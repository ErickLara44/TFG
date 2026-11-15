"""Verificacion independiente de A1: ¿la etiqueta de casillas nuevas es borde de rasterizacion?

Tecnica distinta a la de scripts/exploracion/a1_*.py: en vez de rasterio, para cada
celda se calcula con shapely el area de interseccion con el poligono de EFFIS y si
su centro cae dentro. Cubre TODOS los anyos (2009-2024), no solo val/test.

Lectura: is_fire esta troceado en (781, 115, 149). Se eligen, por anyo, los dos
trozos (bloque temporal x tesela) con mas incendios y se lee cada trozo una sola
vez. Sesgo declarado: sobrerrepresenta las teselas con mas incendios.
Solo lectura.
"""
import sys
import numpy as np
import pandas as pd
import pyogrio
import xarray as xr
from shapely.geometry import box, Point
from shapely.prepared import prep

D = "/Volumes/Erick /fireeye/data"
GEOJSON = "/Users/erickmollinedolara/Erick/Uni/TFG/EFIIS BUENI/beac5b0981234e8c9d3109bb549a36cc.json"
BT, BY, BX = 781, 115, 149
MARGEN = 5
TROZOS_POR_ANYO = 2
MAX_POR_TROZO = 8

cubo = xr.open_dataset(f"{D}/IberFire.nc")
X = cubo.x.values
Y = cubo.y.values
n_t = cubo.sizes["time"]
print(f"x asc: {X[1] > X[0]} | y desc: {Y[1] < Y[0]} | res x {X[1]-X[0]} y {Y[1]-Y[0]}")

e = pd.read_parquet(f"{D}/effis_fire_events.parquet")
g = e.groupby("fire_id").agg(t0=("t_idx", "first"), year=("year", "first"),
                             y0=("y_idx", "min"), y1=("y_idx", "max"),
                             x0=("x_idx", "min"), x1=("x_idx", "max"),
                             n=("y_idx", "size"))
g["y0m"], g["y1m"] = g.y0 - MARGEN, g.y1 + MARGEN
g["x0m"], g["x1m"] = g.x0 - MARGEN, g.x1 + MARGEN
g["b"] = g.t0 // BT
g["ty"], g["tx"] = g.y0m // BY, g.x0m // BX
# la ventana con margen debe caer en una sola tesela, y t0-1..t0+3 en el mismo bloque
ok = ((g.y1m // BY) == g.ty) & ((g.x1m // BX) == g.tx) & (g.y0m >= 0) & (g.x0m >= 0)
ok &= ((g.t0 - 1) // BT == g.b) & ((g.t0 + 3) // BT == g.b) & (g.t0 + 3 < n_t)
g = g[ok]

elegidos = []
for anyo, ga in g.groupby("year"):
    top = ga.groupby(["b", "ty", "tx"]).size().sort_values(ascending=False).index[:TROZOS_POR_ANYO]
    for k in top:
        sub = ga[(ga.b == k[0]) & (ga.ty == k[1]) & (ga.tx == k[2])]
        elegidos.append(sub.sample(min(MAX_POR_TROZO, len(sub)), random_state=0))
m = pd.concat(elegidos)
print(f"muestra: {len(m)} incendios, {m.groupby(['b','ty','tx']).ngroups} trozos, "
      f"anyos {m.year.min()}-{m.year.max()}")

ids = ",".join(str(int(i)) for i in m.index)
pol = pyogrio.read_dataframe(GEOJSON, where=f"id IN ({ids})")
pol = pol.set_index("id")
print(f"poligonos encontrados por id: {len(pol)} de {len(m)}")

celdas = {}  # fire_id -> dict de arrays
for (b, ty, tx), gk in m.groupby(["b", "ty", "tx"]):
    t_a, y_a, x_a = b * BT, ty * BY, tx * BX
    trozo = cubo["is_fire"].isel(time=slice(t_a, min(t_a + BT, n_t)),
                                 y=slice(y_a, y_a + BY), x=slice(x_a, x_a + BX)).values > 0
    for fid, r in gk.iterrows():
        if fid not in pol.index:
            continue
        geom = pol.loc[fid, "geometry"]
        pg = prep(geom)
        ys = np.arange(r.y0m, r.y1m + 1)
        xs = np.arange(r.x0m, r.x1m + 1)
        huella = set(zip(*e.loc[e.fire_id == fid, ["y_idx", "x_idx"]].to_numpy().T))
        filas = []
        for yy in ys:
            for xx in xs:
                xc, yc = X[xx], Y[yy]
                c = box(xc - 500, yc - 500, xc + 500, yc + 500)
                frac = geom.intersection(c).area / 1e6 if pg.intersects(c) else 0.0
                lt = r.t0 - t_a
                filas.append((yy, xx, (yy, xx) in huella, frac, pg.contains(Point(xc, yc)),
                              trozo[lt, yy - y_a, xx - x_a],
                              trozo[lt - 1, yy - y_a, xx - x_a],
                              trozo[lt + 1, yy - y_a, xx - x_a]))
        df = pd.DataFrame(filas, columns=["y", "x", "huella", "frac", "centro", "hoy", "ayer", "manana"])
        df["fire_id"], df["year"] = fid, r.year
        df["dias"] = (pd.Timestamp(str(pol.loc[fid, "finaldate"])[:10].replace("/", "-"))
                      - pd.Timestamp(str(pol.loc[fid, "initialdate"])[:10].replace("/", "-"))).days
        celdas[fid] = df
    del trozo
    print(f"  trozo b={b} ty={ty} tx={tx}: {len(gk)} incendios", flush=True)

T = pd.concat(celdas.values(), ignore_index=True)
T["periodo"] = np.where(T.year <= 2020, "train 2009-20", "val/test 2021-24")


def informe(t, nombre):
    h = t[t.huella]
    nuevas = h[~h.hoy]
    toca = t[t.frac > 0]
    print(f"\n== {nombre}: {t.fire_id.nunique()} incendios, {len(h)} celdas de huella, {len(nuevas)} casillas nuevas")
    print(f"  ID ok: huella con interseccion > 0 con su poligono        {(h.frac > 0).mean():.3f}")
    print(f"  parquet = cualquier interseccion: celdas que tocan y estan en huella {toca.huella.mean():.3f}")
    print(f"  is_fire(t0) en celdas con CENTRO dentro del poligono      {t[t.centro].hoy.mean():.3f}")
    print(f"  is_fire(t0) en huella con centro FUERA                    {h[~h.centro].hoy.mean():.3f}")
    print(f"  casillas nuevas con centro FUERA del poligono             {(~nuevas.centro).mean():.3f}")
    print(f"  casillas nuevas: fraccion cubierta, mediana / p90         {nuevas.frac.median():.3f} / {nuevas.frac.quantile(.9):.3f}")
    print(f"  interior (centro dentro): fraccion cubierta, mediana      {t[t.centro].frac.median():.3f}")
    print(f"  is_fire(t0-1) en celdas con centro dentro (antes del inicio) {t[t.centro].ayer.mean():.3f}")
    var = t[(t.centro) & (t.dias >= 1)]
    if len(var):
        print(f"  incendios de >=2 dias: is_fire(t0+1) == is_fire(t0) en el interior {(var.manana == var.hoy).mean():.3f} "
              f"({var.fire_id.nunique()} incendios)")


informe(T, "TODO")
for p, tp in T.groupby("periodo"):
    informe(tp, p)
T.to_parquet(sys.argv[1] if len(sys.argv) > 1 else "verificacion_is_fire.parquet")
