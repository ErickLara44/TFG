"""A1, test sobre la ETIQUETA: ¿las casillas nuevas son el borde de rasterizacion?

Para cada incendio de 2021-2024 del parquet (>=30 ha):
  huella  = celdas del parquet (all_touched sobre su poligono, en initialdate)
  hoy     = is_fire del cubo en t0, dentro de una caja +-3
  nuevas  = huella & ~hoy   (la etiqueta de propagacion)
  C, AT   = su propio poligono rasterizado con regla del centro y con all_touched
Se mide que fraccion de las casillas nuevas cae en AT - C (borde: celdas que el
poligono toca pero cuyo centro queda fuera) y que fraccion en C (interior).
Ademas: ¿cuanto de C esta ya en is_fire de t0?, y la otra mitad de is_fire:
recall de la union de poligonos con initialdate en [d - k, d] para k = 0..15.
"""
import json
import numpy as np
import pandas as pd
import xarray as xr
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.geometry import shape

D = "/Volumes/Erick /fireeye/data"
cubo = xr.open_dataset(f"{D}/IberFire.nc")
tiempos = pd.DatetimeIndex(cubo.time.values)
X, Y = cubo.x.values, cubo.y.values
forma = (cubo.sizes["y"], cubo.sizes["x"])
tr_global = from_origin(X[0] - 500, Y[0] + 500, 1000, 1000)

fs = json.load(open("/Users/erickmollinedolara/Erick/Uni/TFG/EFIIS BUENI/beac5b0981234e8c9d3109bb549a36cc.json"))["features"]
pol = pd.DataFrame([{"id": f["properties"]["id"],
                     "ini": pd.Timestamp(f["properties"]["initialdate"][:10].replace("/", "-")),
                     "area": f["properties"]["area_ha"],
                     "geom": shape(f["geometry"])} for f in fs]).set_index("id")

e = pd.read_parquet(f"{D}/effis_fire_events.parquet")
e = e[e.year >= 2021]
R = 3
inc = {}
for fid, g in e.groupby("fire_id"):
    if fid not in pol.index:
        continue
    t0 = int(g.t_idx.iloc[0])
    y0, y1 = g.y_idx.min() - R, g.y_idx.max() + R + 1
    x0, x1 = g.x_idx.min() - R, g.x_idx.max() + R + 1
    inc[fid] = (t0, y0, y1, x0, x1, g.y_idx.to_numpy() - y0, g.x_idx.to_numpy() - x0)
print(f"incendios con poligono: {len(inc)} de {e.fire_id.nunique()}")

ts = sorted({v[0] for v in inc.values()})
hoy_de = {}
for t in ts:
    hoy_de[t] = cubo["is_fire"].isel(time=t).values > 0

borde = interior = fuera = tot = 0
c_en_hoy = c_tot = 0
for fid, (t0, y0, y1, x0, x1, ys, xs) in inc.items():
    hoy = hoy_de[t0][y0:y1, x0:x1]
    huella = np.zeros(hoy.shape, bool); huella[ys, xs] = True
    tr = from_origin(X[x0] - 500, Y[y0] + 500, 1000, 1000)
    g = pol.loc[fid, "geom"]
    C = rasterize([(g, 1)], out_shape=hoy.shape, transform=tr, all_touched=False).astype(bool)
    AT = rasterize([(g, 1)], out_shape=hoy.shape, transform=tr, all_touched=True).astype(bool)
    nuevas = huella & ~hoy
    tot += int(nuevas.sum())
    borde += int((nuevas & AT & ~C).sum())
    interior += int((nuevas & C).sum())
    fuera += int((nuevas & ~AT).sum())
    c_en_hoy += int((C & hoy).sum()); c_tot += int(C.sum())

print(f"\nhuella del parquet == all_touched del poligono? (comprobacion de la fuente)")
print(f"casillas nuevas (etiqueta) totales: {tot}")
print(f"  en el BORDE de rasterizacion (AT - C): {borde} ({borde / max(tot, 1):.1%})")
print(f"  en el INTERIOR del poligono (C):        {interior} ({interior / max(tot, 1):.1%})")
print(f"  fuera de AT:                            {fuera} ({fuera / max(tot, 1):.1%})")
print(f"celdas del interior C ya en is_fire de t0: {c_en_hoy}/{c_tot} = {c_en_hoy / max(c_tot, 1):.1%}")

# La otra mitad de is_fire: ¿poligonos que siguen marcados dias despues de initialdate?
rng = np.random.default_rng(0)
p21 = pol[(pol.ini >= "2021-01-01") & (pol.ini <= "2024-12-31")]
dias = sorted(rng.choice(sorted(set(p21.ini)), size=40, replace=False))
print(f"\nunion de poligonos con initialdate en [d-k, d], regla del centro, {len(dias)} dias:")
cubos = {d: cubo["is_fire"].isel(time=tiempos.get_loc(pd.Timestamp(d))).values > 0 for d in dias}
for k in (0, 1, 2, 3, 5, 7, 10, 15, 30):
    tp = fp = fn = 0
    for d in dias:
        d = pd.Timestamp(d)
        sub = pol[(pol.ini <= d) & (pol.ini >= d - pd.Timedelta(days=k))]
        r = (rasterize(((g, 1) for g in sub.geom), out_shape=forma, transform=tr_global,
                       all_touched=False).astype(bool) if len(sub) else np.zeros(forma, bool))
        c = cubos[d]
        tp += int((c & r).sum()); fp += int((~c & r).sum()); fn += int((c & ~r).sum())
    print(f"  k={k:2d}: recall {tp / max(tp + fn, 1):.3f}  precision {tp / max(tp + fp, 1):.3f}")
