"""A2, viabilidad: estado en t0 desde FIRMS (detecciones reales) en vez de is_fire.

Por incendio de EFFIS (2012-2024, donde hay is_fire_firms):
  hoy_F   = is_fire_firms en t0 (o en t0-1..t0) dentro de una caja +-3
  huella  = celdas del parquet (all_touched del poligono final)
  nuevas  = huella & ~hoy_F
Mide cuantos incendios tienen deteccion en t0 (hacen falta para centrar y para
que haya un estado de partida), cuantas casillas nuevas salen, y a que distancia
quedan del fuego detectado: si es propagacion real, no todo deberia estar a 1.
Solo lectura.
"""
import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import distance_transform_cdt

D = "/Volumes/Erick /fireeye/data"
cubo = xr.open_dataset(f"{D}/IberFire.nc")
firms = xr.open_dataset(f"{D}/is_fire_firms.nc")
tc = pd.DatetimeIndex(cubo.time.values)
tf = pd.DatetimeIndex(firms.time.values)

e = pd.read_parquet(f"{D}/effis_fire_events.parquet")
e["date"] = pd.to_datetime(e["date"])
e = e[e.date >= tf[0] + pd.Timedelta(days=1)]
R = 3
filas = []
por_dia = {}
for fid, g in e.groupby("fire_id"):
    d0 = g.date.iloc[0]
    por_dia.setdefault(d0, []).append((fid, g))

for d0, lista in sorted(por_dia.items()):
    i = tf.get_loc(d0)
    hoy = firms["is_fire_firms"].isel(time=i).values > 0
    ayer = firms["is_fire_firms"].isel(time=i - 1).values > 0
    for fid, g in lista:
        y0, y1 = g.y_idx.min() - R, g.y_idx.max() + R + 1
        x0, x1 = g.x_idx.min() - R, g.x_idx.max() + R + 1
        huella = np.zeros((y1 - y0, x1 - x0), bool)
        huella[g.y_idx - y0, g.x_idx - x0] = True
        for nombre, est in (("t0", hoy[y0:y1, x0:x1]), ("t0-1..t0", (hoy | ayer)[y0:y1, x0:x1])):
            dentro = est & huella
            nuevas = huella & ~est
            dist = []
            if dentro.any() and nuevas.any():
                dt = distance_transform_cdt(~est, metric="chessboard")
                dist = dt[nuevas].tolist()
            filas.append({"fire_id": fid, "anyo": d0.year, "estado": nombre,
                          "huella": int(huella.sum()), "detectadas": int(dentro.sum()),
                          "nuevas": int(nuevas.sum()), "dist": dist})

r = pd.DataFrame(filas)
for nombre, s in r.groupby("estado"):
    con = s[s.detectadas > 0]
    dist = np.concatenate([np.array(x) for x in con.dist if len(x)]) if len(con) else np.array([])
    split = np.where(con.anyo <= 2020, "train", np.where(con.anyo <= 2022, "val", "test"))
    print(f"\nestado = FIRMS {nombre}")
    print(f"  incendios 2012-2024: {len(s)} | con deteccion FIRMS en la huella: {len(con)} ({len(con) / len(s):.1%})")
    print(f"  por split: {pd.Series(split).value_counts().to_dict()}")
    print(f"  fraccion de la huella ya detectada: mediana {(con.detectadas / con.huella).median():.0%}")
    print(f"  casillas nuevas: {int(con.nuevas.sum())} (mediana {con.nuevas.median():.0f} por incendio)")
    if len(dist):
        print(f"  distancia (chebyshev) de las nuevas al fuego detectado: "
              f"1: {(dist == 1).mean():.1%} | 2: {(dist == 2).mean():.1%} | 3-5: {((dist >= 3) & (dist <= 5)).mean():.1%} | >5: {(dist > 5).mean():.1%}")
