"""A1: is_fire del cubo, ¿detecciones o poligonos de EFFIS? Solo lectura.

Incendios de 2021-2024 (val y test). Para cada uno, una caja = huella EFFIS
(parquet, all_touched en initialdate) +-3 celdas, dias t0-2 .. t0+9. Se mide:
 - cobertura de la huella por is_fire en t0, y celdas is_fire FUERA de la huella;
 - en incendios de varios dias, si el conjunto is_fire cambia de un dia a otro
   (Jaccard entre dias consecutivos con fuego). Poligono constante -> J = 1;
 - lo mismo con FIRMS (is_fire_firms) como referencia de deteccion real;
 - si las casillas nuevas (huella - is_fire t0) estan TODAS pegadas a is_fire t0.
"""
import json
import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import binary_dilation

D = "/Volumes/Erick /fireeye/data"
cubo = xr.open_dataset(f"{D}/IberFire.nc")
firms = xr.open_dataset(f"{D}/is_fire_firms.nc")
tiempos = pd.DatetimeIndex(cubo.time.values)
t_firms = pd.DatetimeIndex(firms.time.values)

e = pd.read_parquet(f"{D}/effis_fire_events.parquet")
e = e[e.year >= 2021]
dias = json.load(open("outputs/dias_ardiendo_spread.json"))["por_incendio"]

R, PRE, POST = 3, 2, 10
inc = {}
for fid, g in e.groupby("fire_id"):
    t0 = int(g.t_idx.iloc[0])
    y0, y1 = g.y_idx.min() - R, g.y_idx.max() + R + 1
    x0, x1 = g.x_idx.min() - R, g.x_idx.max() + R + 1
    inc[fid] = (t0, y0, y1, x0, x1, g.y_idx.to_numpy() - y0, g.x_idx.to_numpy() - x0)
tmin = min(v[0] for v in inc.values()) - PRE
tmax = max(v[0] for v in inc.values()) + POST
print(f"incendios 2021-2024: {len(inc)} | dias {tiempos[tmin].date()} .. {tiempos[min(tmax, len(tiempos)-1)].date()}")

cajas = {f: None for f in inc}
cajas_f = {f: None for f in inc}
B = 400
for b0 in range(tmin, tmax, B):
    b1 = min(b0 + B, tmax, len(tiempos))
    blo = cubo["is_fire"].isel(time=slice(b0, b1)).values
    fi0 = t_firms.get_indexer(tiempos[b0:b1])
    ok = fi0 >= 0
    blof = np.zeros_like(blo)
    if ok.any():
        blof[ok] = firms["is_fire_firms"].isel(time=fi0[ok]).values
    for f, (t0, y0, y1, x0, x1, _, _) in inc.items():
        a, z = max(t0 - PRE, b0), min(t0 + POST, b1)
        if a >= z:
            continue
        if cajas[f] is None:
            cajas[f] = np.zeros((PRE + POST, y1 - y0, x1 - x0), bool)
            cajas_f[f] = np.zeros_like(cajas[f])
        cajas[f][a - (t0 - PRE):z - (t0 - PRE)] = blo[a - b0:z - b0, y0:y1, x0:x1] > 0
        cajas_f[f][a - (t0 - PRE):z - (t0 - PRE)] = blof[a - b0:z - b0, y0:y1, x0:x1] > 0
    del blo, blof
    print(f"  bloque {tiempos[b0].date()} leido")

cob, fuera, nuevas_pegadas, nuevas_tot = [], [], 0, 0
jac_cubo, jac_firms, identicos = [], [], 0
cambia_dentro = []
for f, (t0, y0, y1, x0, x1, ys, xs) in inc.items():
    c, cf = cajas[f], cajas_f[f]
    huella = np.zeros(c.shape[1:], bool); huella[ys, xs] = True
    hoy = c[PRE]
    cob.append((hoy & huella).sum() / huella.sum())
    fuera.append(int((hoy & ~huella).sum()))
    nuevas = huella & ~hoy
    if hoy.any():
        pegado = binary_dilation(hoy, np.ones((3, 3), bool))
        nuevas_pegadas += int((nuevas & pegado).sum()); nuevas_tot += int(nuevas.sum())
    con = [d for d in range(PRE, PRE + POST) if c[d].any()]
    if len(con) >= 2:
        for a, b in zip(con, con[1:]):
            u = (c[a] | c[b]).sum()
            jac_cubo.append((c[a] & c[b]).sum() / u)
        identicos += int(all((c[con[0]] == c[d]).all() for d in con[1:]))
        cambia_dentro.append(f)
    conf = [d for d in range(PRE, PRE + POST) if cf[d].any()]
    for a, b in zip(conf, conf[1:]):
        u = (cf[a] | cf[b]).sum()
        jac_firms.append((cf[a] & cf[b]).sum() / u)

cob, fuera = np.array(cob), np.array(fuera)
print(f"\ncobertura de la huella EFFIS por is_fire en t0: media {cob.mean():.3f}, mediana {np.median(cob):.3f}")
print(f"incendios con celdas is_fire FUERA de la huella (caja +-3) en t0: {(fuera > 0).mean():.1%} (media {fuera.mean():.2f} celdas)")
print(f"casillas nuevas pegadas (8-vecindad) a is_fire de t0: {nuevas_pegadas}/{nuevas_tot} = {nuevas_pegadas / max(nuevas_tot, 1):.1%}")
jc, jf = np.array(jac_cubo), np.array(jac_firms)
print(f"\nincendios con >=2 dias de is_fire: {len(cambia_dentro)}")
print(f"  is_fire IDENTICO todos sus dias: {identicos} ({identicos / max(len(cambia_dentro), 1):.1%})")
print(f"  Jaccard cubo entre dias consecutivos: mediana {np.median(jc):.3f}, fraccion = 1: {(jc == 1).mean():.1%} (n={len(jc)})")
print(f"  Jaccard FIRMS entre dias consecutivos: mediana {np.median(jf):.3f}, fraccion = 1: {(jf == 1).mean():.1%} (n={len(jf)})")
