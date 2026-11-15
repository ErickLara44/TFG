"""A1, prueba decisiva: is_fire del cubo frente a los poligonos de EFFIS rasterizados.

Para una muestra de dias de 2021-2024 se rasteriza la union de TODOS los
poligonos de EFFIS activos ese dia (initialdate <= dia <= finaldate), con la
regla del centro (all_touched=False) y con all_touched=True, en la rejilla del
cubo, y se compara con is_fire de ese dia en toda España. Variantes:
 - solo initialdate (dia de inicio) frente a todo el intervalo;
 - umbral de area: todos, >=5 ha, >=30 ha.
Solo lectura.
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
x, y = cubo.x.values, cubo.y.values
tr = from_origin(x[0] - 500, y[0] + 500, 1000, 1000)
forma = (cubo.sizes["y"], cubo.sizes["x"])

fs = json.load(open("/Users/erickmollinedolara/Erick/Uni/TFG/EFIIS BUENI/beac5b0981234e8c9d3109bb549a36cc.json"))["features"]
pol = pd.DataFrame([{
    "id": f["properties"]["id"],
    "ini": pd.Timestamp(f["properties"]["initialdate"][:10].replace("/", "-")),
    "fin": pd.Timestamp(str(f["properties"]["finaldate"])[:10].replace("/", "-")),
    "area": f["properties"]["area_ha"],
    "geom": shape(f["geometry"]),
} for f in fs])
pol = pol[(pol.ini >= "2021-01-01") & (pol.ini <= "2024-12-31")]
print(f"poligonos EFFIS 2021-2024: {len(pol)} | area: mediana {pol.area.median():.0f} ha, "
      f"<30 ha {(pol.area < 30).mean():.1%} | duracion fin-ini: mediana {(pol.fin - pol.ini).dt.days.median():.0f} d, "
      f"p90 {(pol.fin - pol.ini).dt.days.quantile(.9):.0f} d")

rng = np.random.default_rng(0)
dias_con = sorted(set(pol.ini) | set(pol.fin))
muestra = sorted(rng.choice(dias_con, size=min(60, len(dias_con)), replace=False))


def raster(sub, todo):
    if len(sub) == 0:
        return np.zeros(forma, bool)
    return rasterize(((g, 1) for g in sub.geom), out_shape=forma, transform=tr,
                     all_touched=todo, fill=0, dtype="uint8").astype(bool)


variantes = {
    "intervalo, centro, todos": (lambda d: pol[(pol.ini <= d) & (pol.fin >= d)], False),
    "intervalo, all_touched, todos": (lambda d: pol[(pol.ini <= d) & (pol.fin >= d)], True),
    "intervalo, centro, >=30 ha": (lambda d: pol[(pol.ini <= d) & (pol.fin >= d) & (pol.area >= 30)], False),
    "intervalo, centro, >=5 ha": (lambda d: pol[(pol.ini <= d) & (pol.fin >= d) & (pol.area >= 5)], False),
    "solo initialdate, centro": (lambda d: pol[pol.ini == d], False),
}
acum = {k: [0, 0, 0, 0] for k in variantes}  # tp, fp(cubo no / raster si), fn(cubo si / raster no), dias exactos
total_cubo = 0
for d in muestra:
    t = tiempos.get_loc(pd.Timestamp(d))
    c = cubo["is_fire"].isel(time=t).values > 0
    total_cubo += int(c.sum())
    for k, (sel, todo) in variantes.items():
        r = raster(sel(pd.Timestamp(d)), todo)
        acum[k][0] += int((c & r).sum()); acum[k][1] += int((~c & r).sum())
        acum[k][2] += int((c & ~r).sum()); acum[k][3] += int((c == r).all())

print(f"\n{len(muestra)} dias, {total_cubo} celdas is_fire en total")
print(f"{'variante':34s} {'recall':>8s} {'precision':>10s} {'dias identicos':>15s}")
for k, (tp, fp, fn, ex) in acum.items():
    print(f"{k:34s} {tp / max(tp + fn, 1):8.3f} {tp / max(tp + fp, 1):10.3f} {ex:>8d}/{len(muestra)}")
