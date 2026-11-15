"""Viabilidad de etiquetas de tiempo de llegada (ETA) y ROS desde FIRMS con hora.

Para cada incendio de EFFIS, se toman las detecciones de FIRMS (MODIS + VIIRS,
filtradas como en src/firms.py) que caen en su huella entre el dia anterior y
15 dias despues, se calcula la primera deteccion de cada celda y se mide si hay
progresion: varias celdas, con primeras detecciones en pasadas distintas.
Solo lectura. No escribe nada en el repo.
"""
import sys
import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer

sys.path.insert(0, "/Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire")
from src.firms import TIPO_VEGETACION, MODIS_CONF_MIN, VIIRS_CONF_OK
from src.grid import celdas_desde_xy

D = "/Volumes/Erick /fireeye/data"
ds = xr.open_dataset(f"{D}/IberFire.nc")

trozos = []
for nombre, sensor in (("modis_sp_2009_2024.csv", "MODIS"), ("viirs_snpp_sp_2012_2024.csv", "VIIRS")):
    df = pd.read_csv(f"{D}/firms/{nombre}", usecols=["latitude", "longitude", "acq_date",
                                                     "acq_time", "confidence", "type"])
    df = df[df["type"] == TIPO_VEGETACION]
    if sensor == "MODIS":
        df = df[pd.to_numeric(df["confidence"], errors="coerce") >= MODIS_CONF_MIN]
    else:
        df = df[df["confidence"].astype(str).str.lower().isin(VIIRS_CONF_OK)]
    df["sensor"] = sensor
    trozos.append(df)
f = pd.concat(trozos, ignore_index=True)
hhmm = f["acq_time"].astype(int)
f["ts"] = pd.to_datetime(f["acq_date"]) + pd.to_timedelta(hhmm // 100, "h") + pd.to_timedelta(hhmm % 100, "m")
tr = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
x, y = tr.transform(f["longitude"].values, f["latitude"].values)
fil, col = celdas_desde_xy(ds, x, y)
ok = (fil >= 0) & (fil < ds.sizes["y"]) & (col >= 0) & (col < ds.sizes["x"])
f = f[ok].assign(fil=fil[ok], col=col[ok])
print(f"detecciones FIRMS utiles en la rejilla: {len(f):,} (MODIS {sum(f.sensor=='MODIS'):,}, VIIRS {sum(f.sensor=='VIIRS'):,})")

e = pd.read_parquet(f"{D}/effis_fire_events.parquet")
e["date"] = pd.to_datetime(e["date"])
huella = e[["fire_id", "y_idx", "x_idx", "date", "year"]].rename(columns={"y_idx": "fil", "x_idx": "col"})
j = huella.merge(f[["fil", "col", "ts", "sensor"]], on=["fil", "col"])
j = j[(j["ts"] >= j["date"] - pd.Timedelta(days=1)) & (j["ts"] < j["date"] + pd.Timedelta(days=15))]

primera = j.groupby(["fire_id", "fil", "col"])["ts"].min().reset_index()
res = []
for fid, g in primera.groupby("fire_id"):
    pasadas = g["ts"].dt.floor("h").nunique()
    span_h = (g["ts"].max() - g["ts"].min()).total_seconds() / 3600
    res.append((fid, len(g), pasadas, span_h))
r = pd.DataFrame(res, columns=["fire_id", "celdas_det", "pasadas", "span_h"])
info = e.groupby("fire_id").agg(year=("year", "first"), celdas=("x_idx", "size"))
r = info.join(r.set_index("fire_id"), how="left").fillna({"celdas_det": 0, "pasadas": 0, "span_h": 0})
r["split"] = np.where(r.year <= 2020, "train", np.where(r.year <= 2022, "val", "test"))
r["progresion"] = (r.celdas_det >= 3) & (r.pasadas >= 2) & (r.span_h > 0)

print(f"\nincendios EFFIS: {len(r)}")
print(f"con alguna deteccion FIRMS en su huella: {(r.celdas_det > 0).sum()} ({(r.celdas_det > 0).mean():.1%})")
print(f"con PROGRESION medible (>=3 celdas, >=2 pasadas): {r.progresion.sum()} ({r.progresion.mean():.1%})")
print("\npor split:")
print(r.groupby("split").agg(incendios=("progresion", "size"), con_progresion=("progresion", "sum")))
p = r[r.progresion]
print("\nen los que tienen progresion:")
print(f"  celdas detectadas por incendio: mediana {p.celdas_det.median():.0f}, p90 {p.celdas_det.quantile(.9):.0f}")
print(f"  cobertura de la huella: mediana {(p.celdas_det / p.celdas).median():.0%}")
print(f"  pasadas distintas: mediana {p.pasadas.median():.0f}, p90 {p.pasadas.quantile(.9):.0f}")
print(f"  horas entre primera y ultima celda: mediana {p.span_h.median():.1f}, p90 {p.span_h.quantile(.9):.1f}")
print(f"  celdas con primera deteccion (total, para entrenar ETA): {int(p.celdas_det.sum())}")
