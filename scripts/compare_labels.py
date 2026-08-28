#!/usr/bin/env python3
"""Compara `is_fire` del datacubo con las anomalias termicas de FIRMS.

Que pregunta responde
---------------------
`is_fire` cambia de comportamiento en 2015 (la persistencia salta de ~0% a
31-71%). La hipotesis es que cambia la FUENTE. Si es cierta, el acuerdo con
FIRMS -- una referencia externa y homogenea -- deberia romperse justo ahi:
antes de 2015 is_fire deberia parecerse a un conjunto de detecciones, y a
partir de 2015 deberia marcar muchas mas celdas que FIRMS, porque rellena el
perimetro quemado cada dia que dura el incendio.

Como se compara
---------------
Estricto: misma celda, mismo dia.

Tolerante: FIRMS a +/-1 celda y +/-1 dia. Necesario para ser justo -- la hora de
paso del satelite (01:30 de la madrugada cuenta como el dia anterior o el
siguiente segun el convenio) y el error de geolocalizacion a 1 km desplazan
detecciones que son el mismo fuego. Un desacuerdo que sobrevive a esta
tolerancia es un desacuerdo real.

Lee las ventanas descargadas que haya en disco, asi que puede ejecutarse antes
de que termine la descarga: informa del periodo que realmente ha podido cubrir.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer
from scipy.ndimage import binary_dilation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config
from src.paths import processed_dir

TIPO_VEGETACION = 0
VIIRS_CONF_OK = {"n", "h"}
MODIS_CONF_MIN = 30


def cargar_firms(sensor_dir, sensor):
    """Concatena las ventanas presentes en disco (la descarga puede ir a medias)."""
    ficheros = sorted(sensor_dir.glob("*.csv")) if sensor_dir.exists() else []
    trozos = []
    for f in ficheros:
        if f.stat().st_size == 0:
            continue
        try:
            d = pd.read_csv(f)
        except pd.errors.EmptyDataError:
            continue
        if not d.empty:
            trozos.append(d)
    if not trozos:
        return None
    df = pd.concat(trozos, ignore_index=True)
    df = df[df["type"] == TIPO_VEGETACION]
    if sensor == "MODIS":
        df = df[pd.to_numeric(df["confidence"], errors="coerce") >= MODIS_CONF_MIN]
    else:
        df = df[df["confidence"].astype(str).str.lower().isin(VIIRS_CONF_OK)]
    df["acq_date"] = pd.to_datetime(df["acq_date"])
    return df


def a_indices(df, ds_year):
    x_c, y_c = ds_year.x.values, ds_year.y.values
    res = float(abs(x_c[1] - x_c[0]))
    tr = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    x, y = tr.transform(df["longitude"].values, df["latitude"].values)
    col = np.floor((x - float(x_c[0])) / res).astype(np.int64)
    fil = np.floor((float(y_c[0]) - y) / res).astype(np.int64)
    t = pd.DatetimeIndex(ds_year.time.values).get_indexer(pd.DatetimeIndex(df["acq_date"]))
    ok = (col >= 0) & (col < len(x_c)) & (fil >= 0) & (fil < len(y_c)) & (t >= 0)
    return t[ok], fil[ok], col[ok]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datacube", default=config.DATACUBE_PATH)
    ap.add_argument("--start-year", type=int, default=2009)
    ap.add_argument("--end-year", type=int, default=2024)
    args = ap.parse_args()

    firms_dir = processed_dir() / "firms"
    fuentes = {}
    for sensor, sub in (("MODIS", "MODIS_SP"), ("VIIRS", "VIIRS_SNPP_SP")):
        df = cargar_firms(firms_dir / sub, sensor)
        if df is None:
            print(f"⚠️  {sensor}: sin ventanas descargadas todavia")
            continue
        fuentes[sensor] = df
        print(f"📡 {sensor}: {len(df):,} detecciones utiles, "
              f"{df['acq_date'].min().date()} → {df['acq_date'].max().date()}")
    if not fuentes:
        raise SystemExit("No hay datos de FIRMS en disco.")

    ds = xr.open_dataset(args.datacube)
    print(f"\n{'anyo':6}{'is_fire':>9}{'FIRMS':>9}{'coincid.':>10}{'toler.':>9}"
          f"{'is_fire∉FIRMS':>15}{'FIRMS∉is_fire':>15}   fuentes")
    print("-" * 88)

    for year in range(args.start_year, args.end_year + 1):
        dsy = ds.sel(time=slice(f"{year}-01-01", f"{year}-12-31"))
        if dsy.sizes["time"] == 0:
            continue
        isfire = dsy["is_fire"].values > 0

        marca = np.zeros_like(isfire)
        presentes = []
        for sensor, df in fuentes.items():
            d = df[df["acq_date"].dt.year == year]
            if d.empty:
                continue
            presentes.append(sensor)
            t, y, x = a_indices(d, dsy)
            marca[t, y, x] = True

        n_if, n_fi = int(isfire.sum()), int(marca.sum())
        if n_fi == 0:
            print(f"{year:<6}{n_if:9,d}{0:9,d}{'—':>10}{'—':>9}{'—':>15}{'—':>15}   sin datos")
            continue

        estricto = int((isfire & marca).sum())
        # Tolerancia +/-1 dia y +/-1 celda: hora de paso y geolocalizacion.
        marca_ancha = binary_dilation(marca, np.ones((3, 3, 3), bool))
        isfire_ancha = binary_dilation(isfire, np.ones((3, 3, 3), bool))
        tol = int((isfire & marca_ancha).sum())
        solo_if = int((isfire & ~marca_ancha).sum())
        solo_fi = int((marca & ~isfire_ancha).sum())

        print(f"{year:<6}{n_if:9,d}{n_fi:9,d}{estricto:10,d}{tol:9,d}"
              f"{solo_if:9,d} {100*solo_if/n_if:4.0f}%"
              f"{solo_fi:9,d} {100*solo_fi/n_fi:4.0f}%   {'+'.join(presentes)}")

    print("\nestricto = misma celda y mismo dia; toler. = FIRMS a +/-1 celda y +/-1 dia")
    ds.close()


if __name__ == "__main__":
    main()
