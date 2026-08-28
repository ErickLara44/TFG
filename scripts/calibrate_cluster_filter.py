#!/usr/bin/env python3
"""Calibra el umbral de agrupacion que separa incendio de quema agricola.

El problema
-----------
El 37% de las detecciones FIRMS caen en suelo agricola y el calendario lo
confirma (picos en octubre-diciembre por rastrojo y en marzo por quema de pasto
en el noroeste). Un modelo entrenado con eso aprende el calendario agricola, no
el riesgo meteorologico.

El criterio
-----------
Una quema de rastrojo es una deteccion suelta: una celda, una pasada. Un
incendio real produce varias detecciones contiguas en espacio y/o repetidas en
pasadas sucesivas. Se agrupan las detecciones vecinas (+/-1 celda, +/-1 dia) y
se exige un tamanyo minimo de grupo.

Es un criterio construido SOLO con propiedades de las detecciones. No usa
meteorologia ni FWI: esas son variables de entrada del modelo, y definir la
etiqueta con ellas ensenyaria al modelo la frontera del filtro en vez del
fenomeno (el defecto F-02 de este proyecto).

La calibracion
--------------
No se elige el umbral a ojo: se mide contra los incendios catalogados por EFFIS
(>=30 ha). Pero EFFIS deriva -- su tasa de deteccion cae del 90% al 55% porque
con los anyos cataloga incendios mas pequenyos -- asi que se calibra sobre
2012-2015, donde es estable, y luego se COMPRUEBA que el umbral elegido da lo
mismo calibrado sobre 2016-2019. Si no coincide, el filtro no sirve.
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config
from src.paths import processed_dir

MODIS_CONF_MIN = 30
VIIRS_CONF_OK = {"n", "h"}
ANYOS_SITIO_FIJO = 8      # celda con detecciones en >=8 anyos distintos = fuente fija


def cargar(firms_dir):
    out = []
    for nombre, sensor in (("modis_sp_2009_2024.csv", "MODIS"),
                           ("viirs_snpp_sp_2012_2024.csv", "VIIRS")):
        p = firms_dir / nombre
        if not p.exists():
            raise SystemExit(f"falta {p}")
        df = pd.read_csv(p, usecols=lambda c: c in {
            "latitude", "longitude", "acq_date", "confidence", "type", "frp"})
        df = df[df["type"] == 0]
        if sensor == "MODIS":
            df = df[pd.to_numeric(df["confidence"], errors="coerce") >= MODIS_CONF_MIN]
        else:
            df = df[df["confidence"].astype(str).str.lower().isin(VIIRS_CONF_OK)]
        df["sensor"] = sensor
        out.append(df[["latitude", "longitude", "acq_date", "frp", "sensor"]])
        print(f"  {sensor}: {len(df):,} detecciones utiles")
    df = pd.concat(out, ignore_index=True)
    df["acq_date"] = pd.to_datetime(df["acq_date"])
    return df


def a_rejilla(df, ds):
    tr = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    x, y = tr.transform(df["longitude"].values, df["latitude"].values)
    col = np.floor((x - float(ds.x[0])) / 1000).astype(np.int64)
    fil = np.floor((float(ds.y[0]) - y) / 1000).astype(np.int64)
    t = pd.DatetimeIndex(ds.time.values).get_indexer(pd.DatetimeIndex(df["acq_date"]))
    ok = ((col >= 0) & (col < ds.sizes["x"]) & (fil >= 0) & (fil < ds.sizes["y"]) & (t >= 0))
    spain = ds["is_spain"].values > 0.5
    ok &= spain[np.clip(fil, 0, ds.sizes["y"] - 1), np.clip(col, 0, ds.sizes["x"] - 1)]
    print(f"  dentro de la rejilla y de España: {ok.sum():,} de {len(df):,}")
    d = df[ok].copy()
    d["t"], d["fil"], d["col"] = t[ok], fil[ok], col[ok]
    return d


def quitar_sitios_fijos(d):
    """Celda con detecciones en muchos anyos distintos = antorcha, industria."""
    d = d.copy()
    d["anyo"] = d["t"] // 366
    celda = d["fil"].values * 100000 + d["col"].values
    d["celda"] = celda
    anyos = d.groupby("celda")["acq_date"].apply(lambda s: s.dt.year.nunique())
    fijos = set(anyos[anyos >= ANYOS_SITIO_FIJO].index)
    quita = d["celda"].isin(fijos)
    print(f"  sitios fijos ({ANYOS_SITIO_FIJO}+ anyos): {len(fijos)} celdas, "
          f"{quita.sum():,} detecciones ({100*quita.mean():.1f}%)")
    return d[~quita]


def agrupar(puntos):
    """Union-find sobre (t, fil, col) con vecindad +/-1 en los tres ejes.

    Sobre coordenadas y no sobre la rejilla completa: la rejilla de un anyo son
    400 millones de celdas y las detecciones unas decenas de miles.
    """
    idx = {p: i for i, p in enumerate(puntos)}
    padre = list(range(len(puntos)))

    def find(a):
        while padre[a] != a:
            padre[a] = padre[padre[a]]
            a = padre[a]
        return a

    def une(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            padre[rb] = ra

    vecinos = [(dt, dy, dx) for dt in (-1, 0, 1) for dy in (-1, 0, 1)
               for dx in (-1, 0, 1) if (dt, dy, dx) > (0, 0, 0)]
    for p, i in idx.items():
        t, y, x = p
        for dt, dy, dx in vecinos:
            j = idx.get((t + dt, y + dy, x + dx))
            if j is not None:
                une(i, j)

    grupos = defaultdict(list)
    for p, i in idx.items():
        grupos[find(i)].append(p)
    return list(grupos.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datacube", default=config.DATACUBE_PATH)
    args = ap.parse_args()

    print("🛰️  Cargando detecciones")
    df = cargar(processed_dir() / "firms")
    ds = xr.open_dataset(args.datacube)
    d = a_rejilla(df, ds)
    d = quitar_sitios_fijos(d)

    ef = pd.read_parquet(processed_dir() / "effis_fire_events.parquet")
    efset = set(zip(ef["t_idx"].values, ef["y_idx"].values, ef["x_idx"].values))
    # tolerancia +/-1 celda y +/-1 dia, igual que en la comparacion de etiquetas
    ef_ancho = set()
    for t, y, x in efset:
        for dt in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ef_ancho.add((t + dt, y + dy, x + dx))

    d["anyo_real"] = d["acq_date"].dt.year
    resultados = {}
    for etiqueta, anyos in (("calibracion 2012-2015", range(2012, 2016)),
                            ("control     2016-2019", range(2016, 2020))):
        sub = d[d["anyo_real"].isin(anyos)]
        puntos = list(set(zip(sub["t"].values.tolist(),
                              sub["fil"].values.tolist(),
                              sub["col"].values.tolist())))
        print(f"\n=== {etiqueta}: {len(puntos):,} celdas-dia ===")
        grupos = agrupar(puntos)
        print(f"    {len(grupos):,} grupos")

        con_effis = [len(g) for g in grupos if any(p in ef_ancho for p in g)]
        sin_effis = [len(g) for g in grupos if not any(p in ef_ancho for p in g)]
        print(f"    grupos que casan con un incendio EFFIS >=30 ha: {len(con_effis):,}")
        print(f"    grupos sin correspondencia en EFFIS          : {len(sin_effis):,}")

        print(f"\n    {'umbral':>7}{'grupos':>9}{'% EFFIS conservados':>22}{'% otros conservados':>22}")
        tabla = {}
        for n in (1, 2, 3, 4, 5, 6, 8, 10, 15):
            ce = sum(1 for s in con_effis if s >= n)
            se = sum(1 for s in sin_effis if s >= n)
            pe = 100 * ce / max(1, len(con_effis))
            ps = 100 * se / max(1, len(sin_effis))
            tabla[n] = pe
            print(f"    {n:>7}{ce+se:>9,}{pe:>21.1f}%{ps:>21.1f}%")
        resultados[etiqueta] = tabla

    print("\n=== ¿es estable el umbral entre periodos? ===")
    print(f"    {'umbral':>7}{'calib.':>10}{'control':>10}{'diferencia':>13}")
    a, b = resultados["calibracion 2012-2015"], resultados["control     2016-2019"]
    for n in sorted(a):
        print(f"    {n:>7}{a[n]:>9.1f}%{b[n]:>9.1f}%{abs(a[n]-b[n]):>12.1f} pp")
    ds.close()


if __name__ == "__main__":
    main()
