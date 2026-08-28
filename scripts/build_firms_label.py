#!/usr/bin/env python3
"""Construye la etiqueta de ignicion a partir de las anomalias termicas de FIRMS.

Por que no se usa `is_fire` del datacubo
---------------------------------------
`is_fire` cambia de fuente en 2015: la persistencia (celdas que ya ardian el dia
anterior) pasa de ~0% en 2009-2014 a 31-71% en 2015-2024. La etiqueta no
significa lo mismo en la primera mitad del entrenamiento que en validacion y
test, y eso no se arregla filtrando: hay que reconstruirla.

Por que la union de las dos fuentes, y por que desde 2012
---------------------------------------------------------
MODIS y VIIRS son el mismo tipo de producto (anomalia termica) con sensibilidad
y horas de paso distintas. Medido sobre 15-19 agosto 2019, ya agregado a celdas
de 1 km y solo type=0:

    MODIS    186 celdas-dia        VIIRS    398 celdas-dia
    ambas     74      solo MODIS   112 (60% de MODIS)   solo VIIRS  324

VIIRS marca 2,1x mas celdas A LA MISMA RESOLUCION -- agregarlo no lo iguala,
porque lo que difiere es el umbral de deteccion, no la geometria del pixel. Y
MODIS ve 112 celdas que VIIRS no: son cuatro pasadas diarias (Terra + Aqua)
frente a dos. No son la misma muestra vista mejor; son dos muestreos distintos.

La union recoge 2,7x mas senyal que MODIS solo, pero VIIRS S-NPP no existe antes
del 2012-01-20: unir sobre 2009-2024 crearia un salto artificial en 2012, que es
exactamente el defecto que se esta corrigiendo. Por eso el periodo se recorta a
2012-2024, donde ambas fuentes existen de principio a fin.

NOAA-20 queda fuera a proposito: empieza en 2018-04 y volveria a introducir un
escalon a mitad de la serie.

Uso
---
    python scripts/build_firms_label.py --start 2012-01-20 --end 2024-12-31
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config
from src.paths import processed_dir

# Solo fuego de vegetacion. Los otros tipos son fuentes fijas que arden todas
# las noches en el mismo sitio (industria, antorchas de gas) o mar; medido,
# son el 16% de MODIS y el 30% de VIIRS. Como positivos ensenyarian al modelo
# a memorizar refinerias.
TIPO_VEGETACION = 0

VIIRS_CONFIANZA_VALIDA = {"n", "h"}    # nominal y alta; se descarta 'l'
MODIS_CONFIANZA_MINIMA = 30            # el umbral nominal de la coleccion 6.1


def _leer(csv_path, sensor, filtrar_confianza=True):
    if not csv_path.exists():
        raise SystemExit(f"No existe {csv_path}. Descarga primero con download_firms.py")
    df = pd.read_csv(csv_path)
    n0 = len(df)

    df = df[df["type"] == TIPO_VEGETACION]
    n1 = len(df)

    if filtrar_confianza:
        # La confianza viene codificada distinto en cada sensor: MODIS da un
        # numero 0-100, VIIRS da 'l'/'n'/'h'. Compararlas sin traducir seria un
        # error silencioso.
        if sensor == "MODIS":
            df = df[pd.to_numeric(df["confidence"], errors="coerce") >= MODIS_CONFIANZA_MINIMA]
        else:
            df = df[df["confidence"].astype(str).str.lower().isin(VIIRS_CONFIANZA_VALIDA)]
    n2 = len(df)

    print(f"  {sensor:6s} {n0:8,d} detecciones -> {n1:8,d} type=0 -> {n2:8,d} tras confianza")
    return df


def _a_celdas(df, ds):
    """Detecciones (lat, lon, fecha) -> indices (t, y, x) de la rejilla."""
    x_coord = ds.x.values
    y_coord = ds.y.values
    res = float(abs(x_coord[1] - x_coord[0]))
    x0, y0 = float(x_coord[0]), float(y_coord[0])

    tr = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    x, y = tr.transform(df["longitude"].values, df["latitude"].values)

    col = np.floor((x - x0) / res).astype(np.int64)
    fil = np.floor((y0 - y) / res).astype(np.int64)   # el eje y decrece

    fechas = pd.to_datetime(df["acq_date"]).values
    tiempos = pd.to_datetime(ds.time.values)
    t = tiempos.get_indexer(pd.DatetimeIndex(fechas))

    dentro = (
        (col >= 0) & (col < len(x_coord)) &
        (fil >= 0) & (fil < len(y_coord)) &
        (t >= 0)
    )
    fuera = int((~dentro).sum())
    if fuera:
        # El recuadro de descarga incluye Francia, Argelia, Marruecos y
        # Portugal; caen fuera de la rejilla y se descartan aqui a proposito.
        print(f"     {fuera:,} detecciones fuera de la rejilla o del rango temporal")
    return t[dentro], fil[dentro], col[dentro]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datacube", default=config.DATACUBE_PATH)
    ap.add_argument("--start", default="2012-01-20")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--output", default=None)
    ap.add_argument("--sin-filtro-confianza", dest="conf", action="store_false")
    ap.set_defaults(conf=True)
    args = ap.parse_args()

    firms = processed_dir() / "firms"
    print(f"📂 {args.datacube}")
    ds = xr.open_dataset(args.datacube).sel(time=slice(args.start, args.end))
    print(f"   periodo {args.start} → {args.end}: {ds.sizes['time']} dias, "
          f"rejilla {ds.sizes['y']}x{ds.sizes['x']}\n")

    print("🛰️  Leyendo detecciones")
    fuentes = {
        "MODIS": firms / "modis_sp_2009_2024.csv",
        "VIIRS": firms / "viirs_snpp_sp_2012_2024.csv",
    }
    label = np.zeros((ds.sizes["time"], ds.sizes["y"], ds.sizes["x"]), dtype=np.uint8)
    por_fuente = {}

    for sensor, path in fuentes.items():
        df = _leer(path, sensor, args.conf)
        t, y, x = _a_celdas(df, ds)
        marca = np.zeros_like(label, dtype=bool)
        marca[t, y, x] = True
        por_fuente[sensor] = int(marca.sum())
        label |= marca.astype(np.uint8)
        print(f"     -> {por_fuente[sensor]:,} celdas-dia\n")

    total = int(label.sum())
    print(f"🔥 union: {total:,} celdas-dia")
    for sensor, n in por_fuente.items():
        print(f"     {sensor}: {n:,} ({100*n/total:.0f}% de la union)")

    # Fuego NUEVO: arde hoy y no ardia ayer. Es la definicion de ignicion que
    # usa el dataset; se calcula aqui tambien para poder verificarla sin
    # regenerar los parches.
    nuevo = label.copy()
    nuevo[1:] = label[1:] & ~label[:-1]
    print(f"\n   de los cuales arranque (no ardia el dia anterior): "
          f"{int(nuevo.sum()):,} ({100*nuevo.sum()/total:.0f}%)")

    out = xr.Dataset(
        {
            "is_fire_firms": (("time", "y", "x"), label),
            "is_new_fire_firms": (("time", "y", "x"), nuevo),
        },
        coords={"time": ds.time, "y": ds.y, "x": ds.x},
        attrs={
            "description": "Anomalias termicas FIRMS (MODIS C6.1 + VIIRS S-NPP), "
                           "type=0, agregadas a la rejilla de 1 km del datacubo",
            "sources": "MODIS_SP, VIIRS_SNPP_SP",
            "period": f"{args.start}/{args.end}",
            "confidence_filter": str(args.conf),
            "crs": "EPSG:3035",
        },
    )
    destino = Path(args.output) if args.output else processed_dir() / "is_fire_firms.nc"
    out.to_netcdf(destino)
    print(f"\n✅ {destino}")


if __name__ == "__main__":
    main()
