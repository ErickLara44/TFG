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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config
from src.firms import (GRUPO_MINIMO, a_rejilla, cargar, filtrar_por_grupo,
                       quitar_sitios_fijos)
from src.paths import processed_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datacube", default=config.DATACUBE_PATH)
    ap.add_argument("--start", default="2012-01-20")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--output", default=None)
    ap.add_argument("--grupo-minimo", type=int, default=GRUPO_MINIMO)
    args = ap.parse_args()

    print(f"📂 {args.datacube}")
    ds = xr.open_dataset(args.datacube).sel(time=slice(args.start, args.end))
    print(f"   {args.start} → {args.end}: {ds.sizes['time']} dias, "
          f"rejilla {ds.sizes['y']}x{ds.sizes['x']}\n")

    print("🛰️  Detecciones")
    df = cargar(processed_dir() / "firms")
    d = a_rejilla(df, ds)
    d = quitar_sitios_fijos(d)

    puntos = list(set(zip(d["t"].values.tolist(),
                          d["fil"].values.tolist(),
                          d["col"].values.tolist())))
    print(f"\n🔗 Agrupacion (minimo {args.grupo_minimo} celdas-dia)")
    print(f"   antes:   {len(puntos):,} celdas-dia")
    vivos = filtrar_por_grupo(puntos, args.grupo_minimo)
    print(f"   despues: {len(vivos):,} celdas-dia "
          f"({100*len(vivos)/len(puntos):.0f}%)")

    label = np.zeros((ds.sizes["time"], ds.sizes["y"], ds.sizes["x"]), dtype=np.uint8)
    t, y, x = np.array(sorted(vivos)).T
    label[t, y, x] = 1

    # Fuego NUEVO: arde hoy y no ardia ayer. Es la definicion de ignicion; el
    # dataset la recalcula por su cuenta y las dos vias deben coincidir. [R46]
    nuevo = label.copy()
    nuevo[1:] = label[1:] & ~label[:-1]
    total, arranques = int(label.sum()), int(nuevo.sum())
    print(f"\n🔥 {total:,} celdas-dia con fuego")
    print(f"   arranques (no ardia el dia anterior): {arranques:,} "
          f"({100*arranques/total:.0f}%)")

    anyos = pd.DatetimeIndex(ds.time.values).year
    print(f"\n   {'anyo':6}{'celdas-dia':>12}{'arranques':>11}   split")
    for a in sorted(set(anyos)):
        s_ = anyos == a
        sp = "train" if a <= 2020 else ("val" if a <= 2022 else "TEST")
        print(f"   {a:<6}{int(label[s_].sum()):>12,}{int(nuevo[s_].sum()):>11,}   {sp}")

    out = xr.Dataset(
        {"is_fire_firms": (("time", "y", "x"), label),
         "is_new_fire_firms": (("time", "y", "x"), nuevo)},
        coords={"time": ds.time, "y": ds.y, "x": ds.x},
        attrs={"description": "Anomalias termicas FIRMS (MODIS C6.1 + VIIRS S-NPP), "
                              "type=0, sin sitios fijos, agrupacion minima "
                              f"{args.grupo_minimo}, en la rejilla de 1 km",
               "sources": "MODIS_SP, VIIRS_SNPP_SP",
               "period": f"{args.start}/{args.end}",
               "min_cluster": str(args.grupo_minimo),
               "crs": "EPSG:3035"},
    )
    destino = Path(args.output) if args.output else processed_dir() / "is_fire_firms.nc"
    out.to_netcdf(destino)
    print(f"\n✅ {destino}")


if __name__ == "__main__":
    main()
