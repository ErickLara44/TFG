#!/usr/bin/env python3
"""Exporta la mascara de sitios fijos de FIRMS para el proxy en vivo.

Las 234 celdas que `src/firms.py` identifica como instalaciones salen de los
CSV historicos de MODIS y VIIRS (cientos de MB, en el disco externo) cruzados
con la rejilla del datacubo (28 GB). La API no puede abrir nada de eso en cada
arranque, asi que el resultado se calcula una vez aqui y se versiona.

CONVENCION DE REJILLA -- importante. `a_rejilla` indexa con
`floor((x - ds.x[0]) / res)`, es decir tratando ds.x[0] como el BORDE de la
columna 0. Es la convencion de src/grid.py, la misma con la que la inferencia
elige el parche y con la que el frontend dibuja la celda (C5). No usar argmin:
trataria ds.x[0] como CENTRO y desplazaria todo medio kilometro.

Uso:
    python scripts/export_fixed_sites.py
"""
import argparse
import json
import sys
from pathlib import Path

import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config
from src.firms import ANYOS_SITIO_FIJO, a_rejilla, cargar, celdas_de_sitios_fijos
from src.grid import resolucion
from src.paths import processed_dir

SALIDA = Path(__file__).resolve().parents[1] / "data" / "firms_sitios_fijos.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datacube", default=config.DATACUBE_PATH)
    ap.add_argument("--output", default=SALIDA)
    args = ap.parse_args()

    print(f"📂 {args.datacube}")
    ds = xr.open_dataset(args.datacube)
    res = resolucion(ds)

    print("🛰️  Detecciones")
    d = a_rejilla(cargar(processed_dir() / "firms"), ds)
    celdas = sorted(celdas_de_sitios_fijos(d, ANYOS_SITIO_FIJO))
    print(f"\n📍 sitios fijos: {len(celdas)} celdas")

    salida = {
        "descripcion": (
            "Celdas con detecciones FIRMS en 8 o mas anyos distintos: no son "
            "incendios, son instalaciones fijas (industria, antorchas de gas). "
            "Generado por scripts/export_fixed_sites.py."
        ),
        "convencion": (
            "col = floor((x_3035 - origen_x) / res); "
            "fil = floor((origen_y - y_3035) / res). "
            "origen_* es ds.x[0]/ds.y[0] tratado como BORDE de la celda 0, que "
            "es como indexa src.firms.a_rejilla -- NO como centro."
        ),
        "origen_x": float(ds.x[0]),
        "origen_y": float(ds.y[0]),
        "res": res,
        "anyos_min": ANYOS_SITIO_FIJO,
        "celdas": [[fil, col] for fil, col in celdas],
    }
    salida_final = Path(args.output)
    temporal = salida_final.with_name(salida_final.name + ".tmp")
    temporal.write_text(json.dumps(salida, indent=1), encoding="utf-8")
    temporal.replace(salida_final)
    print(f"💾 {salida_final}")


if __name__ == "__main__":
    main()
