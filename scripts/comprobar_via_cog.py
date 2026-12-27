#!/usr/bin/env python3
"""Comprueba que leer CLMS por ventanas da lo mismo que bajarlo entero.

Rehace un mes de 2024 por la via COG, lo compara con IberFire.nc y exige que
salgan las mismas medidas que ya dio la via NetCDF en la puerta de validacion
(outputs/validacion_2024_reconstruido.json).

    python scripts/comprobar_via_cog.py --estaticas datos/datacube_static.nc --mes 2024-07
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config
from src.ingesta import cog
from src.ingesta.clms import VARIABLES_QUE_PRODUCE
from src.ingesta.puerta import comparar_variable, medir_sigma_informativo, obtener_stats

PUERTA = Path(__file__).resolve().parents[1] / "outputs" / "validacion_2024_reconstruido.json"
# Cuanto puede moverse cada medida. La correlacion de SWI es 0,60-0,68 y las
# desviaciones 0,02-0,24 sigma: un error de escala, de fecha o de media celda
# las mueve mucho mas que esto.
MARGEN = {"correlacion": 0.01, "desviacion_sigma": 0.01}


def esperado(puerta: dict, mes: str, variable: str):
    """(medida, valor) que dio la via NetCDF. El LST de produccion va aparte."""
    if variable == "LST":
        fila = next(f for f in puerta["informativos"] if f["mes"] == mes)
        return "desviacion_sigma", fila["desviacion_sigma"]
    fila = next(f for f in puerta["variables"] if f["mes"] == mes and f["variable"] == variable)
    medida = "correlacion" if fila["correlacion"] is not None else "desviacion_sigma"
    return medida, fila[medida]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estaticas", required=True)
    ap.add_argument("--mes", default="2024-07", choices=("2024-02", "2024-07", "2024-10"))
    ap.add_argument("--variables", nargs="+", default=list(VARIABLES_QUE_PRODUCE),
                    choices=VARIABLES_QUE_PRODUCE)
    args = ap.parse_args()

    puerta = json.loads(PUERTA.read_text())
    stats = json.loads((config.PROCESSED_DIR / "ignition_stats.json").read_text())
    stats = stats.get("stats", stats)
    estaticas = xr.open_dataset(args.estaticas)
    anyo, mes = map(int, args.mes.split("-"))
    nuevas = cog.proveer_mes(anyo, mes, estaticas, variables=tuple(args.variables))

    espana = estaticas["is_spain"].values > 0.5
    malas = []
    with xr.open_dataset(config.DATACUBE_PATH) as cubo:
        for v in args.variables:
            nueva = nuevas[v]
            ref = cubo[v].sel(time=nueva.time).values
            mascara = np.broadcast_to(espana, ref.shape)
            medida, valor = esperado(puerta, args.mes, v)
            if v == "LST":
                hoy = medir_sigma_informativo(nueva.values, ref, mascara,
                                              obtener_stats(stats, v), v)
            else:
                hoy = comparar_variable(nueva.values, ref, mascara, v, stats)[medida]
            bien = abs(hoy - valor) <= MARGEN[medida]
            print(f"   {v:8s} {medida:17s} NetCDF {valor:.4f}   COG {hoy:.4f}   "
                  f"{'igual' if bien else 'DISTINTO'}", flush=True)
            if not bien:
                malas.append(v)
    if malas:
        raise SystemExit(f"No coinciden: {', '.join(malas)}. No construyas 2025 con esta via.")
    print("Las dos vias dan lo mismo.")


if __name__ == "__main__":
    main()
