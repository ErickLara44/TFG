#!/usr/bin/env python3
"""Construye el cubo 2025-2026 mes a mes, reanudable.

    ./.venv/bin/python scripts/construir_cubo.py --desde 2025-01 --hasta 2026-09

Un fichero por mes en <PROCESSED_DIR>/cubo_nuevo/. Reanudable: salta los meses
que ya existen, igual que scripts/download_firms.py.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paths import processed_dir, require_free_space


def meses(desde: str, hasta: str):
    a0, m0 = (int(p) for p in desde.split("-"))
    a1, m1 = (int(p) for p in hasta.split("-"))
    a, m = a0, m0
    while (a, m) <= (a1, m1):
        yield a, m
        a, m = (a + 1, 1) if m == 12 else (a, m + 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--desde", required=True, help="AAAA-MM")
    ap.add_argument("--hasta", required=True, help="AAAA-MM")
    ap.add_argument("--solo-listar", dest="solo_listar", action="store_true",
                    help="enumera los meses pendientes y sale, sin descargar nada")
    args = ap.parse_args()

    destino = processed_dir() / "cubo_nuevo"
    destino.mkdir(parents=True, exist_ok=True)

    pendientes = [(a, m) for a, m in meses(args.desde, args.hasta)
                  if not (destino / f"cubo_{a}{m:02d}.nc").exists()]
    print(f"{len(pendientes)} meses pendientes, destino {destino}")
    if args.solo_listar:
        for a, m in pendientes:
            print(f"   {a}-{m:02d}")
        return 0

    # ~2,8 GB por variable y mes de margen; se comprueba ANTES de empezar a
    # escribir, no antes de listar: listar no toca el disco.
    require_free_space(60, destino)

    import pandas as pd
    import xarray as xr

    from src.config import DATACUBE_PATH
    from src.ingesta.calendario import construir_is_holiday
    from src.ingesta.clms import proveer_mes as proveer_clms
    from src.ingesta.cubo import (
        contrato_de_variables_producidas, ensamblar_mes, escribir_mes_atomico,
    )
    from src.ingesta.era5 import proveer_mes as proveer_era5
    from src.ingesta.fwi_ewds import proveer_mes as proveer_fwi
    from src.ingesta.rejilla import rejilla_destino

    estaticas = xr.open_dataset(processed_dir() / "datacube_static.nc")
    y_destino, x_destino = rejilla_destino(estaticas)
    comunidades = estaticas["AutonomousCommunities"].values
    referencia = xr.open_dataset(DATACUBE_PATH)

    for a, m in pendientes:
        dias = pd.date_range(f"{a}-{m:02d}-01", periods=pd.Period(f"{a}-{m:02d}").days_in_month)
        print(f"   {a}-{m:02d} ...")

        fuentes = {}
        fuentes.update(proveer_era5(a, m, estaticas))
        fuentes.update(proveer_fwi(a, m, estaticas))
        fuentes.update(proveer_clms(a, m, estaticas))
        fuentes["is_holiday"] = xr.DataArray(
            construir_is_holiday(dias, comunidades),
            coords={"time": dias, "y": y_destino, "x": x_destino},
            dims=("time", "y", "x"))

        ds = ensamblar_mes(fuentes, dias)
        problemas = contrato_de_variables_producidas(ds, referencia)
        if problemas:
            raise RuntimeError(
                f"{a}-{m:02d}: no se escribe, no coincide con el cubo de "
                "referencia:\n  " + "\n  ".join(problemas))
        escribir_mes_atomico(ds, destino / f"cubo_{a}{m:02d}.nc")
        print(f"   {a}-{m:02d} listo")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
