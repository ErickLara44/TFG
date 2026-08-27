#!/usr/bin/env python3
"""
Comprueba que cada variable del registro existe en el datacubo, está dentro de su
rango declarado y no es enteramente NaN.

Detecta cosas como dist_to_railways_mean con un máximo de 1,42 km frente a los
51 km de dist_to_roads_mean, que apunta a unidades distintas en el origen. [V-04]

Uso:
    python scripts/validate_datacube.py
    python scripts/validate_datacube.py --datacube /ruta/IberFire.nc --sample 200
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features import REGISTRY, Kind  # noqa: E402

NAN_TOLERANCE = 0.98  # más de un 98 % de NaN se considera variable rota

# float32 guarda 1.0 como 1.0000001. Sin tolerancia, las proporciones CORINE
# se reportaban como "rango [0.000, 1.000] fuera del declarado [0.0, 1.0]".
# Un validador que ladra en los bordes exactos acaba ignorándose. [R14]
RTOL = 1e-5


def _out_of_range(observed: float, bound: float, side: str) -> bool:
    """True si `observed` viola `bound` más allá de la precisión de float32."""
    tol = RTOL * max(abs(bound), 1.0)
    return observed < bound - tol if side == "low" else observed > bound + tol


def validate(ds: xr.Dataset, sample_times: int = 50) -> list[str]:
    problems: list[str] = []

    for name, feat in REGISTRY.items():
        if feat.kind in (Kind.CALENDAR, Kind.DERIVED):
            continue
        if name not in ds.data_vars:
            problems.append(f"{name}: ausente del datacubo")
            continue

        da = ds[name]
        if "time" in da.dims:
            n_time = da.sizes["time"]
            stride = max(1, n_time // max(1, sample_times))
            da = da.isel(time=slice(0, n_time, stride))

        values = da.values
        nan_frac = float(np.isnan(values).mean())
        if nan_frac > NAN_TOLERANCE:
            problems.append(f"{name}: {nan_frac:.1%} de NaN")
            continue

        vmin = float(np.nanmin(values))
        vmax = float(np.nanmax(values))
        if _out_of_range(vmin, feat.vmin, "low") or _out_of_range(vmax, feat.vmax, "high"):
            problems.append(
                f"{name}: rango observado [{vmin:.3f}, {vmax:.3f}] fuera del "
                f"declarado [{feat.vmin}, {feat.vmax}] ({feat.units})"
            )

    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datacube", default=os.getenv("DATACUBE_PATH"))
    parser.add_argument("--sample", type=int, default=50,
                        help="timesteps a muestrear por variable dinámica")
    args = parser.parse_args()

    if not args.datacube:
        print("Define DATACUBE_PATH o pasa --datacube", file=sys.stderr)
        return 2

    print(f"Validando {args.datacube}")
    ds = xr.open_dataset(args.datacube)
    problems = validate(ds, sample_times=args.sample)

    if not problems:
        print(f"OK: {len(REGISTRY)} variables dentro de sus rangos declarados")
        return 0

    print(f"\n{len(problems)} problema(s):\n")
    for p in problems:
        print(f"  - {p}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
