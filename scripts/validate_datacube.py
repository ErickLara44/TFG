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

# Fracción de valores fuera de rango que se acepta como ruido de sensor.
# Sensores como el LST traen valores de relleno extremos en una fracción ínfima
# de píxeles (nubes, borde de swath). Ensanchar el rango declarado para taparlos
# era la salida fácil y ciega el validador: con [100, 460] K un error de escala
# aterrizando en esa banda pasaría inadvertido. Contando la fracción fuera se
# conserva un rango físico honesto — un error de escala afecta a TODOS los
# píxeles y se delata igual, mientras que 0,05 % de relleno no dispara. [R17]
OUTLIER_TOLERANCE = 0.001

# Un valor que se sale del rango declarado por más de la mitad de su propia
# anchura no es ruido de sensor: es imposible. Se reporta aunque sea uno solo,
# porque la tolerancia por fracción no debe tapar un dato absurdo suelto
# (una elevación de 99999 m en un píxel no es un outlier, es un error). [R17]
GROSS_FACTOR = 0.5


def _below(values, bound):
    """Máscara de valores por debajo de `bound`, más allá de la precisión float32."""
    return values < bound - RTOL * max(abs(bound), 1.0)


def _above(values, bound):
    return values > bound + RTOL * max(abs(bound), 1.0)


def validate(ds: xr.Dataset, sample_times: int = 50,
             warnings: list[str] | None = None) -> list[str]:
    """Problemas que invalidan el datacubo. Los avisos de relleno declarado
    (clip_fill) se acumulan en `warnings` si se pasa una lista. [R17]"""
    problems: list[str] = []
    if warnings is None:
        warnings = []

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

        finite = values[np.isfinite(values)]
        if finite.size == 0:
            problems.append(f"{name}: ningun valor finito")
            continue

        out_frac = float((_below(finite, feat.vmin) | _above(finite, feat.vmax)).mean())

        margin = GROSS_FACTOR * (feat.vmax - feat.vmin)
        obs_min, obs_max = float(finite.min()), float(finite.max())
        gross = obs_min < feat.vmin - margin or obs_max > feat.vmax + margin

        if out_frac > OUTLIER_TOLERANCE or gross:
            motivo = "valor imposible" if gross else f"{out_frac:.3%} de los valores"
            # clip_fill silencia SOLO los valores imposibles sueltos (relleno de
            # sensor), nunca una fracción alta fuera de rango: un error de escala
            # afecta a todos los píxeles y debe seguir siendo un problema aunque
            # la variable esté declarada con relleno. [R17]
            es_relleno = feat.clip_fill and out_frac <= OUTLIER_TOLERANCE
            destino = warnings if es_relleno else problems
            destino.append(
                f"{name}: {motivo} fuera del rango declarado "
                f"[{feat.vmin}, {feat.vmax}] ({feat.units}); "
                f"observado [{obs_min:.3f}, {obs_max:.3f}]"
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
    warnings: list[str] = []
    problems = validate(ds, sample_times=args.sample, warnings=warnings)

    if warnings:
        print(f"\n{len(warnings)} aviso(s) de relleno declarado (no invalidan el datacubo):\n")
        for w in warnings:
            print(f"  ~ {w}")

    if not problems:
        print(f"\nOK: {len(REGISTRY)} variables dentro de sus rangos declarados")
        return 0

    print(f"\n{len(problems)} problema(s):\n")
    for p in problems:
        print(f"  - {p}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
