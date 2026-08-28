#!/usr/bin/env python3
"""
Computes mean/std for every variable in DEFAULT_FEATURE_VARS (ignition dataset)
from the datacube and saves to JSON so training/eval/viz scripts can import them.

Usage:
    python scripts/compute_ignition_stats.py
    python scripts/compute_ignition_stats.py --samples 500
    python scripts/compute_ignition_stats.py --datacube other.nc --output tmp/stats.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.data_ignition_improved import DEFAULT_FEATURE_VARS, DEFAULT_STATS_PATH, VIRTUAL_TIME_VARS
from src.features import IGNITION_CHANNELS, REGISTRY, Transform, apply_transform

DEFAULT_N_TIME_SAMPLES = 200
DEFAULT_SPATIAL_STRIDE = 4


def _time_slice(n_time, n_samples):
    stride = max(1, n_time // max(1, n_samples))
    return slice(0, n_time, stride)


def _apply_mask(arr, mask):
    """Restringe `arr` al dominio de `mask`, devolviendo un vector 1D.

    Se comprueba la FORMA, no el numero de dimensiones: algunas variables
    virtuales (CLC_current_*, vectores de viento) llegan con ejes reordenados o
    reducidos, y adivinar por ndim fallaba con un IndexError. Si las ultimas
    dimensiones no encajan con la mascara, la variable no tiene estructura
    espacial y se devuelve intacta (series de calendario). [R30]
    """
    if arr.ndim >= mask.ndim and arr.shape[-mask.ndim:] == mask.shape:
        return arr[..., mask].ravel()
    return arr


def _spain_mask(ds, sp):
    """Mascara (y, x) del territorio de estudio, submuestreada igual que los datos.

    Sin ella los momentos se calculan sobre toda la rejilla: el 54% es mar o pais
    vecino, y las variables estaticas si tienen valores ahi (elevacion 0, poblacion
    0, is_waterbody 1). Medido: is_waterbody sale con media 0,410 en vez de 0,006
    (5,05 sigma de desvio) y NDVI 0,616 en vez de 0,423. Es el mismo error
    conceptual que F-01 en el muestreo, aplicado a la normalizacion. [R30]
    """
    if "is_spain" not in ds.data_vars:
        raise KeyError("is_spain no esta en el datacubo: no se puede acotar el dominio")
    return ds["is_spain"].isel(y=slice(None, None, sp), x=slice(None, None, sp)).values > 0.5


def _read_temporal(ds, name, t_slice, sp):
    return ds[name].isel(time=t_slice,
                         y=slice(None, None, sp),
                         x=slice(None, None, sp)).values


def _read_static(ds, name, sp):
    return ds[name].isel(y=slice(None, None, sp), x=slice(None, None, sp)).values


def _compute_virtual(var, ds, t_slice):
    """Variables de calendario (1D sobre time). Constantes espacialmente."""
    if var not in VIRTUAL_TIME_VARS:
        return None
    times = pd.to_datetime(ds.time.isel(time=t_slice).values)
    doy = times.dayofyear.values.astype(np.float32)
    two_pi = 2.0 * np.pi
    if var == 'is_weekend':
        return (times.dayofweek.values >= 5).astype(np.float32)
    if var == 'day_of_year_sin':
        return np.sin(two_pi * doy / 365.25).astype(np.float32)
    if var == 'day_of_year_cos':
        return np.cos(two_pi * doy / 365.25).astype(np.float32)
    return None


def _read_values(ds, var, t_slice, sp):
    """Valores crudos de una variable, sea de calendario, temporal o estatica.

    Sustituye al if/elif que estaba embebido en compute_stats. Devuelve None si
    la variable no esta disponible; el caller decide si eso es fatal.
    """
    if var in VIRTUAL_TIME_VARS:
        return _compute_virtual(var, ds, t_slice)
    if var in ds.data_vars:
        da = ds[var]
        if 'time' in da.dims:
            return _read_temporal(ds, var, t_slice, sp)
        return _read_static(ds, var, sp)
    return None


def compute_stats(ds, feature_vars,
                  n_time_samples=DEFAULT_N_TIME_SAMPLES,
                  spatial_stride=DEFAULT_SPATIAL_STRIDE,
                  strict=True):
    """Estadisticas por CANAL, sobre los valores ya transformados.

    Antes se calculaban por variable y sobre el dato crudo. Dos consecuencias:
    las direcciones de viento, que se expanden a (sin, cos), no tenian
    estadisticas propias, y las que llevan log1p u offset se normalizaban con
    los momentos de la escala equivocada. [F-08]
    """
    n_time = ds.sizes['time']
    t_slice = _time_slice(n_time, n_time_samples)
    sp = max(1, int(spatial_stride))

    n_time_used = len(range(*t_slice.indices(n_time)))
    n_y = len(range(0, ds.sizes['y'], sp))
    n_x = len(range(0, ds.sizes['x'], sp))
    print(f"   stride temporal={t_slice.step} -> {n_time_used} timesteps; "
          f"stride espacial={sp} -> {n_y}x{n_x} px por frame\n")

    mask = _spain_mask(ds, sp)
    print(f"   dominio: {mask.sum():,} px de {mask.size:,} tras la mascara is_spain")

    stats = {}
    for var in feature_vars:
        print(f"  {var:40s} ", end='', flush=True)

        vals = _read_values(ds, var, t_slice, sp)
        if vals is None:
            if strict:
                raise KeyError(
                    f"{var} no esta disponible en el datacubo y --strict esta activo. "
                    "Las estadisticas quedarian incompletas y la normalizacion fallaria."
                )
            print("no disponible, skip")
            continue

        transformed = apply_transform(var, vals)
        if REGISTRY[var].transform is Transform.CIRCULAR_DEG:
            pairs = list(zip((f"{var}_sin", f"{var}_cos"), transformed))
            print()
        else:
            pairs = [(var, transformed)]

        for name, arr in pairs:
            arr = _apply_mask(arr, mask)
            mean = float(np.nanmean(arr))
            std = float(np.nanstd(arr))
            label = f"    {name:38s} " if len(pairs) > 1 else ""
            if not np.isfinite(mean) or not np.isfinite(std) or std <= 0.0:
                msg = f"{name}: mean={mean}, std={std} no sirve para normalizar"
                if strict:
                    raise ValueError(msg)
                print(f"{label}{msg}, skip")
                continue
            stats[name] = {'mean': mean, 'std': std}
            print(f"{label}mean={mean: .4f}  std={std: .4f}")

    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datacube', default='data/IberFire.nc')
    parser.add_argument('--output', default=str(DEFAULT_STATS_PATH))
    parser.add_argument('--samples', type=int, default=DEFAULT_N_TIME_SAMPLES,
                        help=f'Número de timesteps a muestrear (default {DEFAULT_N_TIME_SAMPLES})')
    parser.add_argument('--spatial-stride', type=int, default=DEFAULT_SPATIAL_STRIDE,
                        help=f'Stride espacial para subsample (default {DEFAULT_SPATIAL_STRIDE})')
    parser.add_argument('--start-year', type=int, default=2012,
                        help='primer anyo incluido (2012: la etiqueta FIRMS empieza '
                             'el 2012-01-20, asi que train ya no arranca en 2009)')
    parser.add_argument('--end-year', type=int, default=2020,
                        help='ultimo anyo incluido (debe coincidir con el fin de train)')
    parser.add_argument('--no-strict', dest='strict', action='store_false',
                        help='no falla si una variable del registro no se puede calcular')
    parser.set_defaults(strict=True)
    args = parser.parse_args()

    print(f"📂 Abriendo {args.datacube}")
    ds = xr.open_dataset(args.datacube)

    # Las estadisticas se calculan SOLO con anyos de train. Usar el datacubo
    # entero metia momentos de primer y segundo orden de 2023-2024 en la
    # normalizacion del conjunto de test. [F-08]
    ds = ds.sel(time=slice(f"{args.start_year}-01-01", f"{args.end_year}-12-31"))
    print(f"   Recorte temporal: {args.start_year}-{args.end_year} inclusive "
          f"({ds.sizes['time']} timesteps)")

    print(f"⚙️  Computando stats para {len(DEFAULT_FEATURE_VARS)} vars "
          f"({args.samples} timesteps, stride espacial {args.spatial_stride})")
    stats = compute_stats(ds, DEFAULT_FEATURE_VARS,
                          n_time_samples=args.samples,
                          spatial_stride=args.spatial_stride,
                          strict=args.strict)

    if args.strict:
        faltan = sorted(set(IGNITION_CHANNELS) - set(stats))
        sobran = sorted(set(stats) - set(IGNITION_CHANNELS))
        if faltan or sobran:
            raise SystemExit(
                f"Las estadisticas no cubren el registro. Faltan: {faltan}. Sobran: {sobran}."
            )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"\n✅ Guardado en {out_path} ({len(stats)}/{len(IGNITION_CHANNELS)} canales cubiertos)")


if __name__ == '__main__':
    main()
