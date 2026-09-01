#!/usr/bin/env python3
"""
Computes mean/std for every variable in DEFAULT_FEATURE_VARS (spread dataset)
from the datacube and saves to JSON so training scripts can import them.

Usage:
    python scripts/compute_spread_stats.py
    python scripts/compute_spread_stats.py --samples 1000
    python scripts/compute_spread_stats.py --datacube other.nc --output tmp/stats.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATACUBE_PATH
from src.data.data_prop_improved import DEFAULT_FEATURE_VARS, DEFAULT_STATS_PATH
from src.features import SPREAD_CHANNELS

DEFAULT_N_TIME_SAMPLES = 200   # suficiente para mean/std estables con spatial stride
DEFAULT_SPATIAL_STRIDE = 4     # 1 de cada 16 píxeles (920x1188 → 230x297 ≈ 68k puntos/frame)


def _time_slice(n_time, n_samples):
    """Stride contiguo sobre el eje temporal (evita reads aleatorios lentos en NetCDF)."""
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


def _compute_virtual(var, ds, t_slice, sp):
    """Reproduce la lógica de SpreadDataset._read_variable_smart para estadísticas globales."""
    if var in ('wind_u', 'wind_v'):
        ws = _read_temporal(ds, 'wind_speed_mean', t_slice, sp)
        wd = _read_temporal(ds, 'wind_direction_mean', t_slice, sp)
        wd_rad = np.deg2rad(wd)
        # Signo negativo por convencion meteorologica, igual que SpreadDataset
        # y compute_derived_features. Las stats deben describir el mismo vector
        # que ve el modelo. [V-06]
        return -ws * np.sin(wd_rad) if var == 'wind_u' else -ws * np.cos(wd_rad)

    if var == 'hydric_stress':
        t2m = _read_temporal(ds, 't2m_mean', t_slice, sp)
        lst = _read_temporal(ds, 'LST', t_slice, sp)
        if np.nanmean(lst) > 200 and np.nanmean(t2m) < 100:
            return lst - (t2m + 273.15)
        return lst - t2m

    if var == 'solar_risk':
        t2m_max = _read_temporal(ds, 't2m_max', t_slice, sp)
        south = np.zeros_like(t2m_max)
        for a in ('aspect_4', 'aspect_5', 'aspect_6'):
            if a in ds.data_vars:
                south = south + _read_static(ds, a, sp)[None, ...]
        return t2m_max * south

    if var.startswith('CLC_current_'):
        # Mezcla temporal: cada año apunta a la edición de CLC correspondiente.
        suffix = var[len('CLC_current_'):]
        years = pd.to_datetime(ds.time.isel(time=t_slice).values).year.to_numpy()
        buckets = {'CLC_2006': years <= 2009,
                   'CLC_2012': (years > 2009) & (years <= 2015),
                   'CLC_2018': years > 2015}
        parts = []
        for prefix, mask in buckets.items():
            if not mask.any():
                continue
            name = f"{prefix}_{suffix}"
            if name in ds.data_vars:
                vals = _read_static(ds, name, sp).flatten()
                parts.append(np.repeat(vals[None, :], int(mask.sum()), axis=0))
        if not parts:
            return None
        return np.concatenate(parts, axis=0)

    return None


def compute_stats(ds, feature_vars,
                  n_time_samples=DEFAULT_N_TIME_SAMPLES,
                  spatial_stride=DEFAULT_SPATIAL_STRIDE,
                  strict=True):
    n_time = ds.sizes['time']
    t_slice = _time_slice(n_time, n_time_samples)
    sp = max(1, int(spatial_stride))

    n_time_used = len(range(*t_slice.indices(n_time)))
    n_y = len(range(0, ds.sizes['y'], sp))
    n_x = len(range(0, ds.sizes['x'], sp))
    print(f"   stride temporal={t_slice.step} → {n_time_used} timesteps; "
          f"stride espacial={sp} → {n_y}×{n_x} px por frame\n")

    mask = _spain_mask(ds, sp)
    print(f"   dominio: {mask.sum():,} px de {mask.size:,} tras la mascara is_spain")

    stats = {}
    for var in feature_vars:
        print(f"  {var:40s} ", end='', flush=True)

        if var in ds.data_vars:
            da = ds[var]
            vals = _read_temporal(ds, var, t_slice, sp) if 'time' in da.dims else _read_static(ds, var, sp)
        else:
            vals = _compute_virtual(var, ds, t_slice, sp)

        if vals is None:
            msg = f"{var} no esta disponible en el datacubo"
            if strict:
                raise KeyError(
                    f"{msg} y --strict esta activo. Las estadisticas quedarian "
                    "incompletas y la normalizacion fallaria en silencio. [V-08]"
                )
            print("no disponible, skip")
            continue

        vals = _apply_mask(vals, mask)
        mean = float(np.nanmean(vals))
        std = float(np.nanstd(vals))
        if not np.isfinite(mean) or not np.isfinite(std) or std <= 0.0:
            msg = f"{var}: mean={mean}, std={std} no sirve para normalizar"
            if strict:
                raise ValueError(msg)
            print(f"{msg}, skip")
            continue
        stats[var] = {'mean': mean, 'std': std}
        print(f"mean={mean: .4f}  std={std: .4f}")

    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # El defecto sale de config (que lee DATACUBE_PATH del .env), no de una ruta
    # relativa fija: 'data/IberFire.nc' no existe en el repo -- el datacubo vive
    # en el disco externo -- y el defecto viejo fallaba con un "no such file"
    # que no decia que la ruta configurable era la buena.
    parser.add_argument('--datacube', default=DATACUBE_PATH)
    parser.add_argument('--output', default=str(DEFAULT_STATS_PATH))
    parser.add_argument('--samples', type=int, default=DEFAULT_N_TIME_SAMPLES,
                        help=f'Número de timesteps a muestrear (default {DEFAULT_N_TIME_SAMPLES})')
    parser.add_argument('--spatial-stride', type=int, default=DEFAULT_SPATIAL_STRIDE,
                        help=f'Stride espacial para subsample (default {DEFAULT_SPATIAL_STRIDE})')
    parser.add_argument('--end-year', type=int, default=2020,
                        help='ultimo anyo incluido (debe coincidir con el fin de train)')
    parser.add_argument('--no-strict', dest='strict', action='store_false',
                        help='no falla si una variable del registro no se puede calcular')
    parser.set_defaults(strict=True)
    args = parser.parse_args()

    print(f"📂 Abriendo {args.datacube}")
    ds = xr.open_dataset(args.datacube)

    # Solo anyos de train: usar el datacubo entero metia los momentos de 2023-2024,
    # que son el conjunto de test, en la normalizacion. [F-08]
    ds = ds.sel(time=slice(None, f"{args.end_year}-12-31"))
    print(f"   Recorte temporal: hasta {args.end_year} inclusive ({ds.sizes['time']} timesteps)")

    print(f"⚙️  Computando stats para {len(DEFAULT_FEATURE_VARS)} vars "
          f"({args.samples} timesteps, stride espacial {args.spatial_stride})")
    stats = compute_stats(ds, DEFAULT_FEATURE_VARS,
                          n_time_samples=args.samples,
                          spatial_stride=args.spatial_stride,
                          strict=args.strict)

    if args.strict:
        faltan = sorted(set(SPREAD_CHANNELS) - set(stats))
        if faltan:
            raise SystemExit(f"Las estadisticas no cubren el registro. Faltan: {faltan}.")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"\n✅ Guardado en {out_path} ({len(stats)}/{len(DEFAULT_FEATURE_VARS)} vars cubiertas)")


if __name__ == '__main__':
    main()
