"""El vector viento apunta a favor del viento en TODOS los caminos que lo calculan.

La Task 5 corrigio el signo en src/data/preprocessing.py, pero wind_u y wind_v no
existen en IberFire.nc (261 variables, ninguna es wind_u): el camino que corre de
verdad al entrenar propagacion es el on-the-fly de SpreadDataset, que se quedo con
la convencion antigua. Con ella la propagacion avanza 180 grados girada. [V-06]
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from src.data.data_prop_improved import SpreadDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def north_wind_cube(synthetic_datacube):
    """Viento de 10 m/s viniendo del norte (0 grados)."""
    ds = synthetic_datacube.copy(deep=True)
    ds["wind_direction_mean"][:] = 0.0
    ds["wind_speed_mean"][:] = 10.0
    return ds


@pytest.fixture
def east_wind_cube(synthetic_datacube):
    """Viento de 10 m/s viniendo del este (90 grados)."""
    ds = synthetic_datacube.copy(deep=True)
    ds["wind_direction_mean"][:] = 90.0
    ds["wind_speed_mean"][:] = 10.0
    return ds


def _dataset(ds, tmp_path):
    return SpreadDataset(
        datacube=ds, indices=[], filter_fire_samples=False,
        cache_dir=str(tmp_path / "cache"), crop_size=8,
    )


def test_dataset_wind_vector_points_downwind_north(north_wind_cube, tmp_path):
    d = _dataset(north_wind_cube, tmp_path)
    u = d._read_variable_smart("wind_u", 0, 0, 8, 0, 8)
    v = d._read_variable_smart("wind_v", 0, 0, 8, 0, 8)

    assert v.mean() == pytest.approx(-10.0, abs=0.01), \
        "viento del norte sopla HACIA el sur: wind_v debe ser negativa"
    assert abs(u.mean()) < 0.01


def test_dataset_wind_vector_points_downwind_east(east_wind_cube, tmp_path):
    d = _dataset(east_wind_cube, tmp_path)
    u = d._read_variable_smart("wind_u", 0, 0, 8, 0, 8)
    v = d._read_variable_smart("wind_v", 0, 0, 8, 0, 8)

    assert u.mean() == pytest.approx(-10.0, abs=0.01), \
        "viento del este sopla HACIA el oeste: wind_u debe ser negativa"
    assert abs(v.mean()) < 0.01


def test_dataset_agrees_with_preprocessing(north_wind_cube, tmp_path):
    """Los dos caminos que producen wind_u/wind_v deben coincidir."""
    from src.data.preprocessing import compute_derived_features

    ref = compute_derived_features(north_wind_cube.copy(deep=True))
    d = _dataset(north_wind_cube, tmp_path)

    for var in ("wind_u", "wind_v"):
        got = d._read_variable_smart(var, 0, 0, 8, 0, 8)
        expected = ref[var].isel(time=0, y=slice(0, 8), x=slice(0, 8)).values
        np.testing.assert_allclose(got, expected, atol=0.01)


def test_spread_stats_script_uses_the_same_convention(north_wind_cube):
    """Las estadisticas se calculan sobre el mismo vector que ve el modelo."""
    mod = _load_script("compute_spread_stats")

    v = mod._compute_virtual("wind_v", north_wind_cube, slice(0, 4), 1)
    u = mod._compute_virtual("wind_u", north_wind_cube, slice(0, 4), 1)

    assert v.mean() == pytest.approx(-10.0, abs=0.01)
    assert abs(u.mean()) < 0.01
