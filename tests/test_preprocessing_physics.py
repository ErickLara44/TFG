import numpy as np
import pytest

from src.data.preprocessing import compute_derived_features


def test_wind_vectors_point_downwind(synthetic_datacube):
    """Viento del norte (0 grados) sopla HACIA el sur: v debe ser negativa. [V-06]"""
    ds = synthetic_datacube.copy(deep=True)
    ds["wind_direction_mean"][:] = 0.0     # viene del norte
    ds["wind_speed_mean"][:] = 10.0

    out = compute_derived_features(ds)

    assert out["wind_v"].values.mean() == pytest.approx(-10.0, abs=0.01), \
        "wind_v debe ser negativa con viento del norte"
    assert abs(out["wind_u"].values.mean()) < 0.01


def test_wind_vectors_east_wind(synthetic_datacube):
    """Viento del este (90 grados) sopla HACIA el oeste: u debe ser negativa. [V-06]"""
    ds = synthetic_datacube.copy(deep=True)
    ds["wind_direction_mean"][:] = 90.0
    ds["wind_speed_mean"][:] = 10.0

    out = compute_derived_features(ds)

    assert out["wind_u"].values.mean() == pytest.approx(-10.0, abs=0.01)
    assert abs(out["wind_v"].values.mean()) < 0.01


def test_hydric_stress_units_are_explicit_not_inferred(synthetic_datacube):
    """Con lst_units fijado, el resultado no depende de la media del chunk. [V-05]"""
    ds = synthetic_datacube.copy(deep=True)
    ds["LST"][:] = 305.0        # kelvin
    ds["t2m_mean"][:] = 25.0    # celsius

    out = compute_derived_features(ds, lst_units="K")
    # 305 K = 31.85 C -> estrés = 31.85 - 25 = 6.85
    assert out["hydric_stress"].values.mean() == pytest.approx(6.85, abs=0.1)


def test_hydric_stress_same_result_for_partial_chunk(synthetic_datacube):
    """Un subconjunto temporal debe dar el mismo estrés que el completo. [V-05]"""
    ds = synthetic_datacube.copy(deep=True)
    ds["LST"][:] = 305.0
    ds["t2m_mean"][:] = 25.0

    full = compute_derived_features(ds.copy(deep=True), lst_units="K")
    part = compute_derived_features(ds.isel(time=slice(0, 5)).copy(deep=True), lst_units="K")

    assert full["hydric_stress"].values[:5].mean() == pytest.approx(
        part["hydric_stress"].values.mean(), abs=1e-4
    )


def test_derived_features_raise_on_missing_input(synthetic_datacube):
    """Un fallo debe propagarse, no devolver el dataset intacto. [V-07]"""
    ds = synthetic_datacube.drop_vars("LST")
    with pytest.raises(KeyError):
        compute_derived_features(ds, lst_units="K", require=["hydric_stress"])
