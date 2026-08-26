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


def test_hydric_stress_auto_resolves_consistently_across_chunks(synthetic_datacube):
    """La heuristica vieja miraba la MEDIA del chunk. Un mes con LST rellenada a 0 sobre
    zonas sin dato hunde la media por debajo de 200 y resuelve a celsius, desviando el
    canal ~280 unidades. El maximo sigue delatando que la lectura real esta en kelvin.

    Este test discrimina: con .mean() falla (da 280), con .max() pasa (da 6.85). [V-05]"""
    ds = synthetic_datacube.copy(deep=True)
    ds["t2m_mean"][:] = 25.0
    ds["LST"][:] = 0.0             # relleno de "sin dato"
    ds["LST"][:, 0, 0] = 305.0     # unico pixel con lectura real, en kelvin

    out = compute_derived_features(ds, lst_units="auto")

    # 305 K = 31.85 C -> estres = 31.85 - 25 = 6.85
    assert float(out["hydric_stress"].values[0, 0, 0]) == pytest.approx(6.85, abs=0.1)


def test_derived_features_raise_on_missing_input(synthetic_datacube):
    """Un fallo debe propagarse, no devolver el dataset intacto. [V-07]"""
    ds = synthetic_datacube.drop_vars("LST")
    with pytest.raises(KeyError):
        compute_derived_features(ds, lst_units="K", require=["hydric_stress"])
