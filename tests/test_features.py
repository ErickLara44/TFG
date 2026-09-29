import numpy as np
import pytest

from src import features as F


def test_registry_covers_every_declared_feature():
    for name in F.IGNITION_FEATURES + F.SPREAD_FEATURES:
        assert name in F.REGISTRY, f"{name} no está en REGISTRY"


def test_no_duplicate_features_within_a_set():
    assert len(F.IGNITION_FEATURES) == len(set(F.IGNITION_FEATURES))
    assert len(F.SPREAD_FEATURES) == len(set(F.SPREAD_FEATURES))


def test_circular_features_expand_to_sin_and_cos():
    """Un ángulo en grados ocupa dos canales, no uno. [V-04]"""
    chans = F.channel_names(["wind_direction_mean", "t2m_mean"])
    assert chans == ["wind_direction_mean_sin", "wind_direction_mean_cos", "t2m_mean"]


def test_n_channels_matches_channel_names():
    assert F.n_channels(F.IGNITION_FEATURES) == len(F.IGNITION_CHANNELS)
    assert F.n_channels(F.SPREAD_FEATURES) == len(F.SPREAD_CHANNELS)


def test_ignition_has_no_exact_linear_dependencies():
    """RH_range = RH_max - RH_min y surface_pressure_range = max - min por definicion.
    Tener los tres canales mete una dependencia lineal exacta en la entrada. [V-03]"""
    s = set(F.IGNITION_FEATURES)
    assert "RH_range" not in s
    assert "surface_pressure_range" not in s


def test_circular_transform_is_continuous_across_north():
    """359 grados y 1 grado deben quedar próximos tras la transformación. [V-04]"""
    a = np.array([359.0], dtype=np.float32)
    b = np.array([1.0], dtype=np.float32)
    sin_a, cos_a = F.apply_transform("wind_direction_mean", a)
    sin_b, cos_b = F.apply_transform("wind_direction_mean", b)
    dist = np.hypot(sin_a - sin_b, cos_a - cos_b)[0]
    assert dist < 0.05, f"discontinuidad en el norte: {dist}"


def test_log1p_transform_compresses_heavy_tail():
    """popdens llega a 29768 con mediana 4.5. [V-04]"""
    assert F.REGISTRY["popdens_2020"].transform is F.Transform.LOG1P
    out = F.apply_transform("popdens_2020", np.array([0.0, 29767.0], dtype=np.float32))
    assert out.max() < 11.0


def test_static_and_dynamic_kinds_are_correct():
    assert F.REGISTRY["elevation_mean"].kind is F.Kind.STATIC
    assert F.REGISTRY["t2m_mean"].kind is F.Kind.DYNAMIC
    assert F.REGISTRY["day_of_year_sin"].kind is F.Kind.CALENDAR
    assert F.REGISTRY["wind_u"].kind is F.Kind.DERIVED


def test_unknown_feature_raises():
    with pytest.raises(KeyError):
        F.apply_transform("no_existe", np.zeros(3, dtype=np.float32))


def test_channel_counts_are_pinned():
    """Cambiar estos numeros obliga a reentrenar: que no pase por accidente."""
    assert F.N_IGNITION_CHANNELS == 37
    assert F.N_SPREAD_CHANNELS == 29


def test_spread_trae_los_ocho_sectores_contiguos_y_en_orden():
    """La permutacion diedrica es un desplazamiento ciclico sobre este bloque:
    si los sectores no van seguidos y en orden de brujula, la permutacion
    mezcla canales que no se corresponden y nadie se entera."""
    esperado = [f"aspect_{i}" for i in range(1, 9)]
    i = F.SPREAD_FEATURES.index("aspect_1")
    assert F.SPREAD_FEATURES[i:i + 8] == esperado
    assert "aspect_NODATA" in F.SPREAD_FEATURES
    assert "aspect_NODATA" not in F.SPREAD_FEATURES[i:i + 8]


def test_offset_k_recovers_the_real_thermal_range():
    """t2m_range llega desplazada -273.15 del datacubo. Corregida da amplitudes
    diarias plausibles: la mediana observada -264.09 son 9.06 C. [R12]"""
    assert F.REGISTRY["t2m_range"].transform is F.Transform.OFFSET_K
    out = F.apply_transform("t2m_range", np.array([-272.57, -264.09, -251.93], dtype=np.float32))
    assert out[0] == pytest.approx(0.58, abs=0.01)
    assert out[1] == pytest.approx(9.06, abs=0.01)
    assert out[2] == pytest.approx(21.22, abs=0.01)
    assert (out >= 0).all(), "una amplitud termica no puede ser negativa"
