"""La normalización falla ruidosamente y cuenta canales, no variables. [F-08, V-08]"""
import pytest

from src.data.data_ignition_improved import (
    build_channel_stats_arrays,
    build_normalization_tensors,
)
from src.data.data_prop_improved import (
    build_normalization_tensors as build_spread_normalization_tensors,
)
from src import features as F


def _full_stats(channels):
    return {name: {"mean": 1.0, "std": 2.0} for name in channels}


def test_missing_stats_raise_instead_of_silently_skipping_normalization():
    """mean=0/std=1 deja popdens (hasta 29768) sin normalizar y solo lo avisa un print. [V-08]"""
    stats = _full_stats(F.IGNITION_CHANNELS)
    del stats["popdens_2020"]

    with pytest.raises(KeyError, match="popdens_2020"):
        build_channel_stats_arrays(F.IGNITION_FEATURES, stats)


def test_zero_std_raises():
    stats = _full_stats(F.IGNITION_CHANNELS)
    stats["FWI"] = {"mean": 3.0, "std": 0.0}

    with pytest.raises(ValueError, match="FWI"):
        build_channel_stats_arrays(F.IGNITION_FEATURES, stats)


def test_stats_arrays_have_one_entry_per_channel():
    out = build_channel_stats_arrays(F.IGNITION_FEATURES, _full_stats(F.IGNITION_CHANNELS))
    assert out["mean"].shape == (F.N_IGNITION_CHANNELS,)
    assert out["std"].shape == (F.N_IGNITION_CHANNELS,)


def test_normalization_tensors_have_one_entry_per_channel():
    """Iterar feature_vars da 34 entradas para un batch de 36 canales: sin/cos se quedan fuera."""
    mean_t, std_t = build_normalization_tensors(
        F.IGNITION_FEATURES, _full_stats(F.IGNITION_CHANNELS)
    )
    assert mean_t.shape == (1, 1, F.N_IGNITION_CHANNELS, 1, 1)
    assert std_t.shape == (1, 1, F.N_IGNITION_CHANNELS, 1, 1)


def test_normalization_tensors_raise_on_missing_stats():
    stats = _full_stats(F.IGNITION_CHANNELS)
    del stats["wind_direction_mean_sin"]

    with pytest.raises(KeyError, match="wind_direction_mean_sin"):
        build_normalization_tensors(F.IGNITION_FEATURES, stats)


def test_spread_normalization_tensors_raise_on_missing_stats():
    stats = _full_stats(F.SPREAD_CHANNELS)
    del stats["wind_u"]

    with pytest.raises(KeyError, match="wind_u"):
        build_spread_normalization_tensors(F.SPREAD_FEATURES, stats)


def test_spread_fire_state_adds_one_unnormalized_channel():
    """El canal de fire_state no se normaliza: mean=0, std=1 al final."""
    mean_t, std_t = build_spread_normalization_tensors(
        F.SPREAD_FEATURES, _full_stats(F.SPREAD_CHANNELS), include_fire_state=True
    )
    assert mean_t.shape == (1, 1, F.N_SPREAD_CHANNELS + 1, 1, 1)
    assert mean_t.flatten()[-1].item() == 0.0
    assert std_t.flatten()[-1].item() == 1.0
