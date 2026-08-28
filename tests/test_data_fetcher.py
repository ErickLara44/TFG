import pytest

from src.api.data_fetcher import _coalesce, _circular_mean_deg


def test_coalesce_keeps_a_real_zero():
    """`x or default` convierte 0.0 grados en 20 grados. [V-D]"""
    assert _coalesce(0.0, 20.0) == 0.0
    assert _coalesce(None, 20.0) == 20.0
    assert _coalesce(13.5, 20.0) == 13.5


def test_circular_mean_of_350_and_10_is_zero_not_180():
    """La media aritmética de ángulos da el sentido opuesto. [V-06]"""
    assert _circular_mean_deg([350.0, 10.0]) == pytest.approx(0.0, abs=0.01)


def test_circular_mean_of_north_and_east_is_northeast():
    assert _circular_mean_deg([0.0, 90.0]) == pytest.approx(45.0, abs=0.01)


def test_circular_mean_empty_returns_none():
    assert _circular_mean_deg([]) is None


def test_ignition_channel_count_matches_registry():
    from src.api import data_fetcher as df
    from src import features as F
    assert df.IGNITION_CHANNELS is F.IGNITION_CHANNELS
