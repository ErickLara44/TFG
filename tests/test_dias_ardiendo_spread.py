"""Tests de dias_ardiendo_spread: conteo, lector por bloques y parseo de nombres."""
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dias_ardiendo_spread as d  # noqa: E402


def _m(dias, k=2, n=10):
    m = np.zeros((n, k), bool)
    for dia in dias:
        m[dia, 0] = True
    return m


def test_un_dia():
    assert d.contar_dias(_m([0])) == (1, 1)


def test_huecos():
    assert d.contar_dias(_m([0, 1, 3])) == (3, 2)


def test_sin_deteccion_en_d0():
    assert d.contar_dias(_m([2, 3])) == (2, 0)


def test_cualquier_celda_cuenta():
    m = np.zeros((10, 3), bool)
    m[0, 2] = True
    m[1, 1] = True
    assert d.contar_dias(m) == (2, 2)


def test_parseo_fire_id():
    assert d.fire_id_desde_nombre("fuego_045914.pt") == 45914
    assert d.fire_id_desde_nombre(Path("x/fuego_000007.pt")) == 7
    with pytest.raises(ValueError):
        d.fire_id_desde_nombre("otro.pt")


def _ds(n_t=20):
    arr = np.zeros((n_t, 5, 6), np.uint8)
    return xr.Dataset({"is_fire": (("time", "y", "x"), arr)}), arr


def test_lector_cruza_frontera_de_bloque():
    ds, arr = _ds()
    # incendio en t0=3, bloque de 5: dias 3,4 | 5,6 -> frontera en t=5
    arr[3, 1, 1] = 1
    arr[4, 2, 2] = 1
    arr[6, 1, 1] = 1
    inc = {1: (3, np.array([1, 2]), np.array([1, 2]))}
    mats = d.leer_detecciones(ds, inc, bloque=5)
    assert mats[1].shape == (10, 2)
    assert d.contar_dias(mats[1]) == (3, 2)
    np.testing.assert_array_equal(np.flatnonzero(mats[1].any(axis=1)), [0, 1, 3])


def test_lector_ventana_truncada():
    ds, arr = _ds(20)
    arr[17, 0, 0] = 1
    arr[19, 0, 0] = 1
    inc = {9: (17, np.array([0]), np.array([0]))}
    mats = d.leer_detecciones(ds, inc, bloque=4)
    assert mats[9].shape == (3, 1)  # 17,18,19
    assert d.contar_dias(mats[9]) == (2, 1)
    assert d.fue_truncado(ds.sizes["time"], 17)
    assert not d.fue_truncado(ds.sizes["time"], 10)


def test_resumen():
    r = d.resumir([1, 1, 1, 3], [1, 1, 1, 2])
    assert r["incendios"] == 4
    assert r["fraccion_un_dia"] == 0.75
    assert r["mediana"] == 1 and r["max"] == 3
