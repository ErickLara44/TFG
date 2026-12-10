"""El bloque del cuadrado alrededor del punto: una lectura, 121 parches.

El cuadrado de 11 x 11 celdas no lee 121 parches: lee UNA ventana de 74 x 74
y saca cada parche de 64 x 64 como una vista. Lo que fijan estos tests es que
esa vista es, valor a valor, el parche que `get_ignition_tensor` construiria
para la celda que tiene en el centro. Si no lo fuera, la celda central del
cuadrado y la cifra del panel podrian no coincidir.
"""
import asyncio

import numpy as np
import pytest
from pyproj import Transformer

from src.api import data_fetcher as df
from tests.ayudas_api import COL, FIL, LAT, LON, ULTIMO_DIA, preparar_fetcher

A_4326 = Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)


@pytest.fixture
def cubo(synthetic_datacube, monkeypatch, tmp_path):
    ds = synthetic_datacube.copy(deep=True)
    ds["is_spain"].values[:] = 1.0
    preparar_fetcher(monkeypatch, tmp_path, ds)
    return ds


def _centro(ds, fil: int, col: int) -> tuple[float, float]:
    """(lat, lon) del centro de la celda, con la convencion de borde de src/grid.py."""
    x = float(ds.x.values[col]) + 500.0
    y = float(ds.y.values[fil]) - 500.0
    lon, lat = A_4326.transform(x, y)
    return lat, lon


def _tensor(lat, lon):
    return asyncio.run(df.get_ignition_tensor(lat, lon, ULTIMO_DIA))[0][0]


def _bloque(lat, lon):
    return asyncio.run(df.get_ignition_bloque(lat, lon, ULTIMO_DIA))


def test_el_parche_central_del_bloque_es_el_de_get_ignition_tensor(cubo):
    bloque, meta = _bloque(LAT, LON)
    assert bloque.shape[-2:] == (74, 74)
    assert meta["centro"] == {"fil": FIL, "col": COL}
    assert np.array_equal(df.parche_de(bloque, 5, 0, 0), _tensor(LAT, LON))


@pytest.mark.parametrize("dfil, dcol", [(-5, -5), (2, -3), (5, 5)])
def test_un_parche_vecino_es_el_de_get_ignition_tensor_en_su_centro(cubo, dfil, dcol):
    bloque, _ = _bloque(LAT, LON)
    lat, lon = _centro(cubo, FIL + dfil, COL + dcol)
    assert np.array_equal(df.parche_de(bloque, 5, dfil, dcol), _tensor(lat, lon))


def test_cerca_del_borde_el_centro_sigue_coincidiendo(cubo):
    # En la fila 10 la ventana de 74 empieza en la -27: se sale del cubo.
    lat, lon = _centro(cubo, 10, 40)
    bloque, meta = _bloque(lat, lon)
    assert meta["centro"] == {"fil": 10, "col": 40}
    assert np.array_equal(df.parche_de(bloque, 5, 0, 0), _tensor(lat, lon))


def test_es_espanya_marca_las_celdas_fuera(cubo):
    cubo["is_spain"].values[:, 43:] = 0.0
    _, meta = _bloque(LAT, LON)
    es = meta["es_espanya"]
    assert es.shape == (11, 11) and es.dtype == bool
    # Las columnas 35..45 del cuadrado: de la 43 en adelante, fuera.
    assert not es[:, 8:].any()
    assert es[:, :8].all()


def test_fuera_de_la_rejilla_tampoco_es_espanya(cubo):
    # Celda (2, 40): las filas -3..-1 del cuadrado no existen.
    lat, lon = _centro(cubo, 2, 40)
    _, meta = _bloque(lat, lon)
    assert not meta["es_espanya"][:3].any()
    assert meta["es_espanya"][3:].all()


def test_el_bloque_pide_una_sola_meteo(cubo, monkeypatch):
    llamadas = []
    original = df.fetch_climate_window

    async def espia(lat, lon, end_date, n_days=7):
        llamadas.append((lat, lon, end_date, n_days))
        return await original(lat, lon, end_date, n_days)

    monkeypatch.setattr(df, "fetch_climate_window", espia)
    _bloque(LAT, LON)
    assert len(llamadas) == 1
    assert llamadas[0][2:] == (ULTIMO_DIA, 3)
