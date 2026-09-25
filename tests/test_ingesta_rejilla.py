"""El remallado a la rejilla del cubo, que es la pieza de la que depende todo lo demas.

El paper de IberFire (arXiv 2505.00837) fija vecino mas proximo para ERA5-Land,
SWI, FWI y LST, y media para la vegetacion de 300 m. Son deterministas: si la
implementacion es correcta, la puerta de 2024 reproduce el cubo publicado.
"""
import numpy as np
import pytest
import xarray as xr

from src.ingesta.rejilla import rejilla_destino, remallar_media, remallar_vecino


def test_vecino_toma_el_valor_de_la_celda_de_origen_mas_cercana():
    """Vecino mas proximo asigna cada punto destino al valor de su origen mas cercano."""
    # Origen grueso de 2x2 en grados; destino fino de 4x4 dentro del mismo recuadro.
    valores = np.array([[10.0, 20.0],
                        [30.0, 40.0]])
    lat = np.array([44.0, 40.0])
    lon = np.array([-6.0, -2.0])
    y_destino = np.array([43.5, 42.5, 41.5, 40.5])
    x_destino = np.array([-5.5, -4.5, -3.5, -2.5])

    salida = remallar_vecino(valores, lat, lon, y_destino, x_destino)

    assert salida.shape == (4, 4)
    # La esquina superior izquierda del destino esta mas cerca de (44, -6) -> 10.0
    assert salida[0, 0] == 10.0
    # La inferior derecha, de (40, -2) -> 40.0
    assert salida[-1, -1] == 40.0


def test_media_agrega_un_bloque_de_origen_por_celda_de_destino():
    """Media promedia un bloque de celdas de origen para cada celda de destino."""
    # 4x4 de origen -> 2x2 de destino: cada celda destino promedia un bloque 2x2.
    valores = np.arange(16, dtype=np.float64).reshape(4, 4)
    y_origen = np.array([3.5, 2.5, 1.5, 0.5])
    x_origen = np.array([0.5, 1.5, 2.5, 3.5])
    y_destino = np.array([3.0, 1.0])
    x_destino = np.array([1.0, 3.0])

    salida = remallar_media(valores, y_origen, x_origen, y_destino, x_destino)

    assert salida.shape == (2, 2)
    assert salida[0, 0] == pytest.approx(np.mean([0, 1, 4, 5]))
    assert salida[1, 1] == pytest.approx(np.mean([10, 11, 14, 15]))


def test_la_media_ignora_los_nan_del_origen():
    """Un NaN en una celda de origen no debe envenenar toda la celda de destino."""
    valores = np.array([[1.0, np.nan],
                        [3.0, 5.0]])
    y_origen = np.array([1.5, 0.5])
    x_origen = np.array([0.5, 1.5])
    y_destino = np.array([1.0])
    x_destino = np.array([1.0])

    salida = remallar_media(valores, y_origen, x_origen, y_destino, x_destino)

    assert salida[0, 0] == pytest.approx(3.0)  # media de 1, 3, 5


def test_rejilla_destino_devuelve_ejes_como_float64():
    """rejilla_destino devuelve los ejes (y, x) de un Dataset como arrays float64."""
    # Crear un Dataset de referencia con ejes y, x
    ds = xr.Dataset(
        data_vars={"temperature": (["y", "x"], np.zeros((3, 4)))},
        coords={
            "y": np.array([100.0, 200.0, 300.0]),
            "x": np.array([10.0, 20.0, 30.0, 40.0]),
        }
    )

    y_destino, x_destino = rejilla_destino(ds)

    assert isinstance(y_destino, np.ndarray)
    assert isinstance(x_destino, np.ndarray)
    assert y_destino.dtype == np.float64
    assert x_destino.dtype == np.float64
    assert np.array_equal(y_destino, np.array([100.0, 200.0, 300.0]))
    assert np.array_equal(x_destino, np.array([10.0, 20.0, 30.0, 40.0]))
