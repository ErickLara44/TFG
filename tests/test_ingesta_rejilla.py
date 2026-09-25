"""El remallado a la rejilla del cubo, que es la pieza de la que depende todo lo demas.

El paper de IberFire (arXiv 2505.00837) fija vecino mas proximo para ERA5-Land,
SWI, FWI y LST, y media para la vegetacion de 300 m. Son deterministas: si la
implementacion es correcta, la puerta de 2024 reproduce el cubo publicado.

Las fuentes llegan en EPSG:4326 (lat/lon) y el cubo esta en EPSG:3035 (x/y en
metros); varios tests de este fichero pinan que el remallado reproyecta de
verdad en vez de comparar los dos sistemas de coordenadas eje a eje.
"""
import time

import numpy as np
import pytest
import pyproj
import xarray as xr

from src.ingesta.rejilla import (
    malla_latlon_destino,
    rejilla_destino,
    remallar_media,
    remallar_vecino,
)


def test_vecino_toma_el_valor_de_la_celda_de_origen_mas_cercana():
    """Vecino mas proximo asigna cada celda destino al valor de su origen mas cercano."""
    valores = np.array([[10.0, 20.0],
                        [30.0, 40.0]])
    lat_origen = np.array([44.0, 40.0])
    lon_origen = np.array([-6.0, -2.0])
    y_destino = np.array([43.5, 42.5, 41.5, 40.5])
    x_destino = np.array([-5.5, -4.5, -3.5, -2.5])
    lon_destino, lat_destino = np.meshgrid(x_destino, y_destino)

    salida = remallar_vecino(valores, lat_origen, lon_origen, lat_destino, lon_destino)

    assert salida.shape == (4, 4)
    assert salida[0, 0] == 10.0
    assert salida[-1, -1] == 40.0


def test_vecino_usa_la_latitud_y_longitud_propias_de_cada_celda_de_destino():
    """Pin del defecto de CRS del plan original.

    `remallar_vecino` tomaba `y_destino`/`x_destino` como si fueran ejes de
    latitud/longitud separables, cuando en produccion son los ejes en metros
    del cubo (EPSG:3035). Una fila de y constante del cubo real no es una
    fila de latitud constante: entre el borde oeste y el este de esa misma
    fila la latitud cambia mas de 1.5 grados, unos 190 km. Dos celdas de
    destino que comparten fila deben poder caer en celdas de origen
    distintas; una implementacion separable por ejes las trataria igual.
    """
    transformador = pyproj.Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
    y_fila = 2_492_195.9911
    x_oeste, x_este = 2_674_734.3466, 3_861_734.3466
    lon_oeste, lat_oeste = transformador.transform(x_oeste, y_fila)
    lon_este, lat_este = transformador.transform(x_este, y_fila)

    assert lat_este - lat_oeste > 1.5

    lat_destino = np.array([[lat_oeste, lat_este]])
    lon_destino = np.array([[lon_oeste, lon_este]])

    lat_origen = np.array([lat_este + 0.1, lat_oeste - 0.1])
    lon_origen = np.array([lon_este + 0.1, lon_oeste - 0.1])
    valores = np.array([[11.0, 22.0],
                        [33.0, 44.0]])

    salida = remallar_vecino(valores, lat_origen, lon_origen, lat_destino, lon_destino)

    assert salida.shape == (1, 2)
    assert salida[0, 0] == pytest.approx(44.0)
    assert salida[0, 1] == pytest.approx(11.0)


def test_malla_latlon_destino_reproyecta_con_pyproj():
    """malla_latlon_destino debe coincidir, celda a celda, con pyproj EPSG:3035->4326."""
    x = np.array([3_000_000.0, 3_100_000.0, 3_200_000.0])
    y = np.array([2_300_000.0, 2_200_000.0])
    ds = xr.Dataset(coords={"y": y, "x": x})

    lat2d, lon2d = malla_latlon_destino(ds)

    transformador = pyproj.Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
    lon_esperado, lat_esperado = transformador.transform(x[2], y[0])

    assert lat2d.shape == (2, 3)
    assert lon2d.shape == (2, 3)
    assert lat2d[0, 2] == pytest.approx(lat_esperado)
    assert lon2d[0, 2] == pytest.approx(lon_esperado)


def test_media_agrega_un_bloque_de_origen_por_celda_de_destino():
    """Media promedia el bloque de celdas de origen que proyecta dentro de cada celda de destino."""
    lat_origen = np.array([42.0, 41.0, 40.0, 39.0])
    lon_origen = np.array([-4.0, -3.0, -2.0, -1.0])
    valores = np.arange(16, dtype=np.float64).reshape(4, 4)
    ds_destino = xr.Dataset(coords={
        "y": np.array([2_285_659.35792459, 2_022_676.43317081]),
        "x": np.array([3_000_000.0, 3_262_982.92475378]),
    })

    salida = remallar_media(valores, lat_origen, lon_origen, ds_destino)

    assert salida.shape == (2, 2)
    assert salida[0, 0] == pytest.approx(np.mean([0, 1, 4, 5]))
    assert salida[1, 1] == pytest.approx(np.mean([10, 11, 14, 15]))


def test_la_media_ignora_los_nan_del_origen():
    """Un NaN en una celda de origen no debe envenenar la media de la celda de destino."""
    lat_origen = np.array([40.5, 39.5])
    lon_origen = np.array([-3.5, -2.5])
    valores = np.array([[1.0, np.nan],
                        [3.0, 5.0]])
    ds_destino = xr.Dataset(coords={
        "y": np.array([2_100_000.0, 1_900_000.0]),
        "x": np.array([3_100_000.0, 3_300_000.0]),
    })

    salida = remallar_media(valores, lat_origen, lon_origen, ds_destino)

    assert salida.shape == (2, 2)
    assert salida[0, 0] == pytest.approx(3.0)  # media de 1, 3, 5
    assert np.isnan(salida[0, 1])
    assert np.isnan(salida[1, 0])
    assert np.isnan(salida[1, 1])


def test_rejilla_destino_convierte_a_float64():
    """Pin de hallazgo Minor: el test anterior ya recibia ejes float64 y no ejercia la conversion."""
    ds = xr.Dataset(
        data_vars={"temperature": (["y", "x"], np.zeros((3, 4), dtype=np.float32))},
        coords={
            "y": np.array([100, 200, 300], dtype=np.int32),
            "x": np.array([10, 20, 30, 40], dtype=np.float32),
        },
    )

    y_destino, x_destino = rejilla_destino(ds)

    assert y_destino.dtype == np.float64
    assert x_destino.dtype == np.float64
    assert np.array_equal(y_destino, np.array([100.0, 200.0, 300.0]))
    assert np.array_equal(x_destino, np.array([10.0, 20.0, 30.0, 40.0]))


def test_media_a_escala_realista_termina_en_segundos_no_en_minutos():
    """Pin del hallazgo Important: la version O(n_destino) tardaba ~16.9s por variable a esta escala.

    Origen de ~14.3 millones de puntos (equivalente a NDVI/LAI a 300 m sobre
    Iberia) contra el cubo real de 920x1188. No se afirma "es rapido": se
    mide y se exige un margen generoso que una implementacion O(n_destino)
    con bucles de Python no alcanzaria.
    """
    ds_destino = xr.Dataset(coords={
        "y": 2_492_195.9911 - np.arange(920, dtype=np.float64) * 1000.0,
        "x": 2_674_734.3466 + np.arange(1188, dtype=np.float64) * 1000.0,
    })

    n_lat, n_lon = 2963, 4815
    lat_origen = np.linspace(44.0, 36.0, n_lat)
    lon_origen = np.linspace(-9.5, 3.5, n_lon)
    rng = np.random.default_rng(0)
    valores = rng.uniform(0.0, 1.0, size=(n_lat, n_lon))
    valores[rng.random((n_lat, n_lon)) < 0.15] = np.nan

    inicio = time.perf_counter()
    salida = remallar_media(valores, lat_origen, lon_origen, ds_destino)
    duracion = time.perf_counter() - inicio

    assert salida.shape == (920, 1188)
    assert duracion < 15.0
