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


def test_malla_latlon_destino_reproyecta_los_centros_no_los_bordes():
    """Hallazgo Importante I2: media celda de desacuerdo entre las dos familias.

    `src/grid.py` fija la convencion de BORDE -- `ds.x[0]` es el borde
    izquierdo de la primera columna, y `celdas_desde_xy` lo implementa con
    `floor((x - ds.x[0]) / res)` -- y la familia de la media pasa por ahi. La
    familia del vecino reproyectaba `ds.x`/`ds.y` crudos, o sea muestreaba en la
    ESQUINA noroeste de cada celda mientras su docstring decia "el centro":
    500 m de desplazamiento en x y 500 m en y sobre la rejilla real. NDVI y LAI
    quedaban medio pixel desplazados respecto a ERA5, FWI, LST y SWI.

    Se adopta BORDE en las dos, que es la convencion que el proyecto ya eligio
    por un motivo documentado (es la que construyo is_fire_firms y los 131.733
    parches). El centro de la celda es entonces `x + res/2`, `y - res/2`,
    porque el eje y decrece.
    """
    x = np.array([3_000_000.0, 3_100_000.0, 3_200_000.0])
    y = np.array([2_300_000.0, 2_200_000.0])
    res = 100_000.0
    ds = xr.Dataset(coords={"y": y, "x": x})

    lat2d, lon2d = malla_latlon_destino(ds)

    transformador = pyproj.Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
    lon_centro, lat_centro = transformador.transform(x[2] + res / 2, y[0] - res / 2)
    lon_borde, lat_borde = transformador.transform(x[2], y[0])

    assert lat2d.shape == (2, 3)
    assert lon2d.shape == (2, 3)
    assert lat2d[0, 2] == pytest.approx(lat_centro)
    assert lon2d[0, 2] == pytest.approx(lon_centro)
    assert lat2d[0, 2] != pytest.approx(lat_borde), (
        "sigue muestreando en la esquina noroeste de la celda")


def test_la_malla_del_vecino_cae_medio_pixel_dentro_de_la_celda_de_grid():
    """La media celda, medida en metros contra la fuente unica del proyecto.

    `src.grid.celdas_desde_xy` es quien decide en que celda cae un punto. El
    centro que devuelve `malla_latlon_destino` tiene que volver, al
    reproyectarlo de vuelta, a media celda del borde que usa esa funcion: ni al
    borde (lo de antes) ni a una celda entera de distancia.
    """
    res = 1000.0
    y = 2_492_195.9911 - np.arange(4, dtype=np.float64) * res
    x = 2_674_734.3466 + np.arange(5, dtype=np.float64) * res
    ds = xr.Dataset(coords={"y": y, "x": x})

    lat2d, lon2d = malla_latlon_destino(ds)

    a_3035 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    x_vuelta, y_vuelta = a_3035.transform(lon2d[2, 3], lat2d[2, 3])

    assert x_vuelta - x[3] == pytest.approx(res / 2, abs=1e-3)
    assert y[2] - y_vuelta == pytest.approx(res / 2, abs=1e-3)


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


def test_el_vecino_no_rellena_en_silencio_una_celda_de_fuera_del_dominio():
    """Hallazgo Importante I1: el 4,12 % de la rejilla se rellenaba del borde.

    `_indices_vecino` recortaba el `searchsorted` al rango valido, asi que una
    celda de destino fuera del recuadro descargado recibia el valor del borde
    mas cercano -- traido de hasta ~1 grado de distancia -- sin NaN y sin
    aviso. Medido sobre la rejilla real contra el recuadro anterior
    ([44,5, -10,0, 35,0, 5,0]): 45.060 celdas de 1.092.960, 40.175 por el norte
    y 4.885 por el oeste. Caen fuera de `is_spain`, asi que la puerta de 2024
    es ciega a ellas, pero van en el fichero de 2025-2026.

    Medio pixel de desborde se tolera (es la celda de destino que cae justo
    detras del ultimo centro de origen); un grado, no.
    """
    valores = np.array([[10.0, 20.0], [30.0, 40.0]])
    lat_origen = np.array([44.0, 43.0])
    lon_origen = np.array([-6.0, -5.0])
    lat_destino = np.array([[45.0]])   # un grado al norte del dominio
    lon_destino = np.array([[-5.5]])

    with pytest.raises(ValueError) as excinfo:
        remallar_vecino(valores, lat_origen, lon_origen,
                        lat_destino, lon_destino, nombre="t2m_mean")

    mensaje = str(excinfo.value)
    assert "t2m_mean" in mensaje
    assert "lat" in mensaje


def test_el_vecino_tolera_medio_pixel_de_desborde():
    """La otra mitad: la tolerancia no es cero.

    El centro de la celda de destino del borde cae, por construccion, un poco
    mas alla del ultimo centro de la celda de origen. Media celda de origen es
    el limite de lo que el vecino mas proximo puede resolver honestamente.
    """
    valores = np.array([[10.0, 20.0], [30.0, 40.0]])
    lat_origen = np.array([44.0, 43.0])
    lon_origen = np.array([-6.0, -5.0])
    lat_destino = np.array([[44.4]])   # 0,4 grados: menos de media celda (0,5)
    lon_destino = np.array([[-5.5]])

    salida = remallar_vecino(valores, lat_origen, lon_origen,
                             lat_destino, lon_destino, nombre="t2m_mean")

    assert salida[0, 0] == pytest.approx(10.0)


def test_el_vecino_rechaza_un_lat_lon_de_origen_curvilineo():
    """Minor M8: algunos productos de CLMS sirven lat/lon 2D (curvilineo).

    `_indices_vecino` asume ejes 1D regulares y los aplanaria en un sinsentido
    silencioso: el `searchsorted` sobre un array aplanado no ordenado devuelve
    indices sin ningun significado geografico.
    """
    valores = np.zeros((2, 2))
    lat_origen = np.array([[44.0, 44.0], [43.0, 43.0]])
    lon_origen = np.array([[-6.0, -5.0], [-6.0, -5.0]])
    destino = np.array([[43.5]])

    with pytest.raises(ValueError, match="1D"):
        remallar_vecino(valores, lat_origen, lon_origen, destino, destino)


def test_los_indices_del_vecino_se_calculan_una_vez_y_sirven_para_toda_la_serie():
    """Remallar una serie temporal no puede recalcular los indices por paso.

    Medido en la Task 1 de la rama anterior: una malla de destino completa
    (920x1188) tarda ~1,7 s en resolverse. Un mes son 31 dias x 11 variables
    de ERA5 = 341 remallados; recalcular los indices en cada uno son ~10
    minutos por mes, y la ventana son 21 meses. Los indices dependen solo de
    las dos mallas, asi que se calculan una vez y se aplican a todos los
    pasos con `valores[:, fil, col]`.
    """
    import numpy as np

    from src.ingesta.rejilla import indices_vecino, remallar_vecino

    lat_o = np.array([44.0, 43.0, 42.0])
    lon_o = np.array([-6.0, -5.0])
    lat_d = np.array([[43.9, 43.9], [42.1, 42.1]])
    lon_d = np.array([[-5.9, -5.1], [-5.9, -5.1]])

    fil, col = indices_vecino(lat_o, lon_o, lat_d, lon_d, "prueba")

    serie = np.arange(3 * 3 * 2, dtype=np.float64).reshape(3, 3, 2)
    remallada = serie[:, fil, col]

    assert remallada.shape == (3, 2, 2)
    for t in range(3):
        esperado = remallar_vecino(serie[t], lat_o, lon_o, lat_d, lon_d)
        assert np.array_equal(remallada[t], esperado), (
            f"el paso {t} no coincide con remallar_vecino aplicado a ese paso")
