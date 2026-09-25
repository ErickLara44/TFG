"""Remallado a la rejilla de IberFire: (y=920, x=1188), EPSG:3035, 1 km.

Los metodos no son una eleccion nuestra: los fija el paper del datacubo
(arXiv 2505.00837). Vecino mas proximo para ERA5-Land (9 km), SWI (12,5 km),
FWI (0,25 grados) y LST (5 km); media para la vegetacion de 300 m. Al ser
deterministas, la puerta de 2024 es una prueba honesta de la implementacion.

Las fuentes de vecino mas proximo y de media llegan en EPSG:4326 (lat/lon
regular); el cubo esta en EPSG:3035 (x/y en metros, proyeccion Lambert
azimutal). Una fila de y constante del cubo no es una fila de latitud
constante: de punta a punta de la rejilla cruza mas de 1,5 grados de
latitud, unos 190 km. El remallado no puede resolverse eje a eje sobre
(y, x) como si compartieran sistema de coordenadas: hay que reproyectar
explicitamente y comparar cada celda con su propio lat/lon.
"""
from __future__ import annotations

import numpy as np
import pyproj

from src.grid import celdas_desde_xy

_A_4326 = pyproj.Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
_A_3035 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)


def rejilla_destino(ds_referencia):
    """Ejes (y, x) del cubo de referencia, como arrays de float64."""
    return (np.asarray(ds_referencia.y.values, dtype=np.float64),
            np.asarray(ds_referencia.x.values, dtype=np.float64))


def malla_latlon_destino(ds_referencia) -> tuple[np.ndarray, np.ndarray]:
    """Malla 2D (lat, lon) en grados del centro de cada celda del cubo.

    Reproyecta los ejes EPSG:3035 (y, x) del cubo a EPSG:4326 con pyproj.
    El resultado no es separable en (fila, columna): una fila de y
    constante no es una fila de latitud constante (ver cabecera del
    modulo), asi que hacen falta las dos mallas 2D completas, de forma
    (len(y), len(x)), y no dos ejes 1D.
    """
    y, x = rejilla_destino(ds_referencia)
    x2d, y2d = np.meshgrid(x, y)
    lon2d, lat2d = _A_4326.transform(x2d, y2d)
    return np.asarray(lat2d, dtype=np.float64), np.asarray(lon2d, dtype=np.float64)


def _indices_vecino(origen, destino) -> np.ndarray:
    """Para cada punto de `destino` (cualquier forma), el indice de `origen` mas cercano."""
    origen = np.asarray(origen, dtype=np.float64)
    destino = np.asarray(destino, dtype=np.float64)
    forma = destino.shape
    destino_flat = destino.ravel()

    if origen.size == 1:
        return np.zeros(forma, dtype=np.int64)

    orden = np.argsort(origen)
    origen_ordenado = origen[orden]
    pos = np.searchsorted(origen_ordenado, destino_flat)
    pos = np.clip(pos, 1, origen.size - 1)
    izquierda = origen_ordenado[pos - 1]
    derecha = origen_ordenado[pos]
    elegir_izquierda = np.abs(destino_flat - izquierda) <= np.abs(destino_flat - derecha)
    indices_ordenados = np.where(elegir_izquierda, pos - 1, pos)
    return orden[indices_ordenados].reshape(forma)


def remallar_vecino(valores, lat_origen, lon_origen, lat_destino, lon_destino):
    """Vecino mas proximo, celda a celda, sobre el lat/lon propio de cada destino.

    `lat_destino`/`lon_destino` son las mallas 2D de `malla_latlon_destino`
    (o equivalentes), no ejes separables: cada celda de destino busca su
    vecino mas cercano en `lat_origen` y en `lon_origen` usando su propia
    latitud y longitud, no una fila o columna compartida con el resto de la
    malla.
    """
    lat_destino = np.asarray(lat_destino, dtype=np.float64)
    lon_destino = np.asarray(lon_destino, dtype=np.float64)
    if lat_destino.shape != lon_destino.shape:
        raise ValueError("lat_destino y lon_destino deben tener la misma forma")

    fil = _indices_vecino(lat_origen, lat_destino)
    col = _indices_vecino(lon_origen, lon_destino)
    return np.asarray(valores, dtype=np.float64)[fil, col]


def remallar_media(valores, lat_origen, lon_origen, ds_destino):
    """Media de las celdas de origen que caen en cada celda de destino.

    Proyecta cada punto de origen (lat/lon, EPSG:4326) a EPSG:3035 y usa
    `src.grid.celdas_desde_xy` -- la fuente unica del proyecto para "en que
    celda cae este punto", con la convencion de BORDE -- para saber a que
    celda del cubo pertenece. Agrega con `np.bincount`: O(n_origen) en vez
    de recorrer cada celda de destino con bucles de Python, que es lo que
    hace intratable remallar las variables de vegetacion de 300 m a 1 km.

    Un NaN en origen no contamina la celda de destino: se descarta antes de
    sumar y de contar, en vez de usar `np.nanmean` por celda (a LAI le
    falta el 15% de los valores dentro de Espanya).
    """
    lat_origen = np.asarray(lat_origen, dtype=np.float64)
    lon_origen = np.asarray(lon_origen, dtype=np.float64)
    valores = np.asarray(valores, dtype=np.float64)

    lon2d, lat2d = np.meshgrid(lon_origen, lat_origen)
    x2d, y2d = _A_3035.transform(lon2d, lat2d)

    fil, col = celdas_desde_xy(ds_destino, x2d.ravel(), y2d.ravel())

    n_y = len(ds_destino.y)
    n_x = len(ds_destino.x)
    valores_flat = valores.ravel()

    dentro = (fil >= 0) & (fil < n_y) & (col >= 0) & (col < n_x)
    validos = dentro & ~np.isnan(valores_flat)

    indice_celda = fil[validos] * n_x + col[validos]
    suma = np.bincount(indice_celda, weights=valores_flat[validos], minlength=n_y * n_x)
    cuenta = np.bincount(indice_celda, minlength=n_y * n_x)

    salida = np.full(n_y * n_x, np.nan, dtype=np.float64)
    con_datos = cuenta > 0
    salida[con_datos] = suma[con_datos] / cuenta[con_datos]
    return salida.reshape(n_y, n_x)
