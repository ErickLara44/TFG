"""Remallado a la rejilla de IberFire: (y=920, x=1188), EPSG:3035, 1 km.

Los metodos NO son una eleccion nuestra: los fija el paper del datacubo
(arXiv 2505.00837). Vecino mas proximo para ERA5-Land (9 km), SWI (12,5 km),
FWI (0,25 grados) y LST (5 km); media para la vegetacion de 300 m. Al ser
deterministas, la puerta de 2024 es una prueba honesta de la implementacion.
"""
from __future__ import annotations

import numpy as np


def rejilla_destino(ds_referencia):
    """Ejes (y, x) del cubo de referencia, como arrays de float64."""
    return (np.asarray(ds_referencia.y.values, dtype=np.float64),
            np.asarray(ds_referencia.x.values, dtype=np.float64))


def _indices_vecino(origen: np.ndarray, destino: np.ndarray) -> np.ndarray:
    """Para cada punto de `destino`, el indice del punto de `origen` mas cercano."""
    return np.argmin(np.abs(destino[:, None] - origen[None, :]), axis=1)


def remallar_vecino(valores, lat, lon, y_destino, x_destino):
    """Remallado por vecino mas proximo.

    Asigna a cada punto de destino el valor de la celda de origen mas cercana.
    """
    fil = _indices_vecino(np.asarray(lat, dtype=np.float64),
                          np.asarray(y_destino, dtype=np.float64))
    col = _indices_vecino(np.asarray(lon, dtype=np.float64),
                          np.asarray(x_destino, dtype=np.float64))
    return np.asarray(valores, dtype=np.float64)[np.ix_(fil, col)]


def remallar_media(valores, y_origen, x_origen, y_destino, x_destino):
    """Media de las celdas de origen asignadas a cada celda de destino.

    Cada celda de origen se asigna a su celda de destino mas cercana y luego se
    promedia por grupo. `np.nanmean` y no `mean`: a LAI le falta el 15% de los
    valores dentro de Espanya, y un solo hueco no puede anular la celda entera.
    """
    y_origen = np.asarray(y_origen, dtype=np.float64)
    x_origen = np.asarray(x_origen, dtype=np.float64)
    fil = _indices_vecino(np.asarray(y_destino, dtype=np.float64), y_origen)
    col = _indices_vecino(np.asarray(x_destino, dtype=np.float64), x_origen)

    salida = np.full((len(y_destino), len(x_destino)), np.nan, dtype=np.float64)
    valores = np.asarray(valores, dtype=np.float64)
    for i in range(len(y_destino)):
        for j in range(len(x_destino)):
            bloque = valores[np.ix_(fil == i, col == j)]
            if bloque.size and not np.all(np.isnan(bloque)):
                salida[i, j] = np.nanmean(bloque)
    return salida
