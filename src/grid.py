"""Fuente unica de la georreferenciacion: de coordenadas EPSG:3035 a celda.

Existe por la misma razon que src/features.py: habia dos implementaciones de la
misma pregunta, y diferian en media celda.

    src/firms.py            floor((x - x0) / res)      convencion de BORDE
    src/api/data_fetcher.py argmin(|x - ds.x|)         convencion de CENTRO

Se adopta la de BORDE. No porque este demostrado que ds.x son bordes -- los
atributos del datacubo no lo dicen: geospatial_x_min coincide con x[0], asi que
se escribieron desde las coordenadas -- sino porque es la que construyo la
etiqueta is_fire_firms y, con ella, los 131.733 parches. Cambiarla los
invalidaria.

Medida que acota el riesgo: la correlacion cruzada de is_fire_firms contra el
is_fire del datacubo sobre los 12 dias mas activos tiene el pico en (0,0), con
3.161 celdas coincidentes frente a 2.675-2.875 en los ocho vecinos. No hay
desplazamiento de celda entera. Un sesgo sub-celda no es resoluble asi y queda
declarado como limitacion en la memoria.
"""
from __future__ import annotations

import numpy as np


def _resolucion(ds) -> float:
    return float(abs(float(ds.x[1]) - float(ds.x[0])))


def celdas_desde_xy(ds, x, y):
    """(fil, col) para arrays de coordenadas EPSG:3035. No recorta al dominio."""
    res = _resolucion(ds)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    col = np.floor((x - float(ds.x[0])) / res).astype(np.int64)
    fil = np.floor((float(ds.y[0]) - y) / res).astype(np.int64)  # el eje y decrece
    return fil, col


def celda_desde_xy(ds, x: float, y: float) -> tuple[int, int]:
    """(fil, col) para un punto. Misma convencion que la version vectorizada."""
    fil, col = celdas_desde_xy(ds, np.array([x]), np.array([y]))
    return int(fil[0]), int(col[0])
