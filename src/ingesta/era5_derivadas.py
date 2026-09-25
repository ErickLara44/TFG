"""Variables de ERA5-Land que no se descargan: se calculan desde las que si.

El paper del datacubo fija: humedad relativa por la formula de Magnus desde
t2m y d2m, y direccion de viento reconstruida desde las componentes u/v.
"""
from __future__ import annotations

import numpy as np

# ERA5-Land se publica en UTC y aqui se agrega en UTC. Declarado como constante
# y no enterrado en una llamada porque es el candidato numero uno a explicar un
# fallo de la puerta de 2024 en TODAS las meteorologicas a la vez.
HUSO_AGREGACION = "UTC"

_MAGNUS_A = 17.625
_MAGNUS_B = 243.04


def humedad_relativa(t2m_c, d2m_c):
    """RH en % por August-Roche-Magnus, desde temperatura y rocio en Celsius."""
    t2m_c = np.asarray(t2m_c, dtype=np.float64)
    d2m_c = np.asarray(d2m_c, dtype=np.float64)
    num = np.exp((_MAGNUS_A * d2m_c) / (_MAGNUS_B + d2m_c))
    den = np.exp((_MAGNUS_A * t2m_c) / (_MAGNUS_B + t2m_c))
    return np.clip(100.0 * num / den, 0.0, 100.0)


def velocidad_y_direccion(u, v):
    """(velocidad m/s, direccion en grados) desde las componentes u/v.

    Convencion meteorologica: la direccion es DE DONDE viene el viento, y se
    corresponde con la inversa de la que usa src/features.py para construir
    wind_u/wind_v, que son (-ws*sin(theta), -ws*cos(theta)).
    """
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    velocidad = np.hypot(u, v)
    direccion = np.rad2deg(np.arctan2(-u, -v))
    # Doble modulo: para angulos que caen en -1e-15, un solo `% 360` devuelve
    # exactamente 360.0 por redondeo. Mismo motivo que src/api/data_fetcher.py.
    direccion = (direccion % 360.0) % 360.0
    return velocidad, direccion


def rango_termico_crudo(t2m_max_c, t2m_min_c):
    """Amplitud diaria TAL COMO LA GUARDA EL CUBO: desplazada -273,15.

    No es un error que estemos replicando por capricho: `src/features.py`
    declara vmin/vmax sobre el dato crudo y lo corrige con Transform.OFFSET_K.
    Escribir aqui la amplitud fisica romperia ese contrato sin que falle nada.
    """
    t2m_max_c = np.asarray(t2m_max_c, dtype=np.float64)
    t2m_min_c = np.asarray(t2m_min_c, dtype=np.float64)
    return (t2m_max_c - t2m_min_c) - 273.15
