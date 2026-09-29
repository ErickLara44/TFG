"""La geometria de la orientacion del terreno, en un solo sitio.

El raster tiene `y` decreciente: la fila 0 es el NORTE y la columna crece hacia
el ESTE. El aspecto es la direccion a la que MIRA la ladera -- la del descenso
mas rapido, -grad(z) -- y se mide como rumbo horario desde el norte.

La convencion NO se da por supuesta: `tests/test_aspecto.py` la mide contra el
gradiente de `elevation_mean`. La medida del 2026-09-29 tumbo la suposicion de
partida. Lo que hay es:

    aspect_{i+1} = el INTERVALO de rumbo [i*45, (i+1)*45)

es decir aspect_1 = [0,45) = del norte al nordeste, centro 22,5 -- NO un sector
centrado en el norte. Acierto medio 0,672 frente a 0,287 de la hipotesis
centrada, consistente en los ocho canales.

Consecuencia que afecta a lo ya entrenado: con intervalos el espejo manda el bin
i al 7-i, o sea aspect_4 <-> aspect_5. La v1 (`scripts/train_spread.py:62-69`)
intercambiaba aspect_4 <-> aspect_6 dejando aspect_5 fijo, que es la permutacion
de la convencion centrada. La mitad espejada de su entrenamiento llevaba la
orientacion mal.
"""
import numpy as np

# Los ocho intervalos en orden de brujula. El indice i de este modulo es
# `aspect_{i+1}`: indice 0 = aspect_1 = el rumbo [0, 45), del norte al nordeste.
N_SECTORES = 8
GRADOS_POR_SECTOR = 360.0 / N_SECTORES


def rumbo_desde_elevacion(z: np.ndarray) -> np.ndarray:
    """Rumbo (grados, horario desde el norte) al que mira la ladera."""
    dz_fila = np.gradient(z, axis=-2)   # la fila crece hacia el SUR
    dz_col = np.gradient(z, axis=-1)    # la columna crece hacia el ESTE
    este = -dz_col
    norte = dz_fila
    return np.degrees(np.arctan2(este, norte)) % 360.0


def sector_desde_rumbo(rumbo) -> np.ndarray:
    """Sector 0..7, donde el i es el intervalo [i*45, (i+1)*45).

    `floor`, no `round`: el binning del datacubo es por intervalos. Ver la nota
    de cabecera y `tests/test_aspecto.py::test_los_sectores_son_intervalos...`.
    """
    return (np.floor(np.asarray(rumbo) / GRADOS_POR_SECTOR).astype(int)) % N_SECTORES


def permutacion_rotacion(k: int) -> list:
    """Para `np.rot90(..., k)`: nuevo[s] = viejo[permutacion_rotacion(k)[s]].

    Girar la imagen k cuartos de vuelta en sentido antihorario baja el rumbo
    90*k grados, o sea 2*k sectores. La permutacion de canales es la INVERSA de
    ese movimiento: el canal del sector s en la imagen girada trae lo que en la
    original estaba en s + 2k.
    """
    return [(s + 2 * k) % N_SECTORES for s in range(N_SECTORES)]


def permutacion_espejo() -> list:
    """Para el espejo en el eje x (este<->oeste): nuevo[s] = viejo[perm[s]].

    El espejo manda el rumbo th a -th. Con BINS [i*45, (i+1)*45), el intervalo i
    se refleja en el 7-i -- no en el -i, que seria lo correcto si los sectores
    estuvieran centrados. Esa diferencia es la que la v1 tenia mal.
    """
    return [(N_SECTORES - 1 - s) for s in range(N_SECTORES)]


def rotar_viento(u, v, k: int):
    """(u, v) son las componentes (este, norte). Giran con la imagen."""
    for _ in range(k % 4):
        u, v = -v, u
    return u, v


def espejar_viento(u, v):
    """El espejo este<->oeste cambia el signo de la componente este."""
    return -u, v
