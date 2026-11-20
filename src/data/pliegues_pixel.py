"""Columnas de la cache tabular de ignicion y pliegues por pixel negativo.

Sin xgboost ni torch a proposito: lo importan a la vez los guiones tabulares
(xgboost) y el entrenador de las redes (torch), y en macOS cargar las dos
librerias en cierto orden dentro del mismo proceso lo tumba (dos copias de
OpenMP). Este modulo solo necesita numpy y el registro de variables.

Disposicion de las 444 columnas (vector_completo de scripts/baselines_ignicion.py):
    [  0:111] pixel central, t-2, t-1, t0   (T*C, C = 37)
    [111:222] media del parche
    [222:333] maximo del parche
    [333:444] desviacion tipica del parche

Por que existen los pliegues: docs/diagnostico_negativos_ignicion.md.
"""
import numpy as np

from src.features import IGNITION_CHANNELS, REGISTRY, Kind

C = len(IGNITION_CHANNELS)
T = 3
BLOQUES = ("centro", "media", "maximo", "desv")
SPLITS = ("train", "val", "test")


def _tipo(canal: str) -> Kind:
    base = canal if canal in REGISTRY else canal.rsplit("_", 1)[0]
    return REGISTRY[base].kind


ESTATICOS = [i for i, c in enumerate(IGNITION_CHANNELS) if _tipo(c) is Kind.STATIC]
# is_holiday viene del cubo (DYNAMIC en el registro), pero es calendario.
CALENDARIO = [i for i, c in enumerate(IGNITION_CHANNELS)
              if _tipo(c) is Kind.CALENDAR or c == "is_holiday"]
DINAMICOS = [i for i in range(C) if i not in ESTATICOS and i not in CALENDARIO]


def columnas(canales, instantes=(2,), bloques=("centro",)) -> list[int]:
    """Indices de columna para esos canales, instantes (0=t-2, 2=t0) y bloques."""
    return [BLOQUES.index(b) * T * C + t * C + c
            for b in bloques for t in instantes for c in canales]


def clave_de_pixel(X) -> np.ndarray:
    """Identificador del pixel: sus 14 estaticas en el centro (ultimo dia)."""
    est = np.ascontiguousarray(X[:, columnas(ESTATICOS)])
    # Comparacion por bytes: exacta y sin sorpresas con NaN.
    filas = est.view(np.dtype((np.void, est.dtype.itemsize * est.shape[1]))).ravel()
    _, inverso = np.unique(filas, return_inverse=True)
    return inverso


def asignar_pliegues(X: dict, y: dict, K: int, semilla: int = 42):
    """Pliegue de cada fila, por split. Devuelve (pixel, pliegue, pixeles_negativos).

    Una fila negativa lleva el pliegue de su pixel; una positiva, uno al azar. Es
    la UNICA definicion de los pliegues: la usan las lineas base y, a traves de
    scripts/exploracion/exportar_pliegues_de_pixel.py, el entrenador de las redes.
    Si las dos partes los calcularan por su cuenta dejarian de ser comparables.
    """
    cortes = np.cumsum([0] + [len(y[s]) for s in SPLITS])
    pixel_todo = clave_de_pixel(np.concatenate([X[s] for s in SPLITS]))
    pixel = {s: pixel_todo[cortes[i]:cortes[i + 1]] for i, s in enumerate(SPLITS)}

    rng = np.random.default_rng(semilla)
    neg_px = np.unique(np.concatenate([pixel[s][~y[s]] for s in SPLITS]))
    pliegue_de_px = dict(zip(neg_px.tolist(), rng.permutation(len(neg_px)) % K))
    pliegue = {}
    for s in SPLITS:
        p = rng.integers(0, K, size=len(y[s]))
        neg = ~y[s]
        p[neg] = [pliegue_de_px[int(q)] for q in pixel[s][neg]]
        pliegue[s] = p
    return pixel, pliegue, neg_px
