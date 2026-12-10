"""El riesgo alrededor del punto: el modelo sobre un cuadrado de 11 x 11 celdas.

Spec: docs/superpowers/specs/2026-12-03-riesgo-alrededor-design.md

El bloque lo lee `data_fetcher.get_ignition_bloque` de una vez; aqui se sacan
los parches como vistas y se pasan al modelo en lotes. La celda central va
sola, en un lote de 1 y antes que las demas, como en la consulta de celda:
asi su probabilidad es la del panel bit a bit.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from . import data_fetcher as df
from . import inference

# 32 es el tamaño medido el 03-12-2026: 38 ms por celda en CPU; con 128 iba
# peor (65 ms).
LOTE = 32


class Abandonado(Exception):
    """Llego otro cuadrado mientras se calculaba este: ya no lo quiere nadie."""


def calcular(bloque: np.ndarray, es_espanya: np.ndarray, radio: int,
             sustituido: Callable[[], bool]) -> list[float | None]:
    """Probabilidad de cada celda del cuadrado, fila a fila desde `(-r, -r)`.

    `None` donde la celda no es de España: el modelo solo se entreno con
    celdas españolas y fuera de ellas su salida no significa nada. Antes de
    cada lote se pregunta `sustituido()`; si dice que si, se abandona.
    """
    lado = 2 * radio + 1
    probs: list[float | None] = [None] * (lado * lado)
    centro = radio * lado + radio

    def evaluar(indices: list[int]) -> None:
        if sustituido():
            raise Abandonado()
        parches = np.stack([
            df.parche_de(bloque, radio, i // lado - radio, i % lado - radio)
            for i in indices
        ])
        for i, p in zip(indices, inference.probabilidades_en_lote(parches)):
            probs[i] = float(p)

    if es_espanya[radio, radio]:
        evaluar([centro])
    resto = [i for i in range(lado * lado)
             if i != centro and es_espanya[i // lado, i % lado]]
    for inicio in range(0, len(resto), LOTE):
        evaluar(resto[inicio:inicio + LOTE])
    return probs
