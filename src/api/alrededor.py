"""El riesgo alrededor del punto: el modelo sobre un cuadrado de 11 x 11 celdas.

Spec: docs/superpowers/specs/2026-12-03-riesgo-alrededor-design.md

El bloque lo lee `data_fetcher.get_ignition_bloque` de una vez; aqui se sacan
los parches como vistas y se pasan al modelo en lotes. La celda central va
sola, en un lote de 1 y antes que las demas, como en la consulta de celda:
asi su probabilidad es la del panel bit a bit.
"""
from __future__ import annotations

import asyncio
import datetime
from typing import Callable

import httpx
import numpy as np

from . import consulta
from . import data_fetcher as df
from . import inference

# 32 es el tamaño medido el 03-12-2026: 38 ms por celda en CPU; con 128 iba
# peor (65 ms).
LOTE = 32


SUSTITUIDA = "Consulta sustituida por otra más reciente."

# El numero del ultimo cuadrado pedido. Cada peticion se queda con el suyo; si
# al empezar un lote ya no es el vigente, alguien ha pinchado en otro sitio o
# ha cambiado la fecha, y este cuadrado se deja a medias.
_vigente = 0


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


async def responder_alrededor(lat: float, lon: float, fecha: str,
                              hoy: datetime.date | None = None) -> dict:
    """La respuesta de `POST /predict/ignition/alrededor`.

    La misma validacion, la misma ruta (cubo o en vivo) y los mismos avisos
    que la consulta de celda (`consulta.responder_ignicion`). El modelo corre
    en un hilo aparte: la API sigue atendiendo consultas de celda mientras
    tanto. Un fallo imprevisto sale como excepcion y lo recoge el endpoint.
    """
    global _vigente
    _vigente += 1
    este = _vigente

    hoy = hoy or datetime.date.today()
    try:
        objetivo = consulta.validar(lat, lon, fecha, hoy)
        ultimo = consulta.ventana_de(objetivo)
        fuente = df.fuente_para(ultimo)
        bloque, meta = await consulta._tensor_de(fuente, lat, lon, ultimo,
                                                 leer=df.get_ignition_bloque)
        radio = df.RADIO_ALREDEDOR
        bucle = asyncio.get_running_loop()
        probs = await bucle.run_in_executor(
            None, lambda: calcular(bloque, meta["es_espanya"], radio,
                                   lambda: _vigente != este))
    except Abandonado:
        return {"error": SUSTITUIDA}
    except ValueError as exc:
        return {"error": str(exc)}
    except httpx.HTTPError as exc:
        print(f"[API ERROR] Open-Meteo no respondió (alrededor): {exc!r}")
        return {"error": consulta.SIN_METEO}
    except (RuntimeError, OSError) as exc:
        return {"error": str(exc)}

    inference.get_ignition_model()
    lado = 2 * radio + 1
    centro = meta["centro"]
    celdas = []
    for i, prob in enumerate(probs):
        celdas.append({
            "fil": centro["fil"] + i // lado - radio,
            "col": centro["col"] + i % lado - radio,
            "probabilidad": prob,
            "nivel": None if prob is None else inference.nivel_servido(prob),
        })
    return {
        "lado": lado,
        "cortes": inference.cortes_de(inference._ignition_meta),
        "fecha_objetivo": objetivo.isoformat(),
        "ultimo_dia_ventana": ultimo.isoformat(),
        "ruta": meta["ruta"],
        "centro": centro,
        "celdas": celdas,
    }
