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
from collections import OrderedDict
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

# El numero del ultimo cuadrado pedido POR CADA PESTAÑA (la web manda un
# identificador suyo, `cliente`). Cada peticion se queda con su numero; si al
# empezar un lote ya no es el vigente de su pestaña, en esa pestaña se ha
# pinchado en otro sitio o se ha cambiado la fecha, y este cuadrado se deja a
# medias. Por pestaña y no para todo el proceso: dos pestañas, o dos personas
# con la web desplegada, no se quitan el cuadrado la una a la otra.
#
# Se recuerdan las ultimas PESTANYAS_RECORDADAS; una pestaña olvidada con un
# cuadrado en marcha lo deja a medias, que es lo mismo que pasaria si hubiera
# pedido otro.
PESTANYAS_RECORDADAS = 256
_vigentes: OrderedDict[str, int] = OrderedDict()
_ultimo = 0


def _apuntar(cliente: str) -> int:
    """Apunta un cuadrado nuevo de `cliente` y devuelve su numero."""
    global _ultimo
    _ultimo += 1
    _vigentes[cliente] = _ultimo
    _vigentes.move_to_end(cliente)
    while len(_vigentes) > PESTANYAS_RECORDADAS:
        _vigentes.popitem(last=False)
    return _ultimo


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
                              hoy: datetime.date | None = None,
                              cliente: str = "") -> dict:
    """La respuesta de `POST /predict/ignition/alrededor`.

    La misma validacion, la misma ruta (cubo o en vivo) y los mismos avisos
    que la consulta de celda (`consulta.responder_ignicion`). El modelo corre
    en un hilo aparte: la API sigue atendiendo consultas de celda mientras
    tanto. Un fallo imprevisto sale como excepcion y lo recoge el endpoint.

    `cliente` identifica la pestaña que pide: un cuadrado nuevo de la misma
    pestaña deja a medias el anterior; el de otra, no.
    """
    este = _apuntar(cliente)

    hoy = hoy or datetime.date.today()
    try:
        objetivo = consulta.validar(lat, lon, fecha, hoy)
        ultimo = consulta.ventana_de(objetivo)
        fuente = df.fuente_para(ultimo)
        bloque, meta = await consulta._tensor_de(fuente, lat, lon, ultimo,
                                                 leer=df.get_ignition_bloque)
        # Antes de calcular: sin cuantiles no hay escala que servir, y es mejor
        # decirlo ya que tras 5-10 s de CPU (y con el aviso de la celda, no
        # con el generico de fallo imprevisto).
        cortes = inference.cortes_servidos()
        radio = df.RADIO_ALREDEDOR
        bucle = asyncio.get_running_loop()
        probs = await bucle.run_in_executor(
            None, lambda: calcular(bloque, meta["es_espanya"], radio,
                                   lambda: _vigentes.get(cliente) != este))
    except Abandonado:
        return {"error": SUSTITUIDA}
    except ValueError as exc:
        return {"error": str(exc)}
    except httpx.HTTPError as exc:
        print(f"[API ERROR] Open-Meteo no respondió (alrededor): {exc!r}")
        return {"error": consulta.SIN_METEO}
    except (RuntimeError, OSError) as exc:
        return {"error": str(exc)}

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
        "cortes": cortes,
        "fecha_objetivo": objetivo.isoformat(),
        "ultimo_dia_ventana": ultimo.isoformat(),
        "ruta": meta["ruta"],
        "centro": centro,
        "celdas": celdas,
    }
