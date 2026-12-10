"""Una consulta de ignicion, de la peticion a la respuesta.

Vive fuera de `main.py` para poder probarla sin levantar FastAPI, y para que
el contrato de la respuesta este en un solo sitio. Lo que entra es lo que
manda el navegador; lo que sale es `{"error": "..."}` o la respuesta completa
que documenta el plan (probabilidad, nivel, cortes, fechas, ruta, celda y
variables con su procedencia).

QUE DIA ES "LA FECHA" (M6)
--------------------------
La fecha que elige el usuario es el dia PARA EL QUE se predice. El modelo
predice el dia siguiente al ultimo de su ventana de entrada (`t_target = t + 1`
en src/data/data_ignition_improved.py), asi que la ventana acaba el dia
anterior. Hasta el 20-11-2026 la API metia la fecha del usuario como ultimo
dia de la ventana y la interfaz no lo decia: la cifra era la del dia siguiente
al que se leia en pantalla.

El desplazamiento se hace aqui y solo aqui. `get_ignition_tensor` sigue
recibiendo el ultimo dia de la ventana, que es lo que sus tests y el test de
paridad con el entrenamiento llevan fijando desde antes.
"""
from __future__ import annotations

import datetime
import os
from pathlib import Path

import httpx

from . import data_fetcher as df
from . import inference

# La ventana de entrada son 3 dias que acaban la vispera. Con el 2 de enero de
# 2008 como primera fecha, empieza el 30-12-2007, dentro del cubo (que arranca
# el 01-12-2007).
FECHA_MIN = datetime.date(2008, 1, 2)

# El recuadro de la Peninsula que ya validaba main.py.
LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = 35.0, 44.0, -10.0, 5.0

SIN_METEO = (
    "El servicio meteorológico (Open-Meteo) no está disponible ahora mismo. "
    "Inténtalo de nuevo en unos minutos."
)

# El fichero del cubo esta, pero la lectura ha fallado: casi siempre, el disco
# externo se fue y volvio con el `Dataset` abierto. netCDF4 lo dice como
# "NetCDF: HDF error", que no nombra ni el cubo ni el disco.
LECTURA_FALLIDA = (
    "La lectura del datacubo ha fallado (el disco externo puede haberse "
    "desconectado un momento). Repite la consulta: el cubo se vuelve a abrir."
)


def _dia(fecha: datetime.date) -> str:
    return fecha.strftime("%d/%m/%Y")


def ventana_de(fecha_objetivo: datetime.date) -> datetime.date:
    """Ultimo dia de la ventana de entrada para predecir `fecha_objetivo`."""
    return fecha_objetivo - datetime.timedelta(days=1)


def validar(lat: float, lon: float, fecha: str, hoy: datetime.date) -> datetime.date:
    """La fecha objetivo, o `ValueError` con un mensaje para el usuario."""
    if not (LAT_MIN <= lat <= LAT_MAX) or not (LON_MIN <= lon <= LON_MAX):
        raise ValueError("Las coordenadas están fuera de la Península Ibérica.")
    try:
        objetivo = datetime.date.fromisoformat(fecha)
    except (TypeError, ValueError):
        raise ValueError("Formato de fecha inválido. Debe ser AAAA-MM-DD.") from None

    if objetivo < FECHA_MIN:
        raise ValueError(
            f"La primera fecha que se puede consultar es el {_dia(FECHA_MIN)}: "
            "la ventana de entrada tiene que empezar dentro del datacubo."
        )
    manyana = hoy + datetime.timedelta(days=1)
    if objetivo > manyana:
        raise ValueError(
            f"La última fecha que se puede consultar es mañana, {_dia(manyana)}: "
            "el modelo predice el día siguiente al último con datos, y ese es hoy."
        )
    return objetivo


_CODIGO_DE_LA_API = str(Path(__file__).resolve().parents[1]) + os.sep


def _es_fallo_de_lectura(exc: BaseException) -> bool:
    """¿Viene `exc` de LEER el cubo, y no del propio codigo de la API?

    Un `OSError` siempre: la API no lanza ninguno a proposito. Un
    `RuntimeError`, solo si nace fuera de `src/`: es lo que lanza netCDF4 al
    leer un `Dataset` cuyo fichero se ha ido ("NetCDF: HDF error"). Los
    `RuntimeError` de la API (faltan las estadisticas, no coinciden con su
    copia...) nacen en `src/` y llevan su propio mensaje, que no se toca.
    """
    if isinstance(exc, df.CuboNoDisponible):
        return False
    if isinstance(exc, OSError):
        return True
    marco = exc.__traceback__
    if marco is None:
        return False
    while marco.tb_next is not None:
        marco = marco.tb_next
    return not marco.tb_frame.f_code.co_filename.startswith(_CODIGO_DE_LA_API)


async def _tensor_de(fuente, lat: float, lon: float, ultimo: datetime.date,
                     leer=None):
    """Situa la celda y construye el tensor: lo unico de la consulta que LEE datos.

    `leer` es lo que construye el tensor: `df.get_ignition_tensor` para la
    consulta de celda y `df.get_ignition_bloque` para el cuadrado de
    alrededor. Se resuelve al llamar, no al definir, para que los tests puedan
    sustituirlo.

    Va aparte para poder traducir un fallo de lectura. El disco externo se
    desconecta con la API en marcha, y la lectura que falla entonces sale de
    las tripas de netCDF ("NetCDF: HDF error", como `RuntimeError`; como
    `OSError` con otros motores) sin nombrar el disco. Si la fuente es el cubo
    y la lectura falla, el cubo abierto se suelta siempre, para que la consulta
    siguiente lo reabra aunque el disco ya haya vuelto. Si ademas el fichero ya
    no esta, se dice que es el disco; si esta, que la lectura ha fallado y que
    se repita. Un `RuntimeError` del propio codigo de la API sigue su camino
    con su mensaje, igual que cualquier fallo de la ruta en vivo.
    """
    # Como hay que leer para el modelo servido (relleno, CORINE, retardo de la
    # vegetacion) lo declara su checkpoint. Se pregunta antes de leer, porque
    # decide QUE se lee, y fuera del `try`: si el checkpoint no se puede
    # cargar, eso no es un fallo de lectura del cubo.
    contrato = inference.contrato_del_modelo()
    try:
        fil, col, _, _ = df.situar(fuente.rejilla, lat, lon)
        if not df.en_espanya(fuente.rejilla, fil, col):
            raise ValueError(
                "Esa celda está fuera de España. El modelo solo se entrenó con "
                "celdas españolas y fuera de ellas su salida no significa nada."
            )
        leer = leer or df.get_ignition_tensor
        return await leer(lat, lon, ultimo.isoformat(), fuente, **contrato)
    except (OSError, RuntimeError) as exc:
        if isinstance(fuente, df.FuenteCubo):
            if _es_fallo_de_lectura(exc):
                # El `Dataset` queda inservible, este el fichero o no: el disco
                # pudo irse y volver entre dos consultas.
                df.olvidar_cubo()
                if not df.cubo_accesible():
                    raise df.CuboNoDisponible(df.mensaje_sin_cubo()) from exc
                print(f"[API ERROR] Falló la lectura del datacubo: {exc!r}")
                raise RuntimeError(LECTURA_FALLIDA) from exc
        # Un fallo propio de la API (faltan las estadisticas, no esta el
        # checkpoint del modelo) lleva su mensaje y no es cosa del disco, este
        # montado o no.
        raise


async def responder_ignicion(lat: float, lon: float, fecha: str,
                             hoy: datetime.date | None = None) -> dict:
    """La respuesta de `POST /predict/ignition`. Un fallo previsto es un aviso.

    Uno imprevisto (un `KeyError`, un `TypeError`) sale de aqui como excepcion
    y lo recoge el endpoint de main.py, que lo anota y contesta un aviso
    generico en vez de un 500.
    """
    hoy = hoy or datetime.date.today()
    try:
        objetivo = validar(lat, lon, fecha, hoy)
        ultimo = ventana_de(objetivo)
        fuente = df.fuente_para(ultimo)
        tensor, meta = await _tensor_de(fuente, lat, lon, ultimo)
        prediccion = await inference.predict_ignition(tensor, meta)
    except ValueError as exc:
        return {"error": str(exc)}
    except httpx.HTTPError as exc:
        print(f"[API ERROR] Open-Meteo no respondió (ignición): {exc!r}")
        return {"error": SIN_METEO}
    except (RuntimeError, OSError) as exc:
        # Falta el cubo, el checkpoint, las estadisticas o los cuantiles: el
        # mensaje ya dice que falta y como se arregla. Un 500 lo taparia.
        return {"error": str(exc)}

    return {
        "probabilidad": prediccion["probabilidad"],
        "nivel": prediccion["nivel"],
        "cortes": prediccion["cortes"],
        "fecha_objetivo": objetivo.isoformat(),
        "ultimo_dia_ventana": ultimo.isoformat(),
        "ruta": meta["ruta"],
        "celda": meta["celda"],
        "variables": meta["variables"],
    }
