"""Descarga de ERA5-Land desde el CDS, un fichero por mes y reanudable.

Dos colecciones, porque hacen falta las dos:
  - derived-era5-land-daily-statistics: las agregaciones diarias ya hechas.
    El catalogo del CDS dice, textualmente, que las variables acumuladas
    (precipitacion, escorrentia...) se omiten de esta coleccion: nunca puede
    dar total_precipitation.
  - reanalysis-era5-land (horaria): lo que necesita la hora concreta -- las
    componentes u/v del viento, el punto de rocio -- y tambien la
    precipitacion, que solo existe aqui.

ERA5-Land acumula las variables acumuladas (total_precipitation incluida)
desde las 00 UTC: el valor de un paso horario es lo acumulado hasta esa hora,
no la lluvia caida en esa hora sola. El total diario correcto es el valor
acumulado en el ultimo paso del dia, NUNCA la suma de los pasos horarios --
sumarlos cuenta la misma agua varias veces y multiplica la lluvia real. En un
modelo de incendios la lluvia es la senal mas fuerte hacia "no hay fuego":
inflarla no es un error cosmetico.

Ese "ultimo paso del dia" es el de las 00:00 del dia SIGUIENTE, no el de las
23:00 del mismo dia. Por eso `peticion_horaria` devuelve dos peticiones: la del
mes y la del paso que cierra su ultimo dia, que cae ya en el mes siguiente.
"""
from __future__ import annotations

import calendar
import datetime
from pathlib import Path

from src.ingesta.descarga import descargar_a_temporal
from src.ingesta.era5_derivadas import HUSO_AGREGACION

COLECCION_DIARIA = "derived-era5-land-daily-statistics"
COLECCION_HORARIA = "reanalysis-era5-land"

# norte, oeste, sur, este -- el orden que espera el CDS.
#
# Cubre la REJILLA DEL CUBO, no Espanya: son cosas distintas y la diferencia
# eran 45.060 celdas. La envolvente de las 920x1188 celdas de 1 km en EPSG:3035,
# reproyectada a lat/lon, es 35,46..45,38 N y -10,59..4,87 E; el recuadro
# anterior ([44,5, -10,0, 35,0, 5,0]) dejaba fuera el 4,12 % de la rejilla
# (40.175 celdas por el norte y 4.885 por el oeste) y `remallar_vecino` las
# rellenaba con el valor del borde, traido de hasta un grado de distancia, sin
# NaN y sin aviso. Esas celdas caen fuera de `is_spain`, asi que la puerta de
# 2024 es ciega a ellas, pero van en el fichero de 2025-2026.
#
# El margen sobre la envolvente medida es de 0,25 grados por los cuatro lados.
# El mismo recuadro para ERA5-Land y para el FWI: se remallan sobre la misma
# rejilla de destino.
RECUADRO_IBERIA = [46.0, -11.0, 34.5, 5.5]

COBERTURA_MINIMA = datetime.date(1950, 1, 1)

# Un fichero por peticion horaria, en el orden que devuelve `peticion_horaria`:
# el mes, y el paso de las 00:00 del dia siguiente al ultimo, que es el que
# cierra su total diario.
_SUFIJOS_HORARIOS = ["", "_cierre"]

VARIABLES_DIARIAS = [
    "2m_temperature",
    "surface_pressure",
]
VARIABLES_HORARIAS = [
    "2m_temperature",
    "2m_dewpoint_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "total_precipitation",
]


def _dias_del_mes(anyo: int, mes: int) -> list[str]:
    return [f"{d:02d}" for d in range(1, calendar.monthrange(anyo, mes)[1] + 1)]


def peticion_diaria(anyo: int, mes: int) -> dict:
    if HUSO_AGREGACION != "UTC":
        raise NotImplementedError(
            f"HUSO_AGREGACION = {HUSO_AGREGACION!r}: peticion_diaria solo sabe "
            "pedir 'utc+00:00' al CDS. Falta escribir la conversion a time_zone "
            "para este huso antes de usarlo aqui -- no se inventa un conversor "
            "sin un caso real delante."
        )
    return {
        "variable": VARIABLES_DIARIAS,
        "year": str(anyo),
        "month": f"{mes:02d}",
        "day": _dias_del_mes(anyo, mes),
        "daily_statistic": ["daily_mean", "daily_maximum", "daily_minimum"],
        "time_zone": "utc+00:00",
        "frequency": "1_hourly",
        "area": RECUADRO_IBERIA,
        "data_format": "netcdf",
    }


def _dia_siguiente(anyo: int, mes: int, dia: int) -> datetime.date:
    return datetime.date(anyo, mes, dia) + datetime.timedelta(days=1)


def peticion_horaria(anyo: int, mes: int) -> list[dict]:
    """Las peticiones horarias de un mes: la del mes y la del paso de cierre.

    CUAL ES EL PASO QUE REPRESENTA EL TOTAL DE CADA DIA: ERA5-Land acumula las
    variables acumuladas (`total_precipitation` entre ellas) desde las 00 UTC,
    asi que el total del dia D es el valor del paso de las **00:00 del dia
    D+1**, no el de las 23:00 del dia D ni la suma de los 24 pasos. El paso de
    las 23:00 lleva 23 horas de lluvia: usarlo es un defecto sistematico de
    ~4 % a la baja sobre la senyal que mas pesa en sentido contrario al fuego.

    De ahi las DOS peticiones. El paso que cierra el ultimo dia del mes cae ya
    en el mes siguiente, y no se puede meter en la peticion del mes: la API del
    CDS construye el producto cartesiano de year x month x day x time, de modo
    que anyadir el mes siguiente a `month` se traeria el mes siguiente ENTERO.
    La segunda peticion pide un unico paso -- dia 1 del mes siguiente a las
    00:00 -- con su anyo correcto, que en diciembre es el anyo siguiente.

    Quien implemente `proveer_mes` tiene que leer los dos ficheros y tomar,
    para cada dia, el paso de las 00:00 del dia posterior.
    """
    horas = [f"{h:02d}:00" for h in range(24)]
    del_mes = {
        "variable": VARIABLES_HORARIAS,
        "year": str(anyo),
        "month": f"{mes:02d}",
        "day": _dias_del_mes(anyo, mes),
        "time": horas,
        "area": RECUADRO_IBERIA,
        "data_format": "netcdf",
    }
    cierre_fecha = _dia_siguiente(anyo, mes, len(del_mes["day"]))
    cierre = {
        "variable": VARIABLES_HORARIAS,
        "year": str(cierre_fecha.year),
        "month": f"{cierre_fecha.month:02d}",
        "day": [f"{cierre_fecha.day:02d}"],
        "time": ["00:00"],
        "area": RECUADRO_IBERIA,
        "data_format": "netcdf",
    }
    return [del_mes, cierre]


def _consultar_catalogo(coleccion: str) -> list[str]:
    """Extension temporal de la coleccion, tal como la publica el catalogo del CDS."""
    import requests

    r = requests.get(
        f"https://cds.climate.copernicus.eu/api/catalogue/v1/collections/{coleccion}",
        timeout=30)
    r.raise_for_status()
    return r.json()["extent"]["temporal"]["interval"][0]


def cobertura_disponible(coleccion: str = COLECCION_DIARIA,
                         consultar=None) -> tuple[datetime.date, datetime.date]:
    """Rango real de la fuente. Se pregunta al catalogo, no se cablea: avanza cada dia.

    `consultar` se inyecta en los tests para no depender de la red. En
    produccion usa `_consultar_catalogo`.
    """
    inicio, fin = (consultar or _consultar_catalogo)(coleccion)
    return (datetime.date.fromisoformat(inicio[:10]),
            datetime.date.fromisoformat(fin[:10]))


def descargar_mes(anyo: int, mes: int, destino: Path, cliente,
                  ultimo_dia: datetime.date) -> Path:
    """Descarga un mes si no esta ya en disco. Devuelve la ruta del diario.

    No trunca en silencio: si el mes excede la cobertura de la fuente, lanza
    excepcion diciendo hasta donde llega de verdad. Mismo criterio que
    `scripts/download_firms.py:147-153`.
    """
    primer_dia_del_mes = datetime.date(anyo, mes, 1)
    if primer_dia_del_mes > ultimo_dia:
        raise ValueError(
            f"Se ha pedido {anyo}-{mes:02d}, pero ERA5-Land solo llega a "
            f"{ultimo_dia.isoformat()}. Espera a que la fuente avance o recorta el rango."
        )

    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    diario = destino / f"era5land_diario_{anyo}{mes:02d}.nc"

    if not diario.exists():
        descargar_a_temporal(
            COLECCION_DIARIA, peticion_diaria(anyo, mes), diario, cliente)
    # Dos ficheros horarios: el del mes y el del paso que cierra su ultimo dia
    # (ver `peticion_horaria`). Son dos peticiones porque el CDS cruza
    # year x month x day x time y no hay forma de pedir un solo paso del mes
    # siguiente dentro de la peticion del mes.
    for sufijo, peticion in zip(_SUFIJOS_HORARIOS, peticion_horaria(anyo, mes)):
        horario = destino / f"era5land_horario_{anyo}{mes:02d}{sufijo}.nc"
        if not horario.exists():
            descargar_a_temporal(COLECCION_HORARIA, peticion, horario, cliente)
    return diario
