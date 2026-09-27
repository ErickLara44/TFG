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
"""
from __future__ import annotations

import calendar
import datetime
from pathlib import Path

from src.ingesta.era5_derivadas import HUSO_AGREGACION

COLECCION_DIARIA = "derived-era5-land-daily-statistics"
COLECCION_HORARIA = "reanalysis-era5-land"

# norte, oeste, sur, este -- el orden que espera el CDS. Cubre el recuadro del
# datacubo con holgura; el recorte fino lo hace el remallado.
RECUADRO_IBERIA = [44.5, -10.0, 35.0, 5.0]

COBERTURA_MINIMA = datetime.date(1950, 1, 1)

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


def peticion_horaria(anyo: int, mes: int) -> dict:
    return {
        "variable": VARIABLES_HORARIAS,
        "year": str(anyo),
        "month": f"{mes:02d}",
        "day": _dias_del_mes(anyo, mes),
        "time": [f"{h:02d}:00" for h in range(24)],
        "area": RECUADRO_IBERIA,
        "data_format": "netcdf",
    }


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


def _descargar_a_temporal(coleccion: str, peticion: dict, destino: Path, cliente) -> None:
    """Descarga a un temporal y renombra al destino final solo si va bien.

    `cliente.retrieve` vuelca el stream directamente sobre la ruta que se le
    pasa, sin fichero .part ni rename atomico (cdsapi 0.7.7 ->
    ecmwf-datastores-client -> multiurl). Si esa ruta fuese el destino final,
    un corte a mitad -- el disco externo se desmonta, ya mato una corrida de
    11 horas -- dejaria un .nc truncado justo donde `Path.exists()` mira, y la
    reanudacion lo daria por bueno sin volver a pedirlo. Escribiendo al
    temporal, el destino final solo existe cuando esta completo: un rename
    POSIX es atomico.

    El `.tmp` en si puede sobrevivir a un corte duro -- SIGKILL, el disco
    desmontandose a mitad de escritura -- porque en ese caso el `except` de
    abajo no llega a ejecutarse. La cadena real deja `resume_transfers=True`
    por defecto, asi que en la siguiente corrida `cliente.retrieve` apuntado a
    ese `.tmp` ya existente intentaria un Range HTTP a partir del offset
    truncado en vez de volver a empezar. Si el truncado no es un prefijo
    limpio del fichero completo -- justo lo que deja un desmontaje a mitad de
    escritura -- el resultado es un fichero de longitud completa pero
    corrupto, que luego se renombra al destino y se da por bueno para
    siempre. Por eso cualquier `.tmp` previo se borra antes de reintentar:
    volver a descargar un parcial es barato, encajar un truncado sucio no se
    puede deshacer.
    """
    temporal = destino.with_suffix(destino.suffix + ".tmp")
    temporal.unlink(missing_ok=True)
    try:
        cliente.retrieve(coleccion, peticion, str(temporal))
    except BaseException:
        temporal.unlink(missing_ok=True)
        raise
    temporal.replace(destino)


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
    horario = destino / f"era5land_horario_{anyo}{mes:02d}.nc"

    if not diario.exists():
        _descargar_a_temporal(COLECCION_DIARIA, peticion_diaria(anyo, mes), diario, cliente)
    if not horario.exists():
        _descargar_a_temporal(COLECCION_HORARIA, peticion_horaria(anyo, mes), horario, cliente)
    return diario
