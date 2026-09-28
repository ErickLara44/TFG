"""FWI de CEMS, servido por el Early Warning Data Store (EWDS).

Verificado contra la API el 2026-09-25: la coleccion cubre 1940-01-03 ->
2026-09-23, o sea mas lejos que ERA5-Land. El techo del cubo lo pone ERA5-Land.
"""
from __future__ import annotations

import calendar
import os
from pathlib import Path

from src.ingesta.descarga import descargar_a_temporal

COLECCION_FWI = "cems-fire-historical-v1"

# El mismo recuadro que ERA5-Land, y por el mismo motivo: cubre la rejilla del
# cubo (35,46..45,38 N, -10,59..4,87 E) con 0,25 grados de margen, no solo
# Espanya. Ver el comentario extenso en src/ingesta/era5.py.
RECUADRO_IBERIA = [46.0, -11.0, 34.5, 5.5]


def cliente_ewds():
    """cdsapi.Client apuntando a EWDS, con las credenciales de .env.

    `src/paths.py` ya carga el .env al importarse, asi que aqui basta con leer
    el entorno. Se importa por ese efecto, no por sus funciones.
    """
    import cdsapi

    from src import paths  # noqa: F401  -- carga el .env

    url = os.getenv("EWDS_API_URL")
    key = os.getenv("EWDS_API_KEY")
    if not key or not url:
        raise RuntimeError(
            "Faltan EWDS_API_URL y/o EWDS_API_KEY en el entorno o en .env. "
            "Es la misma cuenta de ECMWF que ~/.cdsapirc, pero otro endpoint: "
            "https://ewds.climate.copernicus.eu/api"
        )
    return cdsapi.Client(url=url, key=key)


def peticion_fwi(anyo: int, mes: int) -> dict:
    return {
        "product_type": "reanalysis",
        "variable": ["fire_weather_index"],
        "dataset_type": "consolidated_dataset",
        "system_version": "4_1",
        "year": str(anyo),
        "month": f"{mes:02d}",
        "day": [f"{d:02d}" for d in range(1, calendar.monthrange(anyo, mes)[1] + 1)],
        "grid": "0.25/0.25",
        "area": RECUADRO_IBERIA,
        "data_format": "netcdf",
    }


def descargar_mes(anyo: int, mes: int, destino: Path, cliente) -> Path:
    """Descarga el mes de FWI si no esta ya en disco. Devuelve su ruta.

    La descarga pasa por `src.ingesta.descarga.descargar_a_temporal`, igual que
    la de ERA5-Land. Este modulo tenia el defecto verbatim que la tarea de
    ERA5-Land ya habia arreglado -- `cliente.retrieve` directo sobre la ruta
    final -- porque el arreglo nunca se propago: un corte a mitad dejaba aqui
    un .nc truncado justo donde mira el `exists()` de la linea de abajo, y la
    reanudacion lo daba por bueno para siempre.
    """
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    fichero = destino / f"fwi_{anyo}{mes:02d}.nc"
    if not fichero.exists():
        descargar_a_temporal(COLECCION_FWI, peticion_fwi(anyo, mes), fichero, cliente)
    return fichero
