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


# El consolidado es el producto del cubo. El EWDS publica ademas un
# "intermediate_dataset" para los meses que el consolidado todavia no cubre:
# mismo indice, forzado con datos preliminares.
TIPO_CONSOLIDADO = "consolidated_dataset"
TIPO_INTERMEDIO = "intermediate_dataset"


def peticion_fwi(anyo: int, mes: int, dataset_type: str = TIPO_CONSOLIDADO) -> dict:
    return {
        "product_type": "reanalysis",
        "variable": ["fire_weather_index"],
        "dataset_type": dataset_type,
        "system_version": "4_1",
        "year": str(anyo),
        "month": f"{mes:02d}",
        "day": [f"{d:02d}" for d in range(1, calendar.monthrange(anyo, mes)[1] + 1)],
        "grid": "0.25/0.25",
        "area": RECUADRO_IBERIA,
        "data_format": "netcdf",
    }


def descargar_mes(anyo: int, mes: int, destino: Path, cliente,
                  dataset_type: str = TIPO_CONSOLIDADO) -> Path:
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
        descargar_a_temporal(COLECCION_FWI, peticion_fwi(anyo, mes, dataset_type),
                             fichero, cliente)
    return fichero


_NOMBRES_DE_TIEMPO = ("valid_time", "time")
_NOMBRES_DE_FWI = ("fwinx", "fwi", "FWI")


def _eje_temporal(ds) -> str:
    """El nombre del eje temporal, buscando las dos formas del EWDS.

    Adivinarlo en silencio devolveria un mes con otra forma, y el fallo
    saldria en `ensamblar_mes` nombrando al FWI como fuente corta sin poder
    decir que en realidad se leyo el eje equivocado.
    """
    for nombre in _NOMBRES_DE_TIEMPO:
        if nombre in ds.dims:
            return nombre
    raise KeyError(
        f"El NetCDF del FWI no trae ninguno de {_NOMBRES_DE_TIEMPO} como "
        f"dimension. Las que tiene: {sorted(ds.dims)}. El EWDS ha usado las "
        "dos formas segun la version; si ha aparecido una tercera, anyadela a "
        "_NOMBRES_DE_TIEMPO en vez de renombrar a mano.")


def proveer_mes(anyo: int, mes: int, estaticas, cliente=None,
                destino=None, _fichero=None, _dias=None,
                dataset_type: str = TIPO_CONSOLIDADO) -> dict:
    """El FWI del mes, sobre la rejilla del cubo.

    Se remalla INTERPOLANDO con respaldo por vecino, igual que ERA5-Land y por
    la misma razon medida: el vecino sobre una fuente de 0,25 grados deja
    mesetas de ~28 km en una rejilla de 1 km (ver `remallar_con_respaldo`).
    """
    import numpy as np
    import pandas as pd
    import xarray as xr

    from src.ingesta.rejilla import malla_latlon_destino, remallar_con_respaldo

    if _fichero is None:
        from src.paths import processed_dir
        destino = Path(destino) if destino else processed_dir() / "fwi"
        _fichero = descargar_mes(anyo, mes, destino, cliente, dataset_type)

    ds = xr.open_dataset(_fichero)
    eje = _eje_temporal(ds)
    nombre = next((n for n in _NOMBRES_DE_FWI if n in ds.data_vars), None)
    if nombre is None:
        raise KeyError(
            f"El NetCDF del FWI no trae ninguna de {_NOMBRES_DE_FWI}. Las que "
            f"tiene: {sorted(ds.data_vars)}.")

    dias = pd.DatetimeIndex(_dias if _dias is not None
                            else pd.to_datetime(ds[eje].values).floor("D").unique())
    valores = ds[nombre].reindex({eje: dias}).values

    lat_d, lon_d = malla_latlon_destino(estaticas)
    crudo = remallar_con_respaldo(valores, ds["latitude"].values,
                                  ds["longitude"].values, lat_d, lon_d, "FWI")
    return {"FWI": xr.DataArray(
        crudo, dims=("time", "y", "x"),
        coords={"time": dias,
                "y": np.asarray(estaticas.y.values, dtype=np.float64),
                "x": np.asarray(estaticas.x.values, dtype=np.float64)})}
