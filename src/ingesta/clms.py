"""Productos del Copernicus Land Monitoring Service en la rejilla del cubo.

NDVI y LAI son decadales y el cubo es diario. El autor coloca cada valor en su
fecha decadal y rellena con interpolate_na(dim="time", method="nearest"), lo que
produce una serie ESCALONADA con los saltos en los puntos medios entre decadas.
Medido contra el cubo, no supuesto: ver tests/test_ingesta_clms.py.
"""
from __future__ import annotations

import pandas as pd
import xarray as xr

from src.features import REGISTRY

# Colecciones de LST
COLECCION_LST_PRODUCCION = "clms_lst_global_3km_hourly_v3_nc"
COLECCION_LST_CONTROL = "clms_lst_global_5km_hourly_v2_nc"


def decadal_a_diario(da_decadal: xr.DataArray, dias) -> xr.DataArray:
    """Reindexa a diario y rellena los huecos con el vecino temporal mas proximo."""
    reindexed = da_decadal.reindex(time=dias)
    interpolated = reindexed.interpolate_na(dim="time", method="nearest")
    # Use pandas to forward fill remaining NaNs (avoids bottleneck dependency)
    filled = interpolated.to_pandas().ffill()
    return xr.DataArray(filled.values, coords={"time": filled.index}, dims="time")


def media_diaria_desde_horaria(da_horaria: xr.DataArray) -> xr.DataArray:
    """Media diaria. `skipna=True` por defecto en xarray: una hora ausente no
    anula el dia entero, que es lo que hace falta con las pasadas de satelite."""
    return da_horaria.resample(time="1D").mean()


def escribir_tal_cual(valores):
    """Identidad explicita: la ingesta NO recorta los valores de relleno.

    Existe como funcion y no como "no hacer nada" para que el test la pueda
    nombrar y la decision quede fijada. `src/features.py:217` recorta las
    variables con clip_fill dentro de apply_transform, o sea AL LEER; el cubo
    original guarda el relleno crudo. Recortar aqui romperia el parecido con el
    cubo justo en las celdas con hueco de sensor, y duplicaria una decision que
    ya tiene dueno.
    """
    return valores
