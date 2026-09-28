"""Productos del Copernicus Land Monitoring Service en la rejilla del cubo.

NDVI y LAI son decadales y el cubo es diario. El autor coloca cada valor en su
fecha decadal y rellena con interpolate_na(dim="time", method="nearest"), lo que
produce una serie ESCALONADA con los saltos en los puntos medios entre decadas.
Medido contra el cubo, no supuesto: ver tests/test_ingesta_clms.py.

`decadal_a_diario` no extrapola: exige que la serie decadal recibida abarque
(bracket) el rango de dias pedido. La futura `proveer_mes` es quien debe pedir
un dekad antes y uno despues del mes objetivo para satisfacer ese contrato.
"""
from __future__ import annotations

import pandas as pd
import xarray as xr

# Colecciones de LST
COLECCION_LST_PRODUCCION = "clms_lst_global_3km_hourly_v3_nc"
COLECCION_LST_CONTROL = "clms_lst_global_5km_hourly_v2_nc"


def decadal_a_diario(da_decadal: xr.DataArray, dias) -> xr.DataArray:
    """Reindexa a diario y rellena los huecos con el vecino temporal mas proximo.

    No extrapola: si `dias` se sale del rango cubierto por `da_decadal`, lanza
    ValueError en vez de inventar un valor en el borde. El llamador debe
    proveer un dekad antes del primer dia pedido y uno despues del ultimo.

    Se queda en xarray de principio a fin: `da_decadal` puede tener dimensiones
    espaciales ademas de tiempo (NDVI y LAI se expanden sobre toda la rejilla,
    no pixel a pixel), y `reindex`/`interpolate_na` operan a lo largo de "time"
    sin tocar esas otras dimensiones.
    """
    dias = pd.DatetimeIndex(dias)
    tiempos_decadales = pd.DatetimeIndex(da_decadal["time"].values)
    primera_decada = tiempos_decadales.min()
    ultima_decada = tiempos_decadales.max()

    dias_antes = dias[dias < primera_decada]
    if len(dias_antes) > 0:
        raise ValueError(
            f"faltan {len(dias_antes)} dias antes de la primera decada "
            f"({primera_decada.date()}): la serie decadal no llega tan atras "
            "como el rango pedido, y esta funcion no extrapola"
        )

    dias_despues = dias[dias > ultima_decada]
    if len(dias_despues) > 0:
        raise ValueError(
            f"faltan {len(dias_despues)} dias despues de la ultima decada "
            f"({ultima_decada.date()}): la serie decadal no llega tan adelante "
            "como el rango pedido, y esta funcion no extrapola"
        )

    tiempos_union = tiempos_decadales.union(dias)
    reindexado = da_decadal.reindex(time=tiempos_union)
    interpolado = reindexado.interpolate_na(dim="time", method="nearest")
    return interpolado.sel(time=dias)


# Fraccion minima de las 24 horas del dia que tienen que llegar con valor para
# que la media diaria signifique algo. El denominador son las 24 horas y no los
# pasos presentes en el fichero a proposito: un dia al que le faltan veinte
# pasos ENTEROS -- no en NaN, ausentes -- es justo el caso que hay que cazar, y
# contando solo los presentes daria fraccion 1,0.
FRACCION_MINIMA_DE_HORAS = 0.25
_HORAS_POR_DIA = 24


def media_diaria_desde_horaria(da_horaria: xr.DataArray) -> xr.DataArray:
    """Media diaria. `skipna=True` por defecto en xarray: una hora ausente no
    anula el dia entero, que es lo que hace falta con las pasadas de satelite.

    Con un minimo de horas validas, eso si. Sin el, un dia con un solo paso
    valido produce una "media diaria" con la misma pinta que la de un dia con
    24 y una varianza completamente distinta -- un numero plausible y falso,
    que es peor que un hueco. Por debajo de `FRACCION_MINIMA_DE_HORAS` el dia
    sale NaN, que aguas abajo es un hueco declarado.
    """
    media = da_horaria.resample(time="1D").mean()
    horas_validas = da_horaria.notnull().resample(time="1D").sum()
    minimo = FRACCION_MINIMA_DE_HORAS * _HORAS_POR_DIA
    return media.where(horas_validas >= minimo)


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
