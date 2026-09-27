"""Criterio de aceptacion de la ingesta: spec 2026-09-25, seccion 5."""
from __future__ import annotations

import numpy as np

from src.ingesta.cubo import VARIABLES_DINAMICAS

_EXACTAS = {
    "t2m_mean", "t2m_max", "t2m_range", "RH_min", "RH_max",
    "wind_speed_mean", "wind_speed_max", "wind_direction_mean",
    "wind_direction_at_max_speed", "surface_pressure_mean",
    "total_precipitation_mean", "FWI",
}
# LST se compara contra el cubo usando la coleccion VIEJA (5 km V2), que es la que uso el
# autor: asi el umbral sigue midiendo si la cadena es correcta. La desviacion de la
# coleccion NUEVA (3 km V3), que es la que va a produccion porque la vieja murio en junio de
# 2026, se reporta aparte y en sigmas -- informacion, no criterio. Ver el ruling en la Task 5.
_TOLERANTES = {"SWI_001", "SWI_020", "LST"}
_EN_SIGMAS = {"NDVI", "LAI"}

UMBRALES: dict[str, dict] = {}
for _v in VARIABLES_DINAMICAS:
    if _v in _EXACTAS:
        UMBRALES[_v] = {"tipo": "correlacion", "minimo": 0.999}
    elif _v in _TOLERANTES:
        UMBRALES[_v] = {"tipo": "correlacion", "minimo": 0.99}
    elif _v in _EN_SIGMAS:
        UMBRALES[_v] = {"tipo": "sigmas", "aviso": 0.25, "corte": 0.5}
    else:
        # is_holiday y cualquier binaria futura: coincidencia exacta.
        UMBRALES[_v] = {"tipo": "exacta"}


def comparar_variable(nuevo, referencia, mascara, nombre, stats) -> dict:
    nuevo = np.asarray(nuevo, dtype=np.float64).ravel()[np.asarray(mascara).ravel()]
    referencia = np.asarray(referencia, dtype=np.float64).ravel()[
        np.asarray(mascara).ravel()]
    finitos = np.isfinite(nuevo) & np.isfinite(referencia)
    nuevo, referencia = nuevo[finitos], referencia[finitos]

    umbral = UMBRALES[nombre]
    r = {"variable": nombre, "n_celdas": int(nuevo.size),
         "correlacion": None, "desviacion_sigma": None}

    if umbral["tipo"] == "sigmas":
        sigma = float(stats["std"]) or 1.0
        r["desviacion_sigma"] = float(
            np.median(np.abs(nuevo - referencia)) / sigma)
        if r["desviacion_sigma"] < umbral["aviso"]:
            r["veredicto"] = "pasa"
        elif r["desviacion_sigma"] <= umbral["corte"]:
            r["veredicto"] = "pasa_con_aviso"
        else:
            r["veredicto"] = "para"
        return r

    if umbral["tipo"] == "exacta":
        r["veredicto"] = "pasa" if np.array_equal(nuevo, referencia) else "para"
        return r

    r["correlacion"] = float(np.corrcoef(nuevo, referencia)[0, 1])
    r["veredicto"] = "pasa" if r["correlacion"] > umbral["minimo"] else "para"
    return r


_ORDEN = {"pasa": 0, "pasa_con_aviso": 1, "para": 2}


def veredicto(resultados) -> str:
    """El peor de los individuales. Una variable que para, para la ejecucion."""
    return max((r["veredicto"] for r in resultados),
               key=lambda v: _ORDEN[v], default="pasa")
