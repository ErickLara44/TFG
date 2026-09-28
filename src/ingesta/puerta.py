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
# LST se compara contra el cubo usando la coleccion VIEJA (5 km V2, COLECCION_LST_CONTROL
# en src/ingesta/clms.py), que es la que uso el autor: asi el umbral sigue midiendo si la
# cadena es correcta. La desviacion de la coleccion NUEVA (3 km V3, COLECCION_LST_PRODUCCION),
# que es la que va a produccion porque la vieja murio en junio de 2026, se reporta aparte y en
# sigmas -- informacion, no criterio. Quien construye los ficheros que alimentan ambas lecturas
# es scripts/construir_cubo.py --lst-coleccion; quien las lee y separa criterio de informacion
# es scripts/validar_puerta_2024.py. Ver el ruling en la Task 5 y la revision de la Task 8.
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


def obtener_stats(stats: dict, nombre: str) -> dict:
    """Extrae las estadisticas de una variable del JSON de ignition_stats.json.

    Sin valor por defecto: `stats.get(nombre, {"mean": 0.0, "std": 1.0})` invierte
    el sentido del umbral en sigmas sin avisar -- un std inventado de 1.0 no rompe
    nada visible, solo vuelve el umbral un numero sin sentido. Si `nombre` no esta,
    se para nombrandolo, no se sustituye.
    """
    if nombre not in stats:
        raise KeyError(
            f"ignition_stats.json no tiene estadisticas para '{nombre}': no se "
            "puede inventar un mean/std por defecto. Regenera las estadisticas "
            "con scripts/compute_ignition_stats.py.")
    return stats[nombre]


def _filtrar(nuevo, referencia, mascara):
    nuevo = np.asarray(nuevo, dtype=np.float64).ravel()[np.asarray(mascara).ravel()]
    referencia = np.asarray(referencia, dtype=np.float64).ravel()[
        np.asarray(mascara).ravel()]
    finitos = np.isfinite(nuevo) & np.isfinite(referencia)
    return nuevo[finitos], referencia[finitos]


def _sigma_desviacion(nuevo, referencia, stats, nombre) -> float:
    """Mediana de la diferencia absoluta, en unidades de std del canal.

    `stats["std"]` viene de `obtener_stats`, nunca de un default inventado. Un
    std de 0.0 en las estadisticas de entrenamiento significa un canal sin
    varianza: dividir por el produce inf/nan, y sustituirlo por 1.0 -- como
    hacia el codigo anterior con `float(stats["std"]) or 1.0` -- inventaria un
    umbral sin ningun significado fisico. Se para nombrando la variable.
    """
    sigma = float(stats["std"])
    if sigma == 0.0:
        raise ValueError(
            f"std de {nombre} es 0.0 en las estadisticas de entrenamiento: no "
            "se puede medir una desviacion en sigmas sin dividir entre cero, y "
            "sustituirlo por 1.0 inventaria un umbral sin sentido.")
    return float(np.median(np.abs(nuevo - referencia)) / sigma)


def medir_sigma_informativo(nuevo, referencia, mascara, stats, nombre="LST") -> float:
    """Desviacion en sigmas fuera del criterio: solo para reportar.

    La usa `scripts/validar_puerta_2024.py` para medir cuanto se aparta la
    coleccion de LST de PRODUCCION (3 km V3) del cubo publicado. Un cambio de
    producto no es un fallo de la cadena, asi que este numero se guarda en
    `informativos`, nunca en `resultados`: no pasa por `UMBRALES` ni por
    `veredicto`, y no puede parar ni avisar la ejecucion.
    """
    nuevo, referencia = _filtrar(nuevo, referencia, mascara)
    return _sigma_desviacion(nuevo, referencia, stats, nombre)


def comparar_variable(nuevo, referencia, mascara, nombre, stats) -> dict:
    nuevo, referencia = _filtrar(nuevo, referencia, mascara)

    umbral = UMBRALES[nombre]
    r = {"variable": nombre, "n_celdas": int(nuevo.size),
         "correlacion": None, "desviacion_sigma": None}

    if umbral["tipo"] == "sigmas":
        r["desviacion_sigma"] = _sigma_desviacion(nuevo, referencia, stats, nombre)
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
