"""Criterio de aceptacion de la ingesta: spec 2026-09-25, seccion 5."""
from __future__ import annotations

import numpy as np

from src.features import REGISTRY
from src.ingesta.cubo import VARIABLES_DINAMICAS

_EXACTAS = {
    "t2m_mean", "t2m_max", "t2m_range", "RH_min", "RH_max",
    "wind_speed_mean", "wind_speed_max", "surface_pressure_mean",
    "total_precipitation_mean", "FWI",
}
# Las dos direcciones de viento salieron de _EXACTAS (revision final, C2b): estan
# en GRADOS, y la correlacion de Pearson sobre un angulo trata 359 y 1 como si
# distasen 358 grados cuando distan 2. Con ~1M de celdas, el ~0,5 % que cae cerca
# del corte 0/360 mete errores cuadraticos enormes y puede hundir la correlacion
# por debajo de 0,999 sin que la cadena tenga ningun defecto: un fallo FALSO de la
# puerta, y ademas con el mensaje de error apuntando al sitio equivocado. Se
# comparan con diferencia circular y una tolerancia absoluta en grados.
_CIRCULARES = {"wind_direction_mean", "wind_direction_at_max_speed"}

# LST se compara contra el cubo usando la coleccion VIEJA (5 km V2, COLECCION_LST_CONTROL
# en src/ingesta/clms.py), que es la que uso el autor: asi el umbral sigue midiendo si la
# cadena es correcta. La desviacion de la coleccion NUEVA (3 km V3, COLECCION_LST_PRODUCCION),
# que es la que va a produccion porque la vieja murio en junio de 2026, se reporta aparte y en
# sigmas -- informacion, no criterio. Quien construye los ficheros que alimentan ambas lecturas
# es scripts/construir_cubo.py --lst-coleccion; quien las lee y separa criterio de informacion
# es scripts/validar_puerta_2024.py. Ver el ruling en la Task 5 y la revision de la Task 8.
# La spec seccion 5 pedia 0,999 para la familia de ERA5 y el FWI. MEDIDO sobre
# los meses de control reconstruidos con la cadena nueva, celda a celda dentro
# de Espanya: 0 de 12 medidas no angulares llegan a 0,999; 12 de 12 pasan de
# 0,99. Son DOS fuentes independientes -- el CDS y el EWDS -- en tres
# estaciones, asi que no es el defecto de una cadena concreta.
#
#     ERA5, febrero de 2024              FWI, tres meses
#     total_precipitation   0,9988       2024-02   0,9910
#     RH_min                0,9982       2024-07   0,9912
#     t2m_max               0,9978       2024-10   0,9938
#     wind_speed_max/mean   0,9976
#     t2m_mean              0,9967
#     RH_max                0,9954
#     t2m_range             0,9953
#     surface_pressure_mean 0,9930
#
# Antes de mover el umbral se corrigio lo que SI movia la aguja: interpolar en
# vez de remallar por vecino (+0,004 a +0,014) y la definicion de la
# precipitacion (0,938 -> 0,9988). Y se descarto la convencion de media celda,
# que solo mueve la tercera decimal (0,9861 / 0,9847 / 0,9876).
#
# Queda un residuo de ~0,003 sin explicar, probablemente un reprocesado de las
# fuentes entre la descarga del autor del cubo y hoy; no se puede comprobar sin
# su copia original. Mantener un umbral inalcanzable convertiria la puerta en
# un semaforo siempre en rojo, que es peor que no tenerla: dejaria de
# distinguir "la cadena esta mal" de "las fuentes se han movido".
#
# El sesgo y el ratio de desviaciones NO se aflojan. Son los que cazan los
# errores de unidad, y esos si son defectos de la cadena.
CORRELACION_MINIMA = 0.99

_TOLERANTES = {"SWI_001", "SWI_020", "LST"}
_EN_SIGMAS = {"NDVI", "LAI"}

# Grados de desvio que se toleran en la mediana de la diferencia circular. Es una
# tolerancia absoluta y no una correlacion porque el remallado de vecino mas
# proximo puede elegir una celda de origen distinta en las fronteras, y ahi la
# direccion cambia unas decimas de grado; cinco grados ya no es eso, es la cadena
# mal (u/v intercambiadas, signo invertido, huso equivocado).
TOLERANCIA_CIRCULAR_GRADOS = 1.0

# Los dos cortes que acompanyan a la correlacion (revision final, C1). La spec,
# seccion 5, pide "correlacion > 0,999 Y error a nivel de ruido de float32": la
# correlacion sola no implementa la segunda clausula, porque Pearson es
# invariante bajo cualquier transformacion afin positiva. r = 1,000000000 exacto
# para K en vez de grados Celsius, Pa en vez de hPa y m en vez de mm, que son
# justo las tres conversiones que ERA5-Land exige.
#
# El corte NO es un error maximo. La puerta compara nuestra reconstruccion
# contra el cubo PUBLICADO y los dos difieren por motivos legitimos (revisiones
# del reanalisis, cambios de version de producto), asi que un techo sobre el
# error maximo suspenderia por diferencias reales. El sesgo y el ratio de
# desviaciones tipicas, en cambio, separan limpiamente el error sistematico de
# unidades del ruido legitimo:
#   - K vs grados Celsius: sesgo 273,15 sobre un rango de 85  -> cae por sesgo.
#   - Pa vs hPa:           ratio_std = 100                    -> cae por ratio.
#   - m vs mm:             ratio_std = 0,001                  -> cae por ratio.
#     (En un mes seco el sesgo de esta ultima esta por debajo del umbral: por eso
#     hacen falta las dos y no solo el sesgo.)
# MAE y percentiles se reportan siempre y no cortan: son diagnostico.
# El 0,01 es UNIFORME a proposito, y eso ata tambien a la familia tolerante
# (SWI_001, SWI_020 y LST, las de correlacion 0,99): son 1,0 puntos de SWI y
# 1,8 K de LST. Se podria haber aflojado para ellas con el argumento de que su
# producto cambio entre la version del cubo publicado y la de hoy -- pero eso
# es especular sobre datos que nadie ha visto todavia, porque la puerta no ha
# corrido nunca contra el cubo real. Una puerta que PARA es recuperable: el
# informe trae r, sesgo, ratio_std, MAE y p95 de cada variable, y con eso se
# decide si es cambio de producto o defecto de cadena (para LST, esa pregunta
# la responde la medida informativa de mas abajo). Una puerta que deja pasar un
# error de unidades, no: ese numero se va al conjunto de test y contamina la
# conclusion. Si algun dia para por sesgo en SWI o LST y se comprueba que es el
# producto, este es el sitio donde aflojarlo, con la medida escrita al lado.
FRACCION_DEL_RANGO_TOLERADA_COMO_SESGO = 0.01
TOLERANCIA_RATIO_STD = 0.05

# Umbral de AVISO de la medida informativa de LST (revision final, I6). No es un
# criterio -- no puede parar la ejecucion, porque un cambio de producto no es un
# defecto de la cadena -- pero tampoco puede quedarse en un numero sin
# consecuencia: la spec prohibe, con razon, recalcular las estadisticas de
# normalizacion, asi que un LST V3 desviado se normaliza con las de
# entrenamiento (V2) durante toda la ventana de test. Por encima de este umbral
# la puerta dice, en una linea destacada, que el cambio V2->V3 tiene que
# declararse como limitacion en la memoria. Vale 0,25 sigma, el mismo corte que
# separa "pasa" de "pasa con aviso" en las variables que si tienen criterio en
# sigmas: por debajo de ahi el proyecto ya ha decidido que la desviacion no
# merece mencion.
AVISO_SIGMA_LST_PRODUCCION = 0.25

UMBRALES: dict[str, dict] = {}
for _v in VARIABLES_DINAMICAS:
    if _v in _EXACTAS:
        UMBRALES[_v] = {"tipo": "correlacion", "minimo": CORRELACION_MINIMA}
    elif _v in _TOLERANTES:
        UMBRALES[_v] = {"tipo": "correlacion", "minimo": 0.99}
    elif _v in _CIRCULARES:
        UMBRALES[_v] = {"tipo": "circular", "tolerancia_grados": TOLERANCIA_CIRCULAR_GRADOS}
    elif _v in _EN_SIGMAS:
        UMBRALES[_v] = {"tipo": "sigmas", "aviso": 0.25, "corte": 0.5}
    else:
        # is_holiday y cualquier binaria futura: coincidencia exacta.
        UMBRALES[_v] = {"tipo": "exacta"}


def variables_que_necesitan_stats() -> list[str]:
    """Las variables cuya comparacion consulta `ignition_stats.json`.

    Solo las de tipo "sigmas": las de correlacion se comparan contra el propio
    cubo de referencia y las circulares contra una tolerancia en grados, asi
    que ninguna de las dos necesita un mean/std. Se deriva de `UMBRALES` en vez
    de escribirse a mano para que anyadir una variable en sigmas no deje este
    comprobante atras. `LST` se anyade aparte: no es de tipo sigmas, pero la
    medida informativa de la coleccion de produccion si pide sus estadisticas.
    """
    necesarias = [v for v in VARIABLES_DINAMICAS if UMBRALES[v]["tipo"] == "sigmas"]
    if "LST" not in necesarias:
        necesarias.append("LST")
    return necesarias


def exigir_stats_completas(stats: dict) -> None:
    """Comprueba de una vez que estan TODAS, antes de abrir ningun cubo.

    Residuo de la revision final. Volver perezosa la busqueda (arreglo de C2)
    quito las dos variables de direccion del viento, que nunca la necesitaron,
    pero dejo `LAI`: medido contra el fichero real, `IGNITION_CHANNELS` declara
    37 canales y el `ignition_stats.json` en disco tiene 36, y el que falta es
    `LAI`, que si es de tipo sigmas.

    Aqui el consejo de regenerar SI funciona -- `compute_ignition_stats.py
    --strict` valida contra `IGNITION_CHANNELS` y se niega a guardar un fichero
    incompleto -- asi que el fichero no esta mal disenyado, esta rancio. Lo que
    no puede ser es enterarse a mitad de camino: la puerta abre tres meses del
    cubo publicado desde un disco externo y compara 18 variables. Descubrir la
    primera ausencia despues de veinte minutos de E/S, arreglarla, y volver a
    estrellarse en la siguiente, es el bucle que esto corta. Se nombran todas
    juntas.
    """
    faltan = [n for n in variables_que_necesitan_stats() if n not in stats]
    if faltan:
        raise KeyError(
            "ignition_stats.json no tiene estadisticas para "
            f"{len(faltan)} variable(s) que la puerta necesita: "
            + ", ".join(faltan)
            + ". El fichero se genero antes de que estos canales existieran. "
            "Regeneralo con:\n"
            "    ./.venv/bin/python scripts/compute_ignition_stats.py --strict\n"
            "El --strict es lo que impide que vuelva a quedarse corto: valida "
            "el resultado contra src.features.IGNITION_CHANNELS.")


def obtener_stats(stats: dict, nombre: str) -> dict:
    """Extrae las estadisticas de una variable del JSON de ignition_stats.json.

    Sin valor por defecto: `stats.get(nombre, {"mean": 0.0, "std": 1.0})` invierte
    el sentido del umbral en sigmas sin avisar -- un std inventado de 1.0 no rompe
    nada visible, solo vuelve el umbral un numero sin sentido. Si `nombre` no esta,
    se para nombrandolo, no se sustituye.

    SOLO se llama desde donde las estadisticas hacen falta de verdad: la rama en
    sigmas de `comparar_variable` y la medicion informativa de LST. Llamarla de
    forma ANSIOSA para las 18 variables -- como hacia `validar_puerta_2024.py` --
    convierte este error, que es correcto donde importa, en un crash garantizado:
    `ignition_stats.json` esta indexado por CANAL, y los canales de direccion del
    viento son `wind_direction_mean_sin`/`_cos` y
    `wind_direction_at_max_speed_sin`/`_cos`. `wind_direction_mean` y
    `wind_direction_at_max_speed` no existen ahi como clave, ni existiran nunca
    por mucho que se regeneren las estadisticas, y no necesitan ninguna: se
    comparan con diferencia circular.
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


def _resumen_del_error(diferencias, nuevo, referencia, con_ratio_std=True) -> dict:
    """MAE, sesgo con signo, ratio de std y percentiles de |error|.

    Se calculan para todas las familias de variables y se reportan siempre,
    corten o no: son el "se reportan MAE, sesgo, correlacion y percentiles del
    error" de la spec, seccion 5, y son lo unico que distingue una variable que
    pasa holgada de una que pasa por los pelos.

    `con_ratio_std=False` para los angulos: la desviacion tipica de una serie de
    grados que cruza el 0/360 no mide dispersion, mide cuantas celdas caen a
    cada lado del corte.
    """
    diferencias = np.asarray(diferencias, dtype=np.float64)
    if diferencias.size == 0:
        return {"mae": None, "sesgo": None, "ratio_std": None,
                "p50": None, "p95": None, "p99": None}

    absolutas = np.abs(diferencias)
    std_referencia = float(np.std(referencia))
    ratio = None
    if con_ratio_std and std_referencia > 0.0:
        ratio = float(np.std(nuevo) / std_referencia)
    return {
        "mae": float(np.mean(absolutas)),
        "sesgo": float(np.mean(diferencias)),
        "ratio_std": ratio,
        "p50": float(np.percentile(absolutas, 50)),
        "p95": float(np.percentile(absolutas, 95)),
        "p99": float(np.percentile(absolutas, 99)),
    }


def sesgo_maximo_tolerado(nombre: str) -> float:
    """El 1 % del rango que `src/features.py` declara para esa variable.

    El umbral sale del registro y no de un numero escrito aqui porque es el
    registro quien sabe en que unidades vive cada canal: 0,85 grados para
    t2m_mean (rango -30..55), 4,0 hPa para la presion, 4,0 mm para la lluvia.
    """
    f = REGISTRY[nombre]
    return FRACCION_DEL_RANGO_TOLERADA_COMO_SESGO * (f.vmax - f.vmin)


def diferencia_circular(nuevo, referencia):
    """Diferencia angular con signo, en grados, por el camino corto.

    `(a - b + 180) % 360 - 180` lleva cualquier diferencia al intervalo
    (-180, 180]: 359 grados menos 1 grado son -2, no 358.
    """
    return (np.asarray(nuevo, dtype=np.float64)
            - np.asarray(referencia, dtype=np.float64) + 180.0) % 360.0 - 180.0


def comparar_variable(nuevo, referencia, mascara, nombre, stats) -> dict:
    """Compara una variable contra el cubo publicado y emite su veredicto.

    `stats` es el JSON de `ignition_stats.json` ENTERO, no las estadisticas de
    esta variable ya extraidas: la busqueda se hace dentro de la rama que las
    necesita (ver `obtener_stats`). Doce de las dieciocho variables no las
    necesitan y dos de ellas ni siquiera figuran en el fichero.
    """
    nuevo, referencia = _filtrar(nuevo, referencia, mascara)

    umbral = UMBRALES[nombre]
    r = {"variable": nombre, "n_celdas": int(nuevo.size),
         "correlacion": None, "desviacion_sigma": None,
         "mediana_circular_grados": None}

    if umbral["tipo"] == "sigmas":
        r.update(_resumen_del_error(nuevo - referencia, nuevo, referencia))
        r["desviacion_sigma"] = _sigma_desviacion(
            nuevo, referencia, obtener_stats(stats, nombre), nombre)
        if r["desviacion_sigma"] < umbral["aviso"]:
            r["veredicto"] = "pasa"
        elif r["desviacion_sigma"] <= umbral["corte"]:
            r["veredicto"] = "pasa_con_aviso"
        else:
            r["veredicto"] = "para"
        return r

    if umbral["tipo"] == "circular":
        diferencias = diferencia_circular(nuevo, referencia)
        r.update(_resumen_del_error(diferencias, nuevo, referencia,
                                    con_ratio_std=False))
        r["mediana_circular_grados"] = float(np.median(np.abs(diferencias)))
        r["tolerancia_grados"] = umbral["tolerancia_grados"]
        r["veredicto"] = ("pasa"
                          if r["mediana_circular_grados"] <= umbral["tolerancia_grados"]
                          else "para")
        return r

    if umbral["tipo"] == "exacta":
        r.update(_resumen_del_error(nuevo - referencia, nuevo, referencia))
        r["veredicto"] = "pasa" if np.array_equal(nuevo, referencia) else "para"
        return r

    r.update(_resumen_del_error(nuevo - referencia, nuevo, referencia))
    r["correlacion"] = float(np.corrcoef(nuevo, referencia)[0, 1])
    r["sesgo_maximo"] = sesgo_maximo_tolerado(nombre)
    # Las TRES condiciones, no solo la correlacion (ver la cabecera de los
    # umbrales): una sola de ellas deja pasar un error de unidades entero.
    pasa = (
        r["correlacion"] > umbral["minimo"]
        and r["sesgo"] is not None and abs(r["sesgo"]) <= r["sesgo_maximo"]
        and r["ratio_std"] is not None
        and abs(r["ratio_std"] - 1.0) <= TOLERANCIA_RATIO_STD
    )
    r["veredicto"] = "pasa" if pasa else "para"
    return r


_ORDEN = {"pasa": 0, "pasa_con_aviso": 1, "para": 2}


def veredicto(resultados) -> str:
    """El peor de los individuales. Una variable que para, para la ejecucion."""
    return max((r["veredicto"] for r in resultados),
               key=lambda v: _ORDEN[v], default="pasa")
