"""Ensamblado del cubo mensual y su contrato con el cubo original."""
from __future__ import annotations

import os
import re
from pathlib import Path

from src.features import (
    CALENDAR_FEATURES, IGNITION_FEATURES, REGISTRY, SPREAD_FEATURES, Kind,
)

# Las 18 dinamicas, derivadas del registro y no escritas a mano: si alguien
# anyade una variable a IGNITION_FEATURES, aparece aqui sola.
VARIABLES_DINAMICAS: list[str] = sorted({
    n for n in set(IGNITION_FEATURES) | set(SPREAD_FEATURES)
    if n not in CALENDAR_FEATURES and REGISTRY[n].kind is Kind.DYNAMIC
})


# Fraccion minima de valores finitos que se le exige a una variable dentro de
# Espanya para escribir el mes. El 0,50 no es un numero redondo por casualidad:
# LST y NDVI tienen huecos legitimos por nubes -- de ahi que no valga exigir
# casi el 100 % -- pero ninguna variable real baja de la mitad en un mes
# entero, asi que por debajo de ahi lo que hay es un canal muerto.
FRACCION_FINITA_MINIMA = 0.50


def fraccion_finita(valores, mascara_espana) -> float:
    """Fraccion de valores finitos dentro de la mascara, sobre (time, y, x)."""
    import numpy as np

    valores = np.asarray(valores)
    mascara = np.broadcast_to(np.asarray(mascara_espana, dtype=bool), valores.shape)
    dentro = int(mascara.sum())
    if dentro == 0:
        raise ValueError(
            "la mascara de Espanya no selecciona ninguna celda: medir una "
            "fraccion de valores finitos sobre un conjunto vacio daria un "
            "numero sin sentido")
    return float(np.isfinite(valores[mascara]).sum()) / float(dentro)


def _pid_vivo(pid: int) -> bool:
    """True si un proceso con ese pid sigue vivo, nuestro o ajeno.

    `os.kill(pid, 0)` no manda senal, solo comprueba si el pid existe.
    `ProcessLookupError` es la unica respuesta que dice "muerto". Un pid vivo
    pero de otro usuario responde `PermissionError`, no `ProcessLookupError`:
    sigue vivo, solo que no podemos enviarle senales.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def limpiar_temporales_huerfanos(ruta) -> None:
    """Borra los temporales de `ruta` que dejo un proceso que ya no existe.

    El pid en el nombre del temporal (`escribir_mes_atomico`) cierra la carrera
    entre dos ejecuciones simultaneas del mismo mes, pero abre un problema
    distinto: si el proceso muere sin lanzar -- SIGKILL, o el disco externo
    desconectandose a mitad, el escenario que ya vivio este proyecto -- el
    `except BaseException` de `escribir_mes_atomico` nunca se ejecuta y el
    temporal se queda en disco. Y como esta nombrado con SU pid, ningun
    proceso futuro lo reconocera como propio para borrarlo: queda huerfano
    para siempre. Los meses pesan gigabytes y esta maquina tiene ~15 GB
    libres, asi que los huerfanos acumulados llenan el disco en silencio.

    Se recorre antes de escribir cada mes. Un temporal cuyo pid ya no
    corresponde a ningun proceso vivo se borra; uno cuyo pid sigue vivo se
    deja intacto, porque puede ser una escritura en marcha de otra ejecucion.
    """
    ruta = Path(ruta)
    patron = re.compile(rf"^{re.escape(ruta.name)}\.(\d+)\.tmp$")
    for candidato in ruta.parent.glob(f"{ruta.name}.*.tmp"):
        coincide = patron.match(candidato.name)
        if not coincide:
            continue
        pid = int(coincide.group(1))
        if not _pid_vivo(pid):
            candidato.unlink(missing_ok=True)


def escribir_mes_atomico(ds, ruta) -> Path:
    """Escribe a un temporal y renombra. Un rename es atomico en POSIX.

    Sin esto, el disco externo desmontandose a mitad deja un .nc truncado que la
    reanudacion saltara por existir, y el hueco no se descubre hasta la puerta.

    El temporal lleva el pid del proceso en el nombre, no un sufijo fijo. Con un
    nombre fijo (ruta + ".tmp"), dos ejecuciones simultaneas del mismo mes
    comparten esa misma ruta: cada una puede borrar el temporal de la otra, y
    como `Path.replace` renombra por ruta y no por descriptor, el destino se
    queda con el fichero de la que termine ultima, completo o no. Con el pid en
    el nombre nunca comparten ruta.

    Eso cierra la carrera pero abre un hueco distinto: un temporal de un
    proceso que murio sin lanzar -- SIGKILL, disco desmontado -- no lo borra
    nunca nadie, porque su pid no volvera a repetirse. Por eso, antes de
    escribir, se barren los temporales de esta misma ruta cuyo pid ya no esta
    vivo (`limpiar_temporales_huerfanos`); los de un pid vivo se dejan, por si
    pertenecen a otra ejecucion en marcha.
    """
    ruta = Path(ruta)
    limpiar_temporales_huerfanos(ruta)
    temporal = ruta.with_name(f"{ruta.name}.{os.getpid()}.tmp")
    try:
        ds.to_netcdf(temporal)
    except BaseException:
        temporal.unlink(missing_ok=True)
        raise
    temporal.replace(ruta)
    return ruta


def _contrato_de_coordenadas(ds_nuevo, ds_referencia) -> list[str]:
    """Discrepancias en los ejes `y`/`x`, nombrando cual difiere y en cuanto.

    Un eje ausente en los dos datasets no es un hallazgo (los tests unitarios
    del contrato trabajan con series de solo tiempo); ausente en uno de los
    dos, si.
    """
    import numpy as np

    problemas: list[str] = []
    for eje in ("y", "x"):
        en_nuevo = eje in ds_nuevo.coords
        en_referencia = eje in ds_referencia.coords
        if not en_nuevo and not en_referencia:
            continue
        if not en_nuevo or not en_referencia:
            donde = "el cubo nuevo" if en_referencia else "la referencia"
            problemas.append(f"coordenada {eje}: no existe en {donde}")
            continue
        nueva = np.asarray(ds_nuevo[eje].values, dtype=np.float64)
        original = np.asarray(ds_referencia[eje].values, dtype=np.float64)
        if nueva.shape != original.shape:
            problemas.append(
                f"coordenada {eje}: {nueva.size} valores en vez de "
                f"{original.size}")
        elif not np.array_equal(nueva, original):
            desvio = float(np.max(np.abs(nueva - original)))
            problemas.append(
                f"coordenada {eje}: no coincide con la del cubo de "
                f"referencia, desplazamiento maximo {desvio:.4f} m")
    return problemas


def contrato_de_variables_producidas(ds_nuevo, ds_referencia) -> list[str]:
    """Discrepancias entre lo que `ds_nuevo` produce y como lo lee el cubo original.

    `ds_nuevo` es el resultado de `ensamblar_mes`: solo las 18 dinamicas, sin
    estaticas. No es un descuido -- las estaticas pesan del orden de 1 GB, y
    meterlas en cada uno de los 21 ficheros mensuales serian 21 GB de la misma
    informacion repetida. El reparto de responsabilidad es: los ficheros
    mensuales llevan solo dinamicas; las estaticas se fusionan una unica vez,
    al ensamblar el `IberFire_2025_2026.nc` final, que es trabajo del segundo
    plan y no de este contrato.

    Por eso se recorre `ds_nuevo`, no `ds_referencia`: el cubo original tiene
    261 variables, y recorrer la referencia marcaria como "falta" a mas de 240
    que este mes nunca pretende llevar. Que las 18 dinamicas esten todas ya lo
    garantiza `ensamblar_mes` (lanza si falta alguna); el trabajo de este
    contrato es mas estrecho y deliberadamente no simetrico: que cada variable
    que SI se escribe se lea igual que en el cubo original -- mismo nombre,
    mismas dimensiones, mismo dtype -- porque `scripts/precompute_data.py`
    abre DATACUBE_PATH y lee por nombre. Una variable presente solo en la
    referencia -- las estaticas de la referencia incluidas -- no es un
    hallazgo de este contrato.

    Ademas de nombre, dims y dtype se comparan los VALORES de las coordenadas
    `y` y `x`. Sin eso, un desplazamiento de una sola celda pasa el contrato
    entero -- las dims cuadran, el dtype cuadra -- y reaparece en la puerta
    como una correlacion mala que se atribuye al huso horario, a la formula de
    Magnus o al remallado, o sea a cualquier sitio menos al suyo.
    """
    problemas: list[str] = []
    problemas.extend(_contrato_de_coordenadas(ds_nuevo, ds_referencia))
    for nombre, nueva in ds_nuevo.data_vars.items():
        if nombre not in ds_referencia.data_vars:
            problemas.append(f"{nombre}: no existe en el cubo de referencia")
            continue
        original = ds_referencia[nombre]
        if tuple(nueva.dims) != tuple(original.dims):
            problemas.append(
                f"{nombre}: dims {tuple(nueva.dims)} en vez de {tuple(original.dims)}")
        if nueva.dtype != original.dtype:
            problemas.append(
                f"{nombre}: dtype {nueva.dtype} en vez de {original.dtype}")
    return problemas


# Los dtypes del cubo publicado, verificados contra IberFire.nc. No es un
# detalle de almacenamiento: `scripts/precompute_data.py` lee el cubo por
# dtype, y `contrato_de_variables_producidas` rechaza el mes si no cuadra.
# CLMS y ERA5 publican en float64, asi que sin este casteo TODAS las continuas
# salen float64 -- el mes de febrero del 2026-09-29 descargo sus 14 GB, tardo
# dos horas y se rechazo al final por esto.
DTYPE_DEL_CUBO = {n: "float32" for n in VARIABLES_DINAMICAS}
DTYPE_DEL_CUBO["is_holiday"] = "uint8"


def ensamblar_mes(fuentes: dict, dias, mascara_espana) -> "xr.Dataset":
    """Une las 18 dinamicas ya remalladas en un Dataset del mes.

    `fuentes` es {nombre: DataArray(time, y, x)} con las variables YA en la
    rejilla del cubo. Aqui no se descarga ni se remalla: esta funcion es pura y
    por eso se puede probar sin red.

    `dias` es la lista de dias ESPERADA, que para un mes parcialmente cubierto
    por la fuente es la lista corta (ver `src/ingesta/era5.dias_cubiertos`), no
    el mes entero.

    Dos comprobaciones, y las dos paran el mes:

    1. Completitud temporal: falla si a alguna fuente le falta algun dia de
       `dias`. Rellenar en silencio es justo lo que este proyecto no hace: un
       hueco tapado no se descubre hasta las metricas, y entonces ya no se sabe
       de donde salio.

    2. Que la variable contenga DATOS: cada una tiene que tener al menos
       FRACCION_FINITA_MINIMA de valores finitos dentro de `mascara_espana`.
       Una variable enteramente NaN -- un tile de CLMS que no cubre la huella,
       o bins vacios en `remallar_media` -- pasaba la comprobacion temporal sin
       problema, y aguas abajo `nan_fill_values` y `LAI.nan_neutral=True`
       sustituyen el NaN por la media del canal: un canal muerto durante toda
       la ventana de test es entonces invisible para cualquier comprobacion
       automatica, y lo unico que se ve es un modelo que rinde algo peor.

    La fraccion se mide DENTRO de Espanya porque fuera el NaN es lo normal, y
    contarlo hundiria la fraccion de todas las variables a la vez.
    """
    import numpy as np
    import pandas as pd
    import xarray as xr

    dias = pd.DatetimeIndex(dias)
    mascara_espana = np.asarray(mascara_espana, dtype=bool)
    faltan: list[str] = []
    for nombre in VARIABLES_DINAMICAS:
        if nombre not in fuentes:
            faltan.append(f"{nombre}: no se ha construido")
            continue
        ausentes = dias.difference(pd.DatetimeIndex(fuentes[nombre].time.values))
        if len(ausentes):
            faltan.append(
                f"{nombre}: faltan {len(ausentes)} dias, el primero "
                f"{ausentes[0].date().isoformat()}")
    if faltan:
        raise ValueError("El mes no se escribe, faltan datos:\n  " + "\n  ".join(faltan))

    del_mes = {n: fuentes[n].sel(time=dias).astype(DTYPE_DEL_CUBO[n], copy=False)
               for n in VARIABLES_DINAMICAS}

    vacias: list[str] = []
    for nombre, variable in del_mes.items():
        fraccion = fraccion_finita(variable.values, mascara_espana)
        if fraccion < FRACCION_FINITA_MINIMA:
            vacias.append(
                f"{nombre}: solo el {fraccion:.2%} de los valores dentro de "
                f"Espanya es finito (minimo {FRACCION_FINITA_MINIMA:.0%})")
    if vacias:
        raise ValueError(
            "El mes no se escribe, hay variables sin datos:\n  "
            + "\n  ".join(vacias))

    return xr.Dataset(del_mes)
