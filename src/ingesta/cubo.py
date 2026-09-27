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
    """
    problemas: list[str] = []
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


def ensamblar_mes(fuentes: dict, dias) -> "xr.Dataset":
    """Une las 18 dinamicas ya remalladas en un Dataset del mes.

    `fuentes` es {nombre: DataArray(time, y, x)} con las variables YA en la
    rejilla del cubo. Aqui no se descarga ni se remalla: esta funcion es pura y
    por eso se puede probar sin red.

    Falla si a alguna fuente le falta algun dia de `dias`. Rellenar en silencio
    es justo lo que este proyecto no hace: un hueco tapado no se descubre hasta
    las metricas, y entonces ya no se sabe de donde salio.
    """
    import pandas as pd
    import xarray as xr

    dias = pd.DatetimeIndex(dias)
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

    return xr.Dataset({n: fuentes[n].sel(time=dias) for n in VARIABLES_DINAMICAS})
