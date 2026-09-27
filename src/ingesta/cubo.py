"""Ensamblado del cubo mensual y su contrato con el cubo original."""
from __future__ import annotations

import os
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
    """
    ruta = Path(ruta)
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

    Recorre las variables de `ds_nuevo`, no las de `ds_referencia`: el cubo
    original tiene 261 variables y este solo produce 18 dinamicas mas las
    estaticas, asi que recorrer la referencia marcaria como "falta" mas de 240
    variables que este cubo nunca pretende producir, en cada mes. Que las 18
    dinamicas esten todas ya lo garantiza `ensamblar_mes` (lanza si falta
    alguna); el trabajo de este contrato es mas estrecho y deliberadamente no
    simetrico: que cada variable que SI se escribe se lea igual que en el cubo
    original -- mismo nombre, mismas dimensiones, mismo dtype -- porque
    `scripts/precompute_data.py` abre DATACUBE_PATH y lee por nombre. Una
    variable presente solo en la referencia no es un hallazgo de este contrato.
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
