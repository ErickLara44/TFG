"""Descarga atomica contra el CDS y el EWDS. Una sola implementacion.

Existe por la misma razon que `src/features.py` y `src/grid.py`: habia una
decision correcta implementada en un sitio y ausente en el de al lado.
`src/ingesta/era5.py` aprendio a escribir a un temporal y renombrar; su gemelo
`src/ingesta/fwi_ewds.py` se quedo con `cliente.retrieve(coleccion, peticion,
str(fichero))` directo sobre la ruta final, sin temporal y sin rename, porque
la tarea del FWI se cerro antes de que se encontrara el defecto. Copiar el
arreglo a mano habria dejado la misma trampa montada para la tercera fuente.

Quien descargue de una de estas APIs llama aqui; nadie vuelve a pasarle a
`cliente.retrieve` la ruta definitiva de un fichero.
"""
from __future__ import annotations

from pathlib import Path


def descargar_a_temporal(coleccion: str, peticion: dict, destino: Path,
                         cliente) -> Path:
    """Descarga a un temporal y renombra al destino final solo si va bien.

    `cliente.retrieve` vuelca el stream directamente sobre la ruta que se le
    pasa, sin fichero .part ni rename atomico (cdsapi 0.7.7 ->
    ecmwf-datastores-client -> multiurl). Si esa ruta fuese el destino final,
    un corte a mitad -- el disco externo se desmonta, ya mato una corrida de
    11 horas -- dejaria un .nc truncado justo donde `Path.exists()` mira, y la
    reanudacion lo daria por bueno sin volver a pedirlo. Escribiendo al
    temporal, el destino final solo existe cuando esta completo: un rename
    POSIX es atomico.

    El `.tmp` en si puede sobrevivir a un corte duro -- SIGKILL, el disco
    desmontandose a mitad de escritura -- porque en ese caso el `except` de
    abajo no llega a ejecutarse. La cadena real deja `resume_transfers=True`
    por defecto, asi que en la siguiente corrida `cliente.retrieve` apuntado a
    ese `.tmp` ya existente intentaria un Range HTTP a partir del offset
    truncado en vez de volver a empezar. Si el truncado no es un prefijo
    limpio del fichero completo -- justo lo que deja un desmontaje a mitad de
    escritura -- el resultado es un fichero de longitud completa pero
    corrupto, que luego se renombra al destino y se da por bueno para
    siempre. Por eso cualquier `.tmp` previo se borra antes de reintentar:
    volver a descargar un parcial es barato, encajar un truncado sucio no se
    puede deshacer.

    El nombre del temporal es determinista (destino + ".tmp") y no lleva el pid
    del proceso, a diferencia de `src/ingesta/cubo.escribir_mes_atomico`: dos
    descargas simultaneas del mismo mes se pisarian. Ver el aviso de la
    docstring de `scripts/construir_cubo.py`, que es el unico que lanza esto.
    """
    destino = Path(destino)
    temporal = destino.with_suffix(destino.suffix + ".tmp")
    temporal.unlink(missing_ok=True)
    try:
        cliente.retrieve(coleccion, peticion, str(temporal))
    except BaseException:
        temporal.unlink(missing_ok=True)
        raise
    temporal.replace(destino)
    return destino
