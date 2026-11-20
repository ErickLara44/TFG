#!/usr/bin/env python3
"""El FWI de CEMS posterior al cubo, al recorte diario del disco interno.

El canal FWI del modelo es el de CEMS (EWDS, `cems-fire-historical-v1`), el
mismo producto que trae el cubo. La ruta en vivo NO lo calcula con la meteo de
Open-Meteo: ese calculo arranca de FFMC 85 / DMC 6 / DC 15 con unos pocos dias
de historia, y en verano el DC real de España esta en cientos, asi que saldria
sistematicamente bajo frente a lo que vio el modelo (decision M7 del diseno).

Este guion baja el FWI mes a mes con `src/ingesta/fwi_ewds.py` -- la misma
cadena que la ingesta, no una paralela --, lo deja en la rejilla del cubo y
escribe un item por dia en el recorte, con fuente "CEMS".

UNIDADES: se escribe el indice tal cual lo remalla la cadena de la ingesta
(`fwinx`, adimensional, sin conversion), que es lo que construyo el canal FWI
del cubo; la API lo mete en el tensor sin tocarlo.

REJILLA: cada item se escribe sobre los ejes `y` y `x` de
`data/datacube_static.nc`, y antes de escribir se comprueba que lo que devuelve
la cadena esta exactamente sobre esos ejes: `recorte.leer_item` corta por
posicion y un item sobre otra rejilla desplazaria las celdas sin dar error.

REANUDABLE: un mes con todos sus dias ya escritos no se vuelve a pedir, y de un
mes a medias solo se escriben los dias que faltan. El crudo mensual (~0,2 MB)
se borra siempre al acabar el mes: si se quedara, la siguiente pasada daria por
bueno un mes que la fuente ha seguido completando. Un dia ya escrito no se
reemplaza: un dia del producto intermedio no se sustituye solo por el
consolidado cuando este llegue (hay que borrar el item para rehacerlo).

La clave del EWDS no se imprime nunca: los mensajes de error pasan por
`sin_secretos`.

No toca el disco externo: la red, `data/datacube_static.nc` y `local_dir()`.

Uso:
    python scripts/recorte_fwi.py                    # desde 2025-01 hasta hoy
    python scripts/recorte_fwi.py --desde 2026-10    # solo lo reciente
    python scripts/recorte_fwi.py --desde 2026-10 --tipo intermediate_dataset
"""
import argparse
import calendar
import datetime
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ingesta import fwi_ewds, recorte
from src.paths import local_dir

RUTA_ESTATICAS = Path(__file__).resolve().parents[1] / "data" / "datacube_static.nc"
PRIMER_MES = (2025, 1)     # el cubo acaba el 2024-12-31

FUENTES = {fwi_ewds.TIPO_CONSOLIDADO: "CEMS",
           fwi_ewds.TIPO_INTERMEDIO: "CEMS · intermedio"}


def sin_secretos(texto: str) -> str:
    """El texto sin la clave del EWDS, por si un error de la libreria la arrastra."""
    clave = os.getenv("EWDS_API_KEY")
    return texto.replace(clave, "***") if clave else texto


def meses_entre(desde: tuple[int, int], hasta: datetime.date) -> list[tuple[int, int]]:
    """Los (anyo, mes) desde `desde` hasta el mes de `hasta`, los dos incluidos."""
    anyo, mes = desde
    salida = []
    while (anyo, mes) <= (hasta.year, hasta.month):
        salida.append((anyo, mes))
        anyo, mes = (anyo + 1, 1) if mes == 12 else (anyo, mes + 1)
    return salida


def dias_que_faltan(almacen, anyo: int, mes: int, hasta: datetime.date) -> list[datetime.date]:
    """Dias del mes, hasta `hasta`, que todavia no tienen item de FWI."""
    ya = set(recorte.fechas_disponibles(almacen, "FWI"))
    ultimo = calendar.monthrange(anyo, mes)[1]
    dias = (datetime.date(anyo, mes, d) for d in range(1, ultimo + 1))
    return [d for d in dias if d <= hasta and d not in ya]


def _exigir_rejilla_del_cubo(fwi, estaticas) -> None:
    """Para si el FWI no esta EXACTAMENTE sobre los ejes del cubo."""
    for eje in ("y", "x"):
        esperado = np.asarray(estaticas[eje].values, dtype=np.float64)
        recibido = np.asarray(fwi[eje].values, dtype=np.float64)
        if esperado.shape != recibido.shape or not np.array_equal(esperado, recibido):
            raise ValueError(
                f"El FWI llega sobre otro eje {eje} que el del cubo "
                f"({recibido.shape} frente a {esperado.shape}). No se escribe: "
                "la API corta por posicion y desplazaria las celdas.")


def procesar_mes(anyo: int, mes: int, estaticas, almacen, crudos, cliente,
                 hasta: datetime.date, tipo: str = fwi_ewds.TIPO_CONSOLIDADO,
                 proveer=fwi_ewds.proveer_mes) -> list[datetime.date]:
    """Escribe los dias del mes que falten. Devuelve los que ha escrito."""
    faltan = set(dias_que_faltan(almacen, anyo, mes, hasta))
    if not faltan:
        return []

    crudos = Path(crudos)
    crudo = crudos / f"fwi_{anyo}{mes:02d}.nc"
    # Un crudo que sobrevive a un corte duro se daria por bueno en `descargar_mes`.
    crudo.unlink(missing_ok=True)
    try:
        fwi = proveer(anyo, mes, estaticas, cliente=cliente, destino=crudos,
                      dataset_type=tipo)["FWI"]
        _exigir_rejilla_del_cubo(fwi, estaticas)
        escritos = []
        for i, marca in enumerate(pd.DatetimeIndex(fwi["time"].values)):
            dia = marca.date()
            campo = np.asarray(fwi.values[i], dtype=np.float32)
            # Un dia que la fuente aun no tiene llega entero en NaN: escribirlo
            # lo daria por hecho, y la siguiente pasada ya no lo pediria.
            if dia not in faltan or not np.isfinite(campo).any():
                continue
            recorte.escribir_item(almacen, "FWI", dia, campo, estaticas.y.values,
                                  estaticas.x.values, FUENTES[tipo])
            escritos.append(dia)
        return escritos
    finally:
        crudo.unlink(missing_ok=True)


def _mes(texto: str) -> tuple[int, int]:
    anyo, mes = texto.split("-")
    return int(anyo), int(mes)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--desde", type=_mes, default=PRIMER_MES, metavar="AAAA-MM")
    ap.add_argument("--tipo", default=fwi_ewds.TIPO_CONSOLIDADO, choices=sorted(FUENTES))
    args = ap.parse_args()

    hoy = datetime.date.today()
    almacen = recorte.directorio_por_defecto()
    crudos = local_dir() / "crudos_fwi"
    cliente = fwi_ewds.cliente_ewds()

    with xr.open_dataset(RUTA_ESTATICAS) as estaticas:
        for anyo, mes in meses_entre(args.desde, hoy):
            try:
                escritos = procesar_mes(anyo, mes, estaticas, almacen, crudos,
                                        cliente, hoy, args.tipo)
            except Exception as exc:   # noqa: BLE001 -- el EWDS falla de muchas formas
                print(f"{anyo}-{mes:02d}: el EWDS no lo ha servido "
                      f"({sin_secretos(f'{type(exc).__name__}: {exc}')}).")
                print("  Se para aquí: los meses siguientes tampoco estarán. Si es un mes "
                      "reciente, el consolidado aún no lo cubre; se puede repetir desde "
                      f"este mes con --desde {anyo}-{mes:02d} --tipo intermediate_dataset.")
                return 2
            pendientes = dias_que_faltan(almacen, anyo, mes, hoy)
            print(f"{anyo}-{mes:02d}: {len(escritos)} días escritos"
                  + (f", faltan {len(pendientes)} (la fuente aún no los tiene)"
                     if pendientes else ""))

    fechas = recorte.fechas_disponibles(almacen, "FWI")
    if fechas:
        print(f"FWI en el recorte: {len(fechas)} días, del {fechas[0]} al {fechas[-1]}. "
              f"El recorte ocupa {recorte.tamanyo_total(almacen) / 1e6:.1f} MB.")
    else:
        print("El recorte no tiene ningún día de FWI.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
