#!/usr/bin/env python3
"""Construye el cubo 2025-2026 mes a mes, reanudable.

ESTE CLI TODAVIA NO PUEDE CORRER. Le falta `proveer_mes` en los tres modulos de
ingesta -- src/ingesta/era5.py, src/ingesta/fwi_ewds.py y src/ingesta/clms.py --
que es la pieza que descarga, remalla y devuelve {nombre: DataArray(time, y, x)}
para un mes. Esta sin escribir a proposito: necesita una cuenta de CDSE y una
via de descarga de CLMS que todavia no estan resueltas (spec 2026-09-25,
seccion 3.1 y Task 0 del plan). Hasta entonces, la linea de uso de abajo se
para nada mas empezar, con un NotImplementedError que nombra la pieza que
falta. Lo que si funciona hoy es --solo-listar, que no toca ninguna fuente.

    ./.venv/bin/python scripts/construir_cubo.py --desde 2025-01 --hasta 2026-09

Un fichero por mes en <PROCESSED_DIR>/cubo_nuevo/. Reanudable: salta los meses
que ya existen, igual que scripts/download_firms.py.

NO SE LANZAN DOS A LA VEZ contra el mismo PROCESSED_DIR. La escritura del .nc
mensual si es segura entre procesos (el temporal lleva el pid), pero la cache
de descargas no: `src/ingesta/descarga.py` usa un temporal de nombre
determinista, asi que dos procesos que pidan el mismo mes se pisan el `.tmp` y
pueden promover al destino un fichero a medias. Con --lst-coleccion es facil
caer en la tentacion de lanzar produccion en una terminal y control en otra:
hay que hacerlo en serie.

Un mes que se construya mientras la fuente solo lo cubre a medias se escribe
con el nombre de siempre (cubo_AAAAMM.nc) y las corridas posteriores lo saltan
por existir, aunque la fuente ya haya avanzado. Los ficheros de descarga si
llevan el ultimo dia en el nombre (ver `era5.descargar_mes`); el del cubo no.
Si se construye el mes del borde de cobertura, hay que borrarlo a mano para
rehacerlo.

--lst-coleccion elige la coleccion CLMS de LST: "produccion" (3 km V3, por
defecto, la que va al cubo final) o "control" (5 km V2, la que uso el autor
del cubo original -- solo para reconstruir los meses de control que consume
scripts/validar_puerta_2024.py). El nombre del fichero de salida cambia con
la eleccion para que los dos builds del mismo mes no se pisen.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paths import processed_dir, require_free_space


def nombre_fichero_mes(anyo: int, mes: int, lst_coleccion: str) -> str:
    """Nombre del .nc de un mes, distinto por coleccion de LST.

    "produccion" mantiene el nombre historico (cubo_AAAAMM.nc) para no romper a
    quien lo lee por ese patron, que es UNICAMENTE
    scripts/validar_puerta_2024.py. `scripts/precompute_data.py` no lee este
    patron -- abre `config.DATACUBE_PATH`, un fichero unico --, asi que la
    version anterior de esta docstring inventaba una restriccion que un futuro
    implementador se habria creido. El cubo final de 2025-2026 se ensambla
    aparte (segundo plan) y es el que se apunta con DATACUBE_PATH.

    "control" anyade un sufijo: es un build aparte del mismo mes, con la
    coleccion vieja de LST (COLECCION_LST_CONTROL en src/ingesta/clms.py), que
    solo existe para alimentar el criterio de la puerta.
    """
    sufijo = "" if lst_coleccion == "produccion" else f"_lst_{lst_coleccion}"
    return f"cubo_{anyo}{mes:02d}{sufijo}.nc"


def exigir_proveer_mes(modulo, fuente: str):
    """`modulo.proveer_mes`, o un error que dice que pieza falta y por que.

    Sin esto, `from src.ingesta.era5 import proveer_mes` da un ImportError
    pelado: el lector no puede distinguir "esta a medio escribir" de "se ha
    roto un import". La pieza esta sin escribir a proposito.
    """
    proveer = getattr(modulo, "proveer_mes", None)
    if proveer is None:
        raise NotImplementedError(
            f"Falta proveer_mes en {getattr(modulo, '__name__', modulo)} "
            f"({fuente}): es la funcion que descarga, remalla y devuelve "
            "{nombre: DataArray(time, y, x)} de un mes, y todavia no esta "
            "escrita. No es un import roto: hace falta una cuenta de CDSE y "
            "la via de descarga de CLMS (spec 2026-09-25 seccion 3.1, Task 0 "
            "del plan). Hasta entonces este CLI no puede construir ningun mes."
        )
    return proveer


def meses(desde: str, hasta: str):
    a0, m0 = (int(p) for p in desde.split("-"))
    a1, m1 = (int(p) for p in hasta.split("-"))
    a, m = a0, m0
    while (a, m) <= (a1, m1):
        yield a, m
        a, m = (a + 1, 1) if m == 12 else (a, m + 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--desde", required=True, help="AAAA-MM")
    ap.add_argument("--hasta", required=True, help="AAAA-MM")
    ap.add_argument("--solo-listar", dest="solo_listar", action="store_true",
                    help="enumera los meses pendientes y sale, sin descargar nada")
    ap.add_argument("--lst-coleccion", dest="lst_coleccion",
                    choices=["produccion", "control"], default="produccion",
                    help="coleccion CLMS de LST a ingerir: 'produccion' (3 km V3, "
                    "por defecto) o 'control' (5 km V2, para la puerta de "
                    "validacion). Cambia el nombre del fichero de salida.")
    args = ap.parse_args()

    destino = processed_dir() / "cubo_nuevo"
    destino.mkdir(parents=True, exist_ok=True)

    pendientes = [(a, m) for a, m in meses(args.desde, args.hasta)
                  if not (destino / nombre_fichero_mes(a, m, args.lst_coleccion)).exists()]
    print(f"{len(pendientes)} meses pendientes, destino {destino}, "
          f"coleccion LST: {args.lst_coleccion}")
    if args.solo_listar:
        for a, m in pendientes:
            print(f"   {a}-{m:02d}")
        return 0

    from src.ingesta import clms, era5, fwi_ewds

    # Lo primero, antes incluso de mirar el disco: si falta alguna de las tres
    # piezas de descarga, esta corrida no puede producir nada y hay que decirlo
    # ya, no despues de una comprobacion de espacio que quiza tambien falle.
    proveer_era5 = exigir_proveer_mes(era5, "ERA5-Land, las 11 meteorologicas")
    proveer_fwi = exigir_proveer_mes(fwi_ewds, "FWI de EWDS")
    proveer_clms = exigir_proveer_mes(clms, "CLMS: NDVI, LAI, SWI_001, SWI_020, LST")

    # ~2,8 GB por variable y mes de margen; se comprueba ANTES de empezar a
    # escribir, no antes de listar: listar no toca el disco.
    require_free_space(60, destino)

    import pandas as pd
    import xarray as xr

    from src.config import DATACUBE_PATH
    from src.ingesta.calendario import construir_is_holiday
    from src.ingesta.clms import COLECCION_LST_CONTROL, COLECCION_LST_PRODUCCION
    from src.ingesta.cubo import (
        contrato_de_variables_producidas, ensamblar_mes, escribir_mes_atomico,
    )
    from src.ingesta.era5 import cobertura_disponible, dias_cubiertos
    from src.ingesta.rejilla import rejilla_destino

    coleccion_lst = {"produccion": COLECCION_LST_PRODUCCION,
                     "control": COLECCION_LST_CONTROL}[args.lst_coleccion]

    # ERA5-Land es quien pone el techo temporal (spec, seccion 4), y se le
    # pregunta al catalogo en vez de cablearlo: avanza cada dia. De aqui sale la
    # lista de dias que se le exige a ensamblar_mes, que para el mes del borde
    # de cobertura es la lista corta y no el mes entero.
    _, ultimo_dia_de_la_fuente = cobertura_disponible()

    estaticas = xr.open_dataset(processed_dir() / "datacube_static.nc")
    y_destino, x_destino = rejilla_destino(estaticas)
    comunidades = estaticas["AutonomousCommunities"].values
    if "is_spain" not in estaticas:
        raise KeyError(
            "datacube_static.nc no tiene is_spain: sin el no se puede medir si "
            "una variable llega vacia dentro del dominio, que es la "
            "comprobacion que impide escribir un canal muerto")
    # `> 0.5` y no `.astype(bool)`: es la convencion del resto del proyecto
    # (src/firms.py, compute_ignition_stats.py, precompute_data.py...), y con
    # una mascara fraccionaria las dos cosas no miden el mismo dominio.
    mascara_espana = estaticas["is_spain"].values > 0.5
    referencia = xr.open_dataset(DATACUBE_PATH)

    for a, m in pendientes:
        dias = pd.DatetimeIndex(dias_cubiertos(a, m, ultimo_dia_de_la_fuente))
        if len(dias) < pd.Period(f"{a}-{m:02d}").days_in_month:
            print(f"   {a}-{m:02d} parcial: la fuente llega al "
                  f"{ultimo_dia_de_la_fuente.isoformat()}, se construyen "
                  f"{len(dias)} dias")
        print(f"   {a}-{m:02d} ...")

        fuentes = {}
        fuentes.update(proveer_era5(a, m, estaticas))
        fuentes.update(proveer_fwi(a, m, estaticas))
        # coleccion_lst es la coleccion CLMS real (no solo el nombre corto de la CLI): el
        # dia que proveer_mes exista, la recibe lista para usar, sin traducir de nuevo.
        fuentes.update(proveer_clms(a, m, estaticas, coleccion_lst=coleccion_lst))
        fuentes["is_holiday"] = xr.DataArray(
            construir_is_holiday(dias, comunidades),
            coords={"time": dias, "y": y_destino, "x": x_destino},
            dims=("time", "y", "x"))

        ds = ensamblar_mes(fuentes, dias, mascara_espana)
        problemas = contrato_de_variables_producidas(ds, referencia)
        if problemas:
            raise RuntimeError(
                f"{a}-{m:02d}: no se escribe, no coincide con el cubo de "
                "referencia:\n  " + "\n  ".join(problemas))
        escribir_mes_atomico(ds, destino / nombre_fichero_mes(a, m, args.lst_coleccion))
        print(f"   {a}-{m:02d} listo")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
