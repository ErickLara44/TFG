#!/usr/bin/env python3
"""Construye el cubo 2025-2026 mes a mes, reanudable.

    ./.venv/bin/python scripts/construir_cubo.py --desde 2025-01 --hasta 2026-08

--via elige como se lee CLMS: "netcdf" baja los ficheros globales (~25 GB por
mes) y "cog" lee solo la ventana de Iberia por S3 (src/ingesta/cog.py). La
segunda es la que usa colab/cubo_2025_2026.ipynb.

--copia DIR guarda ademas cada mes terminado en DIR (en Colab, Drive) y da por
hechos los que ya esten alli.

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


def nombre_fichero_mes(anyo: int, mes: int, lst_coleccion: str,
                       ultimo_dia=None) -> str:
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

    Un mes A MEDIO CUBRIR lleva el ultimo dia en el nombre
    (`cubo_202609_hasta19.nc`), igual que los ficheros de descarga. Sin eso, la
    corrida siguiente -- con la fuente ya mas avanzada -- encuentra el mes
    corto, lo salta por existir y se queda con el hueco para siempre. Le pega
    justo al panel NRT de jul-sep 2026, que cae entero sobre meses parciales.
    """
    from src.ingesta.era5 import mes_completo

    sufijo = "" if lst_coleccion == "produccion" else f"_lst_{lst_coleccion}"
    if ultimo_dia is not None and not mes_completo(anyo, mes, ultimo_dia):
        from src.ingesta.era5 import dias_cubiertos
        sufijo += f"_hasta{dias_cubiertos(anyo, mes, ultimo_dia)[-1].day:02d}"
    return f"cubo_{anyo}{mes:02d}{sufijo}.nc"


def techo_efectivo(coberturas: dict):
    """Hasta que dia se puede construir, y QUIEN lo limita.

    El CLI cableaba "ERA5-Land es quien pone el techo temporal", citando la
    seccion 4 de la spec. Medido contra las APIs el 2026-09-28, es FALSO:

        ERA5-Land  2026-09-19       SWI        2026-09-15
        NDVI       2026-09-01       LST 3km    2026-09-21
        LAI        2026-09-01       LST 5km    2026-06-01 (parado)

    NDVI y LAI se paran dieciocho dias antes que ERA5-Land. Construir un mes
    con el techo de ERA5 pediria decenas que no existen, y `decadal_a_diario`
    -- que se niega a extrapolar, por disenyo -- abortaria la corrida.

    Devuelve tambien QUIEN manda porque es la diferencia entre "espera a que
    NDVI publique su decena" y "no se sabe por que se corto el mes".
    """
    techo = min(coberturas.values())
    return techo, [n for n, f in coberturas.items() if f == techo]


def fuentes_de_control(ruta_produccion, lst_control) -> dict:
    """Las 18 del mes de control: 17 del fichero de produccion, y el LST nuevo.

    El mes de control se diferencia del de produccion en UNA variable. Bajar
    las otras diecisiete otra vez son 86 GB de los 157 que cuestan los tres
    meses de control -- duplicados para cambiar solo el LST.

    Y reutilizarlas no es solo mas barato, es MAS CORRECTO: garantiza que
    produccion y control difieren exactamente en LST y en nada mas, asi que la
    desviacion que mide la puerta es atribuible al cambio de producto V2->V3 y
    no a dos descargas que cayeron en momentos distintos.
    """
    import xarray as xr

    from src.ingesta.cubo import VARIABLES_DINAMICAS

    with xr.open_dataset(ruta_produccion) as produccion:
        fuentes = {v: produccion[v].load() for v in VARIABLES_DINAMICAS}
    fuentes["LST"] = lst_control
    return fuentes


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


def liberar_area_de_paso(area, minimo_libre_gb=80.0, libres_gb=None,
                         _borrar=None) -> list:
    """Suelta crudos de CLMS, del mas viejo al mas nuevo, hasta que haya sitio.

    No se vacia el area al cerrar cada mes, aunque seria lo obvio: los meses se
    solapan. Cuando febrero termina, la corrida lleva ya horas bajando el LST
    de julio en el mismo directorio, y borrarlo todo son 8 GB que hay que
    volver a bajar para cambiar un fichero de sitio.

    Lo que de verdad limita es el disco: ~25 GB por mes contra 425 GB libres,
    asi que los seis meses de la puerta caben enteros. El vaciado se dispara
    por espacio, no por calendario, y empieza por lo mas antiguo: lo viejo es
    del mes que ya cerro, lo reciente es lo que la corrida esta usando.

    Devuelve los nombres borrados, para poder decirlo en el log.
    """
    import shutil

    area = Path(area)
    if libres_gb is None:
        def libres_gb(ruta):
            return shutil.disk_usage(ruta).free / 2**30
    if _borrar is None:
        def _borrar(ruta):
            ruta.unlink(missing_ok=True)

    borrados = []
    if not area.exists():
        return borrados
    # Del mas viejo al mas nuevo, y los .tmp primero: un temporal que sobrevive
    # a un corte no lo va a reutilizar nadie.
    candidatos = sorted(area.glob("*.nc.tmp"), key=lambda f: f.stat().st_mtime)
    candidatos += sorted(area.glob("*.nc"), key=lambda f: f.stat().st_mtime)
    for crudo in candidatos:
        if libres_gb(area) >= minimo_libre_gb:
            break
        _borrar(crudo)
        borrados.append(crudo.name)
    return borrados


def copiar_atomico(ruta, directorio) -> Path:
    """Copia con temporal y renombrado: un corte no deja un mes a medias en Drive."""
    import shutil

    directorio = Path(directorio)
    directorio.mkdir(parents=True, exist_ok=True)
    tmp = directorio / f"{Path(ruta).name}.parcial"
    shutil.copyfile(ruta, tmp)
    return tmp.replace(directorio / Path(ruta).name)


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
    ap.add_argument("--conservar-crudos", dest="conservar_crudos",
                    action="store_true",
                    help="no borra cada crudo de CLMS en cuanto se consume, "
                    "sino al cerrar el mes. Cuesta ~25 GB de disco mientras "
                    "dura el mes y a cambio un corte duro -- SIGKILL, el disco "
                    "desmontandose -- no obliga a volver a bajarlo todo.")
    ap.add_argument("--via", choices=["netcdf", "cog"], default="netcdf",
                    help="como se lee CLMS: ficheros globales o ventana por S3")
    ap.add_argument("--era5-diarias", dest="era5_diarias", choices=["cds", "horario"],
                    default=None,
                    help="de donde salen la temperatura y la presion diarias: "
                         "pedidas al CDS, que puede tener cola de horas, o calculadas "
                         "aqui del horario, que es la misma cuenta. Por defecto, "
                         "horario con --via cog y cds con --via netcdf")
    ap.add_argument("--swi", choices=["v4", "v3"], default="v4",
                    help="version de la humedad del suelo. v3 es la de IberFire "
                         "y acaba el 2025-07-15; v4 sigue viva, pero esta "
                         "recalibrada y en verano no cubre media Espanya")
    ap.add_argument("--copia", type=Path, default=None,
                    help="directorio donde copiar cada mes terminado")
    args = ap.parse_args()
    if args.via == "cog" and args.lst_coleccion == "control":
        ap.error("--via cog no tiene la coleccion de control de LST (5 km V2)")

    # Cada version de SWI a su carpeta: los meses se llaman igual, y `exists()`
    # daria por hecho en una lo que se construyo con la otra.
    destino = processed_dir() / ("cubo_nuevo" if args.swi == "v4" else "cubo_nuevo_swi3")
    destino.mkdir(parents=True, exist_ok=True)

    # La cobertura, ANTES de filtrar: el nombre de un mes parcial la lleva, asi
    # que sin ella `exists()` compara contra el nombre equivocado. Cuesta una
    # consulta por fuente, que es barato al lado de listar meses que no se
    # pueden construir.
    from src.ingesta.cdse import cobertura_real
    from src.ingesta.clms import (COLECCION_LAI, COLECCION_LST_CONTROL,
                                  COLECCION_LST_PRODUCCION, COLECCION_NDVI,
                                  COLECCION_SWI, COLECCION_SWI_V3,
                                  area_de_paso_por_defecto)
    from src.ingesta.era5 import cobertura_disponible

    coleccion_lst = {"produccion": COLECCION_LST_PRODUCCION,
                     "control": COLECCION_LST_CONTROL}[args.lst_coleccion]
    coleccion_swi = {"v4": COLECCION_SWI, "v3": COLECCION_SWI_V3}[args.swi]
    coberturas = {"ERA5-Land": cobertura_disponible()[1]}
    for etiqueta, coleccion in (("NDVI", COLECCION_NDVI), ("LAI", COLECCION_LAI),
                                ("SWI", coleccion_swi), ("LST", coleccion_lst)):
        coberturas[etiqueta] = cobertura_real(coleccion)[1]
    ultimo_dia, limitantes = techo_efectivo(coberturas)
    print("cobertura por fuente: "
          + ", ".join(f"{k} {v.isoformat()}" for k, v in coberturas.items()))
    print(f"techo efectivo: {ultimo_dia.isoformat()} (lo pone {', '.join(limitantes)})")

    pendientes = [
        (a, m) for a, m in meses(args.desde, args.hasta)
        if not any((d / nombre_fichero_mes(a, m, args.lst_coleccion, ultimo_dia)).exists()
                   for d in (destino, args.copia) if d is not None)]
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
    diarias = args.era5_diarias or ("horario" if args.via == "cog" else "cds")
    proveer_fwi = exigir_proveer_mes(fwi_ewds, "FWI de EWDS")
    if args.via == "cog":
        from src.ingesta import cog
        proveer_clms = cog.proveer_mes
    else:
        proveer_clms = exigir_proveer_mes(clms, "CLMS: NDVI, LAI, SWI_001, SWI_020, LST")

    # ~2,8 GB por variable y mes de margen; se comprueba ANTES de empezar a
    # escribir, no antes de listar: listar no toca el disco.
    require_free_space(15 if args.via == "cog" else 60, destino)

    import cdsapi
    import pandas as pd
    import xarray as xr

    from src.config import DATACUBE_PATH
    from src.ingesta.calendario import construir_is_holiday
    from src.ingesta.cubo import (
        contrato_de_variables_producidas, ensamblar_mes, escribir_mes_atomico,
    )
    from src.ingesta.era5 import dias_cubiertos
    from src.ingesta.rejilla import rejilla_destino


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
        dias = pd.DatetimeIndex(dias_cubiertos(a, m, ultimo_dia))
        if len(dias) < pd.Period(f"{a}-{m:02d}").days_in_month:
            print(f"   {a}-{m:02d} parcial: la fuente llega al "
                  f"{ultimo_dia.isoformat()}, se construyen "
                  f"{len(dias)} dias")
        print(f"   {a}-{m:02d} ...")

        # coleccion_lst es la coleccion CLMS real (no solo el nombre corto de la
        # CLI): proveer_mes la recibe lista para usar, sin traducir de nuevo.
        if args.lst_coleccion == "control":
            # El mes de control solo cambia el LST: las otras 17 se leen del
            # fichero de produccion en vez de volver a bajarlas. Ver
            # `fuentes_de_control`.
            ruta_produccion = destino / nombre_fichero_mes(
                a, m, "produccion", ultimo_dia)
            if not ruta_produccion.exists():
                raise SystemExit(
                    f"Falta {ruta_produccion}. El mes de control se construye "
                    "SOBRE el de produccion, que hay que hacer antes:\n"
                    f"  ./.venv/bin/python scripts/construir_cubo.py --desde "
                    f"{a}-{m:02d} --hasta {a}-{m:02d}")
            solo_lst = proveer_clms(a, m, estaticas, coleccion_lst=coleccion_lst,
                                    conservar_crudos=args.conservar_crudos,
                                    variables=("LST",))
            fuentes = fuentes_de_control(ruta_produccion, solo_lst["LST"])
        else:
            fuentes = {}
            # Con su cliente: sin el, `proveer_mes` solo sirve si el fichero ya
            # esta bajado. Son dos servidores distintos, el CDS y el EWDS.
            fuentes.update(proveer_era5(a, m, estaticas, cliente=cdsapi.Client(),
                                        ultimo_dia=ultimo_dia,
                                        diarias=diarias))
            fuentes.update(proveer_fwi(a, m, estaticas, cliente=fwi_ewds.cliente_ewds()))
            fuentes.update(proveer_clms(a, m, estaticas,
                                        coleccion_lst=coleccion_lst,
                                        coleccion_swi=coleccion_swi,
                                        conservar_crudos=args.conservar_crudos))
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
        ruta_mes = escribir_mes_atomico(
            ds, destino / nombre_fichero_mes(a, m, args.lst_coleccion, ultimo_dia))
        if args.copia is not None:
            copiar_atomico(ruta_mes, args.copia)
        if args.conservar_crudos:
            # DESPUES de escribir, nunca antes. Y por espacio, no por mes: ver
            # `liberar_area_de_paso`.
            sueltos = liberar_area_de_paso(area_de_paso_por_defecto())
            if sueltos:
                print(f"   area de paso: {len(sueltos)} crudos liberados por "
                      f"falta de espacio, del mas viejo al mas nuevo")
        print(f"   {a}-{m:02d} listo")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
