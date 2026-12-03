#!/usr/bin/env python3
"""Copia al disco interno lo poco que la API necesita para funcionar sin el externo.

La ruta en vivo (fechas posteriores al cubo) no puede depender del disco
externo: se desconecta cuando va cargado, otras sesiones entrenan sobre el, y
en la defensa no va a estar. Este guion se lanza UNA vez, con el disco
conectado, y deja en `local_dir()` (data/local por defecto):

  1. `ignition_stats.json`, byte a byte;
  2. los TRES ultimos dias del cubo (29, 30 y 31-12-2024) de las cinco
     variables de satelite y del FWI, cada uno como su propio item del recorte
     diario con fuente "IberFire". Es el respaldo de la decision U2: cuando no
     hay dato mas nuevo se usa ese, y la interfaz dice de que fecha es. Tres y
     no uno porque la ventana de entrada es de tres dias: la primera fecha en
     vivo (2-1-2025) pide los dias 30-12, 31-12 y 1-1, y para el 30-12 tiene
     que haber un item en o antes de ese dia.

Y comprueba que `data/datacube_static.nc`, que ya esta en el repo, es de
verdad una copia de las estaticas del cubo. No las vuelve a exportar.

CUANTO LEE DEL DISCO
--------------------
Las dinamicas del cubo estan troceadas en bloques de (521, 77, 99). Los tres
ultimos dias caen en el mismo tramo temporal, el ultimo, asi que se leen de
una sola vez por bloque espacial: tocan los 144 bloques de ese tramo y hay que
descomprimirlos enteros, unos 85 MB comprimidos por variable, medio giga para
las seis. Es lo mismo que costaria un solo dia. Es una lectura unica y
pequenya, pero no gratis: se lanza con el disco libre.

Se lee bloque a bloque, siguiendo el troceado, y cada item se escribe de forma
atomica en cuanto esta leido. Si el disco se cae a mitad, se vuelve a lanzar y
los items ya copiados no se releen ni se reescriben.

Uso:
    python scripts/copia_local_api.py
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config
from src.features import IGNITION_FEATURES, REGISTRY, RETARDO_VEGETACION, Kind, retardo_dias
from src.ingesta import recorte
from src.paths import local_dir, processed_dir

NOMBRE_DE_ESTADISTICAS = "ignition_stats.json"
RUTA_ESTATICAS = Path(__file__).resolve().parents[1] / "data" / "datacube_static.nc"

# Dias del final del cubo que se copian: la ventana de entrada del modelo.
DIAS_A_COPIAR = 3


def dias_a_copiar(variable: str) -> int:
    """Cuantos dias del final del cubo hacen falta de `variable`.

    La ventana, mas el retardo con que el modelo la lee. NDVI y LAI se leen 20
    dias antes (src.features.RETARDO_VEGETACION): en las tres primeras semanas
    en vivo esos dias caen DENTRO del cubo, y sin copiarlos la consulta fallaba
    con «No hay ningun dato de NDVI en o antes del...».
    """
    return DIAS_A_COPIAR + retardo_dias(variable, RETARDO_VEGETACION)

# Lo que la ruta en vivo lee de las estaticas: los 14 canales estaticos del
# modelo, la mascara de España y las comunidades (para calcular is_holiday).
ESTATICAS_QUE_SE_USAN = tuple(
    v for v in IGNITION_FEATURES if REGISTRY[v].kind is Kind.STATIC
) + ("is_spain", "AutonomousCommunities")

# Troceado de las dinamicas de IberFire.nc, por si el fichero no lo declara.
TROCEADO_POR_DEFECTO = (77, 99)


def copiar_estadisticas(origen: Path, destino: Path) -> bool:
    """Copia `ignition_stats.json`. Devuelve False si ya estaba identico."""
    origen, destino = Path(origen), Path(destino)
    if not origen.exists():
        raise FileNotFoundError(
            f"No está {origen}. Sin las estadísticas del entrenamiento no hay "
            "nada que copiar: genera primero con scripts/compute_ignition_stats.py."
        )
    if destino.exists() and destino.read_bytes() == origen.read_bytes():
        return False
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporal = destino.with_name(destino.name + ".tmp")
    shutil.copyfile(origen, temporal)
    temporal.replace(destino)
    return True


def _bloques(n_y: int, n_x: int, alto: int, ancho: int):
    """Ventanas (y0, y1, x0, x1) que cubren la rejilla siguiendo el troceado."""
    for y0 in range(0, n_y, alto):
        for x0 in range(0, n_x, ancho):
            yield y0, min(y0 + alto, n_y), x0, min(x0 + ancho, n_x)


def _troceado_espacial(variable: xr.DataArray) -> tuple[int, int]:
    trozos = variable.encoding.get("chunksizes")
    if trozos and len(trozos) == 3:
        return int(trozos[1]), int(trozos[2])
    return TROCEADO_POR_DEFECTO


def leer_ultimos_dias(ds: xr.Dataset, variable: str, indices) -> np.ndarray:
    """Los campos (len(indices), y, x) de esos indices de tiempo, bloque a bloque.

    El eje temporal se pide con UN slice contiguo, el minimo que cubre los
    indices, y despues se escogen los dias: una lista de indices contra el
    NetCDF se resuelve con una lectura por elemento y descomprimiria cada
    bloque hasta tres veces. Con el slice, si caen en el mismo tramo temporal
    del troceado, cada bloque espacial se descomprime una sola vez.
    """
    da = ds[variable]
    n = ds.sizes["time"]
    absolutos = [i % n for i in indices]
    primero, ultimo = min(absolutos), max(absolutos)
    elegidos = [i - primero for i in absolutos]
    campos = np.empty((len(indices), ds.sizes["y"], ds.sizes["x"]), dtype=np.float32)
    alto, ancho = _troceado_espacial(da)
    for y0, y1, x0, x1 in _bloques(ds.sizes["y"], ds.sizes["x"], alto, ancho):
        tramo = da.isel(time=slice(primero, ultimo + 1),
                        y=slice(y0, y1), x=slice(x0, x1)).values
        campos[:, y0:y1, x0:x1] = tramo[elegidos]
    return campos


def _item_legible(almacen: Path, variable: str, fecha: str, avisar) -> bool:
    if not recorte.ruta_item(almacen, variable, fecha).exists():
        return False
    try:
        recorte.leer_item(almacen, variable, fecha)
        return True
    except Exception:   # noqa: BLE001 -- un item ilegible se rehace
        avisar(f"  {variable} {fecha}: el item que habia no se lee; se rehace")
        return False


def copiar_ultimos_dias(ds: xr.Dataset, almacen: Path, variables=recorte.VARIABLES,
                        avisar=print) -> list[tuple[str, str]]:
    """Escribe los ultimos dias del cubo en el recorte: los de `dias_a_copiar`.

    Devuelve las parejas (variable, fecha) que ha copiado. Reanudable por
    item: el que ya esta legible no se lee del disco externo ni se reescribe.
    """
    n = ds.sizes["time"]
    copiadas = []
    for variable in variables:
        dias = min(dias_a_copiar(variable), n)
        indices = list(range(n - dias, n))
        fechas = [str(ds.time.values[i])[:10] for i in indices]
        faltan = [(i, f) for i, f in zip(indices, fechas)
                  if not _item_legible(almacen, variable, f, avisar)]
        if not faltan:
            avisar(f"  {variable}: ya estaban los {dias} días")
            continue
        campos = leer_ultimos_dias(ds, variable, [i - n for i, _ in faltan])
        for campo, (_, fecha) in zip(campos, faltan):
            ruta = recorte.escribir_item(almacen, variable, fecha, campo,
                                         ds.y.values, ds.x.values, recorte.FUENTE_CUBO)
            avisar(f"  {variable} {fecha}: {ruta.stat().st_size / 1e6:.2f} MB")
            copiadas.append((variable, fecha))
    return copiadas


def comprobar_estaticas(ds: xr.Dataset, estaticas: xr.Dataset,
                        variables=ESTATICAS_QUE_SE_USAN) -> list[str]:
    """Lo que NO coincide entre el cubo y `datacube_static.nc`. Vacio si todo va bien."""
    diferencias = []
    for eje in ("x", "y"):
        if not np.array_equal(ds[eje].values, estaticas[eje].values):
            diferencias.append(f"eje {eje}")
    fin_cubo = str(ds.time.values[-1])[:10]
    if str(estaticas.attrs.get("end_date", ""))[:10] != fin_cubo:
        diferencias.append(
            f"end_date ({estaticas.attrs.get('end_date')!r} frente a {fin_cubo})")
    for variable in variables:
        if variable not in estaticas.data_vars:
            diferencias.append(f"{variable} (falta en las estaticas)")
        elif not np.array_equal(ds[variable].values, estaticas[variable].values,
                                equal_nan=True):
            diferencias.append(variable)
    return diferencias


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datacube", default=config.DATACUBE_PATH)
    args = ap.parse_args()

    if not Path(args.datacube).exists():
        print(f"No está el datacubo en {args.datacube}. ¿El disco externo está conectado?")
        return 1

    print("1/3 estadísticas de normalización")
    destino = local_dir() / NOMBRE_DE_ESTADISTICAS
    nueva = copiar_estadisticas(processed_dir() / NOMBRE_DE_ESTADISTICAS, destino)
    print(f"  {'copiadas a' if nueva else 'ya estaban en'} {destino}")

    with xr.open_dataset(args.datacube) as ds:
        mas = max(dias_a_copiar(v) for v in recorte.VARIABLES)
        print(f"2/3 últimos días del cubo, hasta el {str(ds.time.values[-1])[:10]}: "
              f"{DIAS_A_COPIAR} de cada variable y {mas} de NDVI y LAI, que el "
              f"modelo lee con retardo -> {recorte.directorio_por_defecto()}")
        copiar_ultimos_dias(ds, recorte.directorio_por_defecto())

        print(f"3/3 {RUTA_ESTATICAS.name} frente al cubo")
        with xr.open_dataset(RUTA_ESTATICAS) as estaticas:
            diferencias = comprobar_estaticas(ds, estaticas)

    if diferencias:
        print("  NO COINCIDEN: " + ", ".join(diferencias))
        print("  data/datacube_static.nc no es una copia de las estáticas de este "
              "cubo. La ruta en vivo las usaría distintas de las que vio el modelo: "
              "no se puede dar por buena hasta entender por qué.")
        return 1
    print(f"  coinciden las {len(ESTATICAS_QUE_SE_USAN)} variables, los ejes y end_date")
    print(f"Listo. El recorte ocupa {recorte.tamanyo_total(recorte.directorio_por_defecto()) / 1e6:.1f} MB.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
