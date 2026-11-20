#!/usr/bin/env python3
"""El relleno y el proceso diario de CLMS: NDVI, LAI, SWI y LST al recorte.

Baja de CDSE lo que el recorte diario todavia no tiene, item a item, lo
recorta a Iberia, lo pasa a la rejilla del cubo y borra el crudo. Es UN guion
para las dos cosas que pide el diseno:

  - El RELLENO: todo lo publicado desde el 2025-01-01. ~64 ficheros de NDVI y
    otros tantos de LAI (2,3-2,9 GB cada uno), ~640 de SWI (11 MB) y ~15.000
    de LST horario (10 MB). Unos 500 GB de descarga, de uno en uno.
  - El PROCESO DIARIO: lo mismo con `--diario`, que solo mira lo publicado
    despues de lo que ya hay. Se lanza a mano o con un cron del sistema.

Se puede cortar en cualquier momento (red, portatil cerrado, Ctrl-C) y volver
a lanzar: un item ya guardado no se vuelve a pedir (el LST apunta cada hora en
un parcial) y un crudo a medias se borra y se baja de nuevo.

NECESITA `CDSE_USERNAME` y `CDSE_PASSWORD` en .env. El token de cliente
(`CDSE_CLIENT_ID`) vale para buscar en el catalogo pero la descarga lo rechaza
(401 DAT-ZIP-609, medido el 16-11-2026). Sin ellas, `--listar` funciona y dice
cuanto hay pendiente; sin `--listar`, el guion sale ANTES de buscar o escribir.

ORDEN Y TOPE. Se procesa SWI, NDVI, LAI y por ultimo LST, que es el 95 % de
los ficheros y lo primero que se cae si no da tiempo. El recorte tiene un tope
de 2 GB en el disco interno: el guion se para al alcanzarlo, y tambien si el
disco interno se queda sin sitio para el siguiente crudo. `--medir N` baja N
items de cada producto (N dias en LST) y proyecta el tamanyo final ANTES de
lanzar el relleno entero.

Un item que falla no tumba la pasada: se apunta, se sigue con el siguiente y
al final se dice cuantos fallaron y cuales. Los mensajes de fallo no llevan
usuario, contrasenya ni token.

Codigos de salida: 0 bien; 1 faltan credenciales o CDSE no da token; 2 algun
item o catalogo fallo; 3 el recorte alcanza o proyecta pasar el tope; 4 el
disco interno no tiene sitio para el siguiente crudo; 130 cortado con Ctrl-C.
Si hay varias causas, manda el codigo mas bajo de la lista anterior que
aplique (credenciales, luego fallos, luego tope, luego espacio).

Uso:
    python scripts/recorte_clms.py --listar
    python scripts/recorte_clms.py --medir 3
    python scripts/recorte_clms.py --productos SWI NDVI LAI
    python scripts/recorte_clms.py
    python scripts/recorte_clms.py --diario
"""
import argparse
import datetime
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ingesta import cdse, recorte
from src.ingesta import recorte_clms as C
from src.paths import local_dir

PRIMER_DIA = datetime.date(2025, 1, 1)     # el cubo acaba el 2024-12-31

VARIABLES_DE_ACCESO = ("CDSE_USERNAME", "CDSE_PASSWORD")


def inicio_de(producto: C.Producto, almacen, desde: datetime.date, diario: bool) -> datetime.date:
    """Desde que dia se le pregunta al catalogo por este producto.

    En el relleno, desde `desde`. En el proceso diario, desde el ultimo dia
    que ya se tiene: el catalogo de LST son 24 items por dia, y volver a
    listar 15.000 cada manyana para bajar 24 es gastar peticiones.
    """
    if not diario:
        return desde
    fechas = recorte.fechas_disponibles(almacen, producto.variables[0])
    posteriores = [f for f in fechas if f >= desde]
    return posteriores[-1] if posteriores else desde


def limite_de(producto: C.Producto, medir: int | None) -> int | None:
    """Cuantos items baja `--medir N` de este producto.

    N items, salvo en LST: ahi son N DIAS (24 items cada uno), porque un dia
    de LST no se convierte en fichero hasta que tiene todas sus horas, y sin
    ficheros no hay tamanyo que proyectar.
    """
    if medir is None:
        return None
    return medir * 24 if producto.horario else medir


def sin_secretos(texto: str) -> str:
    """El texto sin usuario, contrasenya ni cabeceras Bearer, aunque una libreria los vuelque."""
    for nombre in VARIABLES_DE_ACCESO:
        valor = os.environ.get(nombre)
        if valor:
            texto = texto.replace(valor, "***")
    return re.sub(r"(?i)bearer\s+\S+", "Bearer ***", texto)


def credenciales_que_faltan() -> list[str]:
    return [n for n in VARIABLES_DE_ACCESO if not os.environ.get(n)]


@dataclass
class Resultado:
    """Lo que dejo la pasada de un producto."""
    hechos: int = 0
    fallos: list = field(default_factory=list)   # [(id del item, motivo sin secretos)]
    parada: str | None = None                    # None, "tope" o "espacio"


def procesar_pasada(producto: C.Producto, items: list, rejilla, almacen, area_de_paso,
                    descargar, limite: int | None = None, tope_bytes: int = C.TOPE_BYTES,
                    gb_libres_necesarios: float = 0.0, avisar=print) -> Resultado:
    """Procesa los items pendientes del producto, de uno en uno.

    Es el bucle de `recorte_clms.procesar_producto` con tres diferencias que
    importan a una pasada de horas: un item que falla se apunta y se sigue; el
    espacio libre del disco interno se comprueba antes de CADA crudo; y se
    devuelve por que se paro. El crudo se borra siempre dentro de
    `procesar_item`, asi que no se acumula nada.
    """
    resultado = Resultado()
    for item in C.pendientes(producto, items, almacen):
        if limite is not None and resultado.hechos >= limite:
            break
        ocupado = recorte.tamanyo_total(almacen)
        if ocupado >= tope_bytes:
            avisar(f"{producto.nombre}: el recorte ocupa {ocupado / 1e9:.2f} GB y el tope "
                   f"son {tope_bytes / 1e9:.2f}. No se baja nada más.")
            resultado.parada = "tope"
            break
        Path(area_de_paso).mkdir(parents=True, exist_ok=True)
        libres = shutil.disk_usage(area_de_paso).free / 1e9
        if libres < gb_libres_necesarios:
            avisar(f"{producto.nombre}: quedan {libres:.1f} GB libres en el disco interno y "
                   f"el siguiente crudo necesita {gb_libres_necesarios:.1f}. Me paro antes de "
                   "llenarlo; libera espacio y vuelve a lanzar, seguirá donde iba.")
            resultado.parada = "espacio"
            break
        try:
            C.procesar_item(producto, item, rejilla, almacen, area_de_paso, descargar)
        except Exception as error:   # noqa: BLE001 -- un item no tumba la pasada
            motivo = sin_secretos(f"{type(error).__name__}: {error}")
            resultado.fallos.append((item["id"], motivo))
            avisar(f"{producto.nombre}: FALLO en {item['id']}: {motivo}")
            continue
        resultado.hechos += 1
    if producto.horario:
        C.cerrar_dias_completos(items, almacen, rejilla)
    return resultado


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--desde", type=datetime.date.fromisoformat, default=PRIMER_DIA,
                    metavar="AAAA-MM-DD")
    ap.add_argument("--productos", nargs="+", choices=C.ORDEN, default=list(C.ORDEN))
    ap.add_argument("--diario", action="store_true",
                    help="solo lo publicado después de lo que ya hay")
    ap.add_argument("--listar", action="store_true",
                    help="cuenta lo pendiente y sale; no descarga nada")
    ap.add_argument("--medir", type=int, metavar="N",
                    help="baja N ítems de cada producto (N días en LST), proyecta y sale")
    args = ap.parse_args(argv)

    # Sin credenciales se sale ANTES de buscar y de crear nada: descubrirlo
    # tras listar el catalogo seria un minuto perdido, y tras bajar, un fallo
    # por cada item.
    cache = None
    if not args.listar:
        faltan = credenciales_que_faltan()
        if faltan:
            print(f"Faltan {' y '.join(faltan)}. La descarga de CLMS necesita las dos variables, "
                  f"{VARIABLES_DE_ACCESO[0]} y {VARIABLES_DE_ACCESO[1]} (la cuenta de "
                  "dataspace.copernicus.eu), en el .env del proyecto. No se ha escrito nada.")
            return 1
        cache = cdse.TokenCache(cdse.token_cdse_usuario)
        try:
            cache.vigente()
        except RuntimeError as error:
            print(sin_secretos(str(error)), "No se ha escrito nada.")
            return 1

    hoy = datetime.date.today()
    almacen = recorte.directorio_por_defecto()
    paso = local_dir() / "crudos_clms"

    catalogo, fallos = {}, []
    for nombre in (n for n in C.ORDEN if n in args.productos):
        producto = C.PRODUCTOS[nombre]
        desde = inicio_de(producto, almacen, args.desde, args.diario)
        try:
            catalogo[nombre] = cdse.buscar_items(producto.coleccion, desde, hoy)
        except Exception as error:   # noqa: BLE001 -- un catalogo caido no tumba a los demas
            motivo = sin_secretos(f"{type(error).__name__}: {error}")
            fallos.append((f"catálogo {nombre}", motivo))
            print(f"{nombre}: FALLO al listar el catálogo: {motivo}")
            continue
        faltan = C.pendientes(producto, catalogo[nombre], almacen)
        megas = sum((i.get("bytes") or 0) for i in faltan) / 1e6
        ultimo = max((i["fecha"] for i in catalogo[nombre]), default=None)
        print(f"{nombre}: {len(catalogo[nombre])} ítems desde {desde} (último: {ultimo}), "
              f"{len(faltan)} pendientes, {megas:,.0f} MB por bajar")
    if args.listar:
        return 2 if fallos else 0

    paradas = set()
    try:
        rejilla = C.Rejilla.del_cubo(C.RUTA_ESTATICAS)
        for nombre, items in catalogo.items():
            producto = C.PRODUCTOS[nombre]

            def descargar(item, destino):
                return cdse.descargar_item(item, destino, cache)

            r = procesar_pasada(producto, items, rejilla, almacen, paso, descargar,
                                limite=limite_de(producto, args.medir),
                                gb_libres_necesarios=C.ESPACIO_PARA_BAJAR_GB[nombre])
            fallos += r.fallos
            if r.parada:
                paradas.add(r.parada)
            print(f"{nombre}: {r.hechos} ítems bajados, {len(r.fallos)} fallidos")
    except KeyboardInterrupt:
        print("Cortado con Ctrl-C. Lo ya guardado se queda; al volver a lanzar sigue donde iba.")
        return 130

    esperadas = {}
    for nombre, items in catalogo.items():
        for variable in C.PRODUCTOS[nombre].variables:
            # Lo del catalogo y lo que ya habia (el proceso diario solo lista lo nuevo).
            esperadas[variable] = len({i["fecha"] for i in items}
                                      | {f for f in recorte.fechas_disponibles(almacen, variable)
                                         if f >= PRIMER_DIA})
    ocupado = recorte.tamanyo_total(almacen)
    previsto = C.proyeccion(almacen, esperadas)
    sin_medir = [v for v in esperadas if not recorte.fechas_disponibles(almacen, v)]
    if sin_medir:
        print(f"OJO: aún no hay ningún fichero de {', '.join(sin_medir)}; "
              "la proyección no los cuenta y se queda corta.")
    print(f"El recorte ocupa {ocupado / 1e9:.2f} GB. Proyección con todo lo listado: "
          f"{previsto / 1e9:.2f} GB (tope: {C.TOPE_BYTES / 1e9:.1f} GB).")

    if fallos:
        print(f"FALLARON {len(fallos)}:")
        for quien, motivo in fallos:
            print(f"  {quien}: {motivo}")
        print("Vuelve a lanzar: solo se repite lo que falló.")
    if fallos:
        return 2
    if previsto > C.TOPE_BYTES or "tope" in paradas:
        print("NO CABE. Quita LST (--productos SWI NDVI LAI): la API usará su último "
              "dato publicado y lo dirá en la procedencia.")
        return 3
    if "espacio" in paradas:
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
