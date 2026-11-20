"""Los productos de CLMS al recorte diario, item a item.

Es la parte CLMS de la ingesta 2025-2026 (`src/ingesta/clms.py::proveer_mes`)
partida por ITEM en vez de por mes: el mismo recorte a Iberia, el mismo
remallado (media para NDVI y LAI; interpolacion con respaldo para SWI y LST) y
la misma media diaria de LST. No hay una segunda cadena: las funciones que
tocan el dato se importan de `clms.py` y de `rejilla.py`.

Lo que cambia es donde acaba y cuando se puede cortar:

  - Cada item se guarda en cuanto esta recortado, y un item ya guardado no se
    vuelve a pedir. El relleno desde 2025-01-01 son ~500 GB de descarga y
    horas de portatil: tiene que poder cortarse en cualquier punto.
  - NDVI y LAI se guardan por DECENA, no expandidos a diario. La expansion
    (`decadal_a_diario`) la hace quien lo necesite, a partir de las decenas.
  - SWI y LST se guardan SIN `rellenar_temporal`. Ese relleno mira a los dos
    lados y solo se puede hacer con el mes cerrado; quien lea el recorte
    rellena como le toque (la API, solo hacia atras: `recorte.leer_con_relleno`).

PATRON OBLIGATORIO, fichero a fichero: descargar -> recortar -> guardar ->
BORRAR el crudo. Nunca dos crudos a la vez. Un NDVI global son 2,75 GiB y el
disco interno tiene entre 4 y 13 GB libres.
"""
from __future__ import annotations

import calendar
import datetime
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src import grid
from src.ingesta import recorte
from src.ingesta.cdse import ErrorDeToken
from src.ingesta.clms import (COLECCION_LAI, COLECCION_LST_PRODUCCION,
                              COLECCION_NDVI, COLECCION_SWI, _ejes,
                              _recortar_a_iberia, _variable)

FUENTE = "CLMS"

RUTA_ESTATICAS = Path(__file__).resolve().parents[2] / "data" / "datacube_static.nc"

# UNIDADES. Cada variable se escribe en las unidades del canal del cubo, que
# son las de `src/features.py`: LST en kelvin, SWI en tanto por ciento, NDVI
# en indice (-1..1) y LAI en m2/m2. No se convierte nada aqui: `xr.open_dataset`
# deshace solo el empaquetado del producto (`scale_factor`, `add_offset`,
# `_FillValue`), igual que en `proveer_mes`. Lo que si se hace es PARAR si lo
# que sale no esta en esas unidades -- un fichero sin sus atributos de escala
# llegaria con enteros empaquetados -- porque ese error viaja entero hasta el
# modelo sin que nada se queje.
# COBERTURA. Fraccion minima de celdas finitas, medida DENTRO de `is_spain`, que
# se le exige a un campo antes de escribirlo. `remallar_media` deja NaN sin
# avisar y contaba con que `ensamblar_mes` lo comprobara; esta cadena no pasa
# por `ensamblar_mes`, asi que lo repone aqui, con su misma fraccion
# (`cubo.FRACCION_FINITA_MINIMA`, 0,50). Un item vacio no es solo inutil: tapa
# la decena buena anterior, porque NDVI y LAI no se rellenan al leer.
# EXCEPCION, SWI: un SWI diario cubre por diseno el 46-73 % de las celdas (el
# satelite pasa por franjas; por eso se rellena al leer), asi que 0,50 rechazaria
# un dia normal. Se le pone la mitad: 0,25 caza el canal muerto, no el hueco de
# pasada. Es la unica cifra de esta cadena que no sale de la ingesta.
COBERTURA_MINIMA_SWI = 0.25


def _cobertura_minima(variable: str) -> float:
    from src.ingesta.cubo import FRACCION_FINITA_MINIMA

    return COBERTURA_MINIMA_SWI if variable.startswith("SWI") else FRACCION_FINITA_MINIMA


RANGO_FISICO = {"NDVI": (-1.0, 1.0), "LAI": (0.0, 8.0),
                "SWI_001": (0.0, 100.0), "SWI_020": (0.0, 100.0),
                "LST": (170.0, 350.0)}

# Tope del recorte en el disco interno (diseno del 20-11-2026).
TOPE_BYTES = 2_000_000_000

# GB libres que se exigen antes de bajar un crudo: lo que ocupa, mas margen.
ESPACIO_PARA_BAJAR_GB = {"NDVI": 4.0, "LAI": 4.0, "SWI": 0.5, "LST": 0.5}


@dataclass(frozen=True)
class Producto:
    nombre: str
    coleccion: str
    variables: tuple
    por_media: bool        # True: 300 m -> 1 km promediando. False: interpolacion.
    horario: bool = False  # True: 24 items por dia que se promedian (LST).
    decadal: bool = False  # True: un item cada 10 dias (NDVI y LAI).


PRODUCTOS = {
    "SWI": Producto("SWI", COLECCION_SWI, ("SWI_001", "SWI_020"), por_media=False),
    "NDVI": Producto("NDVI", COLECCION_NDVI, ("NDVI",), por_media=True, decadal=True),
    "LAI": Producto("LAI", COLECCION_LAI, ("LAI",), por_media=True, decadal=True),
    "LST": Producto("LST", COLECCION_LST_PRODUCCION, ("LST",), por_media=False, horario=True),
}

# LST va el ultimo a proposito: son ~15.000 de los ~15.800 ficheros, y es lo
# primero que se cae si no hay tiempo o no cabe (orden del diseno).
ORDEN = ("SWI", "NDVI", "LAI", "LST")


class RejillaNoContrastada(ValueError):
    """Se intenta escribir en el almacen real con una rejilla sin contrastar con el cubo."""


class Rejilla:
    """La rejilla de destino, con su malla lat/lon calculada UNA vez (1,7 s en la real)."""

    def __init__(self, estaticas):
        from src.ingesta.rejilla import malla_latlon_destino

        self.estaticas = estaticas
        self.y = np.asarray(estaticas.y.values, dtype=np.float64)
        self.x = np.asarray(estaticas.x.values, dtype=np.float64)
        if self.y.ndim != 1 or self.x.ndim != 1 or len(self.y) < 2 or len(self.x) < 2:
            raise ValueError("La rejilla necesita ejes y y x de una dimension y 2 celdas o mas.")
        # `recorte.leer_item` corta por posicion y no mira coordenadas: unos ejes
        # que no sean los del cubo (en convencion de centro, de un recorte, de
        # otra version) escribirian el campo corrido sin ningun error. Los
        # ejes del cubo son borde oeste / borde norte y celdas de 1 km.
        esperado_x = grid.ORIGEN_X + grid.RES * np.arange(len(self.x))
        esperado_y = grid.ORIGEN_Y - grid.RES * np.arange(len(self.y))
        for eje, recibido, esperado, origen in (("x", self.x, esperado_x, grid.ORIGEN_X),
                                                ("y", self.y, esperado_y, grid.ORIGEN_Y)):
            if not np.allclose(recibido, esperado, rtol=0, atol=1e-3):
                raise ValueError(
                    f"El eje {eje} no es el del cubo: tiene que empezar en el borde "
                    f"{origen!r} y avanzar {grid.RES:g} m por celda, y empieza en "
                    f"{recibido[0]!r} con paso {recibido[1] - recibido[0]!r}. No se escribe "
                    "sobre una rejilla que no es la de IberFire.")
        self.contrastada_con_el_cubo = False
        mascara = estaticas["is_spain"] if "is_spain" in estaticas.data_vars else None
        # Sin `is_spain` (una rejilla sintetica) la cobertura se mide en toda la rejilla.
        self.mascara_espana = (np.asarray(mascara.values) == 1) if mascara is not None else None
        self.lat, self.lon = malla_latlon_destino(estaticas)

    def contrastar_con_el_cubo(self, ruta=RUTA_ESTATICAS):
        """Exige que esta rejilla sea, valor a valor, la de `data/datacube_static.nc`.

        Es lo que habilita escribir en el almacen real (`procesar_item`). Para
        con un error que dice que no casa: la forma o el eje.
        """
        import xarray as xr

        with xr.open_dataset(ruta) as cubo:
            y = np.asarray(cubo.y.values, dtype=np.float64)
            x = np.asarray(cubo.x.values, dtype=np.float64)
        if (len(y), len(x)) != (grid.FILAS, grid.COLUMNAS):
            raise ValueError(f"{ruta} tiene forma ({len(y)}, {len(x)}) y la rejilla del "
                             f"cubo es ({grid.FILAS}, {grid.COLUMNAS}).")
        if (len(self.y), len(self.x)) != (len(y), len(x)):
            raise ValueError(
                f"La rejilla tiene forma ({len(self.y)}, {len(self.x)}) y la del cubo es "
                f"({len(y)}, {len(x)}). No se escribe en el almacen real.")
        for eje, propio, del_cubo in (("y", self.y, y), ("x", self.x, x)):
            if not np.array_equal(propio, del_cubo):
                raise ValueError(f"El eje {eje} de la rejilla no es igual al de {ruta}: "
                                 "no se escribe en el almacen real.")
        self.contrastada_con_el_cubo = True
        return self

    @classmethod
    def del_cubo(cls, ruta=RUTA_ESTATICAS):
        """La rejilla de `data/datacube_static.nc`, ya contrastada: la del almacen real."""
        import xarray as xr

        with xr.open_dataset(ruta) as estaticas:
            return cls(estaticas.load()).contrastar_con_el_cubo(ruta)


def fecha_de_guardado(producto: Producto, fecha: datetime.date) -> datetime.date:
    """La fecha con la que se guarda un item del catalogo.

    NDVI y LAI son compuestos de 10 dias y el catalogo los fecha por el
    INICIO (dias 1, 11 y 21). Se guardan con el ULTIMO dia de la ventana (10,
    20 o fin de mes): el lector sirve "el ultimo en o antes de D", y con la
    fecha de inicio devolveria para un dia del 1 al 10 un compuesto con
    observaciones posteriores a D, publicado despues. Con el fin, un item solo
    es visible cuando ya habia acabado de observarse.
    """
    if not producto.decadal:
        return fecha
    if fecha.day <= 10:
        return fecha.replace(day=10)
    if fecha.day <= 20:
        return fecha.replace(day=20)
    return fecha.replace(day=calendar.monthrange(fecha.year, fecha.month)[1])


def _exigir_cobertura(variable: str, fecha, campo, rejilla: Rejilla) -> None:
    """Para si el campo no llega a la fraccion minima de celdas finitas dentro de Espanya."""
    from src.ingesta.cubo import fraccion_finita

    mascara = (rejilla.mascara_espana if rejilla.mascara_espana is not None
               else np.ones(campo.shape, dtype=bool))
    fraccion = fraccion_finita(campo, mascara)
    minimo = _cobertura_minima(variable)
    if fraccion < minimo:
        raise ValueError(
            f"{variable} {fecha}: solo el {fraccion:.0%} de las celdas de Espanya tiene dato "
            f"(minimo {minimo:.0%}). No se escribe: seria un item vacio que tapa el anterior.")


def _exigir_unidades(variable: str, campo, rejilla: Rejilla) -> None:
    """Para si el campo no tiene la forma de la rejilla o no esta en las unidades del canal."""
    if campo.shape != (len(rejilla.y), len(rejilla.x)):
        raise ValueError(
            f"{variable}: la cadena devuelve un campo {campo.shape} y la rejilla del "
            f"cubo es ({len(rejilla.y)}, {len(rejilla.x)}). No se escribe nada.")
    validos = campo[np.isfinite(campo)]
    if validos.size == 0:
        return
    minimo, maximo = RANGO_FISICO[variable]
    mediana = float(np.median(validos))
    if not minimo <= mediana <= maximo:
        raise ValueError(
            f"{variable}: la mediana del campo es {mediana:.4g} y el canal del cubo va de "
            f"{minimo:g} a {maximo:g}. Parece que no esta en sus unidades (¿empaquetado "
            "sin deshacer?). No se escribe nada.")


def extraer(producto: Producto, ruta_crudo, rejilla: Rejilla) -> dict:
    """`{variable: campo (y, x)}` de un crudo global, ya en la rejilla del cubo."""
    import xarray as xr

    from src.ingesta.rejilla import remallar_con_respaldo, remallar_media

    with xr.open_dataset(ruta_crudo) as ds:
        ds = _recortar_a_iberia(ds)       # ANTES de pedir valores: 42 GiB si no
        lat_o, lon_o = _ejes(ds)
        campos = {}
        for variable in producto.variables:
            valores = _variable(ds, variable).values
            if valores.dtype.kind in "iu":
                # `open_dataset` deshace el empaquetado y deja float. Un entero
                # es que no lo hizo (faltan scale_factor/add_offset): el dato
                # seria el crudo del producto, en otra escala que la del canal.
                raise ValueError(
                    f"{variable}: llega como entero ({valores.dtype}); el empaquetado "
                    "del producto no se ha deshecho. No se escribe nada.")
            if producto.por_media:
                campos[variable] = remallar_media(valores, lat_o, lon_o, rejilla.estaticas)
            else:
                campos[variable] = remallar_con_respaldo(
                    valores, lat_o, lon_o, rejilla.lat, rejilla.lon, variable)
            campos[variable] = np.asarray(campos[variable], dtype=np.float64)
            _exigir_unidades(variable, campos[variable], rejilla)
        return campos


# --- LST: 24 items por dia, un fichero por dia -----------------------------

def _ruta_parcial(almacen, fecha) -> Path:
    return Path(almacen) / "LST" / ".parcial" / f"{fecha.isoformat()}.npz"


def leer_parcial(almacen, fecha):
    """`(suma, cuenta, ids)` de las horas ya acumuladas de un dia, o None."""
    ruta = _ruta_parcial(almacen, fecha)
    if not ruta.exists():
        return None
    try:
        with np.load(ruta, allow_pickle=False) as z:
            return z["suma"], z["cuenta"], [str(i) for i in z["ids"]]
    except Exception:   # noqa: BLE001 -- un parcial ilegible se tira y el dia empieza de cero
        ruta.unlink(missing_ok=True)
        return None


def acumular_hora(almacen, fecha, item_id: str, campo) -> None:
    """Suma una hora al parcial del dia y lo guarda. Atomico, como todo aqui.

    El parcial es lo que hace el LST reanudable por item: cada hora bajada
    queda apuntada con su id, y una hora apuntada no se vuelve a pedir aunque
    el dia no haya terminado.
    """
    campo = np.asarray(campo, dtype=np.float64)
    previo = leer_parcial(almacen, fecha)
    if previo is not None and item_id in previo[2]:
        return   # ya sumada: sumarla dos veces sesgaria la media
    if previo is None:
        suma = np.zeros(campo.shape, dtype=np.float64)
        cuenta = np.zeros(campo.shape, dtype=np.uint8)
        ids = []
    else:
        suma, cuenta, ids = previo
    valido = np.isfinite(campo)
    suma = suma + np.where(valido, campo, 0.0)
    cuenta = cuenta + valido.astype(np.uint8)

    ruta = _ruta_parcial(almacen, fecha)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    temporal = ruta.with_name(f"{ruta.stem}.tmp-{os.getpid()}.npz")
    try:
        np.savez(temporal, suma=suma, cuenta=cuenta, ids=np.array(ids + [item_id]))
        temporal.replace(ruta)
    except BaseException:
        temporal.unlink(missing_ok=True)
        raise


def cerrar_dia(almacen, fecha, rejilla: Rejilla) -> Path:
    """Escribe la media diaria de LST a partir del parcial y borra el parcial.

    Media de las horas que hay, celda a celda, sin minimo de horas: es lo
    que hace `proveer_mes` (`np.nanmean` de los items del dia). Una celda sin
    ninguna hora valida queda en NaN.
    """
    suma, cuenta, _ = leer_parcial(almacen, fecha)
    media = np.where(cuenta > 0, suma / np.maximum(cuenta, 1), np.nan)
    ruta = recorte.escribir_item(almacen, "LST", fecha, media, rejilla.y, rejilla.x, FUENTE)
    _ruta_parcial(almacen, fecha).unlink(missing_ok=True)
    return ruta


# --- Que falta y como se procesa -------------------------------------------

def pendientes(producto: Producto, items: list, almacen) -> list:
    """Los items del catalogo que todavia no estan en el recorte, por fecha."""
    if not producto.horario:
        ya = set.intersection(*(set(recorte.fechas_disponibles(almacen, v))
                                for v in producto.variables))
        return sorted((i for i in items if fecha_de_guardado(producto, i["fecha"]) not in ya),
                      key=lambda i: (i["fecha"], i["id"]))

    cerrados = set(recorte.fechas_disponibles(almacen, "LST"))
    salida = []
    for fecha in sorted({i["fecha"] for i in items} - cerrados):
        parcial = leer_parcial(almacen, fecha)
        apuntados = set(parcial[2]) if parcial else set()
        salida += sorted((i for i in items
                          if i["fecha"] == fecha and i["id"] not in apuntados),
                         key=lambda i: i["id"])
    return salida


def procesar_item(producto: Producto, item: dict, rejilla: Rejilla, almacen,
                  area_de_paso, descargar) -> None:
    """Baja un item, lo recorta, lo guarda y BORRA el crudo, pase lo que pase."""
    if (Path(almacen) == recorte.directorio_por_defecto()
            and not rejilla.contrastada_con_el_cubo):
        raise RejillaNoContrastada(
            "El almacen real solo se escribe con una rejilla contrastada con "
            "data/datacube_static.nc: usa Rejilla.del_cubo().")
    area_de_paso = Path(area_de_paso)
    area_de_paso.mkdir(parents=True, exist_ok=True)
    ruta = area_de_paso / f"{item['id']}.nc"
    sobras = (ruta, ruta.with_suffix(ruta.suffix + ".tmp"))
    # Un crudo que sobrevive a una ejecucion que murio (SIGKILL, disco que se
    # va) no se da por bueno: se borra ANTES de pedir y se vuelve a bajar.
    for sobra in sobras:
        sobra.unlink(missing_ok=True)
    try:
        campos = extraer(producto, descargar(item, ruta), rejilla)
    finally:
        for sobra in sobras:
            sobra.unlink(missing_ok=True)

    if producto.horario:
        acumular_hora(almacen, item["fecha"], item["id"], campos["LST"])
    else:
        fecha = fecha_de_guardado(producto, item["fecha"])
        for variable, campo in campos.items():       # primero todas: o se escribe el item o nada
            _exigir_cobertura(variable, fecha, campo, rejilla)
        for variable, campo in campos.items():
            recorte.escribir_item(almacen, variable, fecha, campo,
                                  rejilla.y, rejilla.x, FUENTE)


def cerrar_dias_completos(items: list, almacen, rejilla: Rejilla) -> list:
    """Cierra los dias de LST que ya tienen todas sus horas del catalogo.

    El ultimo dia del catalogo NO se cierra aunque no le falte nada: la fuente
    puede seguir publicandole horas, y un dia cerrado ya no se reabre.
    """
    fechas = sorted({i["fecha"] for i in items})
    cerrados = []
    for fecha in fechas[:-1]:
        parcial = leer_parcial(almacen, fecha)
        if parcial is None:
            continue
        del_dia = {i["id"] for i in items if i["fecha"] == fecha}
        if del_dia <= set(parcial[2]):
            cerrar_dia(almacen, fecha, rejilla)
            cerrados.append(fecha)
    return cerrados


# Lo que es de UN item (un 5xx, un NetCDF corrupto, un campo vacio o sin
# desempaquetar) se apunta y se sigue. Lo que es de la pasada entera --un token
# que no se obtiene, una rejilla que no casa-- no se arregla con el item
# siguiente y sube. Un TypeError o un AttributeError son bugs: tambien suben,
# porque la descarga va antes que la extraccion y un bug costaria 2,9 GB por item.
ERRORES_DE_ITEM = (OSError, ValueError, RuntimeError)
ERRORES_DE_PASADA = (ErrorDeToken, RejillaNoContrastada)
FALLOS_SEGUIDOS_MAXIMOS = 5


@dataclass
class Resultado:
    hechos: int = 0
    fallos: list = field(default_factory=list)   # [(id del item, excepcion)]
    parada: str | None = None                    # None, "tope", "racha" o lo que diga `antes_de_bajar`


def procesar_producto(producto: Producto, items: list, rejilla: Rejilla, almacen,
                      area_de_paso, descargar, limite: int | None = None,
                      tope_bytes: int = TOPE_BYTES, avisar=print,
                      antes_de_bajar=None, al_fallar=None,
                      fallos_seguidos_maximos: int = FALLOS_SEGUIDOS_MAXIMOS) -> Resultado:
    """Procesa los items pendientes del producto y devuelve un `Resultado`.

    Se para ANTES de bajar si el recorte ya ha llegado al tope: lo que hay se
    queda y la API sigue sirviendo el ultimo dato que tenga de cada variable.

    Dos puntos de extension, ambos opcionales:
      - `antes_de_bajar(item) -> str | None`: un motivo (no vacio) para la
        pasada; se devuelve como `Resultado.parada`. Quien lo pasa avisa.
      - `al_fallar(item, error)`: si se da, un fallo de item (`ERRORES_DE_ITEM`)
        se apunta en `Resultado.fallos`, se llama a este gancho y se sigue;
        tras `fallos_seguidos_maximos` seguidos se para con parada "racha".
        Sin el, el primer fallo sube, como siempre.
    """
    resultado = Resultado()
    seguidos = 0
    anterior = None
    for item in pendientes(producto, items, almacen):
        if limite is not None and resultado.hechos >= limite:
            break
        # Un parcial de LST son ~10 MB y cuenta para el tope: se cierra cada
        # dia en cuanto la pasada se mueve al siguiente, no al final.
        if producto.horario and anterior is not None and item["fecha"] != anterior:
            cerrar_dias_completos(items, almacen, rejilla)
        anterior = item["fecha"]
        ocupado = recorte.tamanyo_total(almacen)
        if ocupado >= tope_bytes:
            avisar(f"{producto.nombre}: el recorte ocupa {ocupado / 1e9:.2f} GB y el tope "
                   f"son {tope_bytes / 1e9:.2f}. No se baja nada más.")
            resultado.parada = "tope"
            break
        if antes_de_bajar is not None:
            motivo = antes_de_bajar(item)
            if motivo:
                resultado.parada = motivo
                break
        try:
            procesar_item(producto, item, rejilla, almacen, area_de_paso, descargar)
        except ERRORES_DE_PASADA:
            raise
        except ERRORES_DE_ITEM as error:
            if al_fallar is None:
                raise
            resultado.fallos.append((item["id"], error))
            al_fallar(item, error)
            seguidos += 1
            if seguidos >= fallos_seguidos_maximos:
                avisar(f"{producto.nombre}: {seguidos} fallos seguidos. Me paro: algo "
                       "falla en general (red, cuenta, disco), no en un ítem. Vuelve a "
                       "lanzar cuando se arregle; seguirá donde iba.")
                resultado.parada = "racha"
                break
            continue
        seguidos = 0
        resultado.hechos += 1
    if producto.horario:
        cerrar_dias_completos(items, almacen, rejilla)
    return resultado


def proyeccion(almacen, fechas_esperadas: dict) -> int:
    """Bytes que ocuparia el recorte entero, extrapolando de lo ya guardado.

    `fechas_esperadas[variable]` es cuantos ficheros tendra la variable al
    acabar. Cada una se proyecta con el tamanyo medio de los suyos que ya
    existen; las que aun no tienen ninguno no suman, y por eso la proyeccion
    solo vale cuando hay al menos un fichero de cada una.
    """
    total = 0
    for variable, esperadas in fechas_esperadas.items():
        ficheros = list((Path(almacen) / variable).glob("*.nc"))
        if ficheros:
            total += int(esperadas * sum(f.stat().st_size for f in ficheros) / len(ficheros))
    return total
