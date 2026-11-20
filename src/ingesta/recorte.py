"""El recorte diario: satelite y FWI posteriores al cubo, en la rejilla del cubo.

IberFire.nc acaba el 2024-12-31. Lo que la API necesita despues de esa fecha
para las cinco variables de satelite y el FWI vive aqui, en el disco INTERNO,
como un fichero por variable y fecha:

    <raiz>/<VARIABLE>/<AAAA-MM-DD>.nc

La fecha es la del DATO, con una convencion por tipo de producto:
  - SWI, LST y FWI: el dia al que pertenece el dato.
  - NDVI y LAI: el ULTIMO dia de la ventana de su compuesto de 10 dias (10, 20
    o el ultimo dia del mes), no el primero. El catalogo los fecha por el
    inicio (1, 11, 21), pero un compuesto lleva observaciones de todos sus
    dias y se publica despues: con la fecha de inicio, "en o antes de D" para
    un D del 1 al 10 devolveria un dato posterior a D. Quien escribe (`recorte_clms`)
    hace esa conversion; este modulo guarda la fecha que le dan.
La API busca "el ultimo dato en o antes" de cada dia de la ventana y dice de
que fecha es; nunca descarga nada al vuelo.

POR QUE ENTEROS DE 16 BITS Y DIFERENCIAS
----------------------------------------
Medido en el diseno: guardar float32 sin comprimir son ~4,4 MB por fichero y
10-12 GB para la ventana 2025-2026, y el disco interno tiene entre 4 y 13 GB
libres. El tope son ~2 GB. Tres cosas lo consiguen:

  1. int16 con escala y desplazamiento (`EMPAQUETADO`). El error es media
     escala: 0,0005 de NDVI, 0,05 K de LST, 0,05 puntos de SWI y de FWI.
     Entre 0,002 y 0,005 desviaciones tipicas del canal; el SWI V4 ya difiere
     del del cubo en 0,4-0,7.
  2. Antes de comprimir se guarda la DIFERENCIA con la celda de la izquierda.
     SWI (12,5 km), FWI (0,25 grados) y LST (3 km) llegan a la rejilla de 1 km
     interpolados, o sea en rampas: el valor cambia en cada celda y deflate no
     encuentra nada que repetir, pero la diferencia es casi constante.
  3. deflate con shuffle.

La diferencia se hace en aritmetica de 16 bits con desbordamiento, que es
exacta: la suma acumulada la deshace bit a bit.

Un valor fuera de lo que cabe en 16 bits SATURA en el extremo. Los extremos
caen fuera del rango fisico de todas las variables (ver src/features.py), asi
que solo satura un valor de relleno de sensor, que `apply_transform` recorta
igualmente al leer (`clip_fill`).

Cada fichero lleva su `fuente` ("CLMS", "CEMS" o "IberFire"). La ultima es la
copia del ultimo dia del cubo, que hace de respaldo cuando no hay nada mas
nuevo: asi el respaldo no es un camino aparte, es el item mas antiguo del
mismo almacen.
"""
from __future__ import annotations

import bisect
import datetime
import os
from pathlib import Path

import numpy as np

try:
    import fcntl
except ImportError:   # Windows: no hay F_FULLFSYNC, queda fsync
    fcntl = None

VARIABLES = ("NDVI", "LAI", "SWI_001", "SWI_020", "LST", "FWI")

# variable -> (escala, desplazamiento). valor = entero * escala + desplazamiento.
EMPAQUETADO = {
    "NDVI": (0.001, 0.0),       # cabe -32,8 .. 32,8      (fisico: -1 .. 1)
    "LAI": (0.01, 0.0),         # cabe -327,7 .. 327,7    (fisico: 0 .. 8)
    "SWI_001": (0.1, 0.0),      # cabe -3276,7 .. 3276,7  (fisico: 0 .. 100)
    "SWI_020": (0.1, 0.0),
    "LST": (0.1, 273.15),       # cabe -3003 .. 3550 K    (fisico: 170 .. 350)
    "FWI": (0.1, 0.0),          # cabe -3276,7 .. 3276,7  (fisico: 0 .. 200)
}
SIN_DATO = -32768
_ENTERO_MIN, _ENTERO_MAX = -32767, 32767

FUENTE_CUBO = "IberFire"


def directorio_por_defecto() -> Path:
    from src.paths import local_dir
    return local_dir() / "recorte"


def _como_fecha(fecha) -> datetime.date:
    if isinstance(fecha, datetime.datetime):
        return fecha.date()
    if isinstance(fecha, datetime.date):
        return fecha
    return datetime.date.fromisoformat(str(fecha)[:10])


def _exigir_variable(variable: str) -> None:
    if variable not in EMPAQUETADO:
        raise KeyError(
            f"{variable} no es una variable del recorte. Las que hay: {VARIABLES}. "
            "Para anyadir una hay que darle su escala en EMPAQUETADO."
        )


def ruta_item(raiz, variable: str, fecha) -> Path:
    _exigir_variable(variable)
    return Path(raiz) / variable / f"{_como_fecha(fecha).isoformat()}.nc"


def empaquetar(variable: str, valores) -> np.ndarray:
    """float -> int16. NaN pasa a `SIN_DATO`; lo que no cabe, satura."""
    _exigir_variable(variable)
    escala, desplazamiento = EMPAQUETADO[variable]
    valores = np.asarray(valores, dtype=np.float64)
    enteros = np.rint((valores - desplazamiento) / escala)
    enteros = np.clip(enteros, _ENTERO_MIN, _ENTERO_MAX)
    return np.where(np.isnan(valores), SIN_DATO, enteros).astype(np.int16)


def desempaquetar(enteros, escala: float, desplazamiento: float) -> np.ndarray:
    """int16 -> float32, con NaN donde no habia dato."""
    enteros = np.asarray(enteros)
    valores = enteros.astype(np.float64) * escala + desplazamiento
    return np.where(enteros == SIN_DATO, np.nan, valores).astype(np.float32)


def _a_diferencias(enteros: np.ndarray) -> np.ndarray:
    """Cada celda menos la de su izquierda, modulo 2^16. La primera columna, tal cual."""
    salida = enteros.copy()
    salida[:, 1:] = (enteros[:, 1:].astype(np.int32)
                     - enteros[:, :-1].astype(np.int32)).astype(np.int16)
    return salida


def _de_diferencias(diferencias: np.ndarray) -> np.ndarray:
    """La inversa exacta de `_a_diferencias`: la suma acumulada desborda igual."""
    return np.cumsum(diferencias, axis=1, dtype=np.int16)


def _volcar_a_disco(ruta: Path) -> None:
    """Obliga a que los datos de `ruta` esten en disco, no solo en el sistema operativo.

    Sin esto, un apagado puede dejar el renombrado ya en disco y los datos
    sin llegar: un .nc vacio o truncado con nombre valido. En macOS `fsync`
    no basta y se pide `F_FULLFSYNC`; donde no existe o el sistema de
    ficheros no lo admite, se queda en `fsync`.
    """
    fd = os.open(ruta, os.O_RDONLY)
    try:
        os.fsync(fd)
        if fcntl is not None and hasattr(fcntl, "F_FULLFSYNC"):
            try:
                fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
            except OSError:
                pass   # ese sistema de ficheros no lo admite: vale el fsync de arriba
    finally:
        os.close(fd)


def escribir_item(raiz, variable: str, fecha, valores, y, x, fuente: str) -> Path:
    """Guarda un campo (y, x) en la rejilla del cubo. Escritura atomica.

    Se escribe a un temporal y se renombra: un corte a mitad -- ya paso con
    este disco y con este portatil -- no puede dejar un fichero truncado
    justo donde `fechas_disponibles` mira, porque la reanudacion lo daria
    por bueno y la API lo serviria.
    """
    import xarray as xr

    valores = np.asarray(valores)
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if valores.shape != (len(y), len(x)):
        raise ValueError(
            f"{variable} {fecha}: el campo tiene forma {valores.shape} y la "
            f"rejilla ({len(y)}, {len(x)}). No se guarda un campo que no es "
            "de la rejilla del cubo."
        )
    escala, desplazamiento = EMPAQUETADO[variable]
    ruta = ruta_item(raiz, variable, fecha)
    ruta.parent.mkdir(parents=True, exist_ok=True)

    ds = xr.Dataset(
        {variable: (("y", "x"), _a_diferencias(empaquetar(variable, valores)))},
        coords={"y": y, "x": x},
        attrs={"fuente": fuente, "fecha": _como_fecha(fecha).isoformat(),
               "escala": escala, "desplazamiento": desplazamiento,
               "prediccion": "diferencia_en_x"},
    )
    codificacion = {variable: {"dtype": "int16", "zlib": True, "complevel": 5,
                               "shuffle": True}}

    temporal = ruta.with_name(f"{ruta.name}.tmp-{os.getpid()}")
    temporal.unlink(missing_ok=True)
    try:
        ds.to_netcdf(temporal, encoding=codificacion)
        _volcar_a_disco(temporal)
        os.replace(temporal, ruta)
    except BaseException:
        temporal.unlink(missing_ok=True)
        raise
    return ruta


def fechas_disponibles(raiz, variable: str) -> list[datetime.date]:
    """Fechas con item de `variable`, ordenadas. Los temporales no cuentan."""
    _exigir_variable(variable)
    carpeta = Path(raiz) / variable
    if not carpeta.is_dir():
        return []
    fechas = []
    for entrada in carpeta.glob("*.nc"):
        try:
            fechas.append(datetime.date.fromisoformat(entrada.stem))
        except ValueError:
            continue
    return sorted(fechas)


def ultimo_en_o_antes(raiz, variable: str, dia) -> datetime.date | None:
    """La fecha del item mas reciente que NO es posterior a `dia`, o None."""
    fechas = fechas_disponibles(raiz, variable)
    i = bisect.bisect_right(fechas, _como_fecha(dia))
    return fechas[i - 1] if i else None


def leer_item(raiz, variable: str, fecha, y_s=None, y_e=None,
              x_s=None, x_e=None) -> tuple[np.ndarray, str]:
    """`(valores float32, fuente)` de un item, entero o solo una ventana.

    La escala se lee del propio fichero, no de `EMPAQUETADO`: si algun dia
    cambia la tabla, los ficheros ya escritos se siguen leyendo bien.
    """
    import xarray as xr

    ruta = ruta_item(raiz, variable, fecha)
    if not ruta.exists():
        raise FileNotFoundError(f"No hay item de {variable} para {fecha} en {ruta.parent}")
    with xr.open_dataset(ruta, mask_and_scale=False) as ds:
        # Las filas se leen enteras: deshacer la diferencia necesita todo lo
        # que hay a la izquierda de la ventana. Son 2 MB como mucho.
        filas = ds[variable].isel(y=slice(y_s, y_e)).values
        enteros = _de_diferencias(filas)[:, slice(x_s, x_e)]
        return (desempaquetar(enteros, float(ds.attrs["escala"]),
                              float(ds.attrs["desplazamiento"])),
                str(ds.attrs["fuente"]))


# Productos diarios de satelite: una pasada no cubre toda la Peninsula y el
# fichero de un dia trae agujeros. Medido en la ingesta (src/ingesta/clms.py,
# `rellenar_temporal`): sin rellenar, SWI_001 se queda en el 46-73 % de las
# celdas de España y LST en el 94 %; el cubo publicado esta al 99 %.
CON_HUECOS_DE_PASADA = ("SWI_001", "SWI_020", "LST")


def leer_con_origen(raiz, variable: str, dia, y_s=None, y_e=None, x_s=None, x_e=None,
                    maximo_dias: int | None = None):
    """Como `leer_con_relleno`, y ademas de que dia salio cada celda.

    Devuelve `(valores, fecha, fuente, origen)` o None. `origen` es
    `(dias, fuentes)`: `dias` es un array `int32` de la forma de `valores` con
    la fecha de la que salio cada celda (`date.toordinal()`; 0 si la celda
    sigue sin dato tras retroceder hasta el tope) y `fuentes` mapea cada una de
    esas fechas a la fuente de su item. Solo se guarda lo de la ventana leida.
    """
    if maximo_dias is None:
        from src.ingesta.clms import MAXIMO_DIAS_DE_RELLENO
        maximo_dias = MAXIMO_DIAS_DE_RELLENO

    fechas = fechas_disponibles(raiz, variable)
    i = bisect.bisect_right(fechas, _como_fecha(dia))
    if i == 0:
        return None
    fecha = fechas[i - 1]
    valores, fuente = leer_item(raiz, variable, fecha, y_s, y_e, x_s, x_e)
    dias = np.where(np.isnan(valores), 0, fecha.toordinal()).astype(np.int32)
    fuentes = {fecha.toordinal(): fuente}

    if variable in CON_HUECOS_DE_PASADA:
        limite = fecha - datetime.timedelta(days=maximo_dias)
        for anterior in reversed(fechas[:i - 1]):
            if anterior < limite or not np.isnan(valores).any():
                break
            previo, fuente_previa = leer_item(raiz, variable, anterior, y_s, y_e, x_s, x_e)
            tapa = np.isnan(valores) & ~np.isnan(previo)
            if tapa.any():
                fuentes[anterior.toordinal()] = fuente_previa
                dias[tapa] = anterior.toordinal()
            valores = np.where(np.isnan(valores), previo, valores)
    return valores, fecha, fuente, (dias, fuentes)


def leer_con_relleno(raiz, variable: str, dia, y_s=None, y_e=None, x_s=None, x_e=None,
                     maximo_dias: int | None = None):
    """`(valores, fecha, fuente)` del ultimo item en o antes de `dia`, o None si no hay.

    Para SWI y LST, los huecos de ese item se tapan celda a celda con el dato
    valido mas reciente de los `maximo_dias` anteriores (los 10 de
    `MAXIMO_DIAS_DE_RELLENO` de la ingesta). Es la mitad de `rellenar_temporal`:
    aquella mira a los dos lados porque construye un mes cerrado; una consulta
    en vivo solo puede mirar hacia atras. Sin esto, la mitad de las celdas de
    un SWI_001 diario llegarian al modelo como hueco, y el hueco se rellena con
    0 en unidades crudas: suelo completamente seco.

    NDVI y LAI no se rellenan: el cubo tampoco lo hace (a LAI le falta el 15 %
    y por eso es `nan_neutral`). El FWI de CEMS no tiene huecos de pasada.

    `fecha` es la del item mas reciente, que es como fecha el cubo un valor
    rellenado; la de cada celda rellenada la da `leer_con_origen`. Nunca se
    lee un item posterior a `dia`.
    """
    leido = leer_con_origen(raiz, variable, dia, y_s, y_e, x_s, x_e, maximo_dias)
    return None if leido is None else leido[:3]


def tamanyo_total(raiz) -> int:
    """Bytes que ocupa el recorte entero, parciales y temporales incluidos."""
    raiz = Path(raiz)
    if not raiz.is_dir():
        return 0
    return sum(p.stat().st_size for p in raiz.rglob("*") if p.is_file())
