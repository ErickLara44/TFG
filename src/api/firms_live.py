"""Proxy de las anomalias termicas de FIRMS de las ultimas 24 h.

Capa de contexto: NO interviene en la prediccion.

Por que un endpoint y no una llamada directa desde el navegador: la clave
(FIRMS_MAP_KEY) no puede viajar al cliente. Y ya que la peticion sale de aqui,
el filtrado se queda aqui tambien. Los umbrales estan calibrados y viven en
src/firms.py, cuyo docstring dice que existe para ser "fuente unica de la
logica [...] para que el script que la genera y el que calibra el umbral no
puedan divergir": una segunda copia en TypeScript es justo lo que ese modulo
impide.

LA CLAVE ES UN SECRETO
----------------------
Va en la URL de la peticion (asi lo exige FIRMS), y el mensaje de
`httpx.HTTPStatusError` incluye esa URL. Por eso nadie debe imprimir ni
devolver el texto de una excepcion de httpx: ver `/fires/active` en main.py.
Tampoco se deja al logger de httpx registrar las peticiones.

LO QUE NO SE PUEDE FILTRAR EN VIVO
----------------------------------
`type == 0` (fuego de vegetacion). La columna no existe en los productos NRT.
Es el filtro que MAS descarta -- el 13,5% de MODIS y el 30% de VIIRS -- y no
esta disponible. En consecuencia esta capa se rotula "anomalias termicas 24 h"
y no "incendios activos". Rotularla de otro modo seria afirmar algo que los
datos no sostienen.

CONVENCION DE REJILLA
---------------------
`indice_celda` usa `floor` desde el origen tratado como BORDE de la celda 0.
Es la convencion de src/grid.py: la misma con la que `src.firms.a_rejilla`
indexo la mascara de sitios fijos, con la que la inferencia elige el parche y
con la que el frontend dibuja la celda. Aqui no se usa `celda_desde_xy`
porque no hay Dataset: la mascara trae su origen y su resolucion en el JSON.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import pyproj

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.firms import GRUPO_MINIMO, VIIRS_CONF_OK, filtrar_por_grupo

# El logger de httpx escribe la URL de cada peticion (con la clave) en INFO.
logging.getLogger("httpx").setLevel(logging.WARNING)

# NOAA-20 en tiempo casi real. S-NPP serviria igual; se elige uno y se rotula,
# en vez de unir dos sensores con sensibilidades distintas en una sola capa.
SENSOR = "VIIRS_NOAA20_NRT"
AREA = "-10,35,5,44"  # recuadro de la Peninsula, el mismo que valida la API
DIAS = 1
ROTULO = "anomalías térmicas 24 h"

# FIRMS refresca cada ~3 h y admite 5.000 peticiones por cada 10 minutos.
# Con 15 minutos de cache queda lejisimos del limite y el dato nunca es mas
# viejo que el propio refresco.
TTL_SEGUNDOS = 900

URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{clave}/{sensor}/{area}/{dias}"
MASCARA_PATH = Path(__file__).resolve().parents[2] / "data" / "firms_sitios_fijos.json"

_a3035 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
_a4326 = pyproj.Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)


@dataclass(frozen=True)
class Mascara:
    origen_x: float
    origen_y: float
    res: float
    celdas: frozenset[tuple[int, int]]

    @classmethod
    def desde_json(cls, path: Path) -> "Mascara":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            origen_x=float(d["origen_x"]),
            origen_y=float(d["origen_y"]),
            res=float(d["res"]),
            celdas=frozenset((int(f), int(c)) for f, c in d["celdas"]),
        )


def indice_celda(mascara: Mascara, lat: float, lon: float) -> tuple[int, int]:
    """(fil, col) con la convencion de `src.firms.a_rejilla`: floor desde el borde."""
    x, y = _a3035.transform(lon, lat)
    return (
        int(math.floor((mascara.origen_y - y) / mascara.res)),
        int(math.floor((x - mascara.origen_x) / mascara.res)),
    )


def centro_celda(mascara: Mascara, fil: int, col: int) -> tuple[float, float]:
    """(lat, lon) del centro de esa celda. Inversa de `indice_celda`."""
    x = mascara.origen_x + (col + 0.5) * mascara.res
    y = mascara.origen_y - (fil + 0.5) * mascara.res
    lon, lat = _a4326.transform(x, y)
    return lat, lon


def comprobar_rejilla(mascara: Mascara, rejilla) -> None:
    """La mascara y `is_spain` se indexan por la misma (fil, col): han de ser la misma rejilla."""
    from src.grid import resolucion

    if not (
        math.isclose(mascara.origen_x, float(rejilla.x[0]), abs_tol=1e-3)
        and math.isclose(mascara.origen_y, float(rejilla.y[0]), abs_tol=1e-3)
        and math.isclose(mascara.res, resolucion(rejilla), abs_tol=1e-6)
    ):
        raise RuntimeError(
            "La rejilla de la mascara de sitios fijos no coincide con la de las "
            "estaticas del cubo (origen o resolucion distintos): filtrar por "
            "posicion daria celdas equivocadas. Regenera la mascara con "
            "scripts/export_fixed_sites.py."
        )


def _en_la_rejilla_y_en_espanya(rejilla, fil: int, col: int) -> bool:
    if not (0 <= fil < rejilla.sizes["y"] and 0 <= col < rejilla.sizes["x"]):
        return False
    from .data_fetcher import en_espanya

    return en_espanya(rejilla, fil, col)


def filtrar(filas: list[dict], mascara: Mascara, rejilla, minimo: int = GRUPO_MINIMO) -> list[dict]:
    """Aplica los criterios que SI son aplicables en vivo.

    Confianza (la columna viene), que la celda caiga dentro de la rejilla y sea
    de Espanya (como `src.firms.a_rejilla`: el recuadro de descarga incluye
    Francia, Argelia y Marruecos, y la mascara solo conoce celdas espanolas),
    sitios fijos (la mascara esta embarcada) y agrupacion minima de 2
    celdas-dia. El cuarto --type == 0-- no existe en el NRT; ver el docstring
    del modulo.
    """
    comprobar_rejilla(mascara, rejilla)
    utiles = []
    for fila in filas:
        confianza = str(fila.get("confidence", "")).strip().lower()
        if confianza not in VIIRS_CONF_OK:
            continue
        try:
            lat = float(fila["latitude"])
            lon = float(fila["longitude"])
        except (KeyError, TypeError, ValueError):
            # El CSV del NRT llega a veces con filas truncadas. Una fila mala
            # no puede tumbar la capa entera.
            continue
        try:
            frp = float(fila.get("frp") or 0.0)
        except ValueError:
            frp = 0.0

        celda = indice_celda(mascara, lat, lon)
        if not _en_la_rejilla_y_en_espanya(rejilla, *celda):
            continue
        if celda in mascara.celdas:
            continue
        utiles.append({
            "lat": lat, "lon": lon, "frp": frp,
            "confianza": confianza,
            "fecha": str(fila.get("acq_date", "")),
            "_celda": celda,
        })

    if not utiles:
        return []

    dias = {fecha: i for i, fecha in enumerate(sorted({f["fecha"] for f in utiles}))}
    puntos = sorted({(dias[f["fecha"]], f["_celda"][0], f["_celda"][1]) for f in utiles})
    vivos = filtrar_por_grupo(puntos, minimo)

    return [
        {k: v for k, v in f.items() if k != "_celda"}
        for f in utiles
        if (dias[f["fecha"]], f["_celda"][0], f["_celda"][1]) in vivos
    ]


_cache: tuple[float, list[dict]] | None = None
_mascara: Mascara | None = None


def cargar_rejilla():
    """Las estaticas locales del cubo (`is_spain` y la rejilla), sin el disco externo."""
    from .data_fetcher import get_estaticas

    return get_estaticas()


def cargar_mascara() -> Mascara:
    global _mascara
    if _mascara is None:
        if not MASCARA_PATH.exists():
            raise RuntimeError(
                f"No existe {MASCARA_PATH}. Generala con "
                "scripts/export_fixed_sites.py (requiere el disco externo)."
            )
        _mascara = Mascara.desde_json(MASCARA_PATH)
    return _mascara


async def focos_activos() -> list[dict]:
    """Detecciones filtradas de las ultimas 24 h, con cache de TTL_SEGUNDOS."""
    global _cache
    ahora = time.monotonic()
    if _cache is not None and ahora - _cache[0] < TTL_SEGUNDOS:
        return _cache[1]

    clave = os.getenv("FIRMS_MAP_KEY")
    if not clave:
        raise RuntimeError(
            "Falta FIRMS_MAP_KEY. Es gratis e instantanea en "
            "firms.modaps.eosdis.nasa.gov/api/map_key/"
        )

    mascara = cargar_mascara()
    async with httpx.AsyncClient(timeout=20.0) as cliente:
        r = await cliente.get(URL.format(clave=clave, sensor=SENSOR, area=AREA, dias=DIAS))
        r.raise_for_status()
        texto = r.text

    lector = csv.DictReader(io.StringIO(texto))
    if not {"latitude", "longitude", "confidence"} <= set(lector.fieldnames or ()):
        # Una clave invalida o caducada devuelve un 200 con un texto de error.
        # Sin esto saldria "0 anomalias" y se cachearia 15 min. El cuerpo no se
        # cita: podria repetir la clave.
        raise RuntimeError(
            "FIRMS respondio con algo que no es el CSV esperado (¿clave "
            "FIRMS_MAP_KEY invalida o caducada?)."
        )
    focos = filtrar(list(lector), mascara, cargar_rejilla())
    _cache = (ahora, focos)
    return focos
