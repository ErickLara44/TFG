"""CLMS leido por ventanas: solo Iberia, sin bajar el fichero global.

CDSE publica cada producto dos veces: en NetCDF global (la via de `cdse.py`,
~841 GB para 2025-2026) y en COG, un GeoTIFF por banda que se puede leer a
trozos por S3. Aqui se lee solo la ventana de Iberia de la banda que hace falta
y se deja en un NetCDF pequenyo con los mismos nombres, ejes y unidades que el
crudo, para que `clms.proveer_mes` haga exactamente lo mismo con el.

Necesita claves S3 de CDSE (https://eodata-s3keysmanager.dataspace.copernicus.eu)
en CDSE_S3_ACCESS_KEY y CDSE_S3_SECRET_KEY. No son las de CDSE_CLIENT_ID.
"""
from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from src.ingesta.cdse import (BBOX_IBERIA, buscar_items, desfase_dias, fecha_del_item,
                              ultimas_versiones)

SERVIDOR_S3 = "eodata.dataspace.copernicus.eu"
# Conexiones S3 a la vez. CDSE limita las de una cuenta normal a cuatro.
HILOS = 4
ESPERAS = (2.0, 5.0, 15.0, 45.0)
# HDF5 no admite dos hilos escribiendo a la vez, ni en ficheros distintos
# ("NetCDF: HDF error"). La red va en paralelo; la escritura, de una en una.
_ESCRITURA = threading.Lock()

# coleccion NetCDF -> (coleccion COG, {variable del cubo: nombre del asset})
COLECCIONES = {
    "clms_ndvi_global_300m_10daily_v3_nc":
        ("clms_ndvi_global_300m_10daily_v3_cog", {"NDVI": "ndvi"}),
    "clms_lai_global_300m_10daily_v2_nc":
        ("clms_lai_global_300m_10daily_v2_cog", {"LAI": "lai"}),
    "clms_swi_global_12.5km_daily_v4_nc":
        ("clms_swi_global_12.5km_daily_v4_cog", {"SWI_001": "swi001", "SWI_020": "swi020"}),
    "clms_swi_global_12.5km_daily_v3_nc":
        ("clms_swi_global_12.5km_daily_v3_cog", {"SWI_001": "swi001", "SWI_020": "swi020"}),
    "clms_lst_global_3km_hourly_v3_nc":
        ("clms_lst_global_3km_hourly_v3_cog", {"LST": "lst"}),
}


def _normalizar(item: dict, coleccion_nc: str, bandas: dict) -> dict:
    salida = {}
    for variable, nombre in bandas.items():
        activo = item.get("assets", {}).get(nombre)
        if not activo:
            raise KeyError(f"El item {item.get('id')} no trae la banda '{nombre}'. "
                           f"Las que tiene: {sorted(item.get('assets', {}))}")
        if "nodata" not in activo or "raster:scale" not in activo:
            raise KeyError(f"La banda '{nombre}' de {item.get('id')} no declara escala o "
                           "nodata: sin ellas saldrian valores crudos con pinta de buenos.")
        salida[variable] = {"href": activo["href"],
                            "escala": float(activo["raster:scale"]),
                            "offset": float(activo.get("raster:offset", 0.0)),
                            "nodata": float(activo["nodata"])}
    return {"id": item["id"], "fecha": fecha_del_item(item, coleccion_nc), "bandas": salida}


def buscar(coleccion_nc: str, inicio, fin, **kw) -> list[dict]:
    """Como `cdse.buscar_items`, sobre la coleccion COG equivalente."""
    if coleccion_nc not in COLECCIONES:
        raise KeyError(f"{coleccion_nc} no tiene equivalente COG declarado en cog.COLECCIONES.")
    coleccion, bandas = COLECCIONES[coleccion_nc]
    return ultimas_versiones(buscar_items(
        coleccion, inicio, fin, antes=desfase_dias(coleccion_nc),
        normalizar=lambda i: _normalizar(i, coleccion_nc, bandas), **kw))


def _entorno(href: str):
    """rasterio.Env para leer `href`: con claves si es S3, sin nada si es local."""
    import rasterio

    comunes = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tiff",
               "GDAL_HTTP_MULTIRANGE": "YES", "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
               "GDAL_HTTP_TIMEOUT": "120", "GDAL_HTTP_CONNECTTIMEOUT": "30"}
    if not href.startswith("s3://"):
        return rasterio.Env(**comunes)
    from rasterio.session import AWSSession

    claves = {n: os.environ.get(n) for n in ("CDSE_S3_ACCESS_KEY", "CDSE_S3_SECRET_KEY")}
    faltan = [n for n, v in claves.items() if not v]
    if faltan:
        raise RuntimeError(f"Faltan {' y '.join(faltan)}. Se crean en "
                           "https://eodata-s3keysmanager.dataspace.copernicus.eu")
    servidor = os.environ.get("CDSE_S3_ENDPOINT", SERVIDOR_S3)
    return rasterio.Env(
        AWSSession(aws_access_key_id=claves["CDSE_S3_ACCESS_KEY"],
                   aws_secret_access_key=claves["CDSE_S3_SECRET_KEY"],
                   region_name="default", endpoint_url=servidor),
        AWS_VIRTUAL_HOSTING="FALSE",
        AWS_HTTPS="NO" if servidor.startswith(("localhost", "127.0.0.1")) else "YES", **comunes)


def leer_ventana(banda: dict, bbox=BBOX_IBERIA):
    """(valores, lat, lon) de las celdas cuyo CENTRO cae en `bbox`, ya en unidades.

    Solo se enmascara `nodata`, que es lo que hace xarray con el `_FillValue` del
    NetCDF: los dos caminos tienen que dar el mismo campo.
    """
    import rasterio
    from rasterio.windows import Window

    with _entorno(banda["href"]), rasterio.open(banda["href"]) as src:
        if src.crs is None or src.crs.to_epsg() != 4326:
            raise ValueError(f"{banda['href']} no esta en EPSG:4326 sino en {src.crs}")
        t = src.transform
        lon = t.c + (np.arange(src.width) + 0.5) * t.a
        lat = t.f + (np.arange(src.height) + 0.5) * t.e
        oeste, sur, este, norte = bbox
        cols = np.flatnonzero((lon >= oeste) & (lon <= este))
        fils = np.flatnonzero((lat >= sur) & (lat <= norte))
        if not len(cols) or not len(fils):
            raise ValueError(f"{banda['href']} no cubre {bbox}")
        crudo = src.read(1, window=Window(cols[0], fils[0], len(cols), len(fils)))
    valores = crudo.astype(np.float32) * np.float32(banda["escala"]) + np.float32(banda["offset"])
    valores[crudo == banda["nodata"]] = np.nan
    return valores, lat[fils], lon[cols]


def descargar(item: dict, destino, dormir=time.sleep, **_) -> Path:
    """La ventana de Iberia de las bandas del item, en un NetCDF. Atomico."""
    import xarray as xr

    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    campos = {}
    for variable, banda in item["bandas"].items():
        for espera in (*ESPERAS, None):
            try:
                valores, lat, lon = leer_ventana(banda)
                break
            except (OSError, ValueError) as e:      # RasterioIOError es OSError
                # Una clave mala o un objeto que no existe no se arregla esperando.
                fijo = isinstance(e, ValueError) or any(
                    s in str(e) for s in ("InvalidAccessKeyId", "SignatureDoesNotMatch",
                                          "AccessDenied", "403", "404", "does not exist"))
                if espera is None or fijo:
                    raise
                dormir(espera)
        campos[variable] = (("lat", "lon"), valores)
    tmp = destino.with_suffix(destino.suffix + ".tmp")
    tmp.unlink(missing_ok=True)
    try:
        with _ESCRITURA:
            xr.Dataset(campos, coords={"lat": lat, "lon": lon}).to_netcdf(tmp)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(destino)
    return destino


def buscar_y_precargar(area, hilos: int = HILOS):
    """Un `_buscar` para `clms.proveer_mes` que deja las ventanas ya bajadas.

    `proveer_mes` va fichero a fichero, y un mes de LST son 744: en serie, casi
    todo el tiempo es espera de red. Se bajan antes, `hilos` a la vez, en la
    misma area de paso, y `proveer_mes` los encuentra puestos.
    """
    area = Path(area)

    def _buscar(coleccion, inicio, fin):
        # `proveer_mes` solo lee la ultima version de cada fecha: no bajar el resto.
        items = ultimas_versiones(buscar(coleccion, inicio, fin))
        t0 = time.time()
        with ThreadPoolExecutor(hilos) as grupo:
            for f in [grupo.submit(descargar, i, area / f"{i['id']}.nc") for i in items
                      if not (area / f"{i['id']}.nc").exists()]:
                f.result()
        print(f"      {coleccion.split('_global')[0]}: {len(items)} ficheros, "
              f"{time.time() - t0:.0f} s", flush=True)
        return items

    return _buscar


def proveer_mes(anyo: int, mes: int, estaticas, area_de_paso=None, **kw) -> dict:
    """`clms.proveer_mes` leyendo por ventanas. Mismos argumentos y salida."""
    from src.ingesta import clms

    area = Path(area_de_paso) if area_de_paso else clms.area_de_paso_por_defecto()
    area.mkdir(parents=True, exist_ok=True)
    return clms.proveer_mes(anyo, mes, estaticas, area_de_paso=area,
                            _buscar=buscar_y_precargar(area), _descargar=descargar, **kw)
