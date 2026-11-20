#!/usr/bin/env python3
"""Exporta los incendios de EFFIS de 2023-2024 a un fichero ligero para la web.

La web dibuja los incendios registrados del periodo de TEST (2023-2024: el
modelo no los vio al entrenar) y, al pinchar uno, consulta el modelo en su
celda y en su fecha de inicio. Esa consulta es la forma de "probar el modelo"
sobre un caso real: con la ventana acabada la vispera, la pregunta es si lo
veia venir el dia antes.

DE DONDE SALE CADA COSA
  - Fecha de inicio, area y celdas: `effis_fire_events.parquet` (disco
    externo). Es una tabla de CELDAS, una fila por celda quemada, con
    `fire_id, t_idx, y_idx, x_idx, area_ha, date, year`. Medido el 20-11-2026:
    31.169 filas, 1.420 incendios, y cada incendio trae un solo dia.
  - Poligono: el GeoJSON de EFFIS de `~/Erick/Uni/TFG/EFIIS BUENI/`, cruzado
    por `properties.id == fire_id` (los 585 de 2023-2024 cruzan). Esta en
    EPSG:3035, no en grados: se simplifica en metros y se reproyecta.

QUE CELDA SE CONSULTA
  El incendio ocupa varias celdas (mediana 4, hasta 150). Se consulta la mas
  cercana al centroide de las suyas que sea de España segun `is_spain`: es
  una celda quemada, es la mas central, y el modelo solo se entreno dentro
  de esa mascara. En caso de empate, la de menor (fila, columna). La web
  recibe el centro de esa celda en grados, que `celda_desde_xy` devuelve a
  la misma (fila, columna).

TAMANYO. Los poligonos son escalones de pixel MODIS de 250 m: 166.413 vertices
y 3,4 MB sin simplificar. Con 50 m de tolerancia quedan 15.751 vertices y
0,41 MB, con un error de area mediano del 2 % (medido). Son contexto sobre
una rejilla de 1 km: 50 m sobran.

Uso (con el disco externo conectado):
    python scripts/exportar_incendios_registrados.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.grid import resolucion
from src.paths import processed_dir

RAIZ = Path(__file__).resolve().parents[1]
RUTA_REJILLA = RAIZ / "data" / "datacube_static.nc"
RUTA_POLIGONOS = Path.home() / "Erick/Uni/TFG/EFIIS BUENI/beac5b0981234e8c9d3109bb549a36cc.json"
RUTA_SALIDA = RAIZ / "src" / "web" / "public" / "incendios_registrados.json"

ANYOS_DE_TEST = (2023, 2024)
TOLERANCIA_M = 50.0
DECIMALES = 5              # ~1 m en grados
TOPE_BYTES = 1_000_000     # si pasa de 1 MB, algo ha cambiado: se para

_A_4326 = pyproj.Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)


def celda_de_consulta(celdas, es_espanya) -> tuple[int, int] | None:
    """La celda (fil, col) del incendio en la que se consulta el modelo, o None.

    `celdas` es (n, 2) con (fil, col). Ver la cabecera del guion.
    """
    celdas = np.unique(np.asarray(celdas, dtype=np.int64), axis=0)   # ordena por (fil, col)
    validas = celdas[[bool(es_espanya[f, c]) for f, c in celdas]]
    if len(validas) == 0:
        return None
    centro = celdas.mean(axis=0)
    distancia = ((validas - centro) ** 2).sum(axis=1)
    fil, col = validas[int(np.argmin(distancia))]   # argmin se queda con el primero
    return int(fil), int(col)


def centro_de_celda(rejilla, fil: int, col: int) -> tuple[float, float]:
    """(lat, lon) del centro de la celda. Convencion de BORDE de src/grid.py."""
    res = resolucion(rejilla)
    x = float(rejilla.x.values[col]) + res / 2.0
    y = float(rejilla.y.values[fil]) - res / 2.0
    lon, lat = _A_4326.transform(x, y)
    return lat, lon


def _redondear(coordenadas, decimales):
    if coordenadas and isinstance(coordenadas[0], (int, float)):
        return [round(coordenadas[0], decimales), round(coordenadas[1], decimales)]
    return [_redondear(c, decimales) for c in coordenadas]


def _anillo_degenerado(anillo: list) -> bool:
    """Menos de 4 puntos distintos (cierre incluido) o area nula."""
    from shapely.geometry import Polygon

    distintos = {tuple(p) for p in anillo}
    return len(distintos) < 3 or Polygon(anillo).area == 0.0


def _sin_agujeros_degenerados(poligono: list) -> list:
    """`poligono` es [exterior, *agujeros]: se queda con el exterior y los agujeros que valgan."""
    return [poligono[0]] + [a for a in poligono[1:] if not _anillo_degenerado(a)]


def geometria_en_grados(geometria_3035: dict, tolerancia_m: float = TOLERANCIA_M,
                        decimales: int = DECIMALES) -> dict | None:
    """Simplifica en metros (EPSG:3035) y reproyecta a grados, [lon, lat] como GeoJSON.

    Tras redondear, un agujero que haya quedado degenerado (el redondeo a ~1 m
    colapsa los de ese tamano) se quita: el incendio se publica con su anillo
    exterior. Si la forma sigue vacia o invalida, devuelve None.
    """
    from shapely.geometry import mapping, shape
    from shapely.ops import transform

    forma = shape(geometria_3035).simplify(tolerancia_m, preserve_topology=True)
    if forma.is_empty:
        return None
    en_grados = mapping(transform(_A_4326.transform, forma))
    coordenadas = _redondear(en_grados["coordinates"], decimales)
    if en_grados["type"] == "Polygon":
        coordenadas = _sin_agujeros_degenerados(coordenadas)
    else:
        coordenadas = [_sin_agujeros_degenerados(p) for p in coordenadas]
    resultado = {"type": en_grados["type"], "coordinates": coordenadas}
    final = shape(resultado)
    if final.is_empty or not final.is_valid:
        return None
    return resultado


def construir(eventos: pd.DataFrame, poligonos: dict, rejilla,
              anyos=ANYOS_DE_TEST) -> tuple[dict, dict]:
    """`(coleccion GeoJSON, recuento)` de los incendios de `anyos`."""
    por_id = {f["properties"]["id"]: f["geometry"] for f in poligonos["features"]}
    es_espanya = rejilla["is_spain"].values > 0.5
    eventos = eventos[eventos["year"].isin(anyos)]

    features = []
    recuento = {"incendios": 0, "sin_poligono": 0, "sin_celda_en_espanya": 0,
                "geometria_invalida": 0}
    for fire_id, grupo in eventos.groupby("fire_id"):
        recuento["incendios"] += 1
        if fire_id not in por_id:
            recuento["sin_poligono"] += 1
            continue
        primer_dia = grupo[grupo["t_idx"] == grupo["t_idx"].min()]
        celda = celda_de_consulta(primer_dia[["y_idx", "x_idx"]].values, es_espanya)
        if celda is None:
            recuento["sin_celda_en_espanya"] += 1
            continue
        geometria = geometria_en_grados(por_id[fire_id])
        if geometria is None:
            recuento["geometria_invalida"] += 1
            continue
        lat, lon = centro_de_celda(rejilla, *celda)
        features.append({
            "type": "Feature",
            "properties": {
                "id": int(fire_id),
                "inicio": pd.Timestamp(primer_dia["date"].iloc[0]).date().isoformat(),
                "area_ha": float(primer_dia["area_ha"].iloc[0]),
                "fil": celda[0], "col": celda[1],
                "lat": round(lat, 6), "lon": round(lon, 6),
            },
            "geometry": geometria,
        })
    features.sort(key=lambda f: (f["properties"]["inicio"], f["properties"]["id"]))
    coleccion = {
        "type": "FeatureCollection",
        "descripcion": (
            "Incendios de EFFIS (>= 30 ha) de 2023-2024, el periodo de test del "
            "modelo de ignicion. lat/lon es el centro de la celda del datacubo "
            "en la que se consulta el modelo. Generado por "
            "scripts/exportar_incendios_registrados.py."),
        "fuente": "EFFIS/WILDFIRE Database, © European Union",
        "features": features,
    }
    return coleccion, recuento


def escribir(coleccion: dict, salida: Path, tope_bytes: int = TOPE_BYTES) -> int:
    texto = json.dumps(coleccion, ensure_ascii=False, separators=(",", ":"))
    tamanyo = len(texto.encode("utf-8"))
    if tamanyo > tope_bytes:
        raise RuntimeError(
            f"El fichero saldría de {tamanyo / 1e6:.2f} MB y el tope es "
            f"{tope_bytes / 1e6:.1f}. Medido el 20-11-2026 eran 0,45 MB: o han "
            "cambiado los datos de entrada o la simplificación no se está aplicando.")
    salida = Path(salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    temporal = salida.with_name(salida.name + ".tmp")
    temporal.write_text(texto, encoding="utf-8")
    temporal.replace(salida)
    return tamanyo


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eventos", default=None,
                    help="por defecto <IBERFIRE_PROCESSED_DIR>/effis_fire_events.parquet")
    ap.add_argument("--poligonos", default=RUTA_POLIGONOS)
    ap.add_argument("--salida", default=RUTA_SALIDA)
    args = ap.parse_args()

    eventos = pd.read_parquet(args.eventos or processed_dir() / "effis_fire_events.parquet")
    poligonos = json.loads(Path(args.poligonos).read_text(encoding="utf-8"))
    crs = poligonos.get("crs", {}).get("properties", {}).get("name", "")
    if "3035" not in crs:
        print(f"El GeoJSON declara el CRS {crs!r} y este guion espera EPSG:3035. "
              "Simplificar 50 'metros' sobre grados borraría los polígonos.")
        return 1

    with xr.open_dataset(RUTA_REJILLA) as rejilla:
        coleccion, recuento = construir(eventos, poligonos, rejilla)
    tamanyo = escribir(coleccion, Path(args.salida))

    print(f"{len(coleccion['features'])} incendios de {recuento['incendios']} "
          f"({recuento['sin_poligono']} sin polígono, "
          f"{recuento['sin_celda_en_espanya']} sin celda en España, "
          f"{recuento['geometria_invalida']} con geometría inválida) -> "
          f"{args.salida} ({tamanyo / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
