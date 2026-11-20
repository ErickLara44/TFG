"""La exportacion de los incendios de EFFIS de 2023-2024 para la web.

Sin disco externo: una tabla de celdas y unos poligonos inventados sobre el
cubo sintetico. La exportacion de verdad la lanza el controlador.
"""
import json

import numpy as np
import pandas as pd
import pyproj
import pytest

from scripts import exportar_incendios_registrados as E
from src.grid import celda_desde_xy
from tests.ayudas_api import estaticas_de

A_3035 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)


@pytest.fixture
def rejilla(synthetic_datacube):
    ds = synthetic_datacube.copy(deep=True)
    ds["is_spain"].values[:] = 1.0
    return estaticas_de(ds)


def _eventos(filas):
    """filas: (fire_id, t_idx, y_idx, x_idx, fecha, area)."""
    return pd.DataFrame({
        "fire_id": [f[0] for f in filas], "t_idx": [f[1] for f in filas],
        "y_idx": [f[2] for f in filas], "x_idx": [f[3] for f in filas],
        "date": pd.to_datetime([f[4] for f in filas]),
        "area_ha": [f[5] for f in filas],
        "year": [int(f[4][:4]) for f in filas],
    })


def _poligono(rejilla, fid, fil, col, lado=2):
    """Un cuadrado de `lado` celdas con la esquina NO en (fil, col), en EPSG:3035,
    con un escalon de 20 m en un lado: lo que la simplificacion tiene que quitar."""
    x0, y0 = float(rejilla.x.values[col]), float(rejilla.y.values[fil])
    x1, y1 = x0 + lado * 1000.0, y0 - lado * 1000.0
    anillo = [[x0, y0], [x0 + 500.0, y0 + 20.0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
    return {"type": "Feature", "properties": {"id": fid},
            "geometry": {"type": "MultiPolygon", "coordinates": [[anillo]]}}


def _poligonos(*features):
    return {"type": "FeatureCollection", "features": list(features)}


# --- Que celda se consulta ---

def test_la_celda_de_consulta_es_la_mas_centrica_de_las_quemadas():
    todas = np.ones((80, 80), dtype=bool)
    en_cruz = [(10, 11), (11, 10), (11, 11), (11, 12), (12, 11)]
    assert E.celda_de_consulta(en_cruz, todas) == (11, 11)
    # En una L el centroide (10,6; 10,6) cae FUERA del incendio: se consulta
    # la celda quemada mas cercana a el, no el centroide.
    en_ele = [(10, 10), (10, 11), (10, 12), (11, 10), (12, 10)]
    assert E.celda_de_consulta(en_ele, todas) in en_ele
    assert E.celda_de_consulta([(5, 5)], todas) == (5, 5)


def test_un_empate_se_resuelve_siempre_igual():
    todas = np.ones((80, 80), dtype=bool)
    cuadrado = [(11, 11), (10, 11), (11, 10), (10, 10)]     # las cuatro, a la misma distancia
    assert E.celda_de_consulta(cuadrado, todas) == (10, 10)
    assert E.celda_de_consulta(cuadrado[::-1], todas) == (10, 10)


def test_no_se_elige_una_celda_que_no_es_de_espanya():
    """La API rechaza las celdas de fuera de `is_spain`: elegir una dejaria un
    incendio en el mapa que al pincharlo da un aviso."""
    mascara = np.ones((80, 80), dtype=bool)
    mascara[10, 10] = False
    assert E.celda_de_consulta([(10, 10), (10, 11), (11, 10)], mascara) in {(10, 11), (11, 10)}
    mascara[:] = False
    assert E.celda_de_consulta([(10, 10)], mascara) is None


def test_el_centro_exportado_vuelve_a_caer_en_la_misma_celda(rejilla):
    """Es lo que une el fichero con la API: la web manda lat/lon, y
    `celda_desde_xy` tiene que devolver la celda que se eligio aqui."""
    for fil, col in [(0, 0), (40, 40), (79, 79), (12, 67)]:
        lat, lon = E.centro_de_celda(rejilla, fil, col)
        x, y = A_3035.transform(lon, lat)
        assert celda_desde_xy(rejilla, x, y) == (fil, col)


# --- El fichero ---

def test_solo_salen_los_incendios_del_periodo_de_test(rejilla):
    eventos = _eventos([
        (1, 100, 10, 10, "2022-08-01", 50.0),
        (2, 200, 20, 20, "2023-07-15", 120.0),
        (3, 300, 30, 30, "2024-09-02", 75.0),
    ])
    poligonos = _poligonos(*(_poligono(rejilla, i, 10 * i, 10 * i) for i in (1, 2, 3)))

    coleccion, recuento = E.construir(eventos, poligonos, rejilla)

    assert [f["properties"]["id"] for f in coleccion["features"]] == [2, 3]
    assert recuento == {"incendios": 2, "sin_poligono": 0, "sin_celda_en_espanya": 0,
                        "geometria_invalida": 0}


def test_cada_incendio_lleva_su_fecha_su_area_y_su_celda(rejilla):
    eventos = _eventos([(7, 200, 20, 20, "2023-07-15", 120.0),
                        (7, 200, 20, 21, "2023-07-15", 120.0),
                        (7, 200, 21, 20, "2023-07-15", 120.0)])

    coleccion, _ = E.construir(eventos, _poligonos(_poligono(rejilla, 7, 20, 20)), rejilla)
    p = coleccion["features"][0]["properties"]

    assert set(p) == {"id", "inicio", "area_ha", "fil", "col", "lat", "lon"}
    assert (p["id"], p["inicio"], p["area_ha"]) == (7, "2023-07-15", 120.0)
    assert (p["fil"], p["col"]) == (20, 20)
    x, y = A_3035.transform(p["lon"], p["lat"])
    assert celda_desde_xy(rejilla, x, y) == (20, 20)


def test_el_poligono_sale_en_grados_y_simplificado(rejilla):
    eventos = _eventos([(7, 200, 20, 20, "2023-07-15", 120.0)])

    coleccion, _ = E.construir(eventos, _poligonos(_poligono(rejilla, 7, 20, 20)), rejilla)
    geometria = coleccion["features"][0]["geometry"]
    anillo = geometria["coordinates"][0]
    if geometria["type"] == "MultiPolygon":
        anillo = anillo[0]

    assert len(anillo) == 5, "el escalon de 20 m desaparece: quedan las 4 esquinas y el cierre"
    lon, lat = anillo[0]
    assert -11.0 < lon < 5.0 and 35.0 < lat < 46.0, "grados, y en orden [lon, lat]"
    assert all(len(str(c).split(".")[-1]) <= 5 for punto in anillo for c in punto)


def test_un_incendio_sin_poligono_se_cuenta_y_no_sale(rejilla):
    eventos = _eventos([(7, 200, 20, 20, "2023-07-15", 120.0),
                        (8, 210, 30, 30, "2023-07-25", 60.0)])

    coleccion, recuento = E.construir(eventos, _poligonos(_poligono(rejilla, 7, 20, 20)), rejilla)

    assert len(coleccion["features"]) == 1
    assert recuento["sin_poligono"] == 1


def test_el_fichero_es_json_compacto_y_tiene_tope(rejilla, tmp_path):
    eventos = _eventos([(7, 200, 20, 20, "2023-07-15", 120.0)])
    coleccion, _ = E.construir(eventos, _poligonos(_poligono(rejilla, 7, 20, 20)), rejilla)

    salida = tmp_path / "publico" / "incendios_registrados.json"
    tamanyo = E.escribir(coleccion, salida)

    assert salida.stat().st_size == tamanyo
    assert json.loads(salida.read_text(encoding="utf-8"))["features"][0]["properties"]["id"] == 7
    assert ", " not in salida.read_text(encoding="utf-8").split('"features"')[1][:200]
    with pytest.raises(RuntimeError, match="tope"):
        E.escribir(coleccion, tmp_path / "otro.json", tope_bytes=10)
    assert not (tmp_path / "otro.json").exists()


# --- Geometrias que el redondeo estropea ---

def _con_agujero_de_un_metro(rejilla, fid, fil, col):
    """El cuadrado de `_poligono` (sin el escalon) con un agujero de unos centimetros, que el redondeo colapsa."""
    x0, y0 = float(rejilla.x.values[col]), float(rejilla.y.values[fil])
    x1, y1 = x0 + 2000.0, y0 - 2000.0
    exterior = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
    cx, cy = x0 + 1000.0, y0 - 1000.0
    agujero = [[cx, cy], [cx + 0.3, cy], [cx + 0.3, cy + 0.3], [cx, cy + 0.3], [cx, cy]]
    return {"type": "Feature", "properties": {"id": fid},
            "geometry": {"type": "Polygon", "coordinates": [exterior, agujero]}}


def test_un_agujero_diminuto_se_quita_y_el_incendio_sale(rejilla):
    from shapely.geometry import shape

    eventos = _eventos([(7, 200, 20, 20, "2023-07-15", 120.0)])
    poligonos = _poligonos(_con_agujero_de_un_metro(rejilla, 7, 20, 20))

    coleccion, recuento = E.construir(eventos, poligonos, rejilla)

    assert len(coleccion["features"]) == 1
    assert recuento["geometria_invalida"] == 0
    geometria = coleccion["features"][0]["geometry"]
    assert geometria["type"] in {"Polygon", "MultiPolygon"}
    forma = shape(geometria)
    assert forma.is_valid and not forma.is_empty
    poligonos_de_salida = [forma] if geometria["type"] == "Polygon" else list(forma.geoms)
    assert all(len(p.interiors) == 0 for p in poligonos_de_salida)


def test_una_geometria_invalida_sin_remedio_no_se_publica_y_se_cuenta(rejilla):
    x0, y0 = float(rejilla.x.values[20]), float(rejilla.y.values[20])
    corbata = [[x0, y0], [x0 + 2000.0, y0 - 2000.0], [x0 + 2000.0, y0],
               [x0, y0 - 2000.0], [x0, y0]]          # se cruza a si mismo
    malo = {"type": "Feature", "properties": {"id": 7},
            "geometry": {"type": "Polygon", "coordinates": [corbata]}}
    eventos = _eventos([(7, 200, 20, 20, "2023-07-15", 120.0),
                        (8, 210, 30, 30, "2023-07-25", 60.0)])

    coleccion, recuento = E.construir(
        eventos, _poligonos(malo, _poligono(rejilla, 8, 30, 30)), rejilla)

    assert [f["properties"]["id"] for f in coleccion["features"]] == [8]
    assert recuento == {"incendios": 2, "sin_poligono": 0, "sin_celda_en_espanya": 0,
                        "geometria_invalida": 1}
