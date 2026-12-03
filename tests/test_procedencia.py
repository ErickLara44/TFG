"""La hoja de condiciones dice de donde sale cada lectura, y la ruta del cubo no cambia.

Dos cosas que fija este fichero:

  1. Introducir las "fuentes" del tensor (`FuenteCubo`) es una refactorizacion:
     el tensor de la ruta del cubo tiene que ser el mismo, byte a byte.

  2. Las lecturas que ensenya la interfaz salian de `.sel(method="nearest")`,
     o sea de la coordenada mas cercana: media celda de desfase con el parche
     que evalua el modelo, el mismo defecto que `src/grid.py` existe para
     evitar. En el punto de prueba la elevacion ensenyada era la de la celda
     (41, 40) y el modelo evaluaba la (40, 40).
"""
import asyncio
import hashlib

import numpy as np
import pytest

from src.api import data_fetcher as df
from tests.ayudas_api import COL, FIL, LAT, LON, ULTIMO_DIA, preparar_fetcher

# sha256 del tensor (1, 3, 37, 64, 64) float32 que daba `get_ignition_tensor`
# ANTES de introducir las fuentes, medido el 20-11-2026 sobre el cubo sintetico
# de conftest.py (semilla 42) con el clima de `registros_de_clima`.
SHA_DE_ANTES = "d869c128dd35418286f6981059c64ba1b96e4a9c8c22d23abc54e144481ea4b0"
SUMA_DE_ANTES = 38111350.36704109


def _consulta(monkeypatch, tmp_path, ds, dia=ULTIMO_DIA):
    preparar_fetcher(monkeypatch, tmp_path, ds)
    # Con el CORINE de 2018 y sin retardo, que es como se entreno v2 y lo que
    # fijan estas pruebas; el contrato de los modelos nuevos tiene las suyas en
    # tests/test_contrato_del_modelo_en_la_api.py.
    return asyncio.run(df.get_ignition_tensor(LAT, LON, dia, clc="2018", retardo_vegetacion=0))


def _fila(meta, clave):
    return next(v for v in meta["variables"] if v["clave"] == clave)


def test_la_ruta_del_cubo_da_el_mismo_tensor_que_antes(
        monkeypatch, tmp_path, synthetic_datacube):
    tensor, _ = _consulta(monkeypatch, tmp_path, synthetic_datacube)

    assert float(tensor.astype(np.float64).sum()) == pytest.approx(SUMA_DE_ANTES, rel=1e-9)
    assert hashlib.sha256(np.ascontiguousarray(tensor).tobytes()).hexdigest() == SHA_DE_ANTES


def test_la_hoja_trae_las_trece_lecturas_en_orden(monkeypatch, tmp_path, synthetic_datacube):
    _, meta = _consulta(monkeypatch, tmp_path, synthetic_datacube)

    assert [v["clave"] for v in meta["variables"]] == [
        "temperatura", "humedad", "viento", "direccion", "precipitacion",
        "elevacion", "bosque",
        "fwi", "ndvi", "lai", "swi_001", "swi_020", "lst",
    ]
    for fila in meta["variables"]:
        assert set(fila) == {"clave", "etiqueta", "valor", "unidad", "decimales", "grupo",
                             "fuente", "fecha_dato", "antiguedad_dias", "respaldo", "retardo_dias"}


def test_las_lecturas_salen_de_la_celda_que_evalua_el_modelo(
        monkeypatch, tmp_path, synthetic_datacube):
    ds = synthetic_datacube
    _, meta = _consulta(monkeypatch, tmp_path, ds)

    de_la_celda = float(ds["elevation_mean"].values[FIL, COL])
    de_la_vecina = float(ds["elevation_mean"].values[FIL + 1, COL])
    assert de_la_celda != pytest.approx(de_la_vecina), "el test no distinguiria las dos"

    assert _fila(meta, "elevacion")["valor"] == pytest.approx(de_la_celda)
    assert meta["celda"]["fil"] == FIL and meta["celda"]["col"] == COL
    assert len(meta["celda"]["bordes"]) == 5


def test_las_unidades_son_las_que_se_leen(monkeypatch, tmp_path, synthetic_datacube):
    ds = synthetic_datacube
    _, meta = _consulta(monkeypatch, tmp_path, ds)

    # El clima falso da 4 m/s: 14,4 km/h.
    assert _fila(meta, "viento")["valor"] == pytest.approx(14.4)
    assert _fila(meta, "viento")["unidad"] == "km/h"
    # El bosque es una fraccion en el cubo y un porcentaje en la hoja.
    fraccion = float(ds["CLC_2018_forest_proportion"].values[FIL, COL])
    assert _fila(meta, "bosque")["valor"] == pytest.approx(100.0 * fraccion)
    # LST llega en kelvin y se lee en grados.
    kelvin = float(ds["LST"].values[14, FIL, COL])
    assert _fila(meta, "lst")["valor"] == pytest.approx(kelvin - 273.15, abs=1e-3)


def test_el_fwi_de_la_hoja_es_el_que_ve_el_modelo(monkeypatch, tmp_path, synthetic_datacube):
    """El FWI que se ensenyaba se calculaba con 7 dias de Open-Meteo arrancando
    de FFMC 85 / DMC 6 / DC 15; el que entra al modelo es el de CEMS, del cubo.
    Eran dos numeros distintos con el mismo nombre (M7 del diseno)."""
    ds = synthetic_datacube
    _, meta = _consulta(monkeypatch, tmp_path, ds)

    assert _fila(meta, "fwi")["valor"] == pytest.approx(float(ds["FWI"].values[14, FIL, COL]))
    assert _fila(meta, "fwi")["fuente"] == "IberFire"


def test_cada_lectura_dice_de_donde_sale_y_de_que_fecha(
        monkeypatch, tmp_path, synthetic_datacube):
    _, meta = _consulta(monkeypatch, tmp_path, synthetic_datacube)

    temperatura = _fila(meta, "temperatura")
    assert temperatura["fuente"] == "Open-Meteo · archivo"
    assert temperatura["fecha_dato"] == ULTIMO_DIA
    assert temperatura["antiguedad_dias"] == 0

    elevacion = _fila(meta, "elevacion")
    assert elevacion["fuente"] == "IberFire"
    assert elevacion["fecha_dato"] is None and elevacion["antiguedad_dias"] is None

    for clave in ("fwi", "ndvi", "lai", "swi_001", "swi_020", "lst"):
        fila = _fila(meta, clave)
        assert fila["fuente"] == "IberFire"
        assert fila["fecha_dato"] == ULTIMO_DIA
        assert fila["antiguedad_dias"] == 0
        assert fila["respaldo"] is False

    assert meta["ruta"] == "cubo"
    assert meta["ultimo_dia"] == ULTIMO_DIA


def test_un_hueco_se_manda_como_null_no_como_cero(monkeypatch, tmp_path, synthetic_datacube):
    """NaN no es JSON, y un cero seria un dato inventado: NDVI 0 es suelo desnudo."""
    ds = synthetic_datacube.copy(deep=True)
    ds["NDVI"].values[14, FIL, COL] = np.nan
    # Un relleno de sensor fuera del rango fisico de LST (170-350 K).
    ds["LST"].values[14, FIL, COL] = 0.0

    _, meta = _consulta(monkeypatch, tmp_path, ds)

    assert _fila(meta, "ndvi")["valor"] is None
    assert _fila(meta, "lst")["valor"] is None
    assert _fila(meta, "ndvi")["fecha_dato"] == ULTIMO_DIA, "el hueco sigue teniendo fecha"


def test_un_punto_fuera_de_la_rejilla_se_rechaza_con_un_mensaje(synthetic_datacube):
    """`celda_desde_xy` no recorta al dominio: sin esta guarda, un punto en el
    mar al sur de la rejilla daba un parche de alto negativo y numpy reventaba
    con "negative dimensions are not allowed", lejos de la causa."""
    with pytest.raises(ValueError, match="fuera de la rejilla"):
        df.situar(synthetic_datacube, 36.0, -5.096254826536383)
