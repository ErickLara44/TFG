"""La API lee los datos como se leyeron al entrenar el modelo que sirve.

Auditoria del 03-12-2026: CLC_2018 ya traia quemados los fuegos de 2015-2017
(A3), y NDVI y LAI miraban al futuro, porque el cubo asigna cada compuesto
decenal a dias anteriores a sus imagenes. Los modelos nuevos se entrenan con el
CORINE anterior a los fuegos de cada anyo y con la vegetacion de 20 dias antes.
El checkpoint lo declara (`clc`, `retardo_vegetacion`, junto a `relleno`) y la
API tiene que leer igual; sin las claves, como se entreno v2: CLC_2018 y sin
retardo.
"""
import asyncio
import datetime
import json

import numpy as np
import pandas as pd
import pyproj
import pytest
import torch

import src.api.consulta as consulta
import src.api.data_fetcher as df
from src.api import inference as inf
from src.features import (CLC_ACTUAL, IGNITION_CHANNELS, IGNITION_FEATURES,
                          N_IGNITION_CHANNELS, RELLENO_ACTUAL, RETARDO_VEGETACION)
from tests.test_higiene_fetcher import _fake_climate_records

FIL, COL = 40, 40
CLC = [v for v in IGNITION_FEATURES if v.startswith("CLC_2018_")]


def _canal(var):
    return IGNITION_CHANNELS.index(var)


@pytest.fixture
def pedir(monkeypatch, tmp_path):
    """`pedir(ds, fecha, **contrato)` -> (tensor, meta) de `get_ignition_tensor`."""
    ruta = tmp_path / "ignition_stats.json"
    ruta.write_text(json.dumps({c: {"mean": 0.0, "std": 1.0} for c in IGNITION_CHANNELS}))
    monkeypatch.setattr(df, "IGNITION_STATS_PATH", ruta)
    monkeypatch.setattr(df, "__ignition_stats_cache", None)

    async def clima(lat, lon, end_date, n_days=7):
        return _fake_climate_records(end_date, n_days)
    monkeypatch.setattr(df, "fetch_climate_window", clima)

    def _pedir(ds, fecha, **contrato):
        monkeypatch.setattr(df, "get_datacube", lambda: ds)
        lon, lat = pyproj.Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True) \
            .transform(float(ds.x.values[COL]) + 500.0, float(ds.y.values[FIL]) - 500.0)
        return asyncio.run(df.get_ignition_tensor(lat, lon, fecha, **contrato))
    return _pedir


# --- La vegetacion, con retardo ---------------------------------------------

def test_ndvi_y_lai_se_leen_veinte_dias_antes_y_lo_demas_no(pedir, synthetic_datacube):
    ds = synthetic_datacube                      # 2020-06-01 .. 2020-07-10
    con, _ = pedir(ds, "2020-07-05", retardo_vegetacion=20, clc="2018")
    sin, _ = pedir(ds, "2020-07-05", retardo_vegetacion=0, clc="2018")
    antes, _ = pedir(ds, "2020-06-15", retardo_vegetacion=0, clc="2018")
    for var in ("NDVI", "LAI"):
        c = _canal(var)
        np.testing.assert_array_equal(con[0, :, c], antes[0, :, c])
        assert not np.array_equal(con[0, :, c], sin[0, :, c])
    for var in ("FWI", "SWI_001", "LST"):
        c = _canal(var)
        np.testing.assert_array_equal(con[0, :, c], sin[0, :, c])


def test_antes_del_principio_del_cubo_se_repite_el_primer_dia(pedir, synthetic_datacube):
    ds = synthetic_datacube
    con, _ = pedir(ds, "2020-06-10", retardo_vegetacion=20, clc="2018")
    primero, _ = pedir(ds, "2020-06-01", retardo_vegetacion=0, clc="2018")
    c = _canal("NDVI")
    np.testing.assert_array_equal(con[0, :, c], primero[0, :, c])


def test_sin_retardo_el_tensor_es_el_de_siempre(pedir, synthetic_datacube):
    ds = synthetic_datacube
    v2, _ = pedir(ds, "2020-07-05", retardo_vegetacion=0, clc="2018", relleno="cero")
    c = _canal("NDVI")
    t0 = int(np.abs(ds.time.values - np.datetime64("2020-07-05")).argmin())
    esperado = ds["NDVI"].values[t0 - 2:t0 + 1, FIL - 32:FIL + 32, COL - 32:COL + 32]
    np.testing.assert_allclose(v2[0, :, c], np.nan_to_num(esperado), rtol=1e-6)


def test_la_hoja_dice_de_que_dia_es_la_vegetacion_y_no_la_da_por_vieja(pedir, synthetic_datacube):
    _, meta = pedir(synthetic_datacube, "2020-07-05", retardo_vegetacion=20, clc="2018")
    filas = {v["clave"]: v for v in meta["variables"]}
    # El dato es el del 15-06 a proposito: no es un dato atrasado.
    assert filas["ndvi"]["fecha_dato"] == "2020-06-15"
    assert filas["ndvi"]["retardo_dias"] == 20
    assert filas["ndvi"]["antiguedad_dias"] == 0
    assert filas["lai"]["retardo_dias"] == 20
    assert filas["fwi"]["fecha_dato"] == "2020-07-05"
    assert filas["fwi"]["retardo_dias"] == 0
    assert filas["temperatura"]["retardo_dias"] == 0


def test_en_vivo_la_vegetacion_se_busca_veinte_dias_antes(monkeypatch, tmp_path, synthetic_datacube):
    pedidos = []

    def leer(almacen, var, dia, y_s, y_e, x_s, x_e):
        pedidos.append((var, dia))
        return (np.zeros((y_e - y_s, x_e - x_s), np.float32), dia, "CLMS", None)
    monkeypatch.setattr(df.recorte, "leer_con_origen", leer)

    fuente = df.FuenteEnVivo(synthetic_datacube, tmp_path, "2026-08-10")
    fuente.dinamica("NDVI", 3, 0, 4, 0, 4, retardo=20)
    fuente.dinamica("FWI", 3, 0, 4, 0, 4)
    d = datetime.date
    assert [dia for var, dia in pedidos if var == "NDVI"] == [d(2026, 7, 19), d(2026, 7, 20), d(2026, 7, 21)]
    assert [dia for var, dia in pedidos if var == "FWI"] == [d(2026, 8, 8), d(2026, 8, 9), d(2026, 8, 10)]


# --- El CORINE, anterior a los fuegos del anyo ------------------------------

def _con_inventarios(ds, inicio):
    """El cubo sintetico con otra fecha de inicio y un valor distinto por inventario."""
    ds = ds.assign_coords(time=pd.date_range(inicio, periods=ds.sizes["time"], freq="D"))
    forma = (ds.sizes["y"], ds.sizes["x"])
    for inventario, valor in (("2006", 0.06), ("2012", 0.12), ("2018", 0.18)):
        for var in CLC:
            ds[var.replace("2018", inventario)] = (("y", "x"), np.full(forma, valor, np.float32))
    return ds


def _como_si_2018_fuera(ds, inventario):
    ds = ds.copy()
    for var in CLC:
        ds[var] = ds[var.replace("2018", inventario)]
    return ds


@pytest.mark.parametrize("inicio, fecha, inventario", [
    ("2013-06-01", "2013-06-15", "2006"),
    ("2016-06-01", "2016-06-15", "2012"),
    ("2018-12-01", "2018-12-31", "2012"),    # predice el 01-01-2019: manda t0
    ("2018-12-01", "2019-01-02", "2018"),
])
def test_cada_anyo_lee_el_corine_anterior_a_sus_fuegos(pedir, synthetic_datacube,
                                                       inicio, fecha, inventario):
    ds = _con_inventarios(synthetic_datacube, inicio)
    por_anyo, _ = pedir(ds, fecha, clc="por_anyo", retardo_vegetacion=0)
    esperado, _ = pedir(_como_si_2018_fuera(ds, inventario), fecha, clc="2018", retardo_vegetacion=0)
    np.testing.assert_array_equal(por_anyo, esperado)


def test_con_clc_2018_se_lee_el_de_2018_sea_el_anyo_que_sea(pedir, synthetic_datacube):
    ds = _con_inventarios(synthetic_datacube, "2016-06-01")
    v2, _ = pedir(ds, "2016-06-15", clc="2018", retardo_vegetacion=0)
    nuevo, _ = pedir(ds, "2016-06-15", clc="por_anyo", retardo_vegetacion=0)
    c = _canal(CLC[0])
    assert not np.array_equal(v2[0, :, c], nuevo[0, :, c])


def test_sin_decir_nada_se_lee_como_el_entrenamiento_de_hoy(pedir, synthetic_datacube):
    ds = _con_inventarios(synthetic_datacube, "2016-06-01")
    por_defecto, _ = pedir(ds, "2016-07-05")
    explicito, _ = pedir(ds, "2016-07-05", relleno=RELLENO_ACTUAL, clc=CLC_ACTUAL,
                         retardo_vegetacion=RETARDO_VEGETACION)
    np.testing.assert_array_equal(por_defecto, explicito)


# --- El contrato lo declara el checkpoint -----------------------------------

def _servir(monkeypatch, tmp_path, **claves):
    from src.models.ignition import construir_modelo_ignicion

    modelo = construir_modelo_ignicion("convlstm", N_IGNITION_CHANNELS, 3, [8, 16])
    ruta = tmp_path / "modelo.pth"
    torch.save({"model_state_dict": modelo.state_dict(), "umbral": 0.3,
                "cuantiles": {"q90": 0.8, "q99": 0.95}, "n_channels": N_IGNITION_CHANNELS,
                "temporal_context": 3, "hidden_dims": [8, 16], **claves}, ruta)
    monkeypatch.setattr(inf, "MODEL_SAVE_PATH", ruta)
    monkeypatch.setattr(inf, "_ignition_model", None)
    monkeypatch.setattr(inf, "_ignition_meta", None)


def test_un_checkpoint_sin_las_claves_se_sirve_como_se_entreno_v2(monkeypatch, tmp_path):
    _servir(monkeypatch, tmp_path)
    assert inf.clc_del_modelo() == "2018"
    assert inf.retardo_del_modelo() == 0
    assert inf.contrato_del_modelo() == {"relleno": "cero", "clc": "2018", "retardo_vegetacion": 0}


def test_un_checkpoint_nuevo_declara_su_contrato(monkeypatch, tmp_path):
    _servir(monkeypatch, tmp_path, relleno="media", clc="por_anyo", retardo_vegetacion=20)
    assert inf.contrato_del_modelo() == {"relleno": "media", "clc": "por_anyo", "retardo_vegetacion": 20}


def test_la_consulta_construye_el_tensor_con_el_contrato_del_modelo(monkeypatch, synthetic_datacube):
    ds = synthetic_datacube
    lon, lat = pyproj.Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True) \
        .transform(float(ds.x.values[COL]) + 500.0, float(ds.y.values[FIL]) - 500.0)
    contrato = {"relleno": "media", "clc": "por_anyo", "retardo_vegetacion": 20}
    monkeypatch.setattr(inf, "contrato_del_modelo", lambda: contrato)
    monkeypatch.setattr(df, "en_espanya", lambda *a: True)
    recibido = {}

    async def falso(lat, lon, fecha, fuente, **kw):
        recibido.update(kw)
        return "tensor", {}
    monkeypatch.setattr(df, "get_ignition_tensor", falso)

    fuente = df.FuenteCubo(ds, "2020-07-05")
    asyncio.run(consulta._tensor_de(fuente, lat, lon, datetime.date(2020, 7, 5)))
    assert recibido == contrato
