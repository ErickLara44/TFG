"""La consulta de ignicion de punta a punta, sin red, sin disco y sin FastAPI.

Fija el contrato de la respuesta de `POST /predict/ignition` y las tres cosas
que el diseno del 20-11-2026 cambia en el borde de la API:

  M6  la fecha que llega es el dia PARA EL QUE se predice; la ventana de
      entrada acaba la vispera;
  M4  la respuesta lleva los cortes de la escala;
  el rango de fechas llega hasta manyana.
"""
import asyncio
import datetime

import numpy as np
import pytest
import torch

from src.api import consulta
from src.api import data_fetcher as df
from src.api import inference as inf
from src.features import N_IGNITION_CHANNELS
from src.models.ignition import RobustFireIgnitionModel
from src.paths import LOCAL_DIR_ENV
from tests.ayudas_api import COL, FIL, LAT, LON, estaticas_de, preparar_fetcher

HOY = datetime.date(2026, 11, 20)
CORTES = {"moderado": 0.10, "alto": 0.30, "extremo": 0.70}


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    """Checkpoint sintetico con el contrato que escribe src/train.py."""
    modelo = RobustFireIgnitionModel(num_input_channels=N_IGNITION_CHANNELS,
                                     temporal_context=3, hidden_dims=[64, 128])
    ruta = tmp_path / "ignition_convlstm_v2.pth"
    torch.save({
        "model_state_dict": modelo.state_dict(),
        "umbral": CORTES["moderado"],
        "cuantiles": {"q90": CORTES["alto"], "q99": CORTES["extremo"]},
        "n_channels": N_IGNITION_CHANNELS, "temporal_context": 3,
        "hidden_dims": [64, 128],
    }, ruta)
    monkeypatch.setattr(inf, "MODEL_SAVE_PATH", ruta)
    monkeypatch.setattr(inf, "_ignition_model", None)
    monkeypatch.setattr(inf, "_ignition_meta", None)
    return ruta


@pytest.fixture
def cubo(synthetic_datacube):
    """El cubo sintetico, con la celda de prueba dentro de España."""
    ds = synthetic_datacube.copy(deep=True)
    ds["is_spain"].values[:] = 1.0
    return ds


@pytest.fixture
def api(monkeypatch, tmp_path, cubo, checkpoint):
    """Todo listo para llamar a `responder_ignicion`; devuelve los dias pedidos a la meteo."""
    pedidos = []
    preparar_fetcher(monkeypatch, tmp_path, cubo)
    # El ultimo dia del cubo sale de las estaticas: las del cubo sintetico,
    # para que la frontera entre rutas sea la suya (2020-07-10) y no la real.
    monkeypatch.setattr(df, "get_estaticas", lambda: estaticas_de(cubo))
    monkeypatch.setenv(LOCAL_DIR_ENV, str(tmp_path / "local"))
    original = df.fetch_climate_window

    async def espia(lat, lon, end_date, n_days=7):
        pedidos.append((end_date, n_days))
        return await original(lat, lon, end_date, n_days)

    monkeypatch.setattr(df, "fetch_climate_window", espia)
    return pedidos


def _pedir(fecha, lat=LAT, lon=LON, hoy=HOY):
    return asyncio.run(consulta.responder_ignicion(lat, lon, fecha, hoy=hoy))


# --- El contrato ---

def test_la_respuesta_tiene_exactamente_las_claves_del_contrato(api):
    r = _pedir("2020-06-16")

    assert set(r) == {"probabilidad", "nivel", "cortes", "fecha_objetivo",
                      "ultimo_dia_ventana", "ruta", "celda", "variables"}
    assert 0.0 <= r["probabilidad"] <= 1.0
    assert r["nivel"] in ("bajo", "moderado", "alto", "extremo")
    assert r["cortes"] == CORTES
    assert r["ruta"] == "cubo"
    assert r["celda"]["fil"] == FIL and r["celda"]["col"] == COL
    assert len(r["celda"]["bordes"]) == 5
    assert len(r["variables"]) == 13


def test_la_respuesta_se_puede_serializar_a_json_estricto(api, cubo):
    """NaN no es JSON: FastAPI lo escribiria como `NaN` y el navegador no lo
    sabria leer. Un hueco tiene que viajar como null."""
    import json

    cubo["NDVI"].values[14, FIL, COL] = np.nan
    r = _pedir("2020-06-16")

    texto = json.dumps(r, allow_nan=False)
    assert '"clave": "ndvi"' in texto
    assert next(v for v in r["variables"] if v["clave"] == "ndvi")["valor"] is None


# --- M6 ---

def test_la_ventana_acaba_la_vispera_de_la_fecha_pedida(api):
    r = _pedir("2020-06-16")

    assert r["fecha_objetivo"] == "2020-06-16"
    assert r["ultimo_dia_ventana"] == "2020-06-15"
    # La meteo se pide hasta la vispera, y solo los 3 dias de la ventana.
    assert api == [("2020-06-15", 3)]
    # Y las lecturas son de la vispera, no del dia pedido.
    assert all(v["fecha_dato"] in (None, "2020-06-15") for v in r["variables"])


def test_el_desplazamiento_es_de_un_dia_exacto():
    assert consulta.ventana_de(datetime.date(2024, 3, 1)) == datetime.date(2024, 2, 29)
    assert consulta.ventana_de(datetime.date(2025, 1, 1)) == datetime.date(2024, 12, 31)


# --- Rango de fechas ---

def test_la_primera_fecha_es_el_2_de_enero_de_2008():
    assert consulta.validar(LAT, LON, "2008-01-02", HOY) == datetime.date(2008, 1, 2)
    with pytest.raises(ValueError, match="02/01/2008"):
        consulta.validar(LAT, LON, "2008-01-01", HOY)


def test_la_ultima_fecha_es_manyana():
    assert consulta.validar(LAT, LON, "2026-11-21", HOY) == datetime.date(2026, 11, 21)
    with pytest.raises(ValueError, match="21/11/2026"):
        consulta.validar(LAT, LON, "2026-11-22", HOY)


@pytest.mark.parametrize("fecha", ["", "ayer", "2024-13-01", "15/08/2024", None])
def test_una_fecha_ilegible_es_un_aviso_no_un_500(fecha):
    with pytest.raises(ValueError, match="AAAA-MM-DD"):
        consulta.validar(LAT, LON, fecha, HOY)


@pytest.mark.parametrize("lat,lon", [(34.9, -5.0), (44.1, -5.0), (40.0, -10.1), (40.0, 5.1),
                                     (float("nan"), -5.0)])
def test_un_punto_fuera_del_recuadro_es_un_aviso(lat, lon):
    with pytest.raises(ValueError, match="Península"):
        consulta.validar(lat, lon, "2024-08-15", HOY)


# --- Avisos: nunca una excepcion, nunca una cifra ---

def test_un_fallo_de_validacion_vuelve_como_error(api):
    r = _pedir("2007-06-16")
    assert set(r) == {"error"}
    assert api == [], "y no se llega a pedir la meteo"


def test_una_celda_fuera_de_espanya_no_devuelve_una_cifra(api, cubo):
    cubo["is_spain"].values[FIL, COL] = 0.0
    r = _pedir("2020-06-16")

    assert set(r) == {"error"}
    assert "fuera de España" in r["error"]
    assert api == [], "se rechaza antes de gastar la peticion de meteo"


def test_si_open_meteo_no_responde_se_dice(api, monkeypatch):
    import httpx

    async def caido(lat, lon, end_date, n_days=7):
        raise httpx.ConnectError("sin red")

    monkeypatch.setattr(df, "fetch_climate_window", caido)
    r = _pedir("2020-06-16")
    assert set(r) == {"error"}
    assert "Open-Meteo" in r["error"]


def test_sin_checkpoint_el_aviso_dice_que_falta(api, monkeypatch, tmp_path):
    monkeypatch.setattr(inf, "MODEL_SAVE_PATH", tmp_path / "no_existe.pth")
    monkeypatch.setattr(inf, "_ignition_model", None)
    r = _pedir("2020-06-16")
    assert set(r) == {"error"}
    assert "IGNITION_MODEL_PATH" in r["error"]


def test_la_frontera_entre_rutas_es_el_ultimo_dia_del_cubo(api):
    """El cubo sintetico llega al 10-07-2020. La fecha del 11 tiene la ventana
    hasta el 10: cubo. La del 12 la tiene hasta el 11: en vivo -- y aqui no
    hay recorte, asi que avisa de que falta, en vez de inventar."""
    assert _pedir("2020-07-11")["ruta"] == "cubo"

    r = _pedir("2020-07-12")
    assert set(r) == {"error"}
    assert "copia_local_api" in r["error"]


# --- El endpoint es un envoltorio fino ---

def test_el_endpoint_devuelve_lo_que_devuelve_la_consulta(api, monkeypatch):
    from fastapi.testclient import TestClient

    from src.api import main

    respuesta = TestClient(main.app).post(
        "/predict/ignition", json={"lat": LAT, "lon": LON, "date": "2020-06-16"})

    assert respuesta.status_code == 200
    assert respuesta.json()["fecha_objetivo"] == "2020-06-16"
    assert respuesta.json()["ultimo_dia_ventana"] == "2020-06-15"


# --- Un fallo imprevisto no es un 500 ---

def test_un_fallo_imprevisto_es_un_aviso_y_no_un_500(api, monkeypatch, caplog, capsys):
    """Un `KeyError` que nadie esperaba salia como 500. Starlette lo emite sin
    cabeceras CORS, el navegador lo ve como fallo de red y la web dice «la API
    no responde» con la API viva. El texto de la excepcion no sale: ni en la
    respuesta ni en el registro, que es donde podria llevar un secreto."""
    import logging

    from fastapi.testclient import TestClient

    from src.api import main

    secreto = "TEXTO-INTERNO-DE-PRUEBA-9876"

    async def revienta(tensor, meta):
        raise KeyError(secreto)

    monkeypatch.setattr(inf, "predict_ignition", revienta)
    with caplog.at_level(logging.ERROR):
        respuesta = TestClient(main.app).post(
            "/predict/ignition", json={"lat": LAT, "lon": LON, "date": "2020-06-16"})
    salida = capsys.readouterr()

    assert respuesta.status_code == 200
    assert respuesta.json() == {"error": main.FALLO_IMPREVISTO}
    assert secreto not in respuesta.text
    # La traza queda registrada, sin el mensaje.
    assert "KeyError" in caplog.text
    assert "revienta" in caplog.text
    assert secreto not in caplog.text
    assert secreto not in salida.out + salida.err
