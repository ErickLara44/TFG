"""La consulta del cuadrado alrededor del punto, de la peticion a la respuesta.

Sin red, sin disco y sin FastAPI salvo en el test del endpoint. La consulta de
celda (`responder_ignicion`) es la referencia: misma validacion, mismos
avisos, y la celda central del cuadrado con su misma cifra.
"""
import asyncio
import datetime
import time

import numpy as np
import pytest
import torch

from src.api import alrededor
from src.api import consulta
from src.api import data_fetcher as df
from src.api import inference as inf
from src.features import N_IGNITION_CHANNELS
from src.ingesta import recorte
from src.models.ignition import RobustFireIgnitionModel
from src.paths import LOCAL_DIR_ENV
from tests.ayudas_api import COL, FIL, LAT, LON, estaticas_de, preparar_fetcher, sembrar

HOY = datetime.date(2026, 11, 20)
CORTES = {"moderado": 0.10, "alto": 0.30, "extremo": 0.70}
CLAVES = {"lado", "cortes", "fecha_objetivo", "ultimo_dia_ventana", "ruta", "centro", "celdas"}


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    torch.manual_seed(0)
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
    ds = synthetic_datacube.copy(deep=True)
    ds["is_spain"].values[:] = 1.0
    return ds


@pytest.fixture
def api(monkeypatch, tmp_path, cubo, checkpoint):
    preparar_fetcher(monkeypatch, tmp_path, cubo)
    monkeypatch.setattr(df, "get_estaticas", lambda: estaticas_de(cubo))
    monkeypatch.setenv(LOCAL_DIR_ENV, str(tmp_path / "local"))
    return cubo


@pytest.fixture
def lento(monkeypatch):
    """El modelo tarda 0,3 s por lote: lo bastante para que se note quien espera."""
    original = inf.probabilidades_en_lote

    def despacio(parches):
        time.sleep(0.3)
        return original(parches)

    monkeypatch.setattr(inf, "probabilidades_en_lote", despacio)


def _cuadrado(fecha, lat=LAT, lon=LON):
    return asyncio.run(alrededor.responder_alrededor(lat, lon, fecha, hoy=HOY))


def _celda(fecha, lat=LAT, lon=LON):
    return asyncio.run(consulta.responder_ignicion(lat, lon, fecha, hoy=HOY))


# --- El contrato ---

def test_la_respuesta_tiene_las_claves_y_121_celdas_en_orden(api):
    r = _cuadrado("2020-06-16")
    assert set(r) == CLAVES
    assert r["lado"] == 11
    assert r["centro"] == {"fil": FIL, "col": COL}
    assert r["fecha_objetivo"] == "2020-06-16"
    assert r["ultimo_dia_ventana"] == "2020-06-15"
    assert r["ruta"] == "cubo"
    celdas = r["celdas"]
    assert len(celdas) == 121
    assert (celdas[0]["fil"], celdas[0]["col"]) == (FIL - 5, COL - 5)
    assert (celdas[1]["fil"], celdas[1]["col"]) == (FIL - 5, COL - 4)
    assert (celdas[60]["fil"], celdas[60]["col"]) == (FIL, COL)
    assert (celdas[120]["fil"], celdas[120]["col"]) == (FIL + 5, COL + 5)
    assert all(set(c) == {"fil", "col", "probabilidad", "nivel"} for c in celdas)


def test_la_central_es_la_de_la_consulta_de_celda(api):
    cuadrado = _cuadrado("2020-06-16")
    celda = _celda("2020-06-16")
    assert cuadrado["celdas"][60]["probabilidad"] == celda["probabilidad"]
    assert cuadrado["celdas"][60]["nivel"] == celda["nivel"]
    assert cuadrado["cortes"] == celda["cortes"]


def test_la_costa_deja_celdas_sin_valor(api):
    api["is_spain"].values[:, COL + 3:] = 0.0
    celdas = _cuadrado("2020-06-16")["celdas"]
    fuera = [c for c in celdas if c["col"] >= COL + 3]
    dentro = [c for c in celdas if c["col"] < COL + 3]
    assert len(fuera) == 33
    assert all(c["probabilidad"] is None and c["nivel"] is None for c in fuera)
    assert all(isinstance(c["probabilidad"], float) for c in dentro)


# --- Los mismos avisos que la consulta de celda ---

def test_fuera_de_espanya_el_mismo_aviso_que_la_celda(api):
    api["is_spain"].values[:] = 0.0
    r = _cuadrado("2020-06-16")
    assert set(r) == {"error"}
    assert r == _celda("2020-06-16")


@pytest.mark.parametrize("lat, lon", [(50.0, -3.0), (40.0, 10.0)])
def test_fuera_del_recuadro_es_un_aviso(api, lat, lon):
    r = _cuadrado("2020-06-16", lat, lon)
    assert set(r) == {"error"}
    assert "Península" in r["error"]


def test_si_el_disco_falla_al_leer_el_aviso_es_el_de_la_celda(api, monkeypatch):
    def lectura_rota(*args, **kwargs):
        raise OSError("se fue el disco")

    monkeypatch.setattr(df, "ventana_normalizada", lectura_rota)
    monkeypatch.setattr(df, "cubo_accesible", lambda: False)
    assert _cuadrado("2020-06-16") == {"error": df.mensaje_sin_cubo()}


def test_si_open_meteo_no_responde_se_dice(api, monkeypatch):
    import httpx

    async def caido(*args, **kwargs):
        raise httpx.ConnectError("sin red")

    monkeypatch.setattr(df, "fetch_climate_window", caido)
    assert _cuadrado("2020-06-16") == {"error": consulta.SIN_METEO}


def test_sin_cuantiles_en_el_checkpoint_el_aviso_es_el_de_la_celda_y_no_se_calcula(
        api, checkpoint, monkeypatch):
    # Sin cuantiles no hay escala que servir: se dice antes de gastar 5-10 s
    # de CPU en el cuadrado, y con el mismo aviso que la consulta de celda.
    estado = torch.load(checkpoint)
    del estado["cuantiles"]
    torch.save(estado, checkpoint)
    monkeypatch.setattr(inf, "_ignition_model", None)
    monkeypatch.setattr(inf, "_ignition_meta", None)
    calculos = []
    monkeypatch.setattr(alrededor, "calcular", lambda *a, **k: calculos.append(1) or [])

    r = _cuadrado("2020-06-16")
    assert set(r) == {"error"}
    assert "cuantiles" in r["error"]
    assert r == _celda("2020-06-16")
    assert calculos == []


# --- La ruta en vivo ---

def test_una_fecha_en_vivo_sale_del_recorte_local(api, monkeypatch):
    almacen = recorte.directorio_por_defecto()
    for variable, valor in {"NDVI": 0.4, "LAI": 2.0, "SWI_001": 30.0, "SWI_020": 40.0,
                            "LST": 300.0, "FWI": 12.0}.items():
        sembrar(almacen, api, variable, "2020-07-10", valor, fuente=recorte.FUENTE_CUBO)

    def sin_cubo():
        raise df.CuboNoDisponible("este test no puede tocar el cubo")

    monkeypatch.setattr(df, "get_datacube", sin_cubo)
    r = _cuadrado("2020-07-13")
    assert r["ruta"] == "en vivo"
    assert len(r["celdas"]) == 121
    assert r["celdas"][60]["probabilidad"] == _celda("2020-07-13")["probabilidad"]


# --- No bloquea, y lo viejo se abandona ---

def test_la_api_atiende_una_celda_mientras_calcula_un_cuadrado(api, lento):
    terminado = {}

    async def cuadrado():
        await alrededor.responder_alrededor(LAT, LON, "2020-06-16", hoy=HOY)
        terminado["cuadrado"] = time.monotonic()

    async def celda():
        await asyncio.sleep(0.05)
        await consulta.responder_ignicion(LAT, LON, "2020-06-16", hoy=HOY)
        terminado["celda"] = time.monotonic()

    async def ambas():
        await asyncio.gather(cuadrado(), celda())

    asyncio.run(ambas())
    assert terminado["celda"] < terminado["cuadrado"]


def _dos_cuadrados(cliente_viejo, cliente_nuevo):
    """Dos cuadrados; el segundo empieza 0,5 s despues, con el primero calculando."""
    async def dos():
        async def segundo():
            await asyncio.sleep(0.5)
            return await alrededor.responder_alrededor(LAT, LON, "2020-06-17", hoy=HOY,
                                                       cliente=cliente_nuevo)

        return await asyncio.gather(
            alrededor.responder_alrededor(LAT, LON, "2020-06-16", hoy=HOY, cliente=cliente_viejo),
            segundo())

    return asyncio.run(dos())


def test_un_cuadrado_nuevo_deja_al_viejo(api, lento):
    viejo, nuevo = _dos_cuadrados("pestaña-a", "pestaña-a")
    assert viejo == {"error": alrededor.SUSTITUIDA}
    assert nuevo["fecha_objetivo"] == "2020-06-17"
    assert len(nuevo["celdas"]) == 121


def test_dos_pestanyas_no_se_quitan_el_cuadrado(api, lento):
    # Dos pestañas, o dos personas con la web desplegada: el cuadrado de una
    # no deja a medias el de la otra.
    a, b = _dos_cuadrados("pestaña-a", "pestaña-b")
    assert len(a["celdas"]) == 121
    assert len(b["celdas"]) == 121


def test_las_pestanyas_que_se_recuerdan_estan_acotadas(api):
    for i in range(alrededor.PESTANYAS_RECORDADAS + 50):
        alrededor._apuntar(f"pestaña-{i}")
    assert len(alrededor._vigentes) == alrededor.PESTANYAS_RECORDADAS


# --- El endpoint ---

def test_el_endpoint_devuelve_lo_que_devuelve_la_consulta(api):
    from fastapi.testclient import TestClient

    from src.api import main

    respuesta = TestClient(main.app).post(
        "/predict/ignition/alrededor", json={"lat": LAT, "lon": LON, "date": "2020-06-16"})
    assert respuesta.status_code == 200
    datos = respuesta.json()
    assert set(datos) == CLAVES
    assert len(datos["celdas"]) == 121


def test_el_endpoint_pasa_la_pestanya_a_la_consulta(api, monkeypatch):
    from fastapi.testclient import TestClient

    from src.api import main

    recibido = {}

    async def responder(lat, lon, fecha, hoy=None, cliente=""):
        recibido["cliente"] = cliente
        return {"error": "basta"}

    monkeypatch.setattr(alrededor, "responder_alrededor", responder)
    cliente = TestClient(main.app)
    cliente.post("/predict/ignition/alrededor",
                 json={"lat": LAT, "lon": LON, "date": "2020-06-16", "cliente": "9f3a"})
    assert recibido["cliente"] == "9f3a"
    # Una web anterior, que no lo manda, sigue valiendo.
    respuesta = cliente.post("/predict/ignition/alrededor",
                             json={"lat": LAT, "lon": LON, "date": "2020-06-16"})
    assert respuesta.status_code == 200
    assert recibido["cliente"] == ""


def test_un_fallo_imprevisto_del_cuadrado_es_un_aviso_y_no_un_500(api, monkeypatch):
    from fastapi.testclient import TestClient

    from src.api import main

    def revienta(*args, **kwargs):
        raise KeyError("interno")

    monkeypatch.setattr(alrededor, "calcular", revienta)
    respuesta = TestClient(main.app).post(
        "/predict/ignition/alrededor", json={"lat": LAT, "lon": LON, "date": "2020-06-16"})
    assert respuesta.status_code == 200
    assert respuesta.json() == {"error": main.FALLO_IMPREVISTO}
