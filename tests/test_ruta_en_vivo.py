"""La ruta en vivo: dias posteriores al cubo, sin el disco externo.

El cubo sintetico acaba el 2020-07-10. Todo lo de aqui pregunta por dias
posteriores, con las estaticas "locales", un recorte en `tmp_path` y el cubo
deliberadamente inaccesible: si algo de esta ruta lo tocara, el test fallaria.
"""
import asyncio
import datetime

import numpy as np
import pytest

from src import features as F
from src.api import consulta
from src.api import data_fetcher as df
from src.ingesta import recorte
from src.paths import LOCAL_DIR_ENV
from tests.ayudas_api import COL, FIL, LAT, LON, estaticas_de, preparar_fetcher, sembrar

FIN_DEL_CUBO = "2020-07-10"
SATELITE_Y_FWI = ("NDVI", "LAI", "SWI_001", "SWI_020", "LST", "FWI")
# Valores del respaldo, dentro del rango fisico de cada variable.
RESPALDO = {"NDVI": 0.4, "LAI": 2.0, "SWI_001": 30.0, "SWI_020": 40.0,
            "LST": 300.0, "FWI": 12.0}


@pytest.fixture(autouse=True)
def _contrato_de_v2(monkeypatch):
    """Sin checkpoint, el contrato de lectura es el de v2 (ver test_sin_disco.py)."""
    from src.api import inference
    monkeypatch.setattr(inference, "contrato_del_modelo",
                        lambda: {"relleno": "cero", "clc": "2018", "retardo_vegetacion": 0})


@pytest.fixture
def vivo(monkeypatch, tmp_path, synthetic_datacube):
    """Estaticas locales, recorte con el respaldo del ultimo dia del cubo, y sin cubo."""
    ds = synthetic_datacube.copy(deep=True)
    ds["is_spain"].values[:] = 1.0
    preparar_fetcher(monkeypatch, tmp_path, ds)

    monkeypatch.setenv(LOCAL_DIR_ENV, str(tmp_path / "local"))
    almacen = recorte.directorio_por_defecto()
    for variable, valor in RESPALDO.items():
        sembrar(almacen, ds, variable, FIN_DEL_CUBO, valor, fuente=recorte.FUENTE_CUBO)

    monkeypatch.setattr(df, "get_estaticas", lambda: estaticas_de(ds))

    def sin_cubo():
        raise df.CuboNoDisponible("este test no puede tocar el cubo")

    monkeypatch.setattr(df, "get_datacube", sin_cubo)
    return ds, almacen


def _tensor(dia):
    fuente = df.fuente_para(datetime.date.fromisoformat(dia))
    # Contrato de v2 (CORINE de 2018, sin retardo): es lo que fijan estas
    # pruebas. El retardo en vivo se prueba en test_contrato_del_modelo_en_la_api.py.
    return asyncio.run(df.get_ignition_tensor(LAT, LON, dia, fuente, clc="2018",
                                              retardo_vegetacion=0))


def _canal(tensor, nombre):
    """Los 3 frames del canal en la celda consultada (el centro del parche)."""
    return [float(v) for v in tensor[0, :, F.IGNITION_CHANNELS.index(nombre), 32, 32]]


def _fila(meta, clave):
    return next(v for v in meta["variables"] if v["clave"] == clave)


# --- Que ruta toca ---

def test_la_ventana_que_acaba_el_ultimo_dia_del_cubo_va_por_el_cubo(vivo, monkeypatch):
    ds, _ = vivo
    monkeypatch.setattr(df, "get_datacube", lambda: ds)

    assert isinstance(df.fuente_para(datetime.date(2020, 7, 10)), df.FuenteCubo)
    assert isinstance(df.fuente_para(datetime.date(2020, 7, 11)), df.FuenteEnVivo)


def test_el_ultimo_dia_del_cubo_sale_de_las_estaticas_no_del_cubo(vivo):
    assert df.ultimo_dia_cubo() == datetime.date(2020, 7, 10)


# --- Sin recorte nuevo: el respaldo, y dicho ---

def test_sin_nada_mas_nuevo_se_usa_el_ultimo_dia_del_cubo_y_se_dice(vivo):
    tensor, meta = _tensor("2020-09-28")

    assert tensor.shape == (1, 3, F.N_IGNITION_CHANNELS, 64, 64)
    assert meta["ruta"] == "en vivo"
    for variable, valor in RESPALDO.items():
        if variable != "FWI":           # el FWI caduca: ver mas abajo
            assert _canal(tensor, variable) == pytest.approx([valor] * 3, abs=0.06)

    for clave in ("ndvi", "lai", "swi_001", "swi_020", "lst"):
        fila = _fila(meta, clave)
        assert fila["fuente"] == "IberFire"
        assert fila["fecha_dato"] == FIN_DEL_CUBO
        assert fila["antiguedad_dias"] == 80          # del 10-07 al 28-09
        assert fila["respaldo"] is True

    # Las estaticas son las del cubo, y la meteo no tiene antigüedad.
    assert _fila(meta, "elevacion")["valor"] == pytest.approx(
        float(vivo[0]["elevation_mean"].values[FIL, COL]))
    assert _fila(meta, "elevacion")["respaldo"] is False
    assert _fila(meta, "temperatura")["antiguedad_dias"] == 0


def test_sin_la_copia_del_cubo_el_error_dice_como_hacerla(vivo):
    _, almacen = vivo
    for fichero in (almacen / "NDVI").glob("*.nc"):
        fichero.unlink()

    with pytest.raises(RuntimeError, match="copia_local_api"):
        _tensor("2020-09-28")


# --- El FWI puede faltar: hueco declarado y media del canal, no un valor viejo ---

@pytest.fixture
def media_del_fwi(monkeypatch):
    """Estadisticas en las que la media del FWI no es 0 y se distingue del respaldo."""
    stats = {n: {"mean": 0.0, "std": 1.0} for n in F.IGNITION_CHANNELS}
    stats["FWI"] = {"mean": 22.0, "std": 4.0}
    monkeypatch.setattr(df, "_load_ignition_stats", lambda: stats)


def test_un_fwi_de_diez_dias_todavia_se_usa(vivo, media_del_fwi):
    tensor, meta = _tensor("2020-07-20")                 # el dato es del dia 10

    assert _canal(tensor, "FWI") == pytest.approx([(12.0 - 22.0) / 4.0] * 3, abs=0.02)
    assert _fila(meta, "fwi")["valor"] == pytest.approx(12.0, abs=0.06)


def test_un_fwi_de_mas_de_diez_dias_es_un_hueco_y_se_dice(vivo, media_del_fwi):
    tensor, meta = _tensor("2020-07-21")                 # frames a 9, 10 y 11 dias

    usado = (12.0 - 22.0) / 4.0
    assert _canal(tensor, "FWI") == pytest.approx([usado, usado, 0.0], abs=0.02)
    fila = _fila(meta, "fwi")
    assert fila["valor"] is None
    assert (fila["fecha_dato"], fila["antiguedad_dias"]) == (FIN_DEL_CUBO, 11)


def test_sin_ningun_fwi_hay_prediccion_con_la_media_del_canal(vivo, media_del_fwi):
    _, almacen = vivo
    for fichero in (almacen / "FWI").glob("*.nc"):
        fichero.unlink()

    tensor, meta = _tensor("2020-07-12")

    assert _canal(tensor, "FWI") == [0.0, 0.0, 0.0]
    fila = _fila(meta, "fwi")
    assert fila["valor"] is None
    assert (fila["fecha_dato"], fila["antiguedad_dias"], fila["respaldo"]) == (None, None, False)


# --- Con recorte: el ultimo dato en o antes, nunca uno posterior ---

def test_nunca_se_usa_un_dato_posterior_al_dia(vivo):
    ds, almacen = vivo
    sembrar(almacen, ds, "NDVI", "2020-07-21", 0.22)
    sembrar(almacen, ds, "NDVI", "2020-08-01", 0.33)

    tensor, meta = _tensor("2020-07-25")        # ventana 23, 24 y 25 de julio

    assert _canal(tensor, "NDVI") == pytest.approx([0.22] * 3, abs=1e-3)
    fila = _fila(meta, "ndvi")
    assert (fila["fuente"], fila["fecha_dato"], fila["antiguedad_dias"]) == ("CLMS", "2020-07-21", 4)
    assert fila["respaldo"] is False


def test_cada_dia_de_la_ventana_busca_su_propio_ultimo_dato(vivo):
    ds, almacen = vivo
    sembrar(almacen, ds, "FWI", "2020-07-19", 20.0, fuente="CEMS")
    sembrar(almacen, ds, "FWI", "2020-07-20", 30.0, fuente="CEMS")

    tensor, meta = _tensor("2020-07-20")

    # El 18 no tiene nada mas nuevo que el respaldo; el 19 y el 20, lo suyo.
    assert _canal(tensor, "FWI") == pytest.approx([12.0, 20.0, 30.0], abs=0.06)
    fila = _fila(meta, "fwi")
    assert (fila["fuente"], fila["fecha_dato"], fila["antiguedad_dias"]) == ("CEMS", "2020-07-20", 0)


def test_la_hoja_ensenya_el_valor_de_la_celda_no_una_media(vivo):
    ds, almacen = vivo
    campo = np.full((ds.sizes["y"], ds.sizes["x"]), 50.0, dtype=np.float32)
    campo[FIL, COL] = 73.5
    recorte.escribir_item(almacen, "SWI_001", "2020-07-20", campo,
                          ds.y.values, ds.x.values, "CLMS")

    _, meta = _tensor("2020-07-25")

    assert _fila(meta, "swi_001")["valor"] == pytest.approx(73.5, abs=0.06)


# --- is_holiday se calcula ---

def test_is_holiday_se_calcula_con_el_calendario_de_cada_comunidad(vivo):
    """Navidad de 2025 cae en jueves: festivo en toda España, y los dos dias
    de antes son laborables. Fuera de España (codigo 0) no es festivo."""
    ds, _ = vivo
    ds["AutonomousCommunities"].values[:] = 13.0          # Madrid
    ds["AutonomousCommunities"].values[FIL, COL + 1] = 0.0  # una celda de fuera

    tensor, _ = _tensor("2025-12-25")

    assert _canal(tensor, "is_holiday") == [0.0, 0.0, 1.0]
    i = F.IGNITION_CHANNELS.index("is_holiday")
    assert float(tensor[0, 2, i, 32, 33]) == 0.0


def test_un_fin_de_semana_cuenta_como_festivo_igual_que_en_el_cubo(vivo):
    tensor, _ = _tensor("2020-08-10")        # sabado 8, domingo 9, lunes 10
    assert _canal(tensor, "is_holiday") == [1.0, 1.0, 0.0]
    assert _canal(tensor, "is_weekend") == [1.0, 1.0, 0.0]


# --- La consulta entera, sin disco ---

def _con_modelo(monkeypatch, tmp_path):
    """Un checkpoint de juguete servido por `inference`: lo que interesa es la ruta."""
    import torch

    from src.api import inference as inf
    from src.models.ignition import RobustFireIgnitionModel

    modelo = RobustFireIgnitionModel(num_input_channels=F.N_IGNITION_CHANNELS,
                                     temporal_context=3, hidden_dims=[64, 128])
    ruta = tmp_path / "modelo.pth"
    torch.save({"model_state_dict": modelo.state_dict(), "umbral": 0.1,
                "cuantiles": {"q90": 0.3, "q99": 0.7},
                "n_channels": F.N_IGNITION_CHANNELS, "temporal_context": 3,
                "hidden_dims": [64, 128]}, ruta)
    monkeypatch.setattr(inf, "MODEL_SAVE_PATH", ruta)
    monkeypatch.setattr(inf, "_ignition_model", None)
    monkeypatch.setattr(inf, "_ignition_meta", None)


def test_la_consulta_en_vivo_funciona_con_el_disco_externo_desmontado(vivo, monkeypatch, tmp_path):
    _con_modelo(monkeypatch, tmp_path)

    r = asyncio.run(consulta.responder_ignicion(
        LAT, LON, "2026-11-20", hoy=datetime.date(2026, 11, 20)))

    assert "error" not in r, r
    assert r["ruta"] == "en vivo"
    assert r["fecha_objetivo"] == "2026-11-20"
    assert r["ultimo_dia_ventana"] == "2026-11-19"
    assert 0.0 <= r["probabilidad"] <= 1.0
    assert _fila(r, "ndvi")["respaldo"] is True


# --- La primera fecha en vivo que recomienda la API: 2025-01-02 ---
# Su ventana son el 30 y el 31 de diciembre de 2024 y el 1 de enero de 2025.
# La Task 8 deja en el recorte los TRES ultimos dias del cubo (29, 30 y 31).

# (29-12, 30-12, 31-12) por variable, distintos entre si y dentro del rango fisico.
FIN_DE_2024 = {"NDVI": (0.1, 0.2, 0.3), "LAI": (1.0, 2.0, 3.0),
               "SWI_001": (10.0, 20.0, 30.0), "SWI_020": (15.0, 25.0, 35.0),
               "LST": (290.0, 295.0, 300.0), "FWI": (5.0, 10.0, 15.0)}


def _recorte_solo_con(ds, almacen, dias):
    """Quita el respaldo del fixture (2020) y siembra `dias` (indices en FIN_DE_2024)."""
    for variable in FIN_DE_2024:
        recorte.ruta_item(almacen, variable, FIN_DEL_CUBO).unlink()
        for k in dias:
            sembrar(almacen, ds, variable, f"2024-12-{29 + k}", FIN_DE_2024[variable][k],
                    fuente=recorte.FUENTE_CUBO)


def test_el_2_de_enero_con_los_tres_ultimos_dias_del_cubo_es_una_prediccion(
        vivo, monkeypatch, tmp_path):
    ds, almacen = vivo
    _recorte_solo_con(ds, almacen, (0, 1, 2))
    _con_modelo(monkeypatch, tmp_path)

    r = asyncio.run(consulta.responder_ignicion(
        LAT, LON, "2025-01-02", hoy=datetime.date(2026, 11, 20)))

    assert "error" not in r, r
    assert r["ruta"] == "en vivo"
    assert r["ultimo_dia_ventana"] == "2025-01-01"
    assert 0.0 <= r["probabilidad"] <= 1.0
    for clave, variable in (("fwi", "FWI"), ("ndvi", "NDVI"), ("lai", "LAI"),
                            ("swi_001", "SWI_001"), ("swi_020", "SWI_020"), ("lst", "LST")):
        fila = _fila(r, clave)
        # La lectura del collar es la del ultimo frame (1 de enero), que sale del 31.
        assert fila["fecha_dato"] == "2024-12-31"
        assert fila["antiguedad_dias"] == 1
        assert fila["respaldo"] is True

    # Y el tensor: el 30 usa el item del 30, el 31 el del 31 y el 1 de enero el del 31.
    tensor, _ = _tensor("2025-01-01")
    for variable, (_, d30, d31) in FIN_DE_2024.items():
        assert _canal(tensor, variable) == pytest.approx([d30, d31, d31], abs=0.06)


def test_el_2_de_enero_con_solo_el_ultimo_dia_avisa_de_que_falta_el_dato_del_30(vivo):
    """Con solo el 31 en el recorte, el 30 de diciembre no tiene ningun dato en o
    antes de el: un aviso legible, no un 500 ni el dato de un dia posterior."""
    ds, almacen = vivo
    _recorte_solo_con(ds, almacen, (2,))

    r = asyncio.run(consulta.responder_ignicion(
        LAT, LON, "2025-01-02", hoy=datetime.date(2026, 11, 20)))

    assert set(r) == {"error"}
    assert "en o antes del 30/12/2024" in r["error"]
    assert "copia_local_api" in r["error"]


def test_el_aviso_de_que_falta_el_cubo_dice_desde_cuando_no_hace_falta(vivo):
    """El ultimo dia del cubo sintetico es el 10-07-2020: la primera fecha que
    ya no lo necesita es la del 12, cuya ventana acaba el 11."""
    aviso = df.mensaje_sin_cubo()

    assert "disco externo" in aviso
    assert "12/07/2020" in aviso


# --- Procedencia de una celda rellenada: la del dia del que salio el valor ---

def _sembrar_con_huecos(almacen, ds, variable, fecha, valor, huecos, fuente="CLMS"):
    campo = np.full((ds.sizes["y"], ds.sizes["x"]), valor, dtype=np.float32)
    for fil, col in huecos:
        campo[fil, col] = np.nan
    recorte.escribir_item(almacen, variable, fecha, campo, ds.y.values, ds.x.values, fuente)


def test_la_celda_consultada_rellenada_declara_el_dia_del_que_salio(vivo):
    ds, almacen = vivo
    _sembrar_con_huecos(almacen, ds, "SWI_001", "2020-07-22", 10.0, [], fuente="CEMS")
    _sembrar_con_huecos(almacen, ds, "SWI_001", "2020-07-25", 30.0, [(FIL, COL)])

    tensor, meta = _tensor("2020-07-25")

    fila = _fila(meta, "swi_001")
    assert fila["valor"] == pytest.approx(10.0, abs=0.06)
    assert fila["fecha_dato"] == "2020-07-22"
    assert fila["antiguedad_dias"] == 3
    assert fila["fuente"] == "CEMS"
    assert _canal(tensor, "SWI_001")[-1] == pytest.approx(10.0, abs=0.06)


def test_vecinas_rellenadas_no_cambian_la_fecha_de_la_celda_consultada(vivo):
    ds, almacen = vivo
    _sembrar_con_huecos(almacen, ds, "SWI_001", "2020-07-22", 10.0, [])
    _sembrar_con_huecos(almacen, ds, "SWI_001", "2020-07-25", 30.0, [(FIL, COL + 1), (FIL - 1, COL)])

    _, meta = _tensor("2020-07-25")

    fila = _fila(meta, "swi_001")
    assert fila["valor"] == pytest.approx(30.0, abs=0.06)
    assert (fila["fecha_dato"], fila["antiguedad_dias"], fila["fuente"]) == ("2020-07-25", 0, "CLMS")


def test_sin_dato_en_todo_el_retroceso_la_lectura_es_nula(vivo):
    ds, almacen = vivo
    _sembrar_con_huecos(almacen, ds, "SWI_001", "2020-07-22", 10.0, [(FIL, COL)])
    _sembrar_con_huecos(almacen, ds, "SWI_001", "2020-07-25", 30.0, [(FIL, COL)])

    _, meta = _tensor("2020-07-25")

    fila = _fila(meta, "swi_001")
    assert fila["valor"] is None
    assert fila["fecha_dato"] == "2020-07-25"
