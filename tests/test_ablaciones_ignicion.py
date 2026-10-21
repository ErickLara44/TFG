"""La CNN y la LSTM de ignicion, como recortes de la ConvLSTM.

La CNN es la ConvLSTM sin recurrencia (solo el ultimo dia); la LSTM es la
ConvLSTM con nucleo 1x1 (solo el pixel etiquetado). Lo que va despues del
nucleo es identico, para que la comparacion aisle lo que se quita.
"""
import sys
from pathlib import Path

import pytest
import torch

from src import config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from src.features import N_IGNITION_CHANNELS
from src.train import (cargar_checkpoint, comprobar_parcial, guardar_checkpoint,
                       parar_por_paciencia, ruta_checkpoint, ruta_metricas, sembrar)
from src.models.ignition import (ARQUITECTURAS_IGNICION, RobustFireIgnitionModel,
                                 construir_modelo_ignicion, pool_centrado)

C = N_IGNITION_CHANNELS


@pytest.fixture(autouse=True)
def _semilla():
    torch.manual_seed(0)


def test_los_tres_modelos_dan_un_logit_por_muestra():
    for arq in ARQUITECTURAS_IGNICION:
        m = construir_modelo_ignicion(arq, C, 3, [8, 16]).eval()
        assert m(torch.randn(2, 3, C, 64, 64))["ignition"].shape == (2,)
        assert m.arquitectura == arq and m.hidden_dims == [8, 16]


def test_una_arquitectura_desconocida_se_rechaza():
    with pytest.raises(ValueError, match="transformer"):
        construir_modelo_ignicion("transformer", C, 3, [8, 16])


def test_la_cnn_no_ve_los_dias_anteriores():
    m = construir_modelo_ignicion("cnn", C, 3, [8, 16]).eval()
    x = torch.randn(2, 3, C, 64, 64); x2 = x.clone(); x2[:, :-1] = torch.randn(2, 2, C, 64, 64)
    assert torch.equal(m(x)["ignition"], m(x2)["ignition"])


def test_la_lstm_solo_ve_el_pixel_etiquetado():
    m = construir_modelo_ignicion("lstm", C, 3, [8, 16]).eval()
    x = torch.randn(2, 3, C, 64, 64); x2 = torch.randn(2, 3, C, 64, 64)
    x2[..., 32, 32] = x[..., 32, 32]
    assert torch.equal(m(x)["ignition"], m(x2)["ignition"])


def test_la_lstm_da_lo_mismo_sobre_el_parche_que_sobre_su_centro():
    m = construir_modelo_ignicion("lstm", C, 3, [8, 16]).eval()
    x = torch.randn(2, 3, C, 64, 64)
    centro = x[..., 32:33, 32:33]                       # (2, 3, C, 1, 1)
    assert torch.allclose(m(x)["ignition"], m(centro)["ignition"], atol=0, rtol=0)


def test_el_pixel_de_la_lstm_es_el_de_vector_central():
    # vector_central lee x[-1, :, CENTRO, CENTRO] con CENTRO = 32
    from baselines_ignicion import CENTRO   # sys.path a scripts/, como test_swa_y_umbral
    assert CENTRO == 64 // 2


def test_la_cnn_no_tiene_atencion_temporal():
    m = construir_modelo_ignicion("cnn", C, 3, [8, 16])
    assert not any("temporal_attention" in k for k in m.state_dict())


def test_pool_centrado_de_modulo_es_el_del_modelo():
    m = RobustFireIgnitionModel(C, 3, hidden_dims=[8, 16])
    f = torch.randn(2, 16, 32, 32)
    assert torch.equal(pool_centrado(f, 4), m.pool_centrado(f))


# ---- El entrenador elige arquitectura, semilla y paciencia ----

CUANT = {"q90": .6, "q99": .9}


@pytest.mark.parametrize("arq", ARQUITECTURAS_IGNICION)
def test_cada_arquitectura_va_y_vuelve(tmp_path, arq):
    m = construir_modelo_ignicion(arq, C, 3, [8, 16])
    guardar_checkpoint(tmp_path / "c.pth", m, 0.4, 0.5, 1, CUANT)
    r, ck = cargar_checkpoint(tmp_path / "c.pth", torch.device("cpu"))
    assert ck["arquitectura"] == arq and type(r) is type(m)
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), r.state_dict().values()))


def test_un_checkpoint_sin_arquitectura_es_una_convlstm(tmp_path):
    m = construir_modelo_ignicion("convlstm", C, 3, [8, 16])
    guardar_checkpoint(tmp_path / "c.pth", m, 0.4, 0.5, 1, CUANT)
    ck = torch.load(tmp_path / "c.pth", weights_only=False)
    del ck["arquitectura"]
    torch.save(ck, tmp_path / "c.pth")
    r, _ = cargar_checkpoint(tmp_path / "c.pth", torch.device("cpu"))
    assert isinstance(r, RobustFireIgnitionModel)


def test_una_arquitectura_que_no_casa_con_los_pesos_falla_nombrandola(tmp_path):
    m = construir_modelo_ignicion("cnn", C, 3, [8, 16])
    guardar_checkpoint(tmp_path / "c.pth", m, 0.4, 0.5, 1, CUANT)
    ck = torch.load(tmp_path / "c.pth", weights_only=False)
    ck["arquitectura"] = "lstm"
    torch.save(ck, tmp_path / "c.pth")
    with pytest.raises(SystemExit, match="lstm"):
        cargar_checkpoint(tmp_path / "c.pth", torch.device("cpu"))


@pytest.mark.parametrize("auprcs,paciencia,esperado", [
    ([.72, .70, .69, .69], 3, True), ([.72, .70, .73, .71], 3, False),
    ([.72, .70], 3, False), ([.72, .70, .69, .69, .60], None, False)])
def test_parar_por_paciencia(auprcs, paciencia, esperado):
    assert parar_por_paciencia(auprcs, paciencia) is esperado


def test_misma_semilla_mismos_pesos_y_distinta_distintos():
    sembrar(7)
    m1 = construir_modelo_ignicion("lstm", C, 3, [8, 16])
    sembrar(7)
    m2 = construir_modelo_ignicion("lstm", C, 3, [8, 16])
    sembrar(8)
    m3 = construir_modelo_ignicion("lstm", C, 3, [8, 16])
    p1, p2, p3 = (list(m.state_dict().values()) for m in (m1, m2, m3))
    assert all(torch.equal(a, b) for a, b in zip(p1, p2))
    assert not all(torch.equal(a, b) for a, b in zip(p1, p3))


def test_un_parcial_de_otra_arquitectura_se_niega():
    with pytest.raises(SystemExit, match="cnn"):
        comprobar_parcial({"arquitectura": "cnn", "model_state_dict": {}}, "convlstm")
    comprobar_parcial({"model_state_dict": {}}, "convlstm")      # sin clave: convlstm, no lanza


def test_no_se_pisa_un_checkpoint_existente(tmp_path, monkeypatch):
    from src import train
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    (tmp_path / "ignition_convlstm_v2.pth").write_bytes(b"")
    monkeypatch.setattr(sys, "argv", ["train.py", "--arquitectura", "convlstm",
                                      "--modelos-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="--sobrescribir") as e:
        train.main()
    assert "ignition_convlstm_v2.pth" in str(e.value)


def test_las_rutas_de_la_convlstm_no_cambian():
    assert ruta_checkpoint("convlstm", "").name == "ignition_convlstm_v2.pth"
    assert ruta_metricas("convlstm", "").name == "ignition_metrics_v2.json"
    assert ruta_metricas("lstm", "_s1").name == "ignition_metrics_lstm_s1.json"


def test_la_ruta_del_checkpoint_sigue_a_modelos_dir():
    assert ruta_checkpoint("cnn", "", base=Path("/x")) == Path("/x/ignition_cnn_v2.pth")


@pytest.mark.skipif(not (config.MODELS_DIR / "ignition_convlstm_v2.pth").exists(),
                    reason="sin checkpoint local")
def test_el_checkpoint_entregado_sigue_cargando():
    m, ck = cargar_checkpoint(config.MODELS_DIR / "ignition_convlstm_v2.pth", torch.device("cpu"))
    assert isinstance(m, RobustFireIgnitionModel)


def test_finalizar_desde_tampoco_pisa_un_checkpoint_existente(tmp_path, monkeypatch):
    """Cerrar un parcial con la arquitectura por defecto y sin etiqueta apuntaria
    al checkpoint entregado: el guard debe saltar antes de leer parches."""
    from src import train
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    (tmp_path / "ignition_convlstm_v2.pth").write_bytes(b"")
    monkeypatch.setattr(sys, "argv", ["train.py", "--patches", str(tmp_path / "no_existe"),
                                      "--finalizar-desde", str(tmp_path / "p.pth")])
    with pytest.raises(SystemExit, match="--sobrescribir"):
        train.main()
