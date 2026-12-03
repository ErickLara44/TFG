"""La carga del modelo de ignicion se prueba en tests/test_api_ignicion.py.

Este fichero contenia `test_get_ignition_model_raises_on_channel_mismatch`, que
afirmaba que el checkpoint debe encajar con IGNITION_NUM_CHANNELS = 18. Esa
constante ERA el defecto: el fetcher construia 37 canales y el forward
reventaba. El test verde daba cobertura aparente a un endpoint roto.
"""
import pytest

from src.api import inference as inf


def test_sin_checkpoint_falla_ruidosamente(monkeypatch, tmp_path):
    monkeypatch.setattr(inf, "MODEL_SAVE_PATH", tmp_path / "no_existe.pth")
    monkeypatch.setattr(inf, "_ignition_model", None)
    with pytest.raises(RuntimeError, match="No se encuentra"):
        inf.get_ignition_model()


# --- La arquitectura la declara el checkpoint -------------------------------
#
# La API construia siempre una ConvLSTM, aunque el checkpoint declarase otra
# cosa. Con las ablaciones hay tres arquitecturas, y la fabrica es
# `src.models.ignition.construir_modelo_ignicion`.

import torch

from src.features import N_IGNITION_CHANNELS


def _checkpoint(tmp_path, arquitectura):
    """Un checkpoint con las claves de `src.train.guardar_checkpoint`.

    Se escribe a mano y no con `guardar_checkpoint` porque importar `src.train`
    resuelve el directorio de parches al importarse, y sin el disco externo
    montado falla. Por lo mismo la API no puede importarlo: tiene que servir
    fechas en vivo con el disco desconectado.
    """
    from src.models.ignition import construir_modelo_ignicion

    modelo = construir_modelo_ignicion(arquitectura, N_IGNITION_CHANNELS, 3, [8, 16])
    ruta = tmp_path / f"{arquitectura}.pth"
    torch.save({
        "model_state_dict": modelo.state_dict(),
        "umbral": 0.3, "auprc": 0.7, "epoch": 1,
        "cuantiles": {"q90": 0.8, "q99": 0.95},
        "n_channels": N_IGNITION_CHANNELS, "temporal_context": 3, "hidden_dims": [8, 16],
        "arquitectura": arquitectura,
    }, ruta)
    return ruta


def _sirve(monkeypatch, ruta):
    monkeypatch.setattr(inf, "MODEL_SAVE_PATH", ruta)
    monkeypatch.setattr(inf, "_ignition_model", None)
    monkeypatch.setattr(inf, "_ignition_meta", None)
    return inf.get_ignition_model()


@pytest.mark.parametrize("arquitectura, clase", [
    ("convlstm", "RobustFireIgnitionModel"),
    ("cnn", "IgnitionCNN"),
    ("lstm", "IgnitionLSTM"),
])
def test_la_api_construye_la_arquitectura_que_declara_el_checkpoint(
        monkeypatch, tmp_path, arquitectura, clase):
    modelo = _sirve(monkeypatch, _checkpoint(tmp_path, arquitectura))
    assert type(modelo).__name__ == clase
    assert not modelo.training
    # Sin las claves de contrato, el de v2: relleno a cero, CORINE de 2018, sin retardo.
    assert inf._ignition_meta == {"umbral": 0.3, "cuantiles": {"q90": 0.8, "q99": 0.95},
                                  "relleno": "cero", "clc": "2018", "retardo_vegetacion": 0}
    # Y acepta el tensor que construye el fetcher: (1, T, canales, 64, 64).
    with torch.no_grad():
        salida = modelo(torch.zeros(1, 3, N_IGNITION_CHANNELS, 64, 64))
    # Las tres devuelven lo mismo, que es lo que lee `predict_ignition`.
    assert salida["ignition"].shape == (1,)


def test_un_checkpoint_anterior_al_contrato_es_un_aviso(
        monkeypatch, tmp_path):
    ruta = tmp_path / "viejo.pth"
    torch.save({"model_state_dict": {}, "umbral": 0.3}, ruta)
    with pytest.raises(RuntimeError, match="n_channels"):
        _sirve(monkeypatch, ruta)


def test_un_fichero_que_no_es_un_checkpoint_es_un_aviso_legible(monkeypatch, tmp_path):
    ruta = tmp_path / "roto.pth"
    ruta.write_bytes(b"esto no es un checkpoint")
    with pytest.raises(RuntimeError, match="No se puede leer el checkpoint"):
        _sirve(monkeypatch, ruta)


def test_unos_pesos_que_no_casan_con_la_arquitectura_declarada_son_un_aviso(
        monkeypatch, tmp_path):
    ruta = _checkpoint(tmp_path, "cnn")
    ck = torch.load(ruta, weights_only=False)
    ck["arquitectura"] = "lstm"
    torch.save(ck, ruta)
    with pytest.raises(RuntimeError, match="no casan"):
        _sirve(monkeypatch, ruta)
