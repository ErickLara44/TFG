"""La API debe poder EJECUTAR el modelo, y usar el umbral que este trae.

Dos defectos que fijan estos tests:

  1. `inference.py` construia el modelo con IGNITION_NUM_CHANNELS = 18 mientras
     `data_fetcher.py` construia el tensor con N_IGNITION_CHANNELS = 37. El
     forward reventaba con "expected input[1, 101, 64, 64] to have 82 channels".
     Los 106 tests de la suite pasaban igualmente, porque el test de paridad
     comparaba FORMAS de tensor sin llamar nunca al modelo.

  2. El checkpoint guardaba su umbral optimo (0,0987 en el modelo servido) y la
     API lo ignoraba, aplicando bandas fijas 0,25 / 0,50 / 0,75. El punto de
     operacion del modelo caia por debajo de la primera banda: todo lo que el
     modelo clasificaba como ignicion se reportaba al usuario como "Low".
"""
import pytest
import torch

from src.api import inference as inf
from src.features import N_IGNITION_CHANNELS
from src.models.ignition import RobustFireIgnitionModel

META = {"umbral": 0.10, "cuantiles": {"q90": 0.30, "q99": 0.70}}


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    """Checkpoint sintetico con el contrato que escribe src/train.py."""
    model = RobustFireIgnitionModel(num_input_channels=N_IGNITION_CHANNELS,
                                    temporal_context=3, hidden_dims=[64, 128])
    p = tmp_path / "ignition_convlstm_v2.pth"
    torch.save({
        "model_state_dict": model.state_dict(),
        "umbral": META["umbral"],
        "cuantiles": META["cuantiles"],
        "auprc": 0.5, "epoch": 3,
        "n_channels": N_IGNITION_CHANNELS,
        "temporal_context": 3,
        "hidden_dims": [64, 128],
    }, p)
    monkeypatch.setattr(inf, "MODEL_SAVE_PATH", p)
    monkeypatch.setattr(inf, "_ignition_model", None)
    monkeypatch.setattr(inf, "_ignition_meta", None)
    return p


def test_el_modelo_cargado_traga_el_tensor_del_fetcher(checkpoint):
    """Este es el test que faltaba: hacer el forward, no comparar formas."""
    model = inf.get_ignition_model()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, N_IGNITION_CHANNELS, 64, 64))
    assert out["ignition"].shape == (1,)


def test_un_checkpoint_de_otro_numero_de_canales_falla_ruidosamente(tmp_path, monkeypatch):
    model = RobustFireIgnitionModel(num_input_channels=18, temporal_context=3)
    p = tmp_path / "viejo.pth"
    torch.save({"model_state_dict": model.state_dict(), "umbral": 0.1,
                "n_channels": 18, "temporal_context": 3}, p)
    monkeypatch.setattr(inf, "MODEL_SAVE_PATH", p)
    monkeypatch.setattr(inf, "_ignition_model", None)
    with pytest.raises(RuntimeError, match="canales"):
        inf.get_ignition_model()


def test_un_checkpoint_sin_umbral_falla_en_vez_de_inventarselo(tmp_path, monkeypatch):
    model = RobustFireIgnitionModel(num_input_channels=N_IGNITION_CHANNELS,
                                    temporal_context=3)
    p = tmp_path / "sin_umbral.pth"
    torch.save({"model_state_dict": model.state_dict(),
                "n_channels": N_IGNITION_CHANNELS, "temporal_context": 3}, p)
    monkeypatch.setattr(inf, "MODEL_SAVE_PATH", p)
    monkeypatch.setattr(inf, "_ignition_model", None)
    with pytest.raises(RuntimeError, match="umbral"):
        inf.get_ignition_model()


@pytest.mark.parametrize("prob,esperado", [
    (0.01, "Bajo"), (0.09, "Bajo"),
    (0.10, "Moderado"), (0.29, "Moderado"),
    (0.30, "Alto"), (0.69, "Alto"),
    (0.70, "Extremo"), (0.99, "Extremo"),
])
def test_las_bandas_salen_del_checkpoint_no_de_constantes(prob, esperado):
    assert inf.nivel_de_riesgo(prob, META) == esperado


def test_por_debajo_del_umbral_nunca_es_alto():
    """Con las bandas fijas, una probabilidad de 0,20 sobre un umbral de 0,0987
    se reportaba como "Low" pese a estar por ENCIMA del punto de operacion."""
    assert inf.nivel_de_riesgo(0.20, META) != "Bajo"
