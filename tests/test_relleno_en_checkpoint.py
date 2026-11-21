"""El checkpoint declara con que relleno de huecos se entreno, y la API lo sigue.

Desde 6c75ef5 las dinamicas continuas se rellenan con su media. El checkpoint
servido (ignition_convlstm_v2.pth) se entreno con el relleno anterior (0 crudo
salvo LAI), y la API del arbol principal le pasaba ya el nuevo: lo detecto la
sesion de la web. Un checkpoint sin la clave es anterior al cambio: "cero".
"""
import pytest
import torch

from src.api import inference as inf
from src.features import (IGNITION_CHANNELS, N_IGNITION_CHANNELS, RELLENO_ACTUAL,
                          nan_fill_values)
from src.models.ignition import RobustFireIgnitionModel

STATS = {c: {"mean": 5.0, "std": 1.0} for c in IGNITION_CHANNELS}


def test_el_relleno_cero_reproduce_el_de_antes():
    fill = dict(zip(IGNITION_CHANNELS, nan_fill_values(IGNITION_CHANNELS, STATS, relleno="cero")))
    assert fill["LAI"] == 5.0
    assert all(v == 0.0 for c, v in fill.items() if c != "LAI")


def test_el_relleno_media_es_el_actual():
    assert RELLENO_ACTUAL == "media"
    fill = dict(zip(IGNITION_CHANNELS, nan_fill_values(IGNITION_CHANNELS, STATS)))
    assert fill["surface_pressure_mean"] == 5.0 and fill["CLC_2018_forest_proportion"] == 0.0


def test_un_relleno_desconocido_falla():
    with pytest.raises(ValueError, match="relleno"):
        nan_fill_values(IGNITION_CHANNELS, STATS, relleno="mediana")


def _ck(tmp_path, monkeypatch, **extra):
    model = RobustFireIgnitionModel(num_input_channels=N_IGNITION_CHANNELS,
                                    temporal_context=3, hidden_dims=[64, 128])
    p = tmp_path / "ck.pth"
    torch.save({"model_state_dict": model.state_dict(), "umbral": 0.1,
                "cuantiles": {"q90": 0.3, "q99": 0.7}, "auprc": 0.5, "epoch": 1,
                "n_channels": N_IGNITION_CHANNELS, "temporal_context": 3,
                "hidden_dims": [64, 128], **extra}, p)
    monkeypatch.setattr(inf, "MODEL_SAVE_PATH", p)
    monkeypatch.setattr(inf, "_ignition_model", None)
    monkeypatch.setattr(inf, "_ignition_meta", None)


def test_un_checkpoint_sin_la_clave_se_sirve_con_relleno_cero(tmp_path, monkeypatch):
    _ck(tmp_path, monkeypatch)
    assert inf.relleno_del_modelo() == "cero"


def test_un_checkpoint_nuevo_declara_media(tmp_path, monkeypatch):
    _ck(tmp_path, monkeypatch, relleno="media")
    assert inf.relleno_del_modelo() == "media"


def test_el_entrenador_escribe_la_clave(tmp_path):
    from src.train import guardar_checkpoint
    model = RobustFireIgnitionModel(num_input_channels=N_IGNITION_CHANNELS,
                                    temporal_context=3, hidden_dims=[64, 128])
    model.arquitectura = "convlstm"
    p = tmp_path / "x.pth"
    guardar_checkpoint(p, model, 0.1, 0.5, 1, {"q90": 0.3})
    assert torch.load(p, weights_only=False)["relleno"] == RELLENO_ACTUAL
