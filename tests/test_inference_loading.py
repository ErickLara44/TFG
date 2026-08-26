import pytest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_get_ignition_model_raises_when_checkpoint_missing(monkeypatch):
    """Un checkpoint ausente debe ser un error, no un modelo silencioso que devuelve 0.0."""
    import src.api.inference as inf

    monkeypatch.setattr(inf, "MODEL_SAVE_PATH", PROJECT_ROOT / "no_existe.pth")
    monkeypatch.setattr(inf, "_ignition_model", None)

    with pytest.raises(RuntimeError, match="checkpoint"):
        inf.get_ignition_model()


def test_get_ignition_model_raises_on_channel_mismatch(monkeypatch, tmp_path):
    """Si el checkpoint no encaja con la arquitectura, debe explotar, no degradarse."""
    import torch
    import src.api.inference as inf

    bad = tmp_path / "bad.pth"
    torch.save({"model_state_dict": {"nada": torch.zeros(1)}}, bad)
    monkeypatch.setattr(inf, "MODEL_SAVE_PATH", bad)
    monkeypatch.setattr(inf, "_ignition_model", None)

    with pytest.raises(RuntimeError):
        inf.get_ignition_model()
