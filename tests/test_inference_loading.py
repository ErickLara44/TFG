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
