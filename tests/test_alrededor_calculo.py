"""El modelo sobre las 121 celdas del cuadrado: en lotes, con la central sola.

La central va en su propio lote de 1, igual que la consulta de celda, para
que su probabilidad sea la del panel bit a bit y no dependa del tamaño de
lote. El cuadrado se puede abandonar entre lotes si llega otro.
"""
import asyncio

import numpy as np
import pytest
import torch

from src.api import alrededor
from src.api import data_fetcher as df
from src.api import inference as inf
from src.features import N_IGNITION_CHANNELS
from src.models.ignition import RobustFireIgnitionModel

CORTES = {"moderado": 0.10, "alto": 0.30, "extremo": 0.70}


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    """Checkpoint sintetico con el contrato que escribe src/train.py."""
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
def bloque():
    rng = np.random.default_rng(7)
    return rng.standard_normal((3, N_IGNITION_CHANNELS, 74, 74)).astype(np.float32)


@pytest.fixture
def espia(monkeypatch):
    """Anota el tamaño de cada lote que llega al modelo."""
    tamanyos = []
    original = inf.probabilidades_en_lote

    def contar(parches):
        tamanyos.append(len(parches))
        return original(parches)

    monkeypatch.setattr(inf, "probabilidades_en_lote", contar)
    return tamanyos


def _todo_espanya():
    return np.ones((11, 11), dtype=bool)


def test_la_central_va_sola_y_coincide_con_predict_ignition(checkpoint, bloque, espia):
    probs = alrededor.calcular(bloque, _todo_espanya(), 5, lambda: False)
    assert espia[0] == 1
    central = df.parche_de(bloque, 5, 0, 0)[None]
    esperada = asyncio.run(inf.predict_ignition(np.ascontiguousarray(central), {}))
    assert probs[60] == esperada["probabilidad"]


def test_los_demas_van_en_lotes_de_32(checkpoint, bloque, espia):
    probs = alrededor.calcular(bloque, _todo_espanya(), 5, lambda: False)
    assert espia == [1, 32, 32, 32, 24]
    assert len(probs) == 121
    assert all(isinstance(p, float) and 0.0 <= p <= 1.0 for p in probs)


def test_cada_celda_lleva_la_probabilidad_de_su_parche(checkpoint, bloque):
    probs = alrededor.calcular(bloque, _todo_espanya(), 5, lambda: False)
    # (dfil, dcol) = (-5, -5) es la primera; (2, -3) la 7*11 + 2 = 79.
    for indice, (dfil, dcol) in [(0, (-5, -5)), (79, (2, -3)), (120, (5, 5))]:
        sola = inf.probabilidades_en_lote(df.parche_de(bloque, 5, dfil, dcol)[None])[0]
        assert probs[indice] == pytest.approx(float(sola), abs=1e-6)


def test_fuera_de_espanya_es_none_y_no_se_evalua(checkpoint, bloque, espia):
    mascara = _todo_espanya()
    fuera = [(0, 0), (0, 1), (10, 10)]
    for i, j in fuera:
        mascara[i, j] = False
    probs = alrededor.calcular(bloque, mascara, 5, lambda: False)
    assert [k for k, p in enumerate(probs) if p is None] == [0, 1, 120]
    assert sum(espia) == 118


def test_un_cuadrado_sustituido_se_abandona(checkpoint, bloque, espia):
    respuestas = iter([False, True, True, True, True, True])
    with pytest.raises(alrededor.Abandonado):
        alrededor.calcular(bloque, _todo_espanya(), 5, lambda: next(respuestas))
    assert espia == [1]


def test_nivel_servido_usa_los_cortes_del_checkpoint(checkpoint):
    assert inf.nivel_servido(0.05) == "bajo"
    assert inf.nivel_servido(0.2) == "moderado"
    assert inf.nivel_servido(0.5) == "alto"
    assert inf.nivel_servido(0.9) == "extremo"
