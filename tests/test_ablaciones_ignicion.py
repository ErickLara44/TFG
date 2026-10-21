"""La CNN y la LSTM de ignicion, como recortes de la ConvLSTM.

La CNN es la ConvLSTM sin recurrencia (solo el ultimo dia); la LSTM es la
ConvLSTM con nucleo 1x1 (solo el pixel etiquetado). Lo que va despues del
nucleo es identico, para que la comparacion aisle lo que se quita.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from src.features import N_IGNITION_CHANNELS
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
