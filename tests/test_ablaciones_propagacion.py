"""La CNN y la LSTM de propagacion, como recortes de la ConvLSTM.

La CNN es la ConvLSTM sin recurrencia (solo el ultimo dia); la LSTM es la
ConvLSTM con nucleo 1x1 (solo el pixel, mas los rasgos del frente). Lo que va
despues del codificador es identico en la CNN, para aislar lo que se quita.
"""
import pytest
import torch

from src.models.prop import (ARQUITECTURAS_PROPAGACION, RobustFireSpreadModel,
                             SpreadCNN, SpreadLSTM, construir_modelo_propagacion)

C = 24


@pytest.fixture(autouse=True)
def _semilla():
    torch.manual_seed(0)


def test_los_tres_dan_un_mapa_de_logits():
    x = torch.randn(2, 3, C, 32, 32)
    for arq in ARQUITECTURAS_PROPAGACION:
        m = construir_modelo_propagacion(arq, C, [8, 16]).eval()
        assert m.arquitectura == arq
        entrada = torch.cat([x, torch.randn(2, 3, 5, 32, 32)], 2) if arq == "lstm" else x
        assert m(entrada)["spread_probability"].shape == (2, 1, 32, 32)


def test_la_fabrica_de_la_convlstm_es_la_clase_original():
    assert type(construir_modelo_propagacion("convlstm", C, [8, 16])) is RobustFireSpreadModel
    assert isinstance(construir_modelo_propagacion("cnn", C, [8, 16]), SpreadCNN)
    assert isinstance(construir_modelo_propagacion("lstm", C, [8, 16]), SpreadLSTM)
    with pytest.raises(ValueError, match="gru"):
        construir_modelo_propagacion("gru", C, [8, 16])


def test_la_cnn_no_ve_los_dias_anteriores():
    m = construir_modelo_propagacion("cnn", C, [8, 16]).eval()
    x = torch.randn(2, 3, C, 32, 32)
    x2 = x.clone()
    x2[:, :-1] += torch.randn_like(x2[:, :-1])
    assert torch.equal(m(x)["spread_probability"], m(x2)["spread_probability"])
    x3 = x.clone()
    x3[:, -1] += 1.0
    assert not torch.allclose(m(x)["spread_probability"], m(x3)["spread_probability"])


def test_la_cnn_comparte_todo_salvo_el_codificador_con_la_convlstm():
    a = set(construir_modelo_propagacion("convlstm", C, [8, 16]).state_dict())
    b = set(construir_modelo_propagacion("cnn", C, [8, 16]).state_dict())
    assert ({k for k in a if not k.startswith("multiscale_lstm.")}
            == {k for k in b if not k.startswith("multiscale_lstm.")})
    assert a != b


def test_la_lstm_es_estrictamente_por_pixel():
    m = construir_modelo_propagacion("lstm", C, [8, 16]).eval()
    x = torch.randn(1, 3, 29, 32, 32)
    x2 = x.clone()
    x2[0, :, :C, 5, 7] += 1.0
    d = (m(x)["spread_probability"] - m(x2)["spread_probability"]).abs()[0, 0]
    assert d[5, 7] > 0 and d.sum() == d[5, 7]


def test_la_lstm_lee_los_rasgos_del_ultimo_instante():
    m = construir_modelo_propagacion("lstm", C, [8, 16]).eval()
    x = torch.randn(2, 3, C + 5, 16, 16)
    base = m(x)["spread_probability"]
    x2 = x.clone()
    x2[:, :-1, C:] += torch.randn_like(x2[:, :-1, C:])
    assert torch.equal(m(x2)["spread_probability"], base)
    x3 = x.clone()
    x3[:, -1, C:] += 1.0
    assert not torch.allclose(m(x3)["spread_probability"], base)
