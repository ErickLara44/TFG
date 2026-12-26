"""--dropout llega al modelo, y la precision mixta entrena y valida."""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.ignition import construir_modelo_ignicion
from src.train import entrenar_una_epoca, validar


def _todo():
    torch.manual_seed(0)
    x = torch.randn(8, 3, 5, 16, 16)
    y = (x[:, -1, 0, 8, 8] > 0).float().unsqueeze(1)
    modelo = construir_modelo_ignicion("convlstm", 5, 3, [8, 16], dropout=0.0)
    return modelo, DataLoader(TensorDataset(x, y), batch_size=4), nn.BCEWithLogitsLoss()


def test_con_amp_los_pesos_cambian_y_siguen_en_float32():
    modelo, datos, crit = _todo()
    antes = modelo.ignition_head.weight.detach().clone()
    opt = torch.optim.AdamW(modelo.parameters(), lr=1e-2)
    perdida = entrenar_una_epoca(modelo, datos, crit, opt, torch.device("cpu"), None,
                                 escalador=torch.amp.GradScaler("cpu"))
    assert perdida == perdida and perdida > 0
    assert modelo.ignition_head.weight.dtype == torch.float32
    assert not torch.equal(antes, modelo.ignition_head.weight)


def test_validar_con_amp_da_casi_lo_mismo_y_en_float32():
    modelo, datos, crit = _todo()
    cpu = torch.device("cpu")
    _, _, _, p = validar(modelo, datos, crit, cpu, None)
    _, _, _, q = validar(modelo, datos, crit, cpu, None, amp=True)
    assert q.dtype == p.dtype == "float32"
    assert abs(p - q).max() < 0.02
