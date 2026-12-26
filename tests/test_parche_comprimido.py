"""Los parches comprimidos guardan exactamente los mismos bits que los normales."""
import numpy as np
import torch

from src.data.data_ignition_improved import (PrecomputedIgnitionDataset,
                                             precompute_patches)
from src.data.parche_comprimido import comprimir, descomprimir
from src.features import IGNITION_CHANNELS


def _parche(semilla=0):
    rng = np.random.default_rng(semilla)
    x = rng.normal(size=(3, len(IGNITION_CHANNELS), 64, 64)).astype(np.float32)
    x[:, 0] = x[0, 0]          # un canal estatico
    x[1, 5, 3, 3] = np.nan
    x[2, 6, 0, 0] = -0.0
    return torch.from_numpy(x)


class _Muestras:
    """Lo minimo de IgnitionDataset que usa precompute_patches."""

    def __init__(self, n):
        self.samples = [{"time_index": 40 + i, "y": 100 + i, "x": 200 + i}
                        for i in range(n)]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return _parche(i), torch.tensor([float(i % 2)])


def test_ida_y_vuelta_conserva_los_bits():
    x = _parche()
    y = descomprimir(comprimir(x), x.shape)
    assert y.dtype == torch.float32 and y.shape == x.shape
    assert np.array_equal(x.numpy().view(np.uint32), y.numpy().view(np.uint32))


def test_comprimir_no_modifica_la_entrada():
    x = _parche()
    antes = x.numpy().copy().view(np.uint32)
    comprimir(x)
    assert np.array_equal(antes, x.numpy().view(np.uint32))


def test_el_cargador_lee_igual_un_parche_comprimido(tmp_path):
    precompute_patches(_Muestras(3), tmp_path / "normal")
    precompute_patches(_Muestras(3), tmp_path / "comprimido", comprimir_x=True)
    for i in range(3):
        a, b = (PrecomputedIgnitionDataset(tmp_path / d, [0, 1, 2], return_meta=True)[i]
                for d in ("normal", "comprimido"))
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and a[2] == b[2]


def test_comprimir_x_ocupa_menos_con_canales_repetidos(tmp_path):
    class Lisas(_Muestras):
        def __getitem__(self, i):
            return torch.ones(3, len(IGNITION_CHANNELS), 64, 64), torch.tensor([0.0])
    precompute_patches(Lisas(1), tmp_path / "normal")
    precompute_patches(Lisas(1), tmp_path / "comprimido", comprimir_x=True)
    pesos = [(tmp_path / d / "patch_0.pt").stat().st_size for d in ("normal", "comprimido")]
    assert pesos[1] < pesos[0] / 10
