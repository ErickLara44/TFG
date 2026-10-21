"""Dataset de la serie del pixel central, leida de una cache en vez de 94k parches.

La LSTM de ignicion solo mira el pixel etiquetado de cada parche de 64x64. Leer el
parche entero cada epoca desde el disco externo, que es lento y se desconecta,
para quedarse con 1/4096 de lo leido, cuesta horas. scripts/extraer_series_ignicion.py
lo hace una vez y este dataset sirve el resultado.

El preprocesado es EL MISMO que el de PrecomputedIgnitionDataset, en el mismo
orden (crudo -> augment_patch -> normalizar): si difiriera, la comparacion de la
LSTM con la CNN y la ConvLSTM mediria el preprocesado y no el modelo.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.data_ignition_improved import augment_patch, semilla_de_worker


class SeriesCentrales(Dataset):
    """`__getitem__` -> (x, y) con x (T, C, 1, 1) normalizado e y (1,) float32."""

    def __init__(self, ruta_npz, split: str, stats: dict, augment: bool):
        with np.load(ruta_npz) as f:
            self.x = torch.from_numpy(f[f"{split}_x"])            # (N, T, C), ya sin NaN
            self.y = np.asarray(f[f"{split}_y"], dtype=np.float32)  # (N,)
        self.stats = stats
        self.augment = augment
        # Se resuelve en el primer uso, ya dentro del worker; reiniciar_rng_del_worker
        # de src/train.py lo reasigna igualmente.
        self._rng = None

    def __len__(self):
        return len(self.y)

    def etiquetas(self) -> np.ndarray:
        """Todas las etiquetas del split, sin leer ni un parche. Sustituye al
        muestreo de 2000 lecturas con el que se medio pos_weight."""
        return self.y

    def __getitem__(self, idx):
        # (T, C) -> (T, C, 1, 1): la forma de un parche de 1x1, que es lo que
        # espera IgnitionLSTM (lee x[:, :, :, H//2, W//2]).
        x = self.x[idx].reshape(self.x.shape[1], self.x.shape[2], 1, 1)

        # El relleno de NaN ya se hizo en la extraccion, sobre el parche entero.
        # La augmentacion va ANTES de normalizar, como en el dataset de parches:
        # niega sin/cos reales, y sobre valores normalizados no equivale. Sobre
        # 1x1 flip y rot90 son la identidad y solo actua el par sin/cos. Los
        # sorteos y su orden son los de PrecomputedIgnitionDataset.
        if self.augment:
            if self._rng is None:
                self._rng = np.random.default_rng(semilla_de_worker())
            rng = self._rng
            x = augment_patch(
                x,
                flip_x=bool(rng.random() > 0.5),
                flip_y=bool(rng.random() > 0.5),
                k_rot=int(rng.integers(0, 4)),
            )

        if self.stats is not None:
            mean = torch.as_tensor(self.stats["mean"], dtype=x.dtype).view(1, -1, 1, 1)
            std = torch.as_tensor(self.stats["std"], dtype=x.dtype).view(1, -1, 1, 1)
            x = (x - mean) / std

        return x, torch.tensor([self.y[idx]], dtype=torch.float32)
