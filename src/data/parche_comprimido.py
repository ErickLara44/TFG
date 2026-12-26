"""Compresion sin perdida de los parches de ignicion.

Un parche crudo son 1,8 MB y el conjunto v3, 185 GB: no caben en Colab. Los
canales estaticos se repiten en los tres dias y los dinamicos cambian poco de
un dia a otro, asi que se guarda el XOR de cada dia con el anterior, con los
cuatro bytes de cada float separados, y zlib. Medido sobre 60 parches v3: 14 %
del tamanyo. Es exacto bit a bit, NaN incluidos.
"""
import zlib

import numpy as np
import torch


def comprimir(x: torch.Tensor) -> torch.Tensor:
    """(T, C, H, W) float32 -> uint8 1D."""
    bits = np.ascontiguousarray(x.numpy()).view(np.uint32).copy()
    bits[1:] ^= bits[:-1].copy()
    planos = bits.view(np.uint8).reshape(-1, 4).T
    return torch.frombuffer(bytearray(zlib.compress(planos.tobytes(), 1)),
                            dtype=torch.uint8)


def descomprimir(z: torch.Tensor, forma) -> torch.Tensor:
    """Inversa de `comprimir`."""
    planos = np.frombuffer(zlib.decompress(z.numpy().tobytes()), np.uint8).reshape(4, -1)
    bits = np.ascontiguousarray(planos.T).view(np.uint32).reshape(tuple(forma))
    np.bitwise_xor.accumulate(bits, axis=0, out=bits)
    return torch.from_numpy(bits.view(np.float32))
