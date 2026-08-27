import numpy as np
import torch

from src.data.data_ignition_improved import augment_patch
from src import features as F


def _patch_with_direction(deg: float):
    """Parche (T=3, C, H=8, W=8) con la dirección de viento fijada."""
    c = F.N_IGNITION_CHANNELS
    x = torch.zeros(3, c, 8, 8)
    i_sin = F.IGNITION_CHANNELS.index("wind_direction_mean_sin")
    i_cos = F.IGNITION_CHANNELS.index("wind_direction_mean_cos")
    rad = np.deg2rad(deg)
    x[:, i_sin] = float(np.sin(rad))
    x[:, i_cos] = float(np.cos(rad))
    return x, i_sin, i_cos


def test_horizontal_flip_mirrors_wind_east_west():
    """Un flip en el eje x convierte viento del este en viento del oeste. [V-04/F-09]"""
    x, i_sin, i_cos = _patch_with_direction(90.0)   # este: sin=1, cos=0
    out = augment_patch(x, flip_x=True, flip_y=False, k_rot=0)

    assert out[0, i_sin, 0, 0].item() == -1.0
    assert abs(out[0, i_cos, 0, 0].item()) < 1e-6


def test_vertical_flip_mirrors_wind_north_south():
    x, i_sin, i_cos = _patch_with_direction(0.0)    # norte: sin=0, cos=1
    out = augment_patch(x, flip_x=False, flip_y=True, k_rot=0)

    assert out[0, i_cos, 0, 0].item() == -1.0


def test_rotation_by_90_rotates_wind_vector():
    """Rotar el parche 90 grados rota también la dirección del viento."""
    x, i_sin, i_cos = _patch_with_direction(0.0)    # sin=0, cos=1
    out = augment_patch(x, flip_x=False, flip_y=False, k_rot=1)

    assert abs(out[0, i_sin, 0, 0].item() - (-1.0)) < 1e-6
    assert abs(out[0, i_cos, 0, 0].item()) < 1e-6


def test_identity_augmentation_is_a_noop():
    x, _, _ = _patch_with_direction(37.0)
    out = augment_patch(x, flip_x=False, flip_y=False, k_rot=0)
    assert torch.equal(out, x)
