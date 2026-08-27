import numpy as np
import pytest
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


def test_combined_flips_and_rotation_compose_correctly():
    """flip_x + flip_y + rot90 sobre un rumbo de 37 grados. La composicion es
    correcta porque el codigo aplica las tres al angulo en el mismo orden que a la
    geometria; sin test, invertir ese orden pasaria inadvertido."""
    x, i_sin, i_cos = _patch_with_direction(37.0)
    out = augment_patch(x, flip_x=True, flip_y=True, k_rot=1)

    rad = np.deg2rad(37.0)
    assert out[0, i_sin, 0, 0].item() == pytest.approx(float(np.cos(rad)), abs=1e-5)
    assert out[0, i_cos, 0, 0].item() == pytest.approx(float(-np.sin(rad)), abs=1e-5)


def test_augment_then_normalize_matches_normalizing_the_augmented_raw():
    """Negar un valor ya normalizado no equivale a normalizar el valor negado.
    Con mean != 0 las dos rutas divergen, y la fisica esta en la cruda. [R32]

    Constantes tomadas de data/processed/ignition_stats.json
    (wind_direction_mean_sin: mean=-0.15852878987789154, std=0.7228361368179321).
    """
    i_sin = F.IGNITION_CHANNELS.index("wind_direction_mean_sin")
    mean, std = -0.15852878987789154, 0.7228361368179321

    raw = torch.zeros(3, F.N_IGNITION_CHANNELS, 4, 4)
    raw[:, i_sin] = 1.0  # rumbo 90 grados

    # Camino correcto: augmentar la cruda, luego normalizar.
    correcto = (augment_patch(raw, flip_x=True, flip_y=False, k_rot=0)[0, i_sin, 0, 0] - mean) / std
    # Camino incorrecto: normalizar primero, luego augmentar (niega el valor ya normalizado).
    incorrecto = augment_patch((raw - mean) / std, flip_x=True, flip_y=False, k_rot=0)[0, i_sin, 0, 0]

    assert correcto == pytest.approx(-1.1642, abs=1e-3)
    assert not np.isclose(float(correcto), float(incorrecto), atol=1e-2), \
        "si estos coinciden, el test no esta midiendo el problema"
