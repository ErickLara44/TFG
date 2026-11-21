"""La augmentacion centrada deja el pixel etiquetado en (H//2, W//2).

El parche de ignicion es 64x64, par: `torch.flip` manda el indice 32 al 31 y la
cabeza centrada (`pool_centrado`) lee siempre el mismo sitio. Sin centrar, 12 de
las 16 combinaciones movian la etiqueta (ignition_pendiente.md).
"""
import itertools

import pytest
import torch

from src import features as F
from src.data.data_ignition_improved import augment_patch
from src.train import construir_scheduler, leer_hidden

COMBINACIONES = list(itertools.product([False, True], [False, True], range(4)))
I_SIN = F.IGNITION_CHANNELS.index("wind_direction_mean_sin")


def _parche_con_marca():
    torch.manual_seed(0)
    x = torch.rand(3, F.N_IGNITION_CHANNELS, 64, 64)
    canal = 0 if I_SIN != 0 else 1
    x[:, canal, 32, 32] = 99.0
    return x, canal


@pytest.mark.parametrize("fx,fy,k", COMBINACIONES)
def test_centrada_conserva_el_pixel_central(fx, fy, k):
    x, canal = _parche_con_marca()
    out = augment_patch(x, flip_x=fx, flip_y=fy, k_rot=k, centrar=True)
    assert torch.all(out[:, canal, 32, 32] == 99.0)


@pytest.mark.parametrize("fx,fy,k", COMBINACIONES)
def test_centrada_es_una_traslacion_de_a_lo_sumo_una_celda_de_la_normal(fx, fy, k):
    """Mismo giro, mismo tratamiento del viento; solo cambia un desplazamiento."""
    x, _ = _parche_con_marca()
    normal = augment_patch(x, flip_x=fx, flip_y=fy, k_rot=k)
    centrada = augment_patch(x, flip_x=fx, flip_y=fy, k_rot=k, centrar=True)
    assert any(torch.equal(torch.roll(normal, (dy, dx), dims=(-2, -1)), centrada)
               for dy in (-1, 0, 1) for dx in (-1, 0, 1))


def test_sin_centrar_el_comportamiento_no_cambia():
    """Las corridas ya entregadas se reproducen igual: 4 de 16 conservan el centro."""
    x, canal = _parche_con_marca()
    quietas = sum(bool(torch.all(augment_patch(x, flip_x=fx, flip_y=fy, k_rot=k)
                                 [:, canal, 32, 32] == 99.0))
                  for fx, fy, k in COMBINACIONES)
    assert quietas == 4


def _lrs(calentamiento, epocas=4, pasos=10, lr=1e-3):
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=lr)
    sched, por_paso = construir_scheduler(opt, epocas, pasos, calentamiento)
    lrs = []
    for _ in range(epocas):
        for _ in range(pasos):
            lrs.append(opt.param_groups[0]["lr"])
            opt.step()
            if por_paso:
                sched.step()
        if not por_paso:
            sched.step()
    return lrs, por_paso


def test_sin_calentamiento_es_el_coseno_por_epoca_de_siempre():
    lrs, por_paso = _lrs(0)
    assert not por_paso
    assert lrs[0] == pytest.approx(1e-3)
    assert lrs[:10] == [lrs[0]] * 10          # constante dentro de la epoca


def test_con_calentamiento_sube_y_luego_baja():
    lrs, por_paso = _lrs(1)
    assert por_paso
    assert lrs[0] < 0.2e-3                    # arranca bajo
    assert max(lrs) == pytest.approx(1e-3, rel=0.05)
    assert lrs.index(max(lrs)) in (9, 10)     # pico al acabar la primera epoca
    assert lrs[-1] < 0.05e-3                  # y el coseno lo lleva casi a cero


def test_leer_hidden():
    assert leer_hidden("32,64") == [32, 64]
    assert leer_hidden(None) == [64, 128]
    with pytest.raises(SystemExit):
        leer_hidden("32,x")
