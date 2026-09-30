"""SWA sobre la meseta y la rejilla del umbral.

Entre la epoca 19 y la 40 el AUPRC de validacion de la v1 oscila entre 0,55400 y
0,57068 sin tendencia: quedarse con el maximo es quedarse con el pico del ruido.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from train_spread import promediar_pesos, umbral_por_f1


def test_promediar_pesos_es_la_media_elemento_a_elemento():
    a = {"w": torch.tensor([0.0, 2.0]), "b": torch.tensor([4.0])}
    b = {"w": torch.tensor([2.0, 4.0]), "b": torch.tensor([6.0])}
    m = promediar_pesos([a, b])
    assert torch.equal(m["w"], torch.tensor([1.0, 3.0]))
    assert torch.equal(m["b"], torch.tensor([5.0]))


def test_promediar_pesos_respeta_los_enteros():
    """num_batches_tracked de BatchNorm es int64: promediarlo como float lo
    corrompe y la pasada de recalculo arranca de un contador absurdo."""
    a = {"n": torch.tensor(10, dtype=torch.int64)}
    b = {"n": torch.tensor(20, dtype=torch.int64)}
    m = promediar_pesos([a, b])
    assert m["n"].dtype == torch.int64


def test_promediar_pesos_exige_al_menos_uno():
    with pytest.raises(ValueError):
        promediar_pesos([])


def test_promediar_pesos_no_altera_los_originales():
    """Los estados vienen de `state_dict()` sobre el modelo vivo: mutarlos
    corromperia el entrenamiento que sigue."""
    a = {"w": torch.tensor([0.0, 2.0])}
    b = {"w": torch.tensor([2.0, 4.0])}
    promediar_pesos([a, b])
    assert torch.equal(a["w"], torch.tensor([0.0, 2.0]))
    assert torch.equal(b["w"], torch.tensor([2.0, 4.0]))


def test_promediar_pesos_deja_las_estadisticas_de_batchnorm_desfasadas():
    """Modo de fallo 4 del plan, fijado por escrito: promediar pesos NO arregla
    BatchNorm. Este test documenta por que la pasada de recalculo existe -- si
    alguien la borra por parecer redundante, aqui esta la razon."""
    bn_a = torch.nn.BatchNorm2d(2)
    bn_b = torch.nn.BatchNorm2d(2)
    bn_a(torch.randn(8, 2, 4, 4) * 1.0 + 10.0)      # una estadistica
    bn_b(torch.randn(8, 2, 4, 4) * 5.0 - 10.0)      # otra muy distinta
    medio = promediar_pesos([bn_a.state_dict(), bn_b.state_dict()])
    # La media de las running_mean NO es la running_mean de los datos juntos.
    assert not torch.allclose(medio["running_mean"], torch.zeros(2), atol=1e-3)


def test_el_recalculo_de_batchnorm_reinicia_las_estadisticas():
    """Lo que hace el entrenador tras promediar: reset + momentum None + pasada."""
    bn = torch.nn.BatchNorm2d(2)
    bn(torch.randn(8, 2, 4, 4) + 50.0)
    assert bn.running_mean.abs().max() > 1.0
    bn.reset_running_stats()
    bn.momentum = None
    assert bn.running_mean.abs().max() == 0.0
    bn.train()
    with torch.no_grad():
        bn(torch.randn(16, 2, 4, 4))
    assert bn.running_mean.abs().max() < 1.0, "la pasada no recalculo sobre los datos nuevos"


def test_la_rejilla_del_umbral_tiene_400_puntos():
    """Con 60 cuantiles el umbral depende de la resolucion del barrido: medido
    el 2026-09-29, 60 puntos dan 0,99037 y 400 dan 0,99316 sobre los MISMOS
    scores, con recalls de test que difieren en 5 puntos."""
    import inspect
    import train_spread
    src = inspect.getsource(train_spread.umbral_por_f1)
    assert "400" in src, "la rejilla sigue siendo la de 60 puntos"


def test_el_umbral_maximiza_f1_sobre_las_evaluables():
    rng = np.random.default_rng(0)
    p = rng.random(20000)
    y = rng.random(20000) < (p ** 6)       # positivas concentradas arriba
    m = np.ones(20000, dtype=bool)
    u, f1 = umbral_por_f1(y, p, m)
    peor = 2 * ((p >= 0.5) & y).sum() / max(((p >= 0.5).sum() + y.sum()), 1)
    assert f1 >= peor
    assert 0.0 < u < 1.0


def test_el_umbral_ignora_las_celdas_fuera_de_la_mascara():
    """Las celdas que ya arden y las rellenadas no puntuan: si entraran, el
    umbral se elegiria sobre una poblacion que no es la que se evalua."""
    rng = np.random.default_rng(1)
    p = rng.random(20000)
    y = rng.random(20000) < (p ** 6)
    m = np.zeros(20000, dtype=bool)
    m[:10000] = True
    u_mascara, _ = umbral_por_f1(y, p, m)
    u_todo, _ = umbral_por_f1(y[:10000], p[:10000], np.ones(10000, dtype=bool))
    assert u_mascara == pytest.approx(u_todo)


def test_la_semilla_es_un_parametro_y_gobierna_la_inicializacion():
    """Sin esto no hay barra de error: una sola corrida no dice si una
    diferencia es real o ruido de inicializacion."""
    import torch
    from src.models.prop import RobustFireSpreadModel

    def pesos(semilla):
        torch.manual_seed(semilla)
        m = RobustFireSpreadModel(input_channels=30, hidden_dims=[32, 64])
        return next(iter(m.state_dict().values())).clone()

    assert torch.equal(pesos(7), pesos(7)), "la misma semilla debe dar los mismos pesos"
    assert not torch.equal(pesos(7), pesos(8)), "semillas distintas deben diferir"


def test_el_entrenador_acepta_semilla():
    import inspect
    import train_spread
    src = inspect.getsource(train_spread.main)
    assert "--semilla" in src, "el entrenador no expone la semilla"
    assert "torch.manual_seed(42)" not in src, "la semilla sigue clavada a 42"
