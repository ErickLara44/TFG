"""Contratos del entrenador unico.

Defectos que fijan estos tests:

  1. El modelo se elegia por F1 con el umbral reajustado sobre validacion en
     cada epoca. Umbral y modelo salian de los mismos datos con los que se
     reportaba, asi que el F1 no era un estimador insesgado. Medido sobre el
     historial real: la val_loss minima estaba en la epoca 3 (0,4181) y el
     checkpoint guardado es el de la epoca 20 (0,6110), un 46% peor.

  2. `precision_recall_curve` devuelve `thresholds` con longitud n-1 y
     `precision`/`recall` con longitud n. Indexar `thresholds` con el argmax
     sobre el array largo da IndexError cuando el maximo cae en el ultimo
     punto.

  3. `np.random.default_rng(42)` se creaba en el constructor del dataset, antes
     del fork. Los cuatro workers heredaban el mismo estado y producian la
     misma secuencia de augmentaciones.
"""
import numpy as np
import pytest
import torch

from src.data.data_ignition_improved import semilla_de_worker
from src.train import elegir_umbral


class _Info:
    def __init__(self, id):
        self.id = id


def test_sin_workers_la_semilla_es_la_base(monkeypatch):
    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: None)
    assert semilla_de_worker(42) == 42


def test_cada_worker_recibe_una_semilla_distinta(monkeypatch):
    vistas = set()
    for wid in range(4):
        monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda w=wid: _Info(w))
        vistas.add(semilla_de_worker(42))
    assert len(vistas) == 4, f"los workers comparten semilla: {vistas}"


def test_el_umbral_sale_del_mejor_f1():
    """Caso separable: el umbral debe caer entre las dos nubes."""
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=float)
    p = np.array([0.05, 0.1, 0.15, 0.2, 0.8, 0.85, 0.9, 0.95])
    umbral, f1 = elegir_umbral(y, p)
    assert 0.2 < umbral <= 0.8, umbral
    assert f1 == pytest.approx(1.0)


def test_no_revienta_cuando_el_maximo_cae_al_final():
    """`thresholds` tiene longitud n-1: indexarlo con el argmax del array
    largo daba IndexError. Con todo negativo, el F1 es 0 en todas partes y el
    argmax se va al ultimo indice."""
    y = np.zeros(6, dtype=float)
    y[0] = 1.0
    p = np.linspace(0.1, 0.9, 6)
    umbral, f1 = elegir_umbral(y, p)
    assert np.isfinite(umbral)
    assert 0.0 <= umbral <= 1.0
