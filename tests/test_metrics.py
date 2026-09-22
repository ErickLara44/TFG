"""La precision reponderada debe coincidir con la medida directa.

Por que existe: evaluar a prevalencia de despliegue exigiria un conjunto de
test con ~100 negativos por positivo. Medido, son 439.653 parches (~773 GB),
3,3 veces el dataset entero, y no caben en el disco.

No hace falta. TPR y FPR son CONDICIONALES a la clase verdadera --
TPR = P(pred=1 | y=1), FPR = P(pred=1 | y=0) -- asi que no cambian con la
proporcion de clases. La precision si:

    Precision(pi) = TPR*pi / (TPR*pi + FPR*(1-pi))

Este test construye una poblacion sintetica de prevalencia conocida, mide la
precision contando, y comprueba que la formula da lo mismo. Si la formula
estuviera mal, los numeros de despliegue del TFG serian inventados.
"""
import numpy as np
import pytest

from src.metrics import curva_de_precision, precision_a_prevalencia


def test_coincide_con_la_medida_directa():
    """Poblacion de 1.000.000 con prevalencia 0,001, TPR 0,9 y FPR 0,05."""
    n, pi, tpr, fpr = 1_000_000, 0.001, 0.9, 0.05
    n_pos = int(n * pi)
    n_neg = n - n_pos

    tp = n_pos * tpr
    fp = n_neg * fpr
    precision_contada = tp / (tp + fp)

    assert precision_a_prevalencia(tpr, fpr, pi) == pytest.approx(precision_contada)


def test_a_prevalencia_un_medio_no_cambia_nada():
    """Con clases equilibradas, precision = TPR / (TPR + FPR)."""
    assert precision_a_prevalencia(0.8, 0.2, 0.5) == pytest.approx(0.8 / (0.8 + 0.2))


def test_la_precision_cae_al_bajar_la_prevalencia():
    """Es el punto del ejercicio: un modelo bueno en un test 2:1 puede ser
    inutil a 1 entre 35.000."""
    alta = precision_a_prevalencia(0.9, 0.05, 0.33)
    baja = precision_a_prevalencia(0.9, 0.05, 2.8e-5)
    assert baja < alta
    assert baja < 0.01


def test_sin_falsos_positivos_la_precision_es_uno():
    assert precision_a_prevalencia(0.9, 0.0, 1e-5) == pytest.approx(1.0)


def test_un_modelo_que_no_detecta_nada_da_cero():
    assert precision_a_prevalencia(0.0, 0.1, 0.5) == pytest.approx(0.0)


def test_la_curva_devuelve_un_punto_por_prevalencia():
    pis = [1e-5, 1e-4, 1e-3]
    curva = curva_de_precision(0.9, 0.05, pis)
    assert [p for p, _ in curva] == pis
    assert all(0.0 <= v <= 1.0 for _, v in curva)


@pytest.mark.parametrize("pi", [-0.1, 1.5])
def test_una_prevalencia_imposible_falla(pi):
    with pytest.raises(ValueError):
        precision_a_prevalencia(0.9, 0.05, pi)
