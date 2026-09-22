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
    """Sin falsos positivos, TP/(TP+0) = 1. Cubre la rama unica donde
    solo FPR=0 hace desaparecer falsos positivos pero el modelo si detecta.
    """
    assert precision_a_prevalencia(0.9, 0.0, 1e-5) == pytest.approx(1.0)


def test_un_modelo_que_no_detecta_nada_da_cero():
    """Cuando TPR=0 pero FPR>0: TP=0, FP>0, precision=0/(0+FP)=0.
    Distingue del caso degenerado: aqui hay positivos predichos (falsos),
    solo que ningun verdadero positivo. Precision es exactamente cero.
    """
    assert precision_a_prevalencia(0.0, 0.1, 0.5) == pytest.approx(0.0)


def test_la_curva_devuelve_un_punto_por_prevalencia():
    """Valida que curva_de_precision() devuelve exactamente un punto por
    prevalencia y que todos estan en [0, 1]. Fija la interface de la funcion.
    """
    pis = [1e-5, 1e-4, 1e-3]
    curva = curva_de_precision(0.9, 0.05, pis)
    assert [p for p, _ in curva] == pis
    assert all(0.0 <= v <= 1.0 for _, v in curva)


@pytest.mark.parametrize("pi", [-0.1, 1.5])
def test_una_prevalencia_imposible_falla(pi):
    """Prevalencia fuera de [0, 1] es invalida. Fija que no se aceptan
    valores que no representen probabilidades reales.
    """
    with pytest.raises(ValueError):
        precision_a_prevalencia(0.9, 0.05, pi)


def test_degenerado_tpr_y_fpr_cero_con_pi_interior():
    """El modelo no predice positivos a ningun threshold (tpr=0, fpr=0).
    Con pi en (0, 1), el denominador es exactamente cero.
    Precision es indefinida, no cero.
    """
    with pytest.raises(ValueError, match="no predice positivos"):
        precision_a_prevalencia(0.0, 0.0, 0.5)


def test_degenerado_pi_cero_y_fpr_cero():
    """Sin positivos verdaderos (pi=0) ni falsos positivos (fpr=0),
    el modelo hace cero predicciones positivas. Precision indefinida.
    """
    with pytest.raises(ValueError, match="no predice positivos"):
        precision_a_prevalencia(0.9, 0.0, 0.0)


def test_degenerado_pi_uno_y_tpr_cero():
    """Todo es positivo (pi=1) pero el modelo no detecta nada (tpr=0).
    Cero verdaderos positivos, cero predicciones positivas. Precision indefinida.
    """
    with pytest.raises(ValueError, match="no predice positivos"):
        precision_a_prevalencia(0.0, 0.0, 1.0)
