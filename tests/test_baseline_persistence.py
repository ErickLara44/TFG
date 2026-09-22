"""La persistencia es el listón que el modelo de propagacion debe superar.

Predecir fire(t+1) = fire(t) no requiere aprender nada, y en un fenomeno que
persiste dias acierta mucho. Un IoU del modelo que no se compare contra este
numero no dice si el modelo aporta algo.

Estos tests fijan la aritmetica de las metricas de segmentacion, que es donde
un signo o un eje equivocado pasa desapercibido.
"""
import numpy as np

from scripts.baseline_persistence import metricas_binarias


def test_prediccion_perfecta():
    a = np.array([[1, 0], [0, 1]], dtype=bool)
    m = metricas_binarias(a, a)
    assert m["iou"] == 1.0
    assert m["dice"] == 1.0
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0


def test_sin_solape():
    pred = np.array([[1, 0], [0, 0]], dtype=bool)
    real = np.array([[0, 1], [0, 0]], dtype=bool)
    m = metricas_binarias(pred, real)
    assert m["iou"] == 0.0
    assert m["dice"] == 0.0


def test_solape_parcial():
    """2 de 3: IoU = 2/3, Dice = 2*2/(2+3)."""
    pred = np.array([[1, 1, 0]], dtype=bool)
    real = np.array([[1, 1, 1]], dtype=bool)
    m = metricas_binarias(pred, real)
    assert m["iou"] == 2 / 3
    assert m["dice"] == 2 * 2 / (2 + 3)
    assert m["precision"] == 1.0
    assert m["recall"] == 2 / 3


def test_todo_vacio_no_divide_por_cero():
    """Sin fuego en ninguno de los dos fotogramas no hay nada que medir.

    Cuando ambas mascaras estan vacias, retorna NaN (no es un 1.0 plausible)
    para que el codigo que use esta funcion pueda detectar y manejar la
    ausencia de informacion explicitamente.
    """
    z = np.zeros((2, 2), dtype=bool)
    m = metricas_binarias(z, z)
    assert all(np.isnan(v) for v in m.values())
