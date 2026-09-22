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


def test_ignicion_sin_prediccion():
    """Dia de ignicion: fuego aparece pero el modelo no lo predice.

    Sin prediccion positiva, precision es indefinida (NaN)—no hay nada que
    haya sido predicho correctamente o no. Recall es 0: no capturamos nada
    del fuego que aparecio. IoU tambien 0: sin interseccion.

    Si retornara precision=1.0 seria falso: inventar que todo lo predicho fue
    correcto cuando no se predijo nada.
    """
    pred = np.zeros((2, 2), dtype=bool)
    real = np.array([[1, 0], [0, 1]], dtype=bool)
    m = metricas_binarias(pred, real)
    assert np.isnan(m["precision"])
    assert m["recall"] == 0.0
    assert m["iou"] == 0.0


def test_extincion_falsa_alarma():
    """Dia de extincion: el modelo predice fuego donde se apago.

    Sin fuego real, recall es indefinida (NaN)—no hay objetivo que capturar.
    Precision es 0: nada de lo predicho fue correcto. IoU tambien 0: sin
    interseccion.

    Si retornara recall=1.0 seria falso: inventar que capturamos todo el fuego
    real cuando no habia fuego real que capturar.
    """
    pred = np.array([[1, 0], [0, 1]], dtype=bool)
    real = np.zeros((2, 2), dtype=bool)
    m = metricas_binarias(pred, real)
    assert m["precision"] == 0.0
    assert np.isnan(m["recall"])
    assert m["iou"] == 0.0
