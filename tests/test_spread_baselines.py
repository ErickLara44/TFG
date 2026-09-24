"""Las lineas base contra las que se mide el modelo de propagacion.

Existen porque la auditoria encontro que el modelo servido perdia contra copiar
el fuego de ayer y nadie lo sabia: no habia con que comparar. Van ANTES del
modelo a proposito.
"""
import numpy as np
import pytest

from src.models.spread_baselines import (
    auprc_agrupado,
    calibrar_dilatacion,
    distancia_al_fuego,
    probabilidad_por_distancia,
)


def test_la_distancia_es_cero_en_el_fuego_y_crece_hacia_fuera():
    """La dilatacion necesita saber a que distancia esta cada celda del frente."""
    fuego = np.zeros((5, 5), dtype=bool)
    fuego[2, 2] = True

    d = distancia_al_fuego(fuego)

    assert d[2, 2] == 0.0
    assert d[2, 3] == pytest.approx(1.0)
    assert d[0, 0] == pytest.approx(np.hypot(2, 2))


def test_la_dilatacion_se_calibra_con_la_tasa_observada_no_con_un_numero_inventado():
    """El 0,5 del modelo viejo no lo justificaba nadie.

    Aqui la probabilidad de cada anillo sale de contar: de las celdas a distancia
    1, que fraccion ardio.
    """
    dist = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    y = np.array([1, 1, 1, 0, 1, 0, 0, 0], dtype=bool)

    tabla = calibrar_dilatacion(dist, y)

    assert tabla[1.0] == pytest.approx(0.75)
    assert tabla[2.0] == pytest.approx(0.25)


def test_una_distancia_no_vista_en_train_no_se_inventa():
    """Un valor por defecto plausible es justo lo que las restricciones prohiben.

    Fuera del rango calibrado la probabilidad es la del anillo mas lejano que SI
    se observo, y eso se declara; no se extrapola una curva que nadie midio.
    """
    tabla = {1.0: 0.75, 2.0: 0.25}

    p = probabilidad_por_distancia(np.array([1.0, 2.0, 9.0]), tabla)

    assert p.tolist() == pytest.approx([0.75, 0.25, 0.25])


def test_el_auprc_solo_puntua_las_celdas_de_la_mascara():
    """C2: promediar sobre celdas vacias es lo que inflo la metrica vieja 5,5x.

    Las celdas que ya arden y las rellenadas no pueden contar.
    """
    y = np.array([[1, 0], [0, 1]], dtype=bool)
    p = np.array([[0.9, 0.9], [0.1, 0.1]])
    mascara = np.array([[True, True], [True, False]])   # fuera la (1,1)

    ap = auprc_agrupado([y], [p], [mascara])

    # quedan 3 celdas: (0,0)=1 con p=0,9 | (0,1)=0 con p=0,9 | (1,0)=0 con p=0,1
    assert ap == pytest.approx(0.5, abs=1e-6)
