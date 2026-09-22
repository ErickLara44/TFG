"""Una sola respuesta a "en que celda cae este punto".

Defecto que fija este test: habia dos implementaciones distintas.
`src/firms.py` usaba `floor((x - x0) / res)` (convencion de BORDE) y
`src/api/data_fetcher.py` usaba `argmin(|x - ds.x|)` (convencion de CENTRO).
Difieren en media celda.

Medido por correlacion cruzada de is_fire_firms contra el is_fire del datacubo
sobre los 12 dias mas activos, el pico esta en (0,0): no hay desplazamiento de
celda ENTERA. Pero tener dos respuestas para la misma pregunta es exactamente
lo que src/features.py evita para las variables.

Se adopta la convencion de BORDE porque es la que construyo la etiqueta ya
generada: cambiarla invalidaria los 131.733 parches.
"""
import numpy as np
import pytest
import xarray as xr

from src.grid import celda_desde_xy, celdas_desde_xy


@pytest.fixture
def rejilla():
    """5x4 celdas de 1000 m. y decrece, como en el datacubo real."""
    return xr.Dataset(coords={
        "y": np.array([2000.0, 1000.0, 0.0, -1000.0, -2000.0]),
        "x": np.array([0.0, 1000.0, 2000.0, 3000.0]),
    })


def test_el_origen_cae_en_la_celda_cero(rejilla):
    assert celda_desde_xy(rejilla, 0.0, 2000.0) == (0, 0)


def test_dentro_de_la_celda_no_salta(rejilla):
    """999 m a la derecha del origen sigue siendo la celda 0."""
    assert celda_desde_xy(rejilla, 999.0, 2000.0) == (0, 0)


def test_al_cruzar_el_borde_salta_una_celda(rejilla):
    assert celda_desde_xy(rejilla, 1000.0, 2000.0) == (0, 1)


def test_el_eje_y_decrece(rejilla):
    assert celda_desde_xy(rejilla, 0.0, 1000.0) == (1, 0)
    assert celda_desde_xy(rejilla, 0.0, -1500.0) == (3, 0)


def test_la_version_vectorizada_coincide_con_la_escalar(rejilla):
    xs = np.array([0.0, 999.0, 1000.0, 2500.0])
    ys = np.array([2000.0, 2000.0, 2000.0, -1500.0])
    fil, col = celdas_desde_xy(rejilla, xs, ys)
    for i in range(len(xs)):
        assert (int(fil[i]), int(col[i])) == celda_desde_xy(rejilla, xs[i], ys[i])


def test_el_eje_y_creciente_lanza_en_vez_de_devolver_fila_equivocada():
    """R20: antes no habia guardia -- el eje y creciente daba una fila
    equivocada en silencio (el patron de valor por defecto plausible que el
    proyecto prohibe); solo fallaba si otro modulo, mas tarde, explotaba con
    dimensiones negativas. Ahora tiene que fallar aqui, explicito."""
    rejilla_creciente = xr.Dataset(coords={
        "y": np.array([-2000.0, -1000.0, 0.0, 1000.0, 2000.0]),
        "x": np.array([0.0, 1000.0, 2000.0, 3000.0]),
    })
    with pytest.raises(ValueError, match="decrece"):
        celda_desde_xy(rejilla_creciente, 0.0, 0.0)


def test_resoluciones_distintas_en_x_e_y_lanzan():
    """R20: sin esta guardia, una rejilla con pixeles no cuadrados devolveria
    fila o columna mal calculadas en el eje mas fino, en silencio."""
    rejilla_rectangular = xr.Dataset(coords={
        "y": np.array([2000.0, 1000.0, 0.0, -1000.0, -2000.0]),
        "x": np.array([0.0, 500.0, 1000.0, 1500.0]),
    })
    with pytest.raises(ValueError, match="resolucion"):
        celda_desde_xy(rejilla_rectangular, 0.0, 0.0)
