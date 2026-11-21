"""La geometria de la orientacion, y la PUERTA que la verifica contra el terreno.

Una permutacion girada no lanza ninguna excepcion: el modelo converge y aprende
que el fuego sube por la ladera equivocada. El unico sintoma seria "no ha
subido", indistinguible de que el prior no sirviera. De ahi que la convencion se
mida en vez de suponerse.
"""
import os

import numpy as np
import pytest

from src.data import aspecto as A


def test_el_grupo_de_rotaciones_cierra():
    """Cuatro cuartos de vuelta son la identidad."""
    ident = list(range(8))
    assert A.permutacion_rotacion(0) == ident
    assert A.permutacion_rotacion(4) == ident
    dos_veces = [A.permutacion_rotacion(1)[A.permutacion_rotacion(1)[s]] for s in range(8)]
    assert dos_veces == A.permutacion_rotacion(2)


def test_el_espejo_es_su_propia_inversa():
    p = A.permutacion_espejo()
    assert [p[p[s]] for s in range(8)] == list(range(8))


def test_los_sectores_son_intervalos_no_estan_centrados():
    """MEDIDO el 2026-09-29 contra el gradiente de elevation_mean: aspect_{i+1}
    es el INTERVALO [i*45, (i+1)*45), no un sector centrado en i*45.

    Acierto medio 0,672 para esta hipotesis frente a 0,287 para la centrada,
    consistente en los ocho canales. De ahi que el binning use floor y no round.
    """
    assert A.sector_desde_rumbo(0.0) == 0        # justo el borde inferior de [0,45)
    assert A.sector_desde_rumbo(44.9) == 0       # justo debajo del borde superior
    assert A.sector_desde_rumbo(45.0) == 1       # el borde pertenece al siguiente
    assert A.sector_desde_rumbo(359.9) == 7


def test_el_espejo_invierte_el_orden_de_los_bins():
    """Con intervalos, el espejo (rumbo -> -rumbo) manda el bin i al 7-i, no al
    -i. Con la convencion centrada seria -i, y esa es la que la v1 dio por buena:
    scripts/train_spread.py:62-69 intercambiaba aspect_4 con aspect_6 dejando
    aspect_5 fijo. Lo correcto es aspect_4 con aspect_5."""
    p = A.permutacion_espejo()
    assert p == [7, 6, 5, 4, 3, 2, 1, 0]
    assert p[3] == 4, "aspect_4 (indice 3) se espeja en aspect_5 (indice 4)"
    assert p[4] == 3


def test_el_viento_gira_como_vector_no_como_dos_escalares():
    """(u, v) = (este, norte). Un viento hacia el este, girado un cuarto de
    vuelta antihorario con la imagen, apunta al norte."""
    u, v = A.rotar_viento(1.0, 0.0, 1)
    assert (u, v) == pytest.approx((0.0, 1.0))
    assert A.rotar_viento(1.0, 0.0, 4) == pytest.approx((1.0, 0.0))


def test_el_espejo_del_viento_solo_toca_la_componente_este():
    assert A.espejar_viento(3.0, -2.0) == pytest.approx((-3.0, -2.0))


def test_el_rumbo_de_una_ladera_sintetica():
    """Un plano que baja hacia el este mira al este: rumbo 90."""
    z = np.tile(np.arange(10, 0, -1, dtype=np.float64), (10, 1))
    r = A.rumbo_desde_elevacion(z)
    assert r[5, 5] == pytest.approx(90.0, abs=1.0)
    assert A.sector_desde_rumbo(r[5, 5]) == 2   # 2 = aspect_3 = Este


@pytest.mark.datacube
def test_la_convencion_del_datacubo_es_la_supuesta():
    """LA PUERTA. Mide contra el gradiente de elevation_mean que aspect_k es
    el sector k-1 de la brujula.

    Si esto falla, PARA: la permutacion de la augmentacion estaria girada y el
    entrenamiento aprenderia fisica falsa sin lanzar una sola excepcion.
    """
    import xarray as xr
    ruta = os.environ.get("DATACUBE_PATH")
    if not ruta or not os.path.exists(ruta):
        pytest.skip("DATACUBE_PATH no definido o sin el disco externo")

    ds = xr.open_dataset(ruta)
    z = ds["elevation_mean"].values.astype(np.float64)
    sector_del_terreno = A.sector_desde_rumbo(A.rumbo_desde_elevacion(z))

    for i in range(8):
        canal = ds[f"aspect_{i + 1}"].values
        # Celdas donde ESE sector domina la celda de 1 km.
        dominante = np.isfinite(canal) & (canal > 0.5)
        if dominante.sum() < 500:
            pytest.skip(f"aspect_{i + 1} no domina en suficientes celdas")
        acierto = (sector_del_terreno[dominante] == i).mean()
        # El aspecto del cubo se agrego de un DEM mas fino que 1 km, asi que no
        # puede coincidir celda a celda con un gradiente calculado a 1 km. Lo
        # que se exige es que el sector correcto sea el MAS frecuente con
        # holgura: el azar daria 0,125.
        assert acierto > 0.45, (
            f"aspect_{i + 1} coincide con el sector {i} solo el {acierto:.1%} "
            f"de las veces. La convencion NO es 1=N,2=NE...8=NO. PARA el plan "
            f"y corrige src/data/aspecto.py con lo que diga esta medida."
        )
    ds.close()
