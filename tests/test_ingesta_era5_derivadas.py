"""Las variables que NO se descargan, se calculan. Aqui se fija como.

Tres defectos que este test impide:
  - RH por una formula distinta de Magnus daria otro numero que el del cubo.
  - La direccion del viento tiene una discontinuidad en el norte: promediar
    angulos da 180 para 350 y 10. Se reconstruye desde componentes.
  - `t2m_range` vive en el cubo DESPLAZADA -273,15 (src/features.py:104-109).
    Escribir la amplitud fisica "correcta" rompe el canal en silencio, porque
    `Transform.OFFSET_K` le vuelve a sumar 273,15 aguas abajo.
"""
import numpy as np
import pytest

from src.features import REGISTRY, apply_transform
from src.ingesta.era5_derivadas import (
    HUSO_AGREGACION, humedad_relativa, rango_termico_crudo, velocidad_y_direccion,
)


def test_saturacion_cuando_el_rocio_iguala_la_temperatura():
    """Si T == Td el aire esta saturado: RH = 100%."""
    assert humedad_relativa(np.array([20.0]), np.array([20.0])) == pytest.approx(100.0)


def test_la_humedad_fija_las_constantes_de_magnus_17625_y_24304():
    """Hallazgo I9: la tolerancia anterior (40,6 +- 0,5) no decidia nada.

    "Formula de Magnus" no fija constantes: las dos variantes de uso corriente
    son 17,625/243,04 (Alduchov-Eskridge, la que usa este modulo) y 17,27/237,3
    (Tetens). A T=30 C y Td=15 C dan 40,1728 y 40,1914: separadas por 0,019,
    o sea veintiseis veces DENTRO de la tolerancia vieja. El test pasaba con
    cualquiera de las dos, y con varias mas.

    La puerta de 2024 tampoco las distingue (la correlacion entre las dos
    variantes es practicamente 1), asi que si no se fijan aqui no se fijan en
    ningun sitio. Aqui se fijan: la tolerancia es mas estrecha que la
    separacion entre las variantes, y el test lo comprueba explicitamente en
    vez de afirmarlo.
    """
    rh = humedad_relativa(np.array([30.0]), np.array([15.0]))

    assert rh[0] == pytest.approx(40.17284207, abs=0.005)

    tetens = 100.0 * np.exp(17.27 * 15.0 / (237.3 + 15.0)) / \
        np.exp(17.27 * 30.0 / (237.3 + 30.0))
    assert tetens != pytest.approx(40.17284207, abs=0.005), (
        "la tolerancia volvio a ser mas ancha que la diferencia entre las dos "
        "variantes de Magnus: este test ya no fija las constantes")


def test_la_humedad_pasa_de_100_cuando_el_rocio_supera_la_temperatura():
    """Hallazgo I9: la ingesta NO recorta. El cubo guarda RH por encima de 100.

    La prueba esta en el registro del propio proyecto: `RH_min` declara vmax =
    100,0 y `RH_max` declara vmax = 101,0. Esa asimetria solo tiene sentido si
    el cubo publicado GUARDA humedades por encima de 100, o sea si la cadena
    original no recortaba. Es ademas el mismo principio que ya rige en esta
    rama: `escribir_tal_cual` y el ruling de `clip_fill` dicen que el recorte
    es cosa de `apply_transform`, al LEER, no de la ingesta.

    El `np.clip(..., 0.0, 100.0)` que habia aqui era ademas invisible para los
    tres controles que tocan esta variable: la tolerancia de Magnus, un test de
    rango que pasaria igual con un recorte a [0, 90], y una correlacion a 0,999
    que no ve un recorte sobre las pocas milesimas superiores.
    """
    rh = humedad_relativa(np.array([20.0]), np.array([20.1]))

    assert rh[0] > 100.0
    assert rh[0] == pytest.approx(100.6207872, abs=1e-5)
    assert rh[0] <= REGISTRY["RH_max"].vmax
    assert REGISTRY["RH_max"].vmax == 101.0
    assert REGISTRY["RH_min"].vmax == 100.0


def test_viento_del_norte_da_direccion_360_o_0_no_180():
    """Viento que SOPLA DESDE el norte: u=0, v=-1 en convencion meteorologica."""
    _, direccion = velocidad_y_direccion(np.array([0.0]), np.array([-1.0]))
    assert direccion[0] == pytest.approx(0.0, abs=1e-6) or \
           direccion[0] == pytest.approx(360.0, abs=1e-6)


def test_viento_del_oeste_da_270_grados():
    velocidad, direccion = velocidad_y_direccion(np.array([1.0]), np.array([0.0]))
    assert velocidad[0] == pytest.approx(1.0)
    assert direccion[0] == pytest.approx(270.0)


def test_la_direccion_siempre_cae_en_0_360():
    rng = np.random.default_rng(0)
    u = rng.normal(size=500)
    v = rng.normal(size=500)
    _, direccion = velocidad_y_direccion(u, v)
    assert np.all(direccion >= 0.0)
    assert np.all(direccion < 360.0 + 1e-9)


def test_el_rango_termico_se_escribe_desplazado_menos_273_15():
    crudo = rango_termico_crudo(np.array([30.0]), np.array([18.0]))
    assert crudo[0] == pytest.approx(12.0 - 273.15)


def test_el_rango_crudo_cae_dentro_del_rango_declarado_en_el_registro():
    """Lo que escribimos tiene que ser lo que src/features.py dice que es."""
    f = REGISTRY["t2m_range"]
    crudo = rango_termico_crudo(np.array([30.0]), np.array([18.0]))
    assert f.vmin <= crudo[0] <= f.vmax


def test_al_pasar_por_offset_k_sale_la_amplitud_fisica():
    """El viaje completo: escribimos crudo, el registro lo corrige a 12 C."""
    crudo = rango_termico_crudo(np.array([30.0]), np.array([18.0]))
    corregido = apply_transform("t2m_range", crudo)
    assert np.asarray(corregido).ravel()[0] == pytest.approx(12.0)


def test_el_huso_de_agregacion_esta_declarado_explicitamente():
    """ERA5-Land es UTC. Si resulta que el cubo se agrego en otro huso, la puerta
    de 2024 lo cazara por el umbral de 0,999 y este valor es lo que hay que cambiar."""
    assert HUSO_AGREGACION == "UTC"
