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


def test_humedad_relativa_contra_valor_de_referencia():
    """T=30 C, Td=15 C -> ~40,6% por August-Roche-Magnus."""
    rh = humedad_relativa(np.array([30.0]), np.array([15.0]))
    assert rh[0] == pytest.approx(40.6, abs=0.5)


def test_la_humedad_no_se_sale_de_0_100():
    rh = humedad_relativa(np.array([10.0]), np.array([25.0]))  # rocio > temperatura
    assert 0.0 <= rh[0] <= 100.0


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
