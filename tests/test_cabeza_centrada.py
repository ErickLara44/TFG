"""La cabeza debe leer el pixel etiquetado, no el promedio de 64x64 km.

Defecto que fijan estos tests: la etiqueta es "fuego en el pixel CENTRAL en
t+1", pero el pooling era AdaptiveAvgPool2d((1,1)) sobre el parche entero. Con
promedio global el modelo no puede localizar nada, y un parche etiquetado 0
puede contener un incendio a 30 km del centro (el rechazo de negativos solo
comprueba el pixel central).

`ventana_del_parche` reproduce el desplazamiento que IgnitionDataset aplica en
los bordes. Medido sobre 150 parches reales: 99,3% caen en (32,32) y el unico
de borde sale en (37,32).
"""
import torch

from src.data.data_ignition_improved import offset_en_parche, ventana_del_parche
from src.models.ignition import RobustFireIgnitionModel

ALTO, ANCHO, PATCH = 920, 1188, 64


def test_en_el_interior_el_pixel_queda_centrado():
    assert offset_en_parche(556, 444, ALTO, ANCHO, PATCH) == (32, 32)


def test_en_el_borde_superior_la_ventana_se_desplaza():
    # cy=5 esta a menos de 32 del borde: la ventana arranca en 0.
    assert ventana_del_parche(5, ALTO, PATCH) == 0
    assert offset_en_parche(5, 444, ALTO, ANCHO, PATCH) == (5, 32)


def test_en_el_borde_inferior_la_ventana_se_pega_al_final():
    cy = ALTO - 3
    assert ventana_del_parche(cy, ALTO, PATCH) == ALTO - PATCH
    assert offset_en_parche(cy, 444, ALTO, ANCHO, PATCH) == (PATCH - 3, 32)


def test_la_ventana_siempre_cabe():
    for c in (0, 1, 31, 32, 500, ALTO - 32, ALTO - 1):
        s = ventana_del_parche(c, ALTO, PATCH)
        assert 0 <= s <= ALTO - PATCH, (c, s)


def _modelo():
    return RobustFireIgnitionModel(num_input_channels=4, temporal_context=2,
                                   hidden_dims=[8, 16])


def test_el_pooling_devuelve_seis_bloques_por_canal():
    m = _modelo()
    out = m.pool_centrado(torch.randn(3, 16, 32, 32))
    assert out.shape == (3, 16 * 6), out.shape


def test_el_primer_bloque_es_el_valor_exacto_del_centro():
    m = _modelo()
    feat = torch.zeros(1, 16, 32, 32)
    feat[0, :, 16, 16] = 7.0
    out = m.pool_centrado(feat)
    assert torch.allclose(out[0, :16], torch.full((16,), 7.0))


def test_una_senyal_en_el_centro_pesa_mas_que_en_la_esquina():
    """Con pooling global las dos daban exactamente lo mismo."""
    m = _modelo()
    centro = torch.zeros(1, 16, 32, 32); centro[0, :, 16, 16] = 5.0
    esquina = torch.zeros(1, 16, 32, 32); esquina[0, :, 0, 0] = 5.0
    assert m.pool_centrado(centro).abs().sum() > m.pool_centrado(esquina).abs().sum()
