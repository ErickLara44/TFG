"""La atencion temporal debe ponderar los dias, no devolver una constante.

Defecto que fija este test: `nn.Softmax(dim=1)` se aplicaba a un tensor de
forma (B*T, 1). La dimension 1 tiene tamanyo 1, asi que el softmax devolvia
exactamente 1.0 para cada dia. Consecuencias: no habia ponderacion temporal
que aprender, `(x * w).sum(dim=1)` calculaba una SUMA en vez de una media
ponderada, y los ~3,6 M de parametros de este modulo entrenaban para producir
una constante. La "distribucion de atencion temporal" que el README ofrecia
como interpretabilidad era un vector de unos.
"""
import torch

from src.models.ignition import TemporalAttention


def test_los_pesos_suman_uno_a_lo_largo_del_tiempo():
    """Con el defecto la suma daba T (3), no 1."""
    torch.manual_seed(0)
    att = TemporalAttention(8)
    _, w = att(torch.randn(4, 3, 8))

    assert w.shape == (4, 3, 1), w.shape
    assert torch.allclose(w.sum(dim=1), torch.ones(4, 1), atol=1e-6), (
        f"los pesos suman {w.sum(dim=1).flatten().tolist()}, no 1: "
        "el softmax no esta sobre el eje temporal"
    )


def test_los_pesos_no_son_todos_iguales():
    """Un modulo que devuelve la misma constante para todo dia no pondera."""
    torch.manual_seed(0)
    att = TemporalAttention(8)
    _, w = att(torch.randn(4, 3, 8))

    assert w.std(dim=1).max().item() > 1e-6, (
        "todos los dias reciben el mismo peso: la atencion no discrimina"
    )


def test_un_solo_dia_recibe_todo_el_peso():
    """Caso degenerado T=1: el unico dia debe llevarse el 1.0 entero."""
    att = TemporalAttention(8)
    _, w = att(torch.randn(2, 1, 8))

    assert torch.allclose(w, torch.ones(2, 1, 1), atol=1e-6)
