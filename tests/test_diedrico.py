"""Las ocho transformaciones del grupo diedrico sobre una muestra de propagacion.

El modo de fallo que estos tests existen para cazar es MUDO: una permutacion
girada o un signo del viento al reves no lanzan nada, convergen igual, y solo se
notan como "no ha subido". De ahi que el ultimo test no compruebe algebra contra
algebra, sino contra la geometria del terreno.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from src.data import aspecto as A
from train_spread import CANALES, IDX_ASPECTO_0, IDX_U, IDX_V, transformar_diedrico

N_CANALES = len(CANALES)


def _tensor_de_prueba(i0=IDX_ASPECTO_0):
    x = torch.zeros(3, N_CANALES, 8, 8)
    for s in range(8):
        x[:, i0 + s] = float(s + 1)        # cada sector, su marca
    x[:, 0, 2, 5] = 7.0                     # un escalar asimetrico
    return x


def _aplicar(x, t):
    return transformar_diedrico(x, t, IDX_ASPECTO_0, IDX_U, IDX_V)


def test_la_identidad_no_toca_nada():
    x = _tensor_de_prueba()
    assert torch.equal(_aplicar(x, 0), x)


def test_ocho_transformaciones_distintas():
    x = torch.rand(3, N_CANALES, 8, 8)
    vistos = {_aplicar(x, t).numpy().tobytes() for t in range(8)}
    assert len(vistos) == 8, "dos transformaciones del grupo dan el mismo tensor"


def test_cuatro_rotaciones_vuelven_al_origen():
    x = _tensor_de_prueba()
    y = x
    for _ in range(4):
        y = _aplicar(y, 1)
    assert torch.equal(y, x)


def test_el_espejo_es_su_propia_inversa():
    x = _tensor_de_prueba()
    assert torch.equal(_aplicar(_aplicar(x, 4), 4), x)


def test_la_rotacion_permuta_los_sectores_como_dice_aspecto():
    x = _tensor_de_prueba()
    y = _aplicar(x, 1)
    perm = A.permutacion_rotacion(1)
    for s in range(8):
        assert y[0, IDX_ASPECTO_0 + s].max().item() == pytest.approx(float(perm[s] + 1))


def test_el_viento_rota_como_vector():
    x = torch.zeros(3, N_CANALES, 8, 8)
    x[:, IDX_U] = 1.0    # viento hacia el este
    x[:, IDX_V] = 0.0
    y = _aplicar(x, 1)
    assert y[0, IDX_U].mean().item() == pytest.approx(0.0, abs=1e-6)
    assert y[0, IDX_V].mean().item() == pytest.approx(1.0, abs=1e-6)


def test_los_escalares_solo_se_mueven_de_sitio():
    """Un canal escalar rotado conserva sus valores; solo cambian de posicion."""
    x = _tensor_de_prueba()
    y = _aplicar(x, 1)
    assert sorted(y[0, 0].flatten().tolist()) == sorted(x[0, 0].flatten().tolist())


def test_aspect_nodata_es_invariante_a_la_rotacion():
    """El terreno llano sigue llano al girar: NODATA se mueve de sitio con la
    imagen pero NO entra en la permutacion ciclica de los ocho sectores."""
    i_nod = CANALES.index("aspect_NODATA")
    x = torch.zeros(3, N_CANALES, 8, 8)
    x[:, i_nod] = 0.42
    for t in range(8):
        y = _aplicar(x, t)
        assert torch.allclose(y[:, i_nod], torch.full_like(y[:, i_nod], 0.42))
        for s in range(8):
            assert y[:, IDX_ASPECTO_0 + s].abs().max().item() == 0.0


# --- La prueba de verdad: contra la geometria, no contra mi algebra ---

def _aspecto_one_hot_de(z):
    """Los ocho canales de orientacion que le corresponden a un terreno z."""
    sector = A.sector_desde_rumbo(A.rumbo_desde_elevacion(z))
    return np.stack([(sector == s).astype(np.float32) for s in range(8)])


@pytest.mark.parametrize("t", list(range(8)))
def test_la_permutacion_coincide_con_recalcular_la_orientacion_del_terreno_girado(t):
    """LA defensa contra el fallo mudo.

    Construye una muestra cuya orientacion se deriva de un terreno real, la
    transforma, y compara con la orientacion RECALCULADA sobre ese mismo terreno
    transformado. Si la permutacion o su composicion con el espejo estan
    giradas, estas dos cosas no coinciden -- y ninguna de las dos depende de que
    yo haya derivado bien la permutacion a mano.
    """
    rng = np.random.default_rng(7)
    z = rng.normal(size=(24, 24)).astype(np.float64)
    # Suavizado barato: un terreno con ruido blanco tiene gradiente sin sentido.
    for _ in range(4):
        z = (z + np.roll(z, 1, 0) + np.roll(z, -1, 0)
             + np.roll(z, 1, 1) + np.roll(z, -1, 1)) / 5.0

    x = torch.zeros(1, N_CANALES, 24, 24)
    x[0, IDX_ASPECTO_0:IDX_ASPECTO_0 + 8] = torch.from_numpy(_aspecto_one_hot_de(z))

    y = transformar_diedrico(x, t, IDX_ASPECTO_0, IDX_U, IDX_V)

    z_t = np.rot90(z, t % 4)
    if t >= 4:
        z_t = np.flip(z_t, axis=-1)
    esperado = _aspecto_one_hot_de(np.ascontiguousarray(z_t))

    # El borde queda fuera: np.gradient usa diferencias de un solo lado ahi, y
    # eso no conmuta con la rotacion. El interior es donde vive la geometria.
    obtenido = y[0, IDX_ASPECTO_0:IDX_ASPECTO_0 + 8].numpy()[:, 2:-2, 2:-2]
    acuerdo = (obtenido.argmax(0) == esperado[:, 2:-2, 2:-2].argmax(0)).mean()
    assert acuerdo > 0.98, (
        f"t={t}: la orientacion transformada coincide con la recalculada solo "
        f"el {acuerdo:.1%} de las celdas. La permutacion esta girada."
    )


@pytest.mark.parametrize("forma", [(3, N_CANALES, 8, 8), (2, 3, N_CANALES, 8, 8)])
def test_funciona_con_y_sin_eje_de_lote(forma):
    """El Dataset entrega (T,C,H,W) y la inferencia (B,T,C,H,W). El canal es
    siempre el eje -3: indexar por dim=1 rompe uno de los dos casos."""
    x = torch.rand(*forma)
    y = transformar_diedrico(x, 5, IDX_ASPECTO_0, IDX_U, IDX_V)
    assert y.shape == x.shape


# --- El conjunto de transformaciones es elegible, no fijo ---

AUGMENTACIONES = {"ninguna": (0,), "espejo": (0, 4),
                  "diedrico": (0, 1, 2, 3, 4, 5, 6, 7),
                  "espejo_v1": (0, 8)}   # condiciones v1, ver tests/test_condiciones_v1.py


def test_el_catalogo_de_augmentaciones_declara_sus_tamanyos():
    from train_spread import AUGMENTACIONES as reales
    assert reales == AUGMENTACIONES
    assert len(reales["espejo"]) == 2
    assert len(reales["diedrico"]) == 8


def test_la_transformacion_4_es_el_espejo_horizontal_puro():
    """El espejo x2 reutiliza t=4 (rotacion cero + espejo), que lleva la
    permutacion CORREGIDA: aspect_4 <-> aspect_5. La v1 hacia 4 <-> 6."""
    x = _tensor_de_prueba()
    y = _aplicar(x, 4)
    # espacialmente es un flip en x, sin rotar
    assert torch.equal(y[:, 0], torch.flip(x[:, 0], [-1]))
    # y aspect_4 (indice 3 del bloque) trae lo que habia en aspect_5 (indice 4)
    assert y[0, IDX_ASPECTO_0 + 3].max().item() == pytest.approx(5.0)
    assert y[0, IDX_ASPECTO_0 + 4].max().item() == pytest.approx(4.0)


def test_el_dataset_aplica_solo_las_transformaciones_pedidas(tmp_path):
    from train_spread import CANALES as C, MuestrasSpread
    torch.save({"x": torch.rand(3, len(C), 8, 8), "y": torch.zeros(1, 8, 8),
                "mascara": torch.ones(1, 8, 8), "canales": C}, tmp_path / "fuego_1.pt")
    uno = torch.ones(1, len(C), 1, 1)
    cero = torch.zeros(1, len(C), 1, 1)

    assert len(MuestrasSpread(tmp_path, cero, uno, transformaciones=(0,))) == 1
    d = MuestrasSpread(tmp_path, cero, uno, transformaciones=(0, 4))
    assert len(d) == 2
    assert not torch.equal(d[0][0], d[1][0]), "la segunda vista deberia ser el espejo"
    assert len(MuestrasSpread(tmp_path, cero, uno,
                              transformaciones=AUGMENTACIONES["diedrico"])) == 8
