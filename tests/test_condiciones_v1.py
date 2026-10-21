"""Las condiciones del modelo de propagacion entregado (v1), reproducibles desde HEAD."""
import sys
from pathlib import Path

import pytest
import torch

from src import config
from src.features import SPREAD_FEATURES, SPREAD_FEATURES_V1

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_spread as ts  # noqa: E402

CANALES_V1 = ts.CANALES_V1


def _getitem_ece38f7(x, y, m):
    # copia literal de las lineas 61-71 de `git show ece38f7:scripts/train_spread.py`
    # (flip en x, wind_u negado, aspect_4 <-> aspect_6), con CANALES_V1
    idx_u = CANALES_V1.index("wind_u")
    idx_se, idx_sw = CANALES_V1.index("aspect_4"), CANALES_V1.index("aspect_6")
    x = torch.flip(x, [-1]).clone()
    y, m = torch.flip(y, [-1]), torch.flip(m, [-1])
    x[:, idx_u] = -x[:, idx_u]
    x[:, [idx_se, idx_sw]] = x[:, [idx_sw, idx_se]]
    return x, y, m


def test_canales_v1_son_las_23_mas_fire_state():
    assert CANALES_V1 == list(SPREAD_FEATURES_V1) + ["fire_state"]
    assert len(CANALES_V1) == 24
    assert ts.canales_de("v1") == CANALES_V1
    assert ts.canales_de("v2") == ts.CANALES


def test_espejo_v1_reproduce_bit_a_bit_el_del_modelo_entregado():
    x = torch.randn(3, 24, 32, 32)
    y = (torch.rand(1, 32, 32) > .9).float()
    m = torch.ones(1, 32, 32)
    for a, b in zip(ts.espejo_v1(x, y, m, CANALES_V1), _getitem_ece38f7(x, y, m)):
        assert torch.equal(a, b)


@pytest.mark.parametrize("rasgos,aug", [("v1", "espejo"), ("v1", "diedrico"), ("v2", "espejo_v1")])
def test_las_combinaciones_que_no_existen_se_rechazan(rasgos, aug):
    with pytest.raises(SystemExit, match=aug):
        ts.validar_combinacion(rasgos, aug)


@pytest.mark.parametrize("rasgos,aug", [("v1", "ninguna"), ("v1", "espejo_v1"),
                                        ("v2", "ninguna"), ("v2", "espejo"), ("v2", "diedrico")])
def test_las_combinaciones_validas_pasan(rasgos, aug):
    ts.validar_combinacion(rasgos, aug)


def _guardar(tmp_path, canales):
    n = len(canales)
    torch.save({"x": torch.randn(3, n, 8, 8), "y": torch.zeros(1, 8, 8),
                "mascara": torch.ones(1, 8, 8), "canales": canales}, tmp_path / "fuego_0.pt")


def test_muestras_v1_rechaza_parches_v2(tmp_path):
    _guardar(tmp_path, ts.CANALES)
    media, desv = torch.zeros(1, 24, 1, 1), torch.ones(1, 24, 1, 1)
    with pytest.raises(RuntimeError):
        ts.MuestrasSpread(tmp_path, media, desv, canales=CANALES_V1)


def test_muestras_v2_por_defecto_rechaza_parches_v1(tmp_path):
    _guardar(tmp_path, CANALES_V1)
    media, desv = torch.zeros(1, len(ts.CANALES), 1, 1), torch.ones(1, len(ts.CANALES), 1, 1)
    with pytest.raises(RuntimeError):
        ts.MuestrasSpread(tmp_path, media, desv)


def test_muestras_v1_despacha_el_espejo_v1_antes_de_normalizar(tmp_path):
    _guardar(tmp_path, CANALES_V1)
    media = torch.randn(1, 24, 1, 1)
    desv = torch.rand(1, 24, 1, 1) + 0.5
    ds = ts.MuestrasSpread(tmp_path, media, desv, canales=CANALES_V1,
                           transformaciones=(0, ts.ESPEJO_V1))
    assert len(ds) == 2
    x, y, m = ds.items[0]
    xe, ye, me = _getitem_ece38f7(x, y, m)
    x0, *_ = ds[0]
    x1, y1, m1 = ds[1]
    assert torch.equal(x0, (x - media) / desv)
    assert torch.equal(x1, (xe - media) / desv)
    assert torch.equal(y1, ye) and torch.equal(m1, me)


def test_la_normalizacion_v1_tiene_24_canales():
    stats = {c: {"mean": 1.0, "std": 2.0} for c in SPREAD_FEATURES}
    media, desv = ts.tensores_de_normalizacion(stats, SPREAD_FEATURES_V1)
    assert media.shape == (1, 24, 1, 1) and desv.shape == (1, 24, 1, 1)
    assert media[0, -1, 0, 0] == 0.0 and desv[0, -1, 0, 0] == 1.0
    media2, _ = ts.tensores_de_normalizacion(stats)
    assert media2.shape == (1, len(ts.CANALES), 1, 1)


@pytest.mark.datacube
def test_los_parches_v1_del_disco_traen_la_lista_v1():
    base = config.PROCESSED_DIR / "patches" / "spread_effis" / "train"
    ficheros = sorted(base.glob("fuego_*.pt")) if base.exists() else []
    if not ficheros:
        pytest.skip(f"no hay parches v1 en {base}")
    d = torch.load(ficheros[0], weights_only=False)
    assert d["canales"] == CANALES_V1


def test_tta_con_rasgos_v1_se_rechaza_y_con_v2_pasa():
    with pytest.raises(SystemExit, match="tta"):
        ts.validar_combinacion("v1", "espejo_v1", tta=True)
    ts.validar_combinacion("v2", "espejo", tta=True)
