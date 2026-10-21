"""Tests de la biblioteca de diagnostico de propagacion (funciones puras)."""
import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from src.models import diagnostico_spread as dg
from src.models.spread_baselines import auprc_agrupado

H = 32


def _datos(n=5, semilla=0):
    rng = np.random.default_rng(semilla)
    Y = rng.random((n, H, H)) < 0.05
    Y[:, 0, 0] = True  # al menos una positiva por muestra
    M = rng.random((n, H, H)) < 0.9
    M[:, 0, 0] = True
    P = rng.random((n, H, H))
    return Y, P, M


def test_auprc_celdas_coincide_con_auprc_agrupado():
    Y, P, M = _datos()
    r = dg.auprc_celdas(Y, P, M)
    assert r["auprc"] == pytest.approx(auprc_agrupado(list(Y), list(P), list(M)), abs=1e-12)
    assert r["positivas"] == int((Y & M).sum())
    assert r["celdas"] == int(M.sum())


def test_auprc_celdas_sin_positivas_es_nan_y_no_lanza():
    Y, P, M = _datos()
    sel = np.zeros_like(M)
    sel[0] = True
    Y[0] = False
    r = dg.auprc_celdas(Y, P, M, sel=sel)
    assert np.isnan(r["auprc"]) and r["positivas"] == 0 and r["celdas"] > 0


def test_auprc_celdas_respeta_sel():
    Y, P, M = _datos()
    sel = np.zeros_like(M)
    sel[:2] = True
    r = dg.auprc_celdas(Y, P, M, sel=sel)
    assert r["auprc"] == pytest.approx(auprc_agrupado(list(Y[:2]), list(P[:2]), list(M[:2])))


def test_ap_ponderado_igual_a_sklearn_con_empates():
    rng = np.random.default_rng(1)
    y = rng.random(500) < 0.1
    p = np.round(rng.random(500), 1)  # muchos empates
    w = rng.integers(0, 4, 500).astype(float)
    esperado = average_precision_score(y, p, sample_weight=w)
    assert dg.ap_ponderado(y, p, w) == pytest.approx(esperado, abs=1e-9)


def test_replica_ponderada_igual_a_concatenacion_literal():
    Y, P, M = _datos(n=4)
    k = np.array([2, 0, 3, 1])
    idx = np.repeat(np.arange(4), k)
    w = np.broadcast_to(k[:, None, None], Y.shape)[M].astype(float)
    pond = dg.ap_ponderado(Y[M], P[M], w)
    lit = dg.auprc_celdas(Y[idx], P[idx], M[idx])["auprc"]
    assert pond == pytest.approx(lit, abs=1e-9)


def test_bootstrap_una_replica_es_la_concatenacion_de_lo_remuestreado():
    Y, P, M = _datos(n=6)
    r = dg.bootstrap_por_incendio(Y, {"a": P}, M, n=1, semilla=7)
    idx = np.random.default_rng(7).integers(0, 6, 6)
    lit = dg.auprc_celdas(Y[idx], P[idx], M[idx])["auprc"]
    assert r["a"]["ic95"][0] == pytest.approx(lit, abs=1e-9)


def test_bootstrap_mismo_remuestreo_para_todos_los_modelos():
    Y, P, M = _datos()
    r = dg.bootstrap_por_incendio(Y, {"a": P, "b": P.copy()}, M, n=50)
    assert r["a"]["ic95"] == r["b"]["ic95"]
    assert r["a"]["sd"] == r["b"]["sd"]
    assert r["media"]["ic95"] == pytest.approx(r["a"]["ic95"])
    assert r["a"]["auprc"] == pytest.approx(auprc_agrupado(list(Y), list(P), list(M)))
    assert r["n"] == 50 and r["semilla"] == 0


def test_bootstrap_reproducible_y_depende_de_la_semilla():
    Y, P, M = _datos()
    a = dg.bootstrap_por_incendio(Y, {"a": P}, M, n=30, semilla=3)
    b = dg.bootstrap_por_incendio(Y, {"a": P}, M, n=30, semilla=3)
    c = dg.bootstrap_por_incendio(Y, {"a": P}, M, n=30, semilla=4)
    assert a == b
    assert a["a"]["ic95"] != c["a"]["ic95"]


def test_bootstrap_descarta_replicas_sin_positivas():
    Y, P, M = _datos(n=2)
    Y[1] = False
    r = dg.bootstrap_por_incendio(Y, {"a": P}, M, n=100)
    assert r["replicas_descartadas"] > 0


def _fuego_cruz():
    f = np.zeros((3, H, H), bool)
    f[0, 10, 10] = True
    f[1, 5, 5] = True  # sin tocar el resto de la muestra 1
    return f  # la muestra 2 no tiene fuego


def test_estrato_distancia_cinco_estratos():
    e = dg.estrato_distancia(_fuego_cruz())
    assert e[0, 10, 10] == "0"
    assert e[0, 10, 11] == "1"
    assert e[0, 11, 11] == "diag"
    assert e[0, 10, 12] == ">=2"
    assert (e[2] == "sin_fuego").all()


def test_alcanzables_suman_el_total_de_positivas():
    f = _fuego_cruz()
    rng = np.random.default_rng(0)
    Y = rng.random(f.shape) < 0.1
    M = ~f
    Y &= M
    a = dg.alcanzables(Y, M, f)
    assert set(a) == {"1", "diag", ">=2", "sin_fuego"}
    assert sum(v["positivas"] for v in a.values()) == int(Y.sum())
    assert sum(v["fraccion_positivas"] for v in a.values()) == pytest.approx(1.0)
    assert sum(v["celdas"] for v in a.values()) == int(M.sum())
    v = a[">=2"]
    assert v["p_arder"] == pytest.approx(v["positivas"] / v["celdas"])


def test_auprc_por_estrato_muestra():
    Y, P, M = _datos(n=4)
    et = np.array(["x", "y", "x", "y"])
    r = dg.auprc_por_estrato_muestra(Y, P, M, et)
    assert list(r) == ["x", "y"]
    assert r["x"]["incendios"] == 2
    esp = auprc_agrupado(list(Y[[0, 2]]), list(P[[0, 2]]), list(M[[0, 2]]))
    assert r["x"]["auprc"] == pytest.approx(esp)


def test_auprc_por_estrato_celda():
    Y, P, M = _datos(n=3)
    est = np.where(np.arange(H)[None, :, None] < 16, "norte", "sur")
    est = np.broadcast_to(est, Y.shape)
    r = dg.auprc_por_estrato_celda(Y, P, M, est)
    assert list(r) == ["norte", "sur"]
    assert r["norte"]["celdas"] == int(M[:, :16].sum())
    assert r["norte"]["incendios"] == 3


def test_terciles_con_nan():
    v = np.array([1.0, 2, 3, 4, 5, 6, np.nan])
    et, cortes = dg.terciles(v)
    assert cortes == pytest.approx(np.quantile(v[:6], [1 / 3, 2 / 3]))
    assert list(et) == ["T1", "T1", "T2", "T2", "T3", "T3", "nan"]


def test_estrato_casillas_nuevas_cuatro_categorias():
    Y = np.zeros((5, H, H), bool)
    M = np.ones_like(Y)
    Y[1, 0, :1] = True
    Y[2, 0, :2] = True
    Y[3, 0, :3] = True
    Y[4, 0, :9] = True
    M[4, 0, 8] = False  # 8 evaluables, sigue siendo >=4
    assert list(dg.estrato_casillas_nuevas(Y, M)) == ["0", "1", "2-3", "2-3", ">=4"]


def test_errores_por_incendio():
    Y = np.zeros((2, H, H), bool)
    P = np.zeros((2, H, H))
    M = np.ones_like(Y)
    Y[0, 0, :3] = True
    P[0, 0, :2] = 0.9   # 2 tp, 1 fn
    P[0, 1, :4] = 0.9   # 4 fp
    P[1, 5, 5] = 0.5    # fp en el umbral
    M[1, 5, 5] = False  # fuera de la mascara: no cuenta
    e = dg.errores_por_incendio(Y, P, M, 0.5)
    assert list(e["tp"]) == [2, 0]
    assert list(e["fp"]) == [4, 0]
    assert list(e["fn"]) == [1, 0]


def _una_muestra(fila, col):
    f = np.zeros((1, H, H), bool)
    f[0, fila, col] = True
    return f


def test_alineacion_viento_del_norte():
    f = _una_muestra(10, 10)
    u = np.zeros((1, H, H))
    v = np.full((1, H, H), -1.0)  # apunta al sur: sopla del norte
    c = dg.alineacion_viento(f, u, v)
    assert c[0, 11, 10] == pytest.approx(1.0)   # al sur del fuego: sotavento
    assert c[0, 9, 10] == pytest.approx(-1.0)   # al norte: barlovento


def test_alineacion_viento_hacia_el_este():
    f = _una_muestra(10, 10)
    u = np.ones((1, H, H))
    v = np.zeros((1, H, H))
    c = dg.alineacion_viento(f, u, v)
    assert c[0, 10, 11] == pytest.approx(1.0)
    assert c[0, 10, 9] == pytest.approx(-1.0)


def test_alineacion_viento_nan():
    f = np.zeros((2, H, H), bool)
    f[0, 10, 10] = True
    u = np.ones((2, H, H))
    v = np.zeros((2, H, H))
    u[0, 3, 3] = 0.0
    c = dg.alineacion_viento(f, u, v)
    assert np.isnan(c[0, 10, 10])      # la celda arde
    assert np.isnan(c[0, 3, 3])        # viento nulo
    assert np.isnan(c[1]).all()        # sin fuego


def test_fraccion_en_borde():
    sel = np.zeros((1, H, H), bool)
    sel[0, 0, 5] = True    # borde
    sel[0, 31, 31] = True  # borde
    sel[0, 16, 16] = True
    sel[0, 2, 2] = True    # a 2 celdas: no es borde con ancho=2
    assert dg.fraccion_en_borde(sel) == pytest.approx(0.5)
    assert dg.fraccion_en_borde(sel, ancho=3) == pytest.approx(0.75)
