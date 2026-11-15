"""La precision reponderada debe coincidir con la medida directa.

Por que existe: evaluar a prevalencia de despliegue exigiria un conjunto de
test con ~100 negativos por positivo. Medido, son 439.653 parches (~773 GB),
3,3 veces el dataset entero, y no caben en el disco.

No hace falta. TPR y FPR son CONDICIONALES a la clase verdadera --
TPR = P(pred=1 | y=1), FPR = P(pred=1 | y=0) -- asi que no cambian con la
proporcion de clases. La precision si:

    Precision(pi) = TPR*pi / (TPR*pi + FPR*(1-pi))

Este test construye una poblacion sintetica de prevalencia conocida, mide la
precision contando, y comprueba que la formula da lo mismo. Si la formula
estuviera mal, los numeros de despliegue del TFG serian inventados.
"""
import pytest

from src.metrics import curva_de_precision, precision_a_prevalencia, resumen_semillas


def test_coincide_con_la_medida_directa():
    """Poblacion de 1.000.000 con prevalencia 0,001, TPR 0,9 y FPR 0,05."""
    n, pi, tpr, fpr = 1_000_000, 0.001, 0.9, 0.05
    n_pos = int(n * pi)
    n_neg = n - n_pos

    tp = n_pos * tpr
    fp = n_neg * fpr
    precision_contada = tp / (tp + fp)

    assert precision_a_prevalencia(tpr, fpr, pi) == pytest.approx(precision_contada)


def test_a_prevalencia_un_medio_no_cambia_nada():
    """Con clases equilibradas, precision = TPR / (TPR + FPR)."""
    assert precision_a_prevalencia(0.8, 0.2, 0.5) == pytest.approx(0.8 / (0.8 + 0.2))


def test_la_precision_cae_al_bajar_la_prevalencia():
    """Es el punto del ejercicio: un modelo bueno en un test 2:1 puede ser
    inutil a 1 entre 35.000."""
    alta = precision_a_prevalencia(0.9, 0.05, 0.33)
    baja = precision_a_prevalencia(0.9, 0.05, 2.8e-5)
    assert baja < alta
    assert baja < 0.01


def test_sin_falsos_positivos_la_precision_es_uno():
    """Sin falsos positivos, TP/(TP+0) = 1. Cubre la rama unica donde
    solo FPR=0 hace desaparecer falsos positivos pero el modelo si detecta.
    """
    assert precision_a_prevalencia(0.9, 0.0, 1e-5) == pytest.approx(1.0)


def test_un_modelo_que_no_detecta_nada_da_cero():
    """Cuando TPR=0 pero FPR>0: TP=0, FP>0, precision=0/(0+FP)=0.
    Distingue del caso degenerado: aqui hay positivos predichos (falsos),
    solo que ningun verdadero positivo. Precision es exactamente cero.
    """
    assert precision_a_prevalencia(0.0, 0.1, 0.5) == pytest.approx(0.0)


def test_la_curva_devuelve_un_punto_por_prevalencia():
    """Valida que curva_de_precision() devuelve exactamente un punto por
    prevalencia y que todos estan en [0, 1]. Fija la interface de la funcion.
    """
    pis = [1e-5, 1e-4, 1e-3]
    curva = curva_de_precision(0.9, 0.05, pis)
    assert [p for p, _ in curva] == pis
    assert all(0.0 <= v <= 1.0 for _, v in curva)


@pytest.mark.parametrize("pi", [-0.1, 1.5])
def test_una_prevalencia_imposible_falla(pi):
    """Prevalencia fuera de [0, 1] es invalida. Fija que no se aceptan
    valores que no representen probabilidades reales.
    """
    with pytest.raises(ValueError):
        precision_a_prevalencia(0.9, 0.05, pi)


def test_degenerado_tpr_y_fpr_cero_con_pi_interior():
    """El modelo no predice positivos a ningun threshold (tpr=0, fpr=0).
    Con pi en (0, 1), el denominador es exactamente cero.
    Precision es indefinida, no cero.
    """
    with pytest.raises(ValueError, match="no predice positivos"):
        precision_a_prevalencia(0.0, 0.0, 0.5)


def test_degenerado_pi_cero_y_fpr_cero():
    """Sin positivos verdaderos (pi=0) ni falsos positivos (fpr=0),
    el modelo hace cero predicciones positivas. Precision indefinida.
    """
    with pytest.raises(ValueError, match="no predice positivos"):
        precision_a_prevalencia(0.9, 0.0, 0.0)


def test_degenerado_pi_uno_y_tpr_cero():
    """Todo es positivo (pi=1) pero el modelo no detecta nada (tpr=0).
    Cero verdaderos positivos, cero predicciones positivas. Precision indefinida.
    """
    with pytest.raises(ValueError, match="no predice positivos"):
        precision_a_prevalencia(0.0, 0.0, 1.0)


# --- resumen entre semillas -------------------------------------------------

def test_la_sigma_es_la_publicada():
    r = resumen_semillas([0.5707, 0.5857, 0.6017, 0.5951])
    assert r["media"] == pytest.approx(0.5883, abs=1e-4) and r["sigma"] == pytest.approx(0.01346, abs=1e-4) and r["n"] == 4


def test_una_semilla_no_tiene_sigma():
    assert resumen_semillas([0.7438])["sigma"] is None


# --- el script que reune los ficheros por semilla ----------------------------

import json

import torch

from scripts import resumen_ablaciones as ra
from src import config

_MET_IGN = ("auprc", "auroc", "precision", "recall", "f1", "fpr", "tp", "fp", "fn", "tn")
_MET_PROP = ("auprc", "precision", "recall", "f1", "iou", "tp", "fp", "fn")


def _escribe(ruta, d):
    ruta.write_text(json.dumps(d))


def _test_ign(x):
    return {m: x + i for i, m in enumerate(_MET_IGN)}


def _ign_sintetico(out):
    _escribe(out / "test_results_v2.json", _test_ign(1.0))
    _escribe(out / "ignition_metrics_v2.json", {"auprc": 0.5})
    _escribe(out / "test_results_cnn.json", _test_ign(2.0))
    _escribe(out / "ignition_metrics_cnn.json", {"auprc": 0.6})
    for s, x in ((42, 3.0), (1, 4.0), (2, 8.0)):
        _escribe(out / f"test_results_lstm_s{s}.json", _test_ign(x))
        _escribe(out / f"ignition_metrics_lstm_s{s}.json", {"auprc": x / 10})


def test_ignicion_reune_las_semillas(tmp_path):
    _ign_sintetico(tmp_path)
    r = ra.resumir_ignicion(tmp_path)
    assert r["lstm"]["auprc"]["n"] == 3
    assert r["lstm"]["auprc"]["media"] == pytest.approx(5.0)
    assert r["lstm"]["auprc_val"]["media"] == pytest.approx(0.5)
    assert r["lstm"]["semillas"] == [42, 1, 2]
    assert r["convlstm"]["semillas"] == [42] and r["cnn"]["semillas"] == [42]
    assert r["cnn"]["auprc"]["sigma"] is None
    assert r["convlstm"]["tn"]["media"] == pytest.approx(10.0)


def test_ignicion_falla_si_falta_una_semilla(tmp_path):
    _ign_sintetico(tmp_path)
    (tmp_path / "test_results_lstm_s2.json").unlink()
    with pytest.raises(SystemExit) as e:
        ra.resumir_ignicion(tmp_path)
    assert "test_results_lstm_s2.json" in str(e.value)


def _prop_sintetico(out, modelos, repo):
    def test_p(x):
        return {m: x + i for i, m in enumerate(_MET_PROP)}
    _escribe(out / "resultados_spread_v2.json", test_p(1.0))
    (repo / "models").mkdir()
    torch.save({"auprc_val": 0.5}, repo / "models" / "spread_effis_v1.pth")
    for arq in ("convlstm", "cnn", "lstm"):
        semillas = (1, 2, 3) if arq == "convlstm" else (42, 1, 2, 3)
        for s in semillas:
            _escribe(out / f"resultados_spread_{arq}_s{s}.json", test_p(2.0 + s))
            torch.save({"auprc_val": 0.1 * s}, modelos / f"spread_{arq}_v1_s{s}.pth")


def test_propagacion_reune_las_semillas(tmp_path):
    out, modelos, repo = tmp_path / "o", tmp_path / "m", tmp_path / "r"
    out.mkdir(); modelos.mkdir(); repo.mkdir()
    _prop_sintetico(out, modelos, repo)
    r = ra.resumir_propagacion(out, modelos, repo)
    assert r["convlstm"]["semillas"] == [42, 1, 2, 3]
    assert r["convlstm"]["auprc"]["n"] == 4
    assert r["cnn"]["iou"]["n"] == 4
    assert r["convlstm"]["auprc_val"]["valores"][0] == pytest.approx(0.5)
    # el checkpoint de la puerta no entra
    assert "puerta" not in json.dumps(r)
    (modelos / "spread_lstm_v1_s3.pth").unlink()
    with pytest.raises(SystemExit) as e:
        ra.resumir_propagacion(out, modelos, repo)
    assert "spread_lstm_v1_s3.pth" in str(e.value)


def test_ignicion_falla_si_falta_una_clave(tmp_path):
    _ign_sintetico(tmp_path)
    d = _test_ign(3.0)
    del d["fpr"]
    _escribe(tmp_path / "test_results_cnn.json", d)
    with pytest.raises(SystemExit) as e:
        ra.resumir_ignicion(tmp_path)
    assert "test_results_cnn.json" in str(e.value) and "fpr" in str(e.value)


def test_propagacion_falla_si_falta_una_clave(tmp_path):
    out, modelos, repo = tmp_path / "o", tmp_path / "m", tmp_path / "r"
    out.mkdir(); modelos.mkdir(); repo.mkdir()
    _prop_sintetico(out, modelos, repo)
    torch.save({"otra": 1}, modelos / "spread_cnn_v1_s1.pth")
    with pytest.raises(SystemExit) as e:
        ra.resumir_propagacion(out, modelos, repo)
    assert "spread_cnn_v1_s1.pth" in str(e.value) and "auprc_val" in str(e.value)


# ------------------------------------------- variante firms de propagacion
def _prop_firms_sintetico(out, modelos):
    def test_p(x):
        return {m: x + i for i, m in enumerate(_MET_PROP)}
    for arq in ("convlstm", "cnn", "lstm"):
        for s in (42, 1, 2, 3):
            _escribe(out / f"resultados_spread_firms_{arq}_s{s}.json", test_p(2.0 + s))
            torch.save({"auprc_val": 0.1 * s}, modelos / f"spread_firms_{arq}_s{s}.pth")


def test_propagacion_firms_da_cuatro_semillas_por_arquitectura_sin_modelo_entregado(tmp_path):
    out, modelos, repo = tmp_path / "o", tmp_path / "m", tmp_path / "r"
    out.mkdir(); modelos.mkdir(); repo.mkdir()
    _prop_firms_sintetico(out, modelos)   # sin models/ ni resultados_spread_v2.json
    r = ra.resumir_propagacion(out, modelos, repo, variante="firms")
    for arq in ("convlstm", "cnn", "lstm"):
        assert r[arq]["auprc"]["n"] == 4
        assert r[arq]["semillas"] == [42, 1, 2, 3]


def test_propagacion_firms_nombra_el_fichero_que_falta(tmp_path):
    out, modelos, repo = tmp_path / "o", tmp_path / "m", tmp_path / "r"
    out.mkdir(); modelos.mkdir(); repo.mkdir()
    _prop_firms_sintetico(out, modelos)
    (out / "resultados_spread_firms_cnn_s2.json").unlink()
    with pytest.raises(SystemExit) as e:
        ra.resumir_propagacion(out, modelos, repo, variante="firms")
    assert "resultados_spread_firms_cnn_s2.json" in str(e.value)
    _escribe(out / "resultados_spread_firms_cnn_s2.json", {m: 1.0 for m in _MET_PROP})
    (modelos / "spread_firms_lstm_s3.pth").unlink()
    with pytest.raises(SystemExit) as e:
        ra.resumir_propagacion(out, modelos, repo, variante="firms")
    assert "spread_firms_lstm_s3.pth" in str(e.value)


def test_ignicion_con_variante_firms_falla(monkeypatch):
    import sys
    monkeypatch.setattr(sys, "argv", ["x", "--tarea", "ignicion", "--variante", "firms"])
    with pytest.raises(SystemExit) as e:
        ra.main()
    assert "ignicion" in str(e.value)
