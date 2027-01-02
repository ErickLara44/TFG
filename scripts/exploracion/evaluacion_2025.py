#!/usr/bin/env python3
"""Ignicion en 2025, un periodo posterior al cubo, frente al mismo tramo de 2023-2024.

Las notas de 2025 las escribe Colab (colab/cubo_2025_2026.ipynb, rama
feat/ingesta-2025-2026) con los modelos de la particion oficial, sin reentrenar:
XGBoost de hiperparametros fijos y las dos semillas de la ConvLSTM. Aqui se miden:

  - AUPRC y AUROC con IC 95 % por remuestreo de dias (B = 2000, semilla 0).
  - La diferencia pareada XGBoost - ConvLSTM en 2025.
  - 2023-2024 en el mismo tramo del anyo, con los negativos a 2:1 dentro de cada mes
    (el corte de julio descuadra la proporcion).
  - Lo mismo con cada mes pesado segun sus igniciones de 2025. Este analisis se
    decidio DESPUES de ver que las cifras de 2025 eran menores, y asi se dice.

    python scripts/exploracion/evaluacion_2025.py --preds-dir models/negv3/preds
"""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

RAIZ = Path(__file__).resolve().parents[2]
B, SEMILLA = 2000, 0
MODELOS = ("xgboost", "convlstm")


def metricas(y, p, w):
    """AUPRC y AUROC ponderados, con los empates agrupados como en sklearn."""
    o = np.argsort(-p, kind="mergesort")
    y, p, w = y[o], p[o], w[o]
    fin = np.r_[np.nonzero(np.diff(p))[0], len(p) - 1]
    tp, fp = np.cumsum(w * y)[fin], np.cumsum(w * (1 - y))[fin]
    rec = tp / tp[-1]
    ap = np.sum(np.diff(np.r_[0, rec]) * tp / np.maximum(tp + fp, 1e-300))
    return np.array([ap, np.trapezoid(np.r_[0, rec], np.r_[0, fp / fp[-1]])])


def ic(m):
    return np.percentile(m, [2.5, 97.5], axis=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds-2025", default=str(RAIZ / "outputs/predicciones_ignicion_2025.npz"))
    ap.add_argument("--preds-dir", default=str(RAIZ / "models/negv3/preds"))
    ap.add_argument("--out", default=str(RAIZ / "outputs/evaluacion_2025.json"))
    a = ap.parse_args()

    n, d = np.load(a.preds_2025), Path(a.preds_dir)
    r, m, b = (np.load(d / f) for f in ("preds_test.npz", "meta_test.npz", "lineas_base_test.npz"))
    if not np.array_equal(r["idx"], m["idx"]):
        raise SystemExit("las filas de preds_test y meta_test no casan")
    nuevo = {"xgboost": n["xgboost"], "s42": n["convlstm_s42"], "s1": n["convlstm_s1"]}
    viejo = {"xgboost": b["xgboost_parche"], "s42": r["p_convlstm_s42"], "s1": r["p_convlstm_s1"]}
    P = {k: np.r_[nuevo[k], viejo[k]].astype(float) for k in nuevo}
    P["convlstm"] = (P["s42"] + P["s1"]) / 2
    y = np.r_[n["y"], r["y"]].astype(float)
    fecha = np.r_[n["fecha"], m["fecha"] + 1]            # las dos, dia de la etiqueta

    # Controles: las notas de 2023-2024 dan lo publicado y las de 2025, lo de Colab.
    es25 = np.arange(len(y)) < len(n["y"])
    pub = json.loads((RAIZ / "outputs/baselines_ignicion_v3.json").read_text())["xgboost_parche"]["auprc"]
    if abs(average_precision_score(y[~es25], P["xgboost"][~es25]) - pub) > 1e-4:
        raise SystemExit("XGBoost no reproduce su AUPRC publicado en 2023-2024")

    dias = [date.fromordinal(int(f)) for f in fecha]
    mes = np.array([x.month for x in dias])
    md = mes * 100 + np.array([x.day for x in dias])
    tramo = (md >= md[es25].min()) & (md <= md[es25].max())
    anyo = np.array([x.year for x in dias])

    w = np.zeros(len(y))                                 # negativos a 2:1 dentro de cada mes
    for k in np.unique((anyo * 100 + mes)[tramo]):
        q = tramo & (anyo * 100 + mes == k)
        w[q] = 1
        if (q & (y == 0)).any():
            w[q & (y == 0)] = 2 * (q & (y == 1)).sum() / (q & (y == 0)).sum()
    g25, g23 = tramo & es25, tramo & ~es25
    pos = {g: np.array([(q & (y == 1) & (mes == k)).sum() for k in range(13)]) for g, q in (("25", g25), ("23", g23))}
    if ((pos["23"] == 0) & (pos["25"] > 0)).any():
        raise SystemExit("hay un mes de 2025 sin igniciones en 2023-2024: no se puede igualar")
    w_mes = w * np.where(pos["23"][mes] > 0, pos["25"][mes] / np.maximum(pos["23"][mes], 1), 0)

    rng = np.random.default_rng(SEMILLA)

    def medir(q, peso):
        yy, ww = y[q], peso[q]
        _, u = np.unique(fecha[q], return_inverse=True)
        U = u.max() + 1
        W = [np.bincount(rng.integers(0, U, U), minlength=U)[u] * ww for _ in range(B)]
        return U, {k: (metricas(yy, P[k][q], ww), np.array([metricas(yy, P[k][q], v) for v in W]))
                   for k in (*MODELOS, "s42", "s1")}

    casos = {"2025": (g25, w), "2023_2024": (g23, w), "2023_2024_meses_de_2025": (g23, w_mes),
             "2023": (g23 & (anyo == 2023), w), "2024": (g23 & (anyo == 2024), w)}
    med = {k: medir(*v) for k, v in casos.items()}
    # con pesos 1 (2025 ya viene a 2:1) tiene que dar lo mismo que sklearn
    for k in MODELOS:
        s = (average_precision_score(y[g25], P[k][g25]), roc_auc_score(y[g25], P[k][g25]))
        if not np.allclose(med["2025"][1][k][0], s, atol=1e-9):
            raise SystemExit(f"{k}: la metrica ponderada no coincide con sklearn")

    def fila(x):
        v, bo = x
        lo, hi = ic(bo)
        return {n_: {"valor": float(v[i]), "ic95": [float(lo[i]), float(hi[i])]} for i, n_ in enumerate(("auprc", "auroc"))}

    def resta(x, z, p=False):
        e, bo = x[0] - z[0], x[1] - z[1]
        lo, hi = ic(bo)
        out = {}
        for i, n_ in enumerate(("auprc", "auroc")):
            out[n_] = {"valor": float(e[i]), "ic95": [float(lo[i]), float(hi[i])]}
            if p:
                out[n_]["p"] = float((1 + (abs(bo[:, i] - e[i]) >= abs(e[i])).sum()) / (B + 1))
        return out

    verano = lambda g: float(pos[g][6:8].sum() / pos[g].sum())
    res = {
        "B": B, "semilla": SEMILLA, "bloque": "dia",
        "tramo": [str(min(dias[i] for i in np.where(g25)[0])), str(max(dias[i] for i in np.where(g25)[0]))],
        "casos": {k: {"n": int(casos[k][0].sum()), "igniciones": int(y[casos[k][0]].sum()), "dias": int(U),
                      "modelos": {j: fila(x) for j, x in v.items()}} for k, (U, v) in med.items()},
        "xgboost_menos_convlstm_2025": resta(med["2025"][1]["xgboost"], med["2025"][1]["convlstm"], p=True),
        "2025_menos_2023_2024": {k: resta(med["2025"][1][k], med["2023_2024"][1][k]) for k in MODELOS},
        "2025_menos_2023_2024_meses_de_2025": {
            k: resta(med["2025"][1][k], med["2023_2024_meses_de_2025"][1][k]) for k in MODELOS},
        "igniciones_por_mes": {g: {str(k): int(pos[c][k]) for k in range(1, 13) if pos[c][k]}
                               for g, c in (("2025", "25"), ("2023_2024", "23"))},
        "auprc_por_mes_2025": {j: {str(k): float(metricas(y[g25 & (mes == k)], P[j][g25 & (mes == k)], w[g25 & (mes == k)])[0])
                                   for k in range(1, 13) if pos["25"][k]} for j in MODELOS},
        "fraccion_junio_julio": {"2025": verano("25"), "2023_2024": verano("23")},
    }
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    for k, v in res["casos"].items():
        print(k, v["n"], v["igniciones"], {j: (round(x["auprc"]["valor"], 3), [round(q, 3) for q in x["auprc"]["ic95"]])
                                             for j, x in v["modelos"].items() if j in MODELOS})
    print("xgb-convlstm", res["xgboost_menos_convlstm_2025"])
    print("igualando meses", res["2025_menos_2023_2024_meses_de_2025"])


if __name__ == "__main__":
    main()
