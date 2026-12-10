#!/usr/bin/env python3
"""XGBoost parche de ignicion v3 con los hiperparametros elegidos en VALIDACION.

La linea base publicada (0,744 de AUPRC en test) usa una configuracion fija
(600 arboles, profundidad 6, lr 0,05) sin mirar validacion, mientras que las redes
eligen su mejor epoca en validacion. Esto la iguala. Regla fijada ANTES de correr:

  1. Rejilla de 24 configuraciones (profundidad 4/6/8, lr 0,03/0,1, min_child_weight
     1/10, colsample 0,5/0,8), con parada temprana sobre el AUPRC de validacion
     (hasta 4000 arboles, paciencia 200). Misma vista (444 columnas) y mismo
     scale_pos_weight que la publicada.
  2. Se elige la de mayor AUPRC de validacion.
  3. Con esa configuracion, 5 semillas; si el promedio de las 5 da mas AUPRC de
     validacion que la semilla 42 sola, el modelo final es el promedio.
  4. El umbral se elige en validacion (F1 maximo) y se aplica en test.

El test solo se calcula para la referencia (ya publicada) y para el final. Se
reporta el final aunque quede por debajo de la referencia.

    nice -n 15 .venv/bin/python scripts/exploracion/xgb_ajuste_val_ignicion.py
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "scripts"))

from baselines_ignicion import VISTAS, _metricas  # noqa: E402
from src.train import elegir_umbral  # noqa: E402

REJILLA = {
    "max_depth": (4, 6, 8),
    "learning_rate": (0.03, 0.1),
    "min_child_weight": (1, 10),
    "colsample_bytree": (0.5, 0.8),
}
SEMILLAS = (42, 1, 2, 3, 4)


def modelo(peso, n_jobs, semilla=42, parada=True, **h):
    base = dict(subsample=0.8, scale_pos_weight=peso, eval_metric="aucpr",
                n_jobs=n_jobs, random_state=semilla, tree_method="hist")
    if parada:
        base.update(n_estimators=4000, early_stopping_rounds=200)
    return xgb.XGBClassifier(**base, **h)


def probas(m, X):
    it = getattr(m, "best_iteration", None)
    rango = (0, it + 1) if it is not None else None
    return m.predict_proba(X, iteration_range=rango)[:, 1] if rango else m.predict_proba(X)[:, 1]


def guardar(ruta, res):
    tmp = Path(str(ruta) + ".tmp")
    tmp.write_text(json.dumps(res, indent=2))
    tmp.replace(ruta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="models/negv3/cache_baselines_ignicion_v3.npz")
    ap.add_argument("--out", default="outputs/xgb_ajuste_val_ignicion_v3.json")
    ap.add_argument("--n-jobs", type=int, default=3)
    args = ap.parse_args()

    z = np.load(RAIZ / args.cache)
    col = VISTAS["parche"]
    trX, trY = z["train_X"][:, col], z["train_y"]
    vaX, vaY = z["val_X"][:, col], z["val_y"]
    teX, teY = z["test_X"][:, col], z["test_y"]
    pos = float(trY.sum())
    peso = (len(trY) - pos) / pos
    out = RAIZ / args.out
    res = json.loads(out.read_text()) if out.exists() else {
        "regla": __doc__.split("\n\n")[1], "rejilla": {}, "scale_pos_weight": peso}

    # 0. Referencia: la configuracion publicada, sin parada temprana.
    if "referencia" not in res:
        t = time.time()
        m = modelo(peso, args.n_jobs, parada=False, n_estimators=600, max_depth=6,
                   learning_rate=0.05, colsample_bytree=0.8)
        m.fit(trX, trY)
        pv, pt = probas(m, vaX), probas(m, teX)
        umbral, _ = elegir_umbral(vaY, pv)
        res["referencia"] = {"auprc_val": float(average_precision_score(vaY, pv)),
                             "test": _metricas(teY, pt, umbral), "segundos": time.time() - t}
        guardar(out, res)
        print(f"referencia: val {res['referencia']['auprc_val']:.4f} "
              f"test {res['referencia']['test']['auprc']:.4f}", flush=True)

    # 1. Rejilla, solo validacion.
    claves = list(REJILLA)
    for valores in itertools.product(*REJILLA.values()):
        h = dict(zip(claves, valores))
        nombre = "_".join(f"{k}={v}" for k, v in h.items())
        if nombre in res["rejilla"]:
            continue
        t = time.time()
        m = modelo(peso, args.n_jobs, **h)
        m.fit(trX, trY, eval_set=[(vaX, vaY)], verbose=False)
        av = float(average_precision_score(vaY, probas(m, vaX)))
        res["rejilla"][nombre] = {**h, "auprc_val": av, "arboles": int(m.best_iteration + 1),
                                  "segundos": time.time() - t}
        guardar(out, res)
        print(f"{nombre}: val {av:.4f} ({m.best_iteration + 1} arboles, "
              f"{time.time() - t:.0f} s)", flush=True)

    # 2. La mejor por validacion.
    mejor = max(res["rejilla"].values(), key=lambda r: r["auprc_val"])
    h = {k: mejor[k] for k in claves}
    res["elegida"] = mejor

    # 3. Cinco semillas con el numero de arboles de la elegida.
    pv, pt = [], []
    for s in SEMILLAS:
        m = modelo(peso, args.n_jobs, semilla=s, parada=False,
                   n_estimators=mejor["arboles"], **h)
        m.fit(trX, trY)
        pv.append(probas(m, vaX)); pt.append(probas(m, teX))
        print(f"semilla {s}: val {average_precision_score(vaY, pv[-1]):.4f}", flush=True)
    val_sola = float(average_precision_score(vaY, pv[0]))
    val_media = float(average_precision_score(vaY, np.mean(pv, axis=0)))
    final_es_media = val_media > val_sola
    pv_f = np.mean(pv, axis=0) if final_es_media else pv[0]
    pt_f = np.mean(pt, axis=0) if final_es_media else pt[0]
    umbral, _ = elegir_umbral(vaY, pv_f)
    res["semillas"] = {"auprc_val_por_semilla": [float(average_precision_score(vaY, p)) for p in pv],
                       "auprc_val_semilla_42": val_sola, "auprc_val_media_5": val_media}
    res["final"] = {"es_media_de_5_semillas": final_es_media,
                    "auprc_val": float(average_precision_score(vaY, pv_f)),
                    "test": _metricas(teY, pt_f, umbral)}
    guardar(out, res)
    np.savez_compressed(RAIZ / "models/negv3/preds_xgb_ajustado_v3.npz",
                        val=pv_f.astype(np.float32), test=pt_f.astype(np.float32),
                        val_y=vaY, test_y=teY)
    print(f"\nFINAL ({'media de 5' if final_es_media else 'semilla 42'}): "
          f"val {res['final']['auprc_val']:.4f} test {res['final']['test']['auprc']:.4f} "
          f"AUROC {res['final']['test']['auroc']:.4f} | referencia test "
          f"{res['referencia']['test']['auprc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
