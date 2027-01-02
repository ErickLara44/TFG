#!/usr/bin/env python3
"""Cuanto pierde XGBoost de ignicion en prueba (2023-2024) si falta cada variable o familia.

Dos preguntas distintas, sobre las mismas 10.254 muestras:

  --parte entrenado    El modelo ya entrenado se queda sin el dato. Se mide de dos maneras:
                       con la media de entrenamiento (lo que hace la aplicacion con un hueco)
                       y barajando sus columnas entre muestras (media de 5 repeticiones).
  --parte reentrenado  Se entrena de nuevo sin la familia, con 3 semillas: dice si otras
                       variables pueden suplirla.

El seno y el coseno de una misma direccion o fecha se quitan juntos. Las familias son las
de outputs/shap_por_familias.json; se anaden dos grupos que se solapan con ellas, el FWI solo
y los seis productos de Copernicus. IC 95 % de la diferencia por remuestreo de dias.

--solo calcula unicamente los grupos indicados y los anade al JSON que ya existe, despues de
comprobar que el modelo con todas las variables sale igual.

    python scripts/exploracion/ignicion_sin_variables.py --negv3 models/negv3 --parte entrenado
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

RAIZ = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(RAIZ), str(RAIZ / "scripts/exploracion")]
from ignicion_sin_fwi import CANALES, COPERNICUS, SEMILLA, ap_ponderado, columnas  # noqa: E402

B, REPETICIONES, SEMILLAS = 1000, 5, (42, 1, 2)


def grupos():
    """({variable: canales}, {familia: canales})."""
    variables = {}
    for c in CANALES:
        variables.setdefault(re.sub(r"_(sin|cos)$", "", c), []).append(c)
    defs = json.loads((RAIZ / "outputs/shap_por_familias.json").read_text())["familias"]
    familias = {f: [c for c in CANALES if re.search(r, c)] for f, r in defs.items() if f != "fuego_de_hoy"}
    if sorted(sum(familias.values(), [])) != sorted(CANALES):
        raise SystemExit("las familias no reparten todos los canales")
    familias.update(fwi=["FWI"], copernicus=list(COPERNICUS))
    return variables, familias


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--negv3", default=str(RAIZ / "models/negv3"))
    ap.add_argument("--parte", choices=("entrenado", "reentrenado"), required=True)
    ap.add_argument("--solo", nargs="+", help="grupos que se calculan y se anaden al JSON existente")
    ap.add_argument("--out", default=str(RAIZ / "outputs/ignicion_sin_variables_{parte}.json"))
    a = ap.parse_args()
    M = Path(a.negv3)

    z = np.load(M / "cache_baselines_ignicion_v3.npz")
    X, y, Xt, yt = z["test_X"], z["test_y"] > 0.5, z["train_X"], z["train_y"]
    pub = json.loads((RAIZ / "outputs/baselines_ignicion_v3.json").read_text())["xgboost_parche"]
    _, dia = np.unique(np.load(M / "preds/meta_test.npz")["fecha"], return_inverse=True)
    D = dia.max() + 1
    rng = np.random.default_rng(SEMILLA)
    pesos = [np.bincount(rng.integers(0, D, D), minlength=D)[dia] for _ in range(B)]

    def remuestra(p):
        f = ap_ponderado(y, p)
        return np.array([f(w) for w in pesos])

    variables, familias = grupos()
    sale = Path(a.out.format(parte=a.parte))
    previo = json.loads(sale.read_text()) if a.solo else None
    if a.solo:
        variables, familias = {}, {f: familias[f] for f in a.solo}
    res = {"n": len(y), "dias": int(D), "B": B, "familias": familias}

    if a.parte == "entrenado":
        m = xgb.Booster()
        m.load_model(str(M / "baselines_ignicion_v3/xgboost_parche.ubj"))
        nota = lambda Z: m.predict(xgb.DMatrix(Z))
        base = nota(X)
        ap0, r0 = average_precision_score(y, base), remuestra(base)
        if abs(ap0 - pub["auprc"]) > 1e-4:
            raise SystemExit("XGBoost no reproduce su AUPRC publicado")
        u, media = pub["umbral"], Xt.mean(0)

        def cifras(p):
            return {"auprc": float(average_precision_score(y, p)), "auroc": float(roc_auc_score(y, p)),
                    "deteccion": float((p >= u)[y].mean()), "falsos_positivos": float((p >= u)[~y].mean())}

        def sin(canales):
            cols = columnas(canales)
            Z = X.copy()
            Z[:, cols] = media[cols]
            p = nota(Z)
            out = cifras(p)
            out.update(diferencia=out["auprc"] - ap0,
                       ic95=np.percentile(remuestra(p) - r0, [2.5, 97.5]).tolist())
            baraja = []
            for k in range(REPETICIONES):
                Z[:, cols] = X[np.random.default_rng(k).permutation(len(X))][:, cols]
                baraja.append(average_precision_score(y, nota(Z)) - ap0)
            out["diferencia_barajando"] = float(np.mean(baraja))
            return out

        res["con_todo"] = cifras(base)
        res["por_variable"] = {v: sin(c) for v, c in variables.items()}
        res["por_familia"] = {f: sin(c) for f, c in familias.items()}
    else:
        def entrena(canales):
            q = np.setdiff1d(np.arange(X.shape[1]), columnas(canales))
            ps = []
            for s in SEMILLAS:
                m = xgb.XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8,
                                      colsample_bytree=0.8, scale_pos_weight=pub["scale_pos_weight"],
                                      eval_metric="aucpr", n_jobs=-1, random_state=s, tree_method="hist")
                m.fit(Xt[:, q], yt)
                ps.append(m.predict_proba(X[:, q])[:, 1])
            return [float(average_precision_score(y, p)) for p in ps], np.mean([remuestra(p) for p in ps], 0)

        a0, r0 = entrena([])
        res.update(semillas=SEMILLAS, con_todo={"auprc": a0}, por_familia={})
        for f, c in familias.items():
            af, rf = entrena(c)
            res["por_familia"][f] = {"auprc": af, "diferencia": float(np.mean(af) - np.mean(a0)),
                                     "ic95": np.percentile(rf - r0, [2.5, 97.5]).tolist()}
            print(f, res["por_familia"][f], flush=True)

    if previo:
        if not np.allclose(res["con_todo"]["auprc"], previo["con_todo"]["auprc"], atol=1e-6, rtol=0):
            raise SystemExit("el modelo con todas las variables no sale igual que en el JSON existente")
        for k in ("familias", "por_familia"):
            previo[k].update(res[k])
        res = previo
    sale.write_text(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
