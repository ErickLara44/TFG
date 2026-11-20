"""Ignicion con pixeles negativos disjuntos entre ajuste y evaluacion.

Por que existe. Los negativos del conjunto de ignicion salen de 5.507 pixeles
fijos: scripts/precompute_data.py crea un IgnitionDataset por mes y
`_generate_spatial_samples` siembra `np.random.default_rng(42)` en cada llamada,
asi que todos los meses recorren la misma secuencia de pixeles. El 100 % de los
negativos de test cae en un pixel que ya fue negativo en train. Las variables
estaticas identifican el pixel, y un modelo puede acertar memorizando cuales son
los pixeles negativos.

Que mide. Lo mismo que las lineas base, quitando esa via: los pixeles negativos
se reparten en K pliegues; para el pliegue k se ajusta SIN los negativos de esos
pixeles y se evalua SOLO contra ellos (los de val para el umbral, los de test
para la cifra). Asi ningun negativo evaluado esta en un pixel visto al ajustar.
Los positivos se reparten al azar entre los K pliegues para conservar la
proporcion 1:2 del conjunto original.

Limites, para leer la cifra: los negativos siguen siendo los mismos ~5.500
lugares (una muestra de Espanya, no toda), cada uno repetido en muchos dias; y
el ajuste usa 4/5 de los negativos. No sustituye a regenerar los negativos con
una semilla por mes; es lo que se puede medir con las caches que ya existen.

Entrada: la cache de scripts/baselines_ignicion.py con el train completo.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[2]
sys.path.append(str(RAIZ))

from scripts.baselines_ignicion import _metricas  # noqa: E402
from scripts.exploracion.xgb_estaticas_vs_dinamicas import (  # noqa: E402
    BLOQUES, C, DINAMICOS, ESTATICOS, columnas)
from src.metrics import resumen_semillas  # noqa: E402
from src.train import elegir_umbral  # noqa: E402

SPLITS = ("train", "val", "test")
METRICAS = ("auprc", "auroc", "f1", "tpr", "fpr")


def clave_de_pixel(X) -> np.ndarray:
    """Identificador del pixel: sus 14 estaticas en el centro (ultimo dia)."""
    est = np.ascontiguousarray(X[:, columnas(ESTATICOS)])
    # Comparacion por bytes: exacta y sin sorpresas con NaN.
    filas = est.view(np.dtype((np.void, est.dtype.itemsize * est.shape[1]))).ravel()
    _, inverso = np.unique(filas, return_inverse=True)
    return inverso


def configuraciones(hilos: int) -> dict:
    """{nombre: (columnas, fabrica(peso))}, con los hiperparametros de las lineas base."""
    def xgboost(peso):
        return xgb.XGBClassifier(
            n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=peso, eval_metric="aucpr",
            n_jobs=hilos, random_state=42, tree_method="hist")

    def logistica(_peso):
        return make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=42))

    def bosque(_peso):
        return RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                      n_jobs=hilos, random_state=42)

    central = columnas(range(C))
    return {
        "logistica_central": (central, logistica),
        "random_forest_central": (central, bosque),
        "xgboost_central": (central, xgboost),
        "xgboost_temporal": (columnas(range(C), instantes=(0, 1, 2)), xgboost),
        "xgboost_parche": (list(range(len(BLOQUES) * 3 * C)), xgboost),
        "xgboost_central_solo_estaticas": (columnas(ESTATICOS), xgboost),
        "xgboost_central_solo_dinamicas": (columnas(DINAMICOS), xgboost),
        "xgboost_parche_solo_estaticas": (columnas(ESTATICOS, bloques=BLOQUES), xgboost),
        "xgboost_parche_solo_dinamicas": (
            columnas(DINAMICOS, instantes=(0, 1, 2), bloques=BLOQUES), xgboost),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default=str(RAIZ / "outputs" / "ignicion_pixeles_disjuntos.json"))
    ap.add_argument("--pliegues", type=int, default=5)
    ap.add_argument("--hilos", type=int, default=4)
    ap.add_argument("--solo", default=None, help="nombres separados por comas (pruebas)")
    args = ap.parse_args()
    K = args.pliegues

    with np.load(args.cache) as z:
        X = {s: z[f"{s}_X"] for s in SPLITS}
        y = {s: (z[f"{s}_y"].ravel() > 0.5) for s in SPLITS}
    cortes = np.cumsum([0] + [len(y[s]) for s in SPLITS])
    pixel_todo = clave_de_pixel(np.concatenate([X[s] for s in SPLITS]))
    pixel = {s: pixel_todo[cortes[i]:cortes[i + 1]] for i, s in enumerate(SPLITS)}

    rng = np.random.default_rng(42)
    neg_px = np.unique(np.concatenate([pixel[s][~y[s]] for s in SPLITS]))
    pliegue_de_px = dict(zip(neg_px.tolist(), rng.permutation(len(neg_px)) % K))
    # Pliegue de cada fila: el de su pixel si es negativa; al azar si es positiva.
    pliegue = {}
    for s in SPLITS:
        p = rng.integers(0, K, size=len(y[s]))
        neg = ~y[s]
        p[neg] = [pliegue_de_px[int(q)] for q in pixel[s][neg]]
        pliegue[s] = p

    descripcion = {
        "pixeles_negativos_distintos": int(len(neg_px)),
        "negativos": {s: int((~y[s]).sum()) for s in SPLITS},
        "negativos_de_test_en_pixel_negativo_de_train": float(np.isin(
            pixel["test"][~y["test"]], pixel["train"][~y["train"]]).mean()),
        "negativos_de_val_en_pixel_negativo_de_train": float(np.isin(
            pixel["val"][~y["val"]], pixel["train"][~y["train"]]).mean()),
    }
    print("descripcion:", descripcion)

    resultados = {
        "protocolo": f"{K} pliegues por pixel negativo: se ajusta sin los negativos de "
                     f"esos pixeles y se evalua solo contra ellos; umbral en val, cifra "
                     f"en test; positivos repartidos al azar entre pliegues",
        "cache": args.cache, "descripcion": descripcion, "modelos": {},
    }
    elegidas = configuraciones(args.hilos)
    if args.solo:
        elegidas = {k: v for k, v in elegidas.items() if k in args.solo.split(",")}

    for nombre, (cols, fabrica) in elegidas.items():
        por_pliegue = []
        for k in range(K):
            # Ajuste: todos los positivos de train y los negativos de OTROS pixeles.
            tr = y["train"] | (pliegue["train"] != k)
            y_tr = y["train"][tr]
            peso = float((~y_tr).sum() / max(1, y_tr.sum()))
            modelo = fabrica(peso).fit(X["train"][tr][:, cols], y_tr.astype(int))
            va, te = pliegue["val"] == k, pliegue["test"] == k
            p_va = modelo.predict_proba(X["val"][va][:, cols])[:, 1]
            p_te = modelo.predict_proba(X["test"][te][:, cols])[:, 1]
            umbral, _ = elegir_umbral(y["val"][va].astype(int), p_va)
            m = _metricas(y["test"][te].astype(int), p_te, umbral)
            m["auprc_val"] = float(average_precision_score(y["val"][va], p_va))
            m["n_ajuste"] = int(tr.sum())
            por_pliegue.append(m)
        resumen = {clave: resumen_semillas([m[clave] for m in por_pliegue])
                   for clave in METRICAS + ("auprc_val",)}
        resultados["modelos"][nombre] = {"n_columnas": len(cols), "resumen": resumen,
                                         "pliegues": por_pliegue}
        print(f"   {nombre:34s} {len(cols):4d} col | test AUPRC "
              f"{resumen['auprc']['media']:.4f} ± {resumen['auprc']['sigma']:.4f} | AUROC "
              f"{resumen['auroc']['media']:.4f} | F1 {resumen['f1']['media']:.4f} | "
              f"val AUPRC {resumen['auprc_val']['media']:.4f} | prev test "
              f"{np.mean([m['prevalencia_del_conjunto'] for m in por_pliegue]):.3f}")

    tmp = Path(args.out).with_suffix(".tmp")
    tmp.write_text(json.dumps(resultados, indent=2, ensure_ascii=False))
    os.replace(tmp, args.out)
    print(f"escrito {args.out}")


if __name__ == "__main__":
    main()
