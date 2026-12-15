#!/usr/bin/env python3
"""Validacion cruzada temporal (B6) y XGBoost por grupos de variables, ignicion v3.

Sustituye a la corrida del 20-11 (rama feat/metricas-ignicion), que se hizo con
los parches anteriores a v3. Aqui todo sale de la cache local
models/negv3/cache_baselines_ignicion_v3.npz (444 columnas), sin el disco:

  - Anyo de cada fila: la cache recorre los parches en orden de numero y no
    falta ninguno (74.787 / 16.728 / 10.254, igual que el registro de
    generacion), asi que la fila i es el parche i y su mes sale del bloque
    "Pre-computando ... (Start ID: S)" de logs/regenerar_v3_lanzador.log. Se
    comprueba que los bloques sean contiguos y sumen el split entero.

Regla fijada ANTES de correr:
  1. Ventana creciente por anyos sobre train + val (2012-2022): pliegue Y =
     ajuste con los anyos < Y, medida en Y, Y = 2016..2022. Test no entra.
     Modelos y configuracion: los publicados (logistica y RF sobre el pixel
     central de t0, XGBoost sobre el parche, 444 columnas).
  2. Particion oficial (ajuste en 2012-2020): AUPRC de cada anyo de 2021 a 2024.
  3. XGBoost parche con solo un grupo de variables (estaticas, dinamicas,
     calendario y combinaciones), ajuste en train y medida en val y test. Es la
     prueba directa de «aprende sitios o condiciones»: SHAP reparte atribucion,
     esto quita la informacion.

    caffeinate -dimsu .venv/bin/python scripts/exploracion/validacion_cruzada_temporal_v3.py
"""
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[2]
CACHE = RAIZ / "models/negv3/cache_baselines_ignicion_v3.npz"
LOG = RAIZ / "logs/regenerar_v3_lanzador.log"
OUT = RAIZ / "outputs/validacion_cruzada_temporal_v3.json"

# src/features.py sin importar `src` (su __init__ exige el disco montado)
_s = importlib.util.spec_from_file_location("_features", RAIZ / "src/features.py")
_f = importlib.util.module_from_spec(_s)
sys.modules["_features"] = _f
_s.loader.exec_module(_f)
CANALES = list(_f.IGNITION_CHANNELS)
C = len(CANALES)
assert C == 37
COL_CANAL = np.array([CANALES[j % C] for j in range(12 * C)])   # 4 bloques x 3 dias x 37
CENTRAL_T0 = np.arange(2 * C, 3 * C)

ESTATICAS = set(CANALES[:14])                   # relieve, CLC, distancias, poblacion, Natura 2000
CALENDARIO = {"is_holiday", "is_weekend", "day_of_year_sin", "day_of_year_cos"}
DINAMICAS = set(CANALES) - ESTATICAS - CALENDARIO
assert len(DINAMICAS) == 19
GRUPOS = {
    "todas": set(CANALES),
    "solo_estaticas": ESTATICAS,
    "solo_dinamicas": DINAMICAS,
    "solo_calendario": CALENDARIO,
    "estaticas_y_calendario": ESTATICAS | CALENDARIO,
    "dinamicas_y_calendario": DINAMICAS | CALENDARIO,
}


def anyos_por_fila():
    bloques, mes = {"train": [], "val": [], "test": []}, None
    for linea in LOG.read_text(errors="replace").splitlines():
        m = re.search(r"Procesando Mes: (\d{4})-(\d{2})", linea)
        if m:
            mes = int(m[1])
        m = re.search(r"Pre-computando (\d+) parches en .*/(\w+) \(Start ID: (\d+)\)", linea)
        if m:
            bloques[m[2]].append((int(m[3]), int(m[1]), mes))
    out = {}
    for split, bs in bloques.items():
        bs.sort()
        a, sig = [], 0
        for ini, n, anyo in bs:
            if ini != sig:
                raise SystemExit(f"{split}: el registro no es contiguo en {ini}")
            a += [anyo] * n
            sig = ini + n
        out[split] = np.array(a)
    return out


def logistica():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced",
                                                              random_state=42))


def bosque():
    return RandomForestClassifier(n_estimators=400, class_weight="balanced", n_jobs=-1, random_state=42)


def xgb_parche(y):
    pos = float(y.sum())
    return xgb.XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, scale_pos_weight=(len(y) - pos) / pos,
                             eval_metric="aucpr", n_jobs=-1, random_state=42, tree_method="hist")


MODELOS = {
    "logistica_central": (logistica, CENTRAL_T0),
    "random_forest_central": (bosque, CENTRAL_T0),
    "xgboost_parche": (None, np.arange(12 * C)),
}


def ajustar_y_medir(nombre, Xa, ya, evals):
    hacer, col = MODELOS[nombre]
    m = (xgb_parche(ya) if hacer is None else hacer()).fit(Xa[:, col], ya)
    out = {}
    for k, (X, y) in evals.items():
        p = m.predict_proba(X[:, col])[:, 1]
        out[k] = {"auprc": float(average_precision_score(y, p)), "auroc": float(roc_auc_score(y, p)),
                  "n": int(len(y)), "positivos": int(y.sum())}
    return out


def main():
    t_ini = time.time()
    z = np.load(CACHE)
    anyo = anyos_por_fila()
    for s in ("train", "val", "test"):
        if len(anyo[s]) != len(z[f"{s}_y"]):
            raise SystemExit(f"{s}: {len(anyo[s])} filas en el registro y {len(z[s + '_y'])} en la cache")
    print({s: sorted(set(a.tolist())) for s, a in anyo.items()}, flush=True)
    X = np.concatenate([z["train_X"], z["val_X"]])
    y = np.concatenate([z["train_y"], z["val_y"]])
    a = np.concatenate([anyo["train"], anyo["val"]])
    res = {"regla": __doc__.split("\n\n")[2], "muestras_por_anyo": {
        int(k): int((a == k).sum()) for k in np.unique(a)}, "pliegues": {}, "particion_oficial_por_anyo": {},
        "xgboost_por_grupos": {}, "grupos": {k: sorted(v) for k, v in GRUPOS.items()}}

    # 1. ventana creciente
    for Y in range(2016, 2023):
        fit, ev = a < Y, a == Y
        res["pliegues"][Y] = {}
        for nombre in MODELOS:
            r = ajustar_y_medir(nombre, X[fit], y[fit], {"medida": (X[ev], y[ev])})["medida"]
            res["pliegues"][Y][nombre] = r
            print(f"  pliegue {Y} {nombre:22s} AUPRC {r['auprc']:.4f}  ({time.time() - t_ini:5.0f} s)", flush=True)
    resumen = {}
    for nombre in MODELOS:
        v = np.array([res["pliegues"][Y][nombre]["auprc"] for Y in res["pliegues"]])
        resumen[nombre] = {"media": float(v.mean()), "desv": float(v.std(ddof=1)),
                           "min": float(v.min()), "max": float(v.max())}
    gana = {Y: max(MODELOS, key=lambda n: res["pliegues"][Y][n]["auprc"]) for Y in res["pliegues"]}
    res["resumen_pliegues"] = resumen
    res["mejor_por_pliegue"] = gana

    # 2. particion oficial, por anyo
    tr = np.isin(a, range(2012, 2021))
    evals = {}
    for Y in (2021, 2022):
        evals[Y] = (X[a == Y], y[a == Y])
    for Y in (2023, 2024):
        s = anyo["test"] == Y
        evals[Y] = (z["test_X"][s], z["test_y"][s])
    evals["test_completo"] = (z["test_X"], z["test_y"])
    for nombre in MODELOS:
        res["particion_oficial_por_anyo"][nombre] = {
            str(k): v for k, v in ajustar_y_medir(nombre, X[tr], y[tr], evals).items()}
        print(f"  oficial {nombre}: " + "  ".join(
            f"{k} {v['auprc']:.4f}" for k, v in res["particion_oficial_por_anyo"][nombre].items()), flush=True)

    # comprobacion: el XGBoost parche oficial tiene que reproducir lo publicado
    t = res["particion_oficial_por_anyo"]["xgboost_parche"]["test_completo"]["auprc"]
    if abs(t - 0.743715) > 1e-4:
        raise SystemExit(f"xgboost_parche oficial da {t:.6f} en test y lo publicado es 0,743715")

    # 3. XGBoost parche por grupos de variables
    for g, canales in GRUPOS.items():
        col = np.flatnonzero(np.isin(COL_CANAL, sorted(canales)))
        m = xgb_parche(z["train_y"]).fit(z["train_X"][:, col], z["train_y"])
        r = {"columnas": int(len(col))}
        for s in ("val", "test"):
            p = m.predict_proba(z[f"{s}_X"][:, col])[:, 1]
            r[s] = {"auprc": float(average_precision_score(z[f"{s}_y"], p)),
                    "auroc": float(roc_auc_score(z[f"{s}_y"], p))}
        res["xgboost_por_grupos"][g] = r
        print(f"  xgb {g:24s} ({len(col):3d} col)  val {r['val']['auprc']:.4f}  test {r['test']['auprc']:.4f}"
              f"  ({time.time() - t_ini:5.0f} s)", flush=True)

    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print("\nventana creciente (2016-2022), AUPRC media ± desv:")
    for n, r in resumen.items():
        print(f"   {n:22s} {r['media']:.4f} ± {r['desv']:.4f}  [{r['min']:.4f}, {r['max']:.4f}]")
    print(f"   mejor por pliegue: {gana}")
    print(f"✓ {OUT}\nFIN", flush=True)


if __name__ == "__main__":
    main()
