#!/usr/bin/env python3
"""Cuanto pierde el modelo de ignicion en prueba (2023-2024) si falta el FWI.

CEMS dejo de actualizar el FWI en noviembre de 2026. Se mide, sobre las 10.254 muestras
de prueba y sin tocar el umbral elegido en validacion:

  - XGBoost ya entrenado, con el FWI sustituido por su media de entrenamiento (lo que
    hace la aplicacion con un hueco), y entrenado de nuevo sin el canal.
  - Lo mismo quitando a la vez las seis variables de Copernicus (satelite y FWI).
  - Las tres LSTM con el FWI en su media. La ConvLSTM no se mide: sus parches no estan
    en la cache.

IC 95 % de la diferencia por remuestreo de dias.

    python scripts/exploracion/ignicion_sin_fwi.py --negv3 models/negv3
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
from src.features import IGNITION_CHANNELS as CANALES  # noqa: E402
from src.models.ignition import construir_modelo_ignicion  # noqa: E402

B, SEMILLA = 2000, 0
C = len(CANALES)
COPERNICUS = ("NDVI", "LAI", "SWI_001", "SWI_020", "LST", "FWI")


def columnas(variables):
    """Las de esas variables en los 12 bloques de la vista de parche."""
    return [CANALES.index(v) + C * j for v in variables for j in range(12)]


def ap_ponderado(y, p):
    """AUPRC con pesos enteros por muestra, para una nota fija: ordena una sola vez."""
    orden = np.argsort(-p, kind="stable")
    yo, po = y[orden], p[orden]
    corte = np.r_[np.flatnonzero(np.diff(po)), len(po) - 1]

    def f(w):
        w = w[orden]
        tp, n = np.cumsum(w * yo)[corte], np.cumsum(w)[corte]
        return float((np.diff(np.r_[0, tp]) * tp / np.maximum(n, 1)).sum() / tp[-1])
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--negv3", default=str(RAIZ / "models/negv3"))
    ap.add_argument("--estadisticas", default=str(RAIZ / "data/local/ignition_stats.json"))
    ap.add_argument("--out", default=str(RAIZ / "outputs/ignicion_sin_fwi.json"))
    a = ap.parse_args()
    M = Path(a.negv3)

    z = np.load(M / "cache_baselines_ignicion_v3.npz")
    X, y, Xt, yt = z["test_X"], z["test_y"] > 0.5, z["train_X"], z["train_y"]
    fecha = np.load(M / "preds/meta_test.npz")["fecha"]
    pub = json.loads((RAIZ / "outputs/baselines_ignicion_v3.json").read_text())["xgboost_parche"]
    red = xgb.Booster()
    red.load_model(str(M / "baselines_ignicion_v3/xgboost_parche.ubj"))

    notas = {"con_todo": red.predict(xgb.DMatrix(X))}
    if abs(average_precision_score(y, notas["con_todo"]) - pub["auprc"]) > 1e-4:
        raise SystemExit("XGBoost no reproduce su AUPRC publicado")
    for nombre, faltan in (("fwi", ("FWI",)), ("copernicus", COPERNICUS)):
        cols = columnas(faltan)
        Z = X.copy()
        Z[:, cols] = Xt[:, cols].mean(0)
        notas[f"{nombre}_en_su_media"] = red.predict(xgb.DMatrix(Z))
        quedan = np.setdiff1d(np.arange(X.shape[1]), cols)
        m = xgb.XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8,
                              colsample_bytree=0.8, scale_pos_weight=pub["scale_pos_weight"],
                              eval_metric="aucpr", n_jobs=-1, random_state=42, tree_method="hist")
        m.fit(Xt[:, quedan], yt)
        notas[f"{nombre}_reentrenado"] = m.predict_proba(X[:, quedan])[:, 1]

    _, dia = np.unique(fecha, return_inverse=True)
    D = dia.max() + 1
    rng = np.random.default_rng(SEMILLA)
    pesos = [np.bincount(rng.integers(0, D, D), minlength=D)[dia] for _ in range(B)]
    remuestras = {}
    for n, p in notas.items():
        f = ap_ponderado(y, p)
        if abs(f(np.ones(len(y), int)) - average_precision_score(y, p)) > 1e-9:
            raise SystemExit("la metrica ponderada no coincide con la de sklearn")
        remuestras[n] = np.array([f(w) for w in pesos])

    xgboost = {}
    for n, p in notas.items():
        avisa = p >= pub["umbral"]
        xgboost[n] = {"auprc": float(average_precision_score(y, p)), "auroc": float(roc_auc_score(y, p))}
        if n == "con_todo" or n.endswith("en_su_media"):      # el umbral es de este modelo
            xgboost[n].update(deteccion=float(avisa[y].mean()), falsos_positivos=float(avisa[~y].mean()))
        if n != "con_todo":
            xgboost[n].update(
                diferencia=xgboost[n]["auprc"] - xgboost["con_todo"]["auprc"],
                ic95=np.percentile(remuestras[n] - remuestras["con_todo"], [2.5, 97.5]).tolist())

    # --- LSTM del pixel central ---------------------------------------------------
    st = json.loads(Path(a.estadisticas).read_text())
    s = np.load(M / "series_ignicion_v3.test.npz")
    if not np.array_equal(s["y"] > 0.5, y):
        raise SystemExit("las series y la cache no llevan las muestras en el mismo orden")
    x = (s["x"] - np.array([st[c]["mean"] for c in CANALES], "f4")) / np.array([st[c]["std"] for c in CANALES], "f4")
    x0 = x.copy()
    x0[:, :, CANALES.index("FWI")] = 0
    lstm = {}
    for semilla in (42, 1, 2):
        ck = torch.load(M / f"ignition_lstm_v2_negv3_s{semilla}.pth", map_location="cpu", weights_only=False)
        r = construir_modelo_ignicion(ck["arquitectura"], ck["n_channels"], ck["temporal_context"], ck["hidden_dims"])
        r.load_state_dict(ck["model_state_dict"])
        r.eval()

        def nota(v):
            with torch.no_grad():
                return np.concatenate([torch.sigmoid(r(b[..., None, None])["ignition"]).numpy().ravel()
                                       for b in torch.tensor(v).split(512)])
        con, sin = (float(average_precision_score(y, nota(v))) for v in (x, x0))
        lstm[str(semilla)] = {"con_todo": con, "fwi_en_su_media": sin}

    res = {"n": len(y), "igniciones": int(y.sum()), "dias": int(D), "B": B, "semilla": SEMILLA,
           "xgboost": xgboost, "lstm": lstm}
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
