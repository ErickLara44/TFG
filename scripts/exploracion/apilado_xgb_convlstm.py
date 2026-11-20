#!/usr/bin/env python3
"""¿La ConvLSTM de ignicion aporta algo sobre XGBoost (vista parche)?

Version barata del hibrido residual que preparaba la sesion iberfire-3e, sin
entrenar nada. Se toman los dos modelos ya ajustados, se puntua cada muestra de
validacion y de prueba con los dos, y se ajusta EN VALIDACION una logistica
sobre [margen de XGBoost, logit de la ConvLSTM]. Despues se evalua en prueba.

Si la combinacion no supera a XGBoost solo, la red no tiene informacion que a
los arboles les falte, y el hibrido completo (9-17 h de disco) no compensa.

La diferencia se acompanya de un IC bootstrap pareado sobre prueba, porque
0,90 frente a 0,91 sin intervalo no dice nada.

Comprobaciones antes de creerse nada:
- las etiquetas de la cache de las lineas base y las del dataset de la red
  coinciden muestra a muestra (mismo orden, `indices_existentes`);
- cada modelo por separado reproduce su AUPRC publicado (0,9041 y 0,7438).

Uso:
    python scripts/exploracion/apilado_xgb_convlstm.py
Lee el disco externo una vez: unos 37.000 parches de val y test.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import config
from src.data.data_ignition_improved import (PrecomputedIgnitionDataset,
                                             build_channel_stats_arrays)
from src.features import IGNITION_FEATURES
from src.train import cargar_checkpoint, cargar_stats, indices_existentes

D = Path("/Volumes/Erick /fireeye/data")


def puntuar_red(ruta_modelo, data_dir, split, device, cache):
    """Logits de la red en el orden de indices_existentes. Se cachean."""
    if cache.exists():
        z = np.load(cache)
        if f"{split}_logit" in z.files:
            return z[f"{split}_logit"], z[f"{split}_y"]
    model, _ = cargar_checkpoint(ruta_modelo, device)
    model.eval()
    d = Path(data_dir) / split
    idx = indices_existentes(d)
    stats = build_channel_stats_arrays(IGNITION_FEATURES, cargar_stats())
    ds = PrecomputedIgnitionDataset(d, indices=idx, stats=stats, augment=False)
    ys, ls = [], []
    with torch.no_grad():
        for i, (x, y) in enumerate(DataLoader(ds, batch_size=64, shuffle=False)):
            ls.append(model(x.to(device))["ignition"].float().cpu().numpy().ravel())
            ys.append(y.numpy().ravel())
            if i % 50 == 0:
                print(f"   {split}: {i * 64:,}/{len(idx):,}", flush=True)
    logit, y = np.concatenate(ls), np.concatenate(ys)
    previo = dict(np.load(cache)) if cache.exists() else {}
    previo.update({f"{split}_logit": logit, f"{split}_y": y})
    np.savez(cache, **previo)
    return logit, y


def auprc_bootstrap(y, a, b, n=2000, semilla=0):
    """IC 95 % de AUPRC(b) - AUPRC(a), remuestreando las mismas muestras."""
    rng = np.random.default_rng(semilla)
    difs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        difs.append(average_precision_score(y[i], b[i]) - average_precision_score(y[i], a[i]))
    return np.percentile(difs, [2.5, 97.5]).tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--red", default=str(config.MODELS_DIR / "ignition_convlstm_v2.pth"))
    ap.add_argument("--nombre-red", default="convlstm")
    ap.add_argument("--xgb", default=str(D / "modelos_ablaciones/baselines_ignicion_completo/xgboost_parche.ubj"))
    ap.add_argument("--cache-lb", default=str(D / "cache_baselines_ignicion_completo.npz"))
    ap.add_argument("--data_dir", default=str(config.PROCESSED_DIR / "patches_temporal_strict_FULL"))
    ap.add_argument("--out", default=str(config.OUTPUTS_DIR / "apilado_xgb_convlstm.json"))
    args = ap.parse_args()

    import xgboost as xgb
    lb = np.load(args.cache_lb)
    clf = xgb.XGBClassifier()
    clf.load_model(args.xgb)
    margen = {s: clf.predict(lb[f"{s}_X"][:, :444], output_margin=True) for s in ("val", "test")}

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cache_red = D / f"predicciones_ignicion_{args.nombre_red}.npz"
    red, y = {}, {}
    for s in ("val", "test"):
        red[s], y_red = puntuar_red(args.red, args.data_dir, s, device, cache_red)
        y_lb = lb[f"{s}_y"]
        if len(y_red) != len(y_lb) or not np.array_equal(y_red.astype(int), y_lb.astype(int)):
            raise SystemExit(f"{s}: las etiquetas de la red y de la cache no coinciden "
                             f"muestra a muestra ({len(y_red)} vs {len(y_lb)}). No se apila.")
        y[s] = y_lb.astype(int)

    res = {"n_val": int(len(y["val"])), "n_test": int(len(y["test"]))}
    for nombre, p in (("xgboost_parche", margen), (args.nombre_red, red)):
        res[nombre] = {s: {"auprc": float(average_precision_score(y[s], p[s])),
                           "auroc": float(roc_auc_score(y[s], p[s]))} for s in ("val", "test")}
    res["correlacion_spearman_test"] = float(
        np.corrcoef(np.argsort(np.argsort(margen["test"])),
                    np.argsort(np.argsort(red["test"])))[0, 1])

    Xv = np.column_stack([margen["val"], red["val"]])
    Xt = np.column_stack([margen["test"], red["test"]])
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(Xv, y["val"])
    apilado = lr.decision_function(Xt)
    res["apilado"] = {
        "coeficientes": {"xgboost": float(lr.coef_[0][0]), args.nombre_red: float(lr.coef_[0][1]),
                         "intercepto": float(lr.intercept_[0])},
        "test": {"auprc": float(average_precision_score(y["test"], apilado)),
                 "auroc": float(roc_auc_score(y["test"], apilado))},
    }
    res["apilado"]["ic95_dif_auprc_vs_xgboost"] = auprc_bootstrap(y["test"], margen["test"], apilado)

    # Control: con la red sustituida por ruido, el apilado no deberia mejorar.
    rng = np.random.default_rng(1)
    Xv0 = np.column_stack([margen["val"], rng.normal(size=len(y["val"]))])
    Xt0 = np.column_stack([margen["test"], rng.normal(size=len(y["test"]))])
    ruido = LogisticRegression(C=1e6, max_iter=1000).fit(Xv0, y["val"]).decision_function(Xt0)
    res["control_ruido_test_auprc"] = float(average_precision_score(y["test"], ruido))

    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
