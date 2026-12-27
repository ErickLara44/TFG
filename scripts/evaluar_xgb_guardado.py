#!/usr/bin/env python3
"""Evalua el XGBoost de la memoria, ya entrenado, sobre unos parches nuevos.

No entrena ni elige nada: el modelo y el umbral son los de 2012-2022.

    python scripts/evaluar_xgb_guardado.py --parches DIR/test \\
        --modelo colab/datos/modelos/xgboost_parche.ubj --out xgb_2025.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "scripts")]
from baselines_ignicion import VISTAS, _metricas, vector_completo
from src.data.parche_comprimido import descomprimir

ORIGINAL = RAIZ / "outputs" / "baselines_ignicion_v3.json"


def leer(directorio):
    rutas = sorted(Path(directorio).glob("patch_*.pt"), key=lambda r: int(r.stem.split("_")[1]))
    if not rutas:
        raise SystemExit(f"No hay parches en {directorio}")
    X, y = [], []
    for r in rutas:
        d = torch.load(r, weights_only=False)
        x = descomprimir(d["x_zip"], d["x_forma"]) if "x_zip" in d else d["x"]
        X.append(vector_completo(x))
        y.append(float(d["y"]))
    return np.array(X), np.array(y)


def evaluar(modelo, X, y):
    import xgboost as xgb

    m = xgb.XGBClassifier()
    m.load_model(str(modelo))
    umbral = json.loads(ORIGINAL.read_text())["xgboost_parche"]["umbral"]
    return _metricas(y, m.predict_proba(X[:, VISTAS["parche"]])[:, 1], umbral)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parches", required=True)
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = evaluar(a.modelo, *leer(a.parches))
    Path(a.out).write_text(json.dumps(r, indent=2))
    print(f"XGBoost: {r['n']:,} muestras, {r['positivos']:,} igniciones, "
          f"AUPRC {r['auprc']:.4f}, AUROC {r['auroc']:.4f}")


if __name__ == "__main__":
    main()
