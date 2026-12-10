#!/usr/bin/env python3
"""Combinar XGBoost y redes en ignicion v3, eligiendo en VALIDACION.

Regla fijada ANTES de ver ningun resultado de test:
  - Candidatos, promedio simple de probabilidades:
      xgb                      XGBoost parche ajustado en validacion
      convlstm                 media de las semillas de la ConvLSTM
      xgb+convlstm
      xgb+convlstm+cnn
      xgb+convlstm+cnn+lstm    (la LSTM como media de sus semillas)
    Cada familia pesa lo mismo dentro del promedio, sea cual sea su numero de semillas.
  - Se elige el de mayor AUPRC de validacion. Umbral: F1 maximo en validacion.
  - Se dan las cifras de test de todos, marcando el elegido. Se reporta el
    elegido aunque otro saque mas en test.

    .venv/bin/python scripts/exploracion/ensamble_ignicion_v3.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "scripts"))

from baselines_ignicion import _metricas  # noqa: E402
from src.train import elegir_umbral  # noqa: E402

M = RAIZ / "models/negv3"
OUT = RAIZ / "outputs/ensamble_ignicion_v3.json"


def familia(p, prefijo):
    cols = sorted(k for k in p.files if k.startswith(f"p_{prefijo}_"))
    return (np.mean([p[k] for k in cols], axis=0), [k[2:] for k in cols]) if cols else (None, [])


def main():
    xgb = np.load(M / "preds_xgb_ajustado_v3.npz")
    redes = {s: np.load(M / "preds" / f"preds_{s}.npz") for s in ("val", "test")}
    cache = np.load(M / "cache_baselines_ignicion_v3.npz")
    for s in ("val", "test"):
        if not (np.array_equal(redes[s]["y"], xgb[f"{s}_y"])
                and np.array_equal(redes[s]["y"], cache[f"{s}_y"])):
            raise SystemExit(f"{s}: las filas de las redes y de XGBoost no casan")

    fam = {"xgb": {s: xgb[s] for s in ("val", "test")}}
    miembros = {"xgb": ["xgb_ajustado"]}
    for nombre in ("convlstm", "cnn", "lstm"):
        v, mv = familia(redes["val"], nombre)
        t, mt = familia(redes["test"], nombre)
        if v is None or mv != mt:
            raise SystemExit(f"faltan predicciones de {nombre} o no coinciden val/test")
        fam[nombre] = {"val": v, "test": t}
        miembros[nombre] = mv

    candidatos = {"xgb": ["xgb"], "convlstm": ["convlstm"], "xgb+convlstm": ["xgb", "convlstm"],
                  "xgb+convlstm+cnn": ["xgb", "convlstm", "cnn"],
                  "xgb+convlstm+cnn+lstm": ["xgb", "convlstm", "cnn", "lstm"]}
    yv, yt = redes["val"]["y"], redes["test"]["y"]
    res = {"regla": __doc__.split("\n\n")[1], "miembros": miembros, "candidatos": {}}
    for nombre, fs in candidatos.items():
        pv = np.mean([fam[f]["val"] for f in fs], axis=0)
        pt = np.mean([fam[f]["test"] for f in fs], axis=0)
        umbral, _ = elegir_umbral(yv, pv)
        res["candidatos"][nombre] = {"auprc_val": float(average_precision_score(yv, pv)),
                                     "test": _metricas(yt, pt, umbral)}
        np.savez_compressed(M / "preds" / f"ensamble_{nombre}.npz", val=pv, test=pt)
    elegido = max(res["candidatos"], key=lambda k: res["candidatos"][k]["auprc_val"])
    res["elegido_por_val"] = elegido
    OUT.write_text(json.dumps(res, indent=2))
    for k, c in res["candidatos"].items():
        print(f"{'*' if k == elegido else ' '} {k:24s} val {c['auprc_val']:.4f}  "
              f"test {c['test']['auprc']:.4f}  AUROC {c['test']['auroc']:.4f}")
    print(f"\n{OUT}")


if __name__ == "__main__":
    main()
