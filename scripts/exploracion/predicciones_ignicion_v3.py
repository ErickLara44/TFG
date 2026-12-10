#!/usr/bin/env python3
"""Probabilidad por parche de las redes de ignicion v3, para combinar y remuestrear.

Mismo preprocesado que scripts/evaluate_ignition.py (sin sustituir parches
ilegibles) y mismo orden que la cache tabular de las lineas base
(`indices_existentes`), asi que la fila i de aqui es la fila i de XGBoost.
Lee cada parche UNA vez y lo pasa por todos los checkpoints. Comprueba que cada
modelo reproduce el AUPRC de su outputs/{split}_results_*.json.

    .venv/bin/python scripts/exploracion/predicciones_ignicion_v3.py --split val test
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

from src.data.data_ignition_improved import (PrecomputedIgnitionDataset,  # noqa: E402
                                             build_channel_stats_arrays)
from src.features import IGNITION_FEATURES  # noqa: E402
from src.train import cargar_checkpoint, cargar_stats, indices_existentes  # noqa: E402

PARCHES = Path("/Volumes/Erick /fireeye/data/patches_temporal_strict_FULL_v3")
M = RAIZ / "models/negv3"
SALIDA = M / "preds"
# nombre -> (checkpoint, sufijo de outputs/{split}_results_{sufijo}.json)
CANDIDATOS = {
    "convlstm_s42": ("ignition_convlstm_v2_negv3.pth", "convlstm_negv3"),
    "convlstm_s1": ("ignition_convlstm_v2_negv3_s1.pth", "convlstm_negv3_s1"),
    "convlstm_s2": ("ignition_convlstm_v2_negv3_s2.pth", "convlstm_negv3_s2"),
    "cnn_s42": ("ignition_cnn_v2_negv3.pth", "cnn_negv3"),
    "lstm_s42": ("ignition_lstm_v2_negv3_s42.pth", "lstm_negv3_s42"),
    "lstm_s1": ("ignition_lstm_v2_negv3_s1.pth", "lstm_negv3_s1"),
    "lstm_s2": ("ignition_lstm_v2_negv3_s2.pth", "lstm_negv3_s2"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", nargs="+", default=["val", "test"], choices=("val", "test"))
    ap.add_argument("--prueba", type=int, default=0,
                    help="solo los N primeros parches, sin comprobar ni guardar")
    args = ap.parse_args()
    disp = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    SALIDA.mkdir(parents=True, exist_ok=True)
    stats = build_channel_stats_arrays(IGNITION_FEATURES, cargar_stats())

    for split in args.split:
        f = SALIDA / f"preds_{split}.npz"
        previas = dict(np.load(f)) if f.exists() else {}
        faltan = {n: c for n, c in CANDIDATOS.items()
                  if (M / c[0]).exists() and f"p_{n}" not in previas}
        if not faltan:
            print(f"{split}: nada nuevo que predecir", flush=True)
            continue
        modelos = {n: cargar_checkpoint(M / c[0], disp)[0].eval() for n, c in faltan.items()}
        d = PARCHES / split
        idx = indices_existentes(d)
        if args.prueba:
            idx = idx[:args.prueba]
        ds = PrecomputedIgnitionDataset(d, indices=idx, stats=stats, augment=False,
                                        sustituir=False)
        print(f"{split}: {len(idx):,} parches, modelos {list(modelos)}", flush=True)
        ps = {n: [] for n in modelos}; ys = []
        with torch.no_grad():
            for x, y in DataLoader(ds, batch_size=32, shuffle=False, num_workers=2):
                x = x.to(disp)
                for n, m in modelos.items():
                    ps[n].append(torch.sigmoid(m(x)["ignition"]).cpu().numpy().ravel())
                ys.append(y.squeeze(1).numpy())
        y = np.concatenate(ys)
        if args.prueba:
            print({n: np.concatenate(v)[:5].round(3).tolist() for n, v in ps.items()}, y[:5])
            continue
        if "y" in previas and not np.array_equal(previas["y"], y):
            raise SystemExit(f"{split}: las etiquetas no coinciden con las de {f}")
        nuevas = {f"p_{n}": np.concatenate(v).astype(np.float32) for n, v in ps.items()}
        for n in modelos:
            pub = json.loads((RAIZ / f"outputs/{split}_results_{faltan[n][1]}.json").read_text())["auprc"]
            a = average_precision_score(y, nuevas[f"p_{n}"])
            print(f"   {n}: AUPRC {a:.6f} (publicado {pub:.6f})", flush=True)
            if abs(a - pub) > 1e-4:
                raise SystemExit(f"{n}/{split}: no reproduce lo publicado")
        tmp = Path(str(f) + ".tmp.npz")
        np.savez_compressed(tmp, **{**previas, **nuevas, "y": y, "idx": np.asarray(idx)})
        tmp.replace(f)


if __name__ == "__main__":
    main()
