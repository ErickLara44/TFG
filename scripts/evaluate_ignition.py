#!/usr/bin/env python3
"""Evalua la ConvLSTM de ignicion en TEST, con el umbral que trae el checkpoint.

El umbral se elige en VALIDACION (src/train.py, `elegir_umbral`) y viaja dentro
del checkpoint. Aqui solo se lee. La version anterior barria umbrales sobre el
propio test, lo que convertia el conjunto reservado en un segundo validacion.

Reporta tambien TPR y FPR, que son condicionales a la clase verdadera y por
tanto NO dependen de la prevalencia: src/metrics.py los usa para dar la
precision a prevalencia de despliegue sin generar un split gigante.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data.data_ignition_improved import (PrecomputedIgnitionDataset,
                                             build_channel_stats_arrays)
from src.features import IGNITION_FEATURES, N_IGNITION_CHANNELS
from src.models.ignition import RobustFireIgnitionModel
from src.train import cargar_stats, indices_existentes


def cargar_modelo(path, device):
    """Construye el modelo con la arquitectura que declara el propio checkpoint."""
    ck = torch.load(path, map_location=device, weights_only=False)
    # Requeridas: leer hidden_dims sin defecto evita reconstruir la arquitectura
    # propia del entrenador cuando el checkpoint no la trae. Un .get() con defecto
    # plausible silenciaria la incompatibilidad y evaluaria un modelo incorrecto.
    for clave in ("model_state_dict", "umbral", "n_channels", "temporal_context", "hidden_dims"):
        if clave not in ck:
            raise SystemExit(
                f"{path} no trae la clave '{clave}'. Es un checkpoint anterior al "
                f"contrato de src/train.py: reentrena con el entrenador actual."
            )
    if ck["n_channels"] != N_IGNITION_CHANNELS:
        raise SystemExit(
            f"El checkpoint declara {ck['n_channels']} canales y el registro "
            f"{N_IGNITION_CHANNELS}. No son el mismo modelo."
        )
    model = RobustFireIgnitionModel(
        num_input_channels=ck["n_channels"],
        temporal_context=ck["temporal_context"],
        hidden_dims=ck["hidden_dims"],
    )
    model.load_state_dict(ck["model_state_dict"])
    model.to(device).eval()
    return model, ck


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data_dir",
                    default=str(config.PROCESSED_DIR / "patches_temporal_strict_FULL"))
    ap.add_argument("--model_path",
                    default=str(config.MODELS_DIR / "ignition_convlstm_v2.pth"))
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--out", default=str(config.OUTPUTS_DIR / "test_results_v2.json"))
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, ck = cargar_modelo(args.model_path, device)
    umbral = float(ck["umbral"])
    print(f"📐 Umbral leido del checkpoint (elegido en validacion): {umbral:.4f}")

    test_dir = Path(args.data_dir) / "test"
    idx = indices_existentes(test_dir)
    if not idx:
        raise SystemExit(f"No hay parches de test en {test_dir}")

    stats = build_channel_stats_arrays(IGNITION_FEATURES, cargar_stats())
    ds = PrecomputedIgnitionDataset(test_dir, indices=idx, stats=stats, augment=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    print(f"📂 {len(idx):,} muestras de test")

    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))["ignition"]
            ys.append(y.squeeze(1).numpy())
            ps.append(torch.sigmoid(logits).cpu().numpy())
    y_true = np.concatenate(ys)
    probs = np.concatenate(ps)

    pred = (probs >= umbral).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    tpr = recall
    fpr = fp / (fp + tn) if fp + tn else 0.0

    res = {
        "n": int(len(y_true)), "positivos": int(y_true.sum()),
        "umbral": umbral,
        "auprc": float(average_precision_score(y_true, probs)),
        "auroc": float(roc_auc_score(y_true, probs)),
        "precision": precision, "recall": recall, "f1": f1,
        "tpr": tpr, "fpr": fpr,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "prevalencia_del_conjunto": float(y_true.mean()),
    }
    for k, v in res.items():
        print(f"   {k:26s} {v}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n✅ {args.out}")


if __name__ == "__main__":
    main()
