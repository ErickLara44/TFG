#!/usr/bin/env python3
"""Corre el modelo de ignicion sobre el conjunto de test y exporta el resultado.

Produce un JSON con una fila por parche: probabilidad predicha, etiqueta real,
coordenadas y fecha. Sirve para el mapa y para calcular las metricas que de
verdad importan -- AUC y precision-exhaustividad -- en lugar de la exactitud,
que sobre un conjunto equilibrado al 2:1 tiene el suelo en el 66,7% y no
distingue entre perder un incendio y dar una falsa alarma.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from pyproj import Transformer
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config
from src.data.data_ignition_improved import (DEFAULT_STATS_PATH,
                                             PrecomputedIgnitionDataset,
                                             build_channel_stats_arrays)
from src.features import IGNITION_FEATURES, N_IGNITION_CHANNELS
from src.models.ignition import RobustFireIgnitionModel
from src.train import cargar_stats, indices_existentes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modelo", default="models/best_ignition_model_T3.pth")
    ap.add_argument("--split", default="test")
    ap.add_argument("--patches", default=str(config.PROCESSED_DIR / "patches_temporal_strict_FULL"))
    ap.add_argument("--salida", default="reports/test_predictions.json")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    split_dir = Path(args.patches) / args.split
    idx = indices_existentes(split_dir)
    stats = build_channel_stats_arrays(IGNITION_FEATURES, cargar_stats())
    ds = PrecomputedIgnitionDataset(split_dir, idx, mode="convlstm",
                                    stats=stats, augment=False, return_meta=True)
    print(f"{args.split}: {len(ds):,} parches")

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = RobustFireIgnitionModel(num_input_channels=N_IGNITION_CHANNELS,
                                    temporal_context=3, hidden_dims=[64, 128]).to(dev)
    model.load_state_dict(torch.load(args.modelo, map_location=dev))
    model.eval()
    print(f"modelo: {args.modelo}")

    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
    probs, labels = [], []
    with torch.no_grad():
        for lote in tqdm(dl, desc="inferencia"):
            x, y = lote[0], lote[1]
            p = torch.sigmoid(model(x.to(dev))["ignition"]).cpu().numpy().ravel()
            probs.append(p)
            labels.append(y.numpy().ravel())
    probs = np.concatenate(probs)
    labels = np.concatenate(labels)

    # Metadatos: se leen del fichero, que es donde viven cy/cx/time_index.
    import xarray as xr
    ds_cube = xr.open_dataset(config.DATACUBE_PATH)
    xs, ys = ds_cube.x.values, ds_cube.y.values
    tiempos = ds_cube.time.values
    tr = Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)

    cy, cx, ti = [], [], []
    for i in tqdm(idx, desc="metadatos"):
        d = torch.load(split_dir / f"patch_{i}.pt", weights_only=False)
        cy.append(d["cy"]); cx.append(d["cx"]); ti.append(d["time_index"])
    cy, cx, ti = np.array(cy), np.array(cx), np.array(ti)
    lon, lat = tr.transform(xs[cx], ys[cy])
    fechas = [str(tiempos[min(t + 1, len(tiempos) - 1)])[:10] for t in ti]
    ds_cube.close()

    from sklearn.metrics import (average_precision_score, precision_recall_curve,
                                 roc_auc_score, roc_curve)
    auc = float(roc_auc_score(labels, probs))
    ap_score = float(average_precision_score(labels, probs))
    prev = float(labels.mean())
    print(f"\nAUC ROC            : {auc:.4f}")
    print(f"Average precision  : {ap_score:.4f}   (azar = prevalencia = {prev:.4f})")

    fpr, tpr, _ = roc_curve(labels, probs)
    pr, rc, _ = precision_recall_curve(labels, probs)
    k = max(1, len(fpr) // 200)
    salida = {
        "modelo": args.modelo,
        "split": args.split,
        "n": int(len(probs)),
        "prevalencia": prev,
        "auc": auc,
        "average_precision": ap_score,
        "roc": {"fpr": fpr[::k].round(4).tolist(), "tpr": tpr[::k].round(4).tolist()},
        "pr": {"precision": pr[::max(1, len(pr)//200)].round(4).tolist(),
               "recall": rc[::max(1, len(rc)//200)].round(4).tolist()},
        "puntos": {
            "lat": np.round(lat, 4).tolist(),
            "lon": np.round(lon, 4).tolist(),
            "prob": np.round(probs, 4).tolist(),
            "real": labels.astype(int).tolist(),
            "fecha": fechas,
        },
    }
    out = Path(args.salida); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(salida))
    print(f"✅ {out}  ({out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
