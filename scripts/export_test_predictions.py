#!/usr/bin/env python3
"""Corre el modelo de ignicion sobre el conjunto de test y exporta el resultado.

Produce un JSON con una fila por parche: probabilidad predicha, etiqueta real y
coordenadas. NO lleva fecha: ver NOTA_TIME_INDEX. Sirve para el mapa y para
calcular las metricas que de verdad importan -- AUC y precision-exhaustividad -- en lugar de la exactitud,
que sobre un conjunto equilibrado al 2:1 tiene el suelo en el 66,7% y no
distingue entre perder un incendio y dar una falsa alarma.

Las coordenadas salen de cy/cx, que el parche guarda como METADATO y no como
canal de entrada: darle la posicion al modelo le dejaria memorizar que en tal
comarca arde mucho en vez de aprender del estado del terreno.

El umbral no se elige aqui. Viaja dentro del checkpoint, elegido una sola vez
en validacion (src/train.py, `elegir_umbral`). Elegirlo sobre test convertiria
el conjunto reservado en un segundo validacion.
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
from src.data.data_ignition_improved import (PrecomputedIgnitionDataset,
                                             build_channel_stats_arrays)
from src.features import IGNITION_FEATURES
from src.metrics import PREVALENCIA_MEDIDA, precision_a_prevalencia
from src.train import cargar_checkpoint, cargar_stats, indices_existentes

NOTA_TIME_INDEX = (
    "Sin fecha: time_index es un indice dentro del trozo MENSUAL con que "
    "precompute_data.py genero el parche, no una posicion en el eje temporal "
    "del cubo. El anyo y el mes no se guardan, asi que la fecha absoluta no es "
    "recuperable desde el parche."
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modelo",
                    default=str(config.MODELS_DIR / "ignition_convlstm_v2.pth"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--patches",
                    default=str(config.PROCESSED_DIR / "patches_temporal_strict_FULL"))
    ap.add_argument("--salida", default="reports/test_predictions.json")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, ck = cargar_checkpoint(args.modelo, dev)
    umbral = float(ck["umbral"])
    print(f"modelo: {args.modelo}  (epoca {ck.get('epoch', '?')}, "
          f"AUPRC val {ck.get('auprc', float('nan')):.4f})")
    print(f"umbral leido del checkpoint (elegido en validacion): {umbral:.4f}")

    split_dir = Path(args.patches) / args.split
    idx = indices_existentes(split_dir)
    if not idx:
        raise SystemExit(f"No hay parches en {split_dir}")

    stats = build_channel_stats_arrays(IGNITION_FEATURES, cargar_stats())
    # return_meta=True: cy/cx/time_index llegan con el propio lote. Releerlos
    # despues, parche a parche, duplicaria la lectura del disco externo -- que
    # es el cuello de botella de todo este proyecto.
    ds = PrecomputedIgnitionDataset(split_dir, indices=idx, mode="convlstm",
                                    stats=stats, augment=False, return_meta=True)
    print(f"{args.split}: {len(ds):,} parches")

    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                    num_workers=args.workers)
    probs, labels, cy, cx = [], [], [], []
    with torch.no_grad():
        for x, y, meta in tqdm(dl, desc="inferencia"):
            p = torch.sigmoid(model(x.to(dev))["ignition"]).cpu().numpy().ravel()
            probs.append(p)
            labels.append(y.numpy().ravel())
            cy.append(meta["cy"].numpy())
            cx.append(meta["cx"].numpy())
    probs = np.concatenate(probs)
    labels = np.concatenate(labels)
    cy, cx = (np.concatenate(a) for a in (cy, cx))

    if (cy < 0).any() or (cx < 0).any():
        raise SystemExit("Hay parches sin cy/cx. Se generaron con una version "
                         "anterior del precomputo: no se pueden situar en el mapa.")

    # Coordenadas: el cubo solo se abre para leer los ejes, que son vectores de
    # unos pocos miles de valores, no la malla completa.
    import xarray as xr
    with xr.open_dataset(config.DATACUBE_PATH) as cubo:
        xs, ys = cubo.x.values, cubo.y.values
    tr = Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
    lon, lat = tr.transform(xs[cx], ys[cy])
    # NO se deriva fecha de time_index. Medido el 2026-09-30: los tres splits
    # comparten el mismo rango de time_index (5 a 34, 30 valores), porque
    # precompute_data.py lo asigna DENTRO del trozo mensual que esta
    # procesando (scripts/precompute_data.py:263) y no sobre el eje del cubo.
    # La version anterior hacia `tiempos[time_index + 1]` y devolvia siempre
    # diciembre de 2007 para un conjunto de test que es de 2023-2024. El anyo
    # y el mes no viajan en el parche: la fecha no es recuperable desde aqui.

    from sklearn.metrics import (average_precision_score, precision_recall_curve,
                                 roc_auc_score, roc_curve)
    auc = float(roc_auc_score(labels, probs))
    ap_score = float(average_precision_score(labels, probs))
    prev = float(labels.mean())

    pred = (probs >= umbral).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    tpr = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0

    print(f"\nAUC ROC            : {auc:.4f}")
    print(f"Average precision  : {ap_score:.4f}   (azar = prevalencia = {prev:.4f})")
    print(f"En el umbral       : TPR {tpr:.4f}  FPR {fpr:.4f}  "
          f"(tp {tp}, fp {fp}, fn {fn}, tn {tn})")

    fpr_c, tpr_c, _ = roc_curve(labels, probs)
    pr_c, rc_c, _ = precision_recall_curve(labels, probs)
    kr = max(1, len(fpr_c) // 200)
    kp = max(1, len(pr_c) // 200)
    salida = {
        "modelo": args.modelo,
        "epoca": int(ck.get("epoch", -1)),
        "split": args.split,
        "n": int(len(probs)),
        "prevalencia": prev,
        "prevalencia_real": PREVALENCIA_MEDIDA,
        "umbral": umbral,
        "auc": auc,
        "average_precision": ap_score,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "tpr": tpr, "fpr": fpr,
        "precision_a_prevalencia_real": (
            precision_a_prevalencia(tpr, fpr, PREVALENCIA_MEDIDA)
            if (tpr or fpr) else 0.0),
        "roc": {"fpr": fpr_c[::kr].round(4).tolist(),
                "tpr": tpr_c[::kr].round(4).tolist()},
        "pr": {"precision": pr_c[::kp].round(4).tolist(),
               "recall": rc_c[::kp].round(4).tolist()},
        "puntos": {
            "lat": np.round(lat, 4).tolist(),
            "lon": np.round(lon, 4).tolist(),
            "prob": np.round(probs, 4).tolist(),
            "real": labels.astype(int).tolist(),
        },
        "sin_fecha": NOTA_TIME_INDEX,
    }
    out = Path(args.salida)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(salida))
    print(f"✅ {out}  ({out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
