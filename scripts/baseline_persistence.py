#!/usr/bin/env python3
"""Linea base de persistencia para propagacion: fire(t+1) = fire(t).

El modelo de propagacion recibe el estado de fuego en t y predice t+1. Copiar la
entrada no exige aprender nada y, en un fenomeno que persiste dias, acierta
mucho. Cualquier IoU del modelo que no se compare contra este numero es un
numero sin escala.

Se mide sobre los anyos de TEST (2023-2024) y sobre la etiqueta de FIRMS, que es
la misma que usa el resto del pipeline.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.firms import abrir_con_etiqueta


def metricas_binarias(pred: np.ndarray, real: np.ndarray) -> dict:
    """IoU, Dice, precision y recall sobre dos mascaras booleanas.

    Cuando ambas mascaras estan vacias (sin fuego en ninguna), retorna NaN
    para cada metrica porque no hay nada que medir. No es un exito (1.0),
    es ausencia de informacion.
    """
    pred = pred.astype(bool)
    real = real.astype(bool)
    tp = int((pred & real).sum())
    fp = int((pred & ~real).sum())
    fn = int((~pred & real).sum())

    union = tp + fp + fn
    if union == 0:
        # Ambas mascaras vacias: no hay nada que medir
        return {
            "iou": np.nan,
            "dice": np.nan,
            "precision": np.nan,
            "recall": np.nan,
        }

    return {
        "iou": tp / union,
        "dice": (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan,
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "recall": tp / (tp + fn) if tp + fn else np.nan,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--desde", default="2023-01-01")
    ap.add_argument("--hasta", default="2024-12-31")
    ap.add_argument("--out", default=str(config.OUTPUTS_DIR / "baseline_persistence.json"))
    args = ap.parse_args()

    ds = abrir_con_etiqueta(config.DATACUBE_PATH,
                            config.PROCESSED_DIR / "is_fire_firms.nc")
    fuego = ds["is_fire_firms"].sel(time=slice(args.desde, args.hasta))
    spain = ds["is_spain"].values > 0.5
    n = fuego.sizes["time"]
    print(f"📅 {n} dias entre {args.desde} y {args.hasta}")

    acumulado = {"iou": [], "dice": [], "precision": [], "recall": []}
    dias_con_fuego = 0

    for i in range(n - 1):
        hoy = (fuego.isel(time=i).values > 0) & spain
        manyana = (fuego.isel(time=i + 1).values > 0) & spain
        if not manyana.any() and not hoy.any():
            continue   # dia sin fuego en ninguno de los dos: no informa
        dias_con_fuego += 1
        for k, v in metricas_binarias(hoy, manyana).items():
            acumulado[k].append(v)

    ds.close()

    res = {k: float(np.nanmean(v)) for k, v in acumulado.items()}
    res["n_dias"] = int(dias_con_fuego)
    print("\n🔥 Persistencia (fire(t+1) = fire(t)):")
    for k, v in res.items():
        print(f"   {k:10s} {v}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n✅ {args.out}")


if __name__ == "__main__":
    main()
