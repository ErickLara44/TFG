#!/usr/bin/env python3
"""Reevalua el XGBoost tabular contra la etiqueta FIRMS (MODIS + VIIRS).

Por que hace falta
------------------
El modelo se entreno y se midio contra `is_fire` del datacubo, que cambia de
significado en 2015 (ver scripts/build_firms_label.py). `is_fire_firms.nc`
reconstruye la etiqueta desde las anomalias termicas de MODIS C6.1 + VIIRS
S-NPP, homogenea de 2012 a 2024. Medir el modelo contra ella dice si el
rendimiento publicado (AUROC test 0.9316) sobrevive a una etiqueta honesta.

Que NO hace
-----------
No evalua 2025-2026: los 41 predictores salen del datacubo, que termina el
2024-12-31. Bajar FIRMS de 2025 da la etiqueta, no las features.

Uso
---
    python scripts/evaluate_xgboost_firms.py
    python scripts/evaluate_xgboost_firms.py --label is_fire_firms --year 2024
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import processed_dir

META = ("_meta_time_label", "_meta_y_idx", "_meta_x_idx", "_meta_year",
        "_meta_y", "_meta_x")


def cargar_etiqueta_firms(df, ruta, variable):
    """Valor de `variable` en (t, y, x) para cada fila de `df`.

    La rejilla del parquet y la de FIRMS deben ser la MISMA, no solo parecida:
    se comprueba que la coordenada guardada en `_meta_y`/`_meta_x` coincide
    exactamente con la que hay en ese indice. Un desfase de una celda movería
    la etiqueta un kilometro y las metricas seguirian saliendo plausibles.
    """
    ds = xr.open_dataset(ruta)

    dy = ds.y.values[df["_meta_y_idx"].values] - df["_meta_y"].values
    dx = ds.x.values[df["_meta_x_idx"].values] - df["_meta_x"].values
    if not (np.abs(dy).max() == 0 and np.abs(dx).max() == 0):
        raise SystemExit(
            f"Rejillas distintas: desfase max y={np.abs(dy).max():.1f} m, "
            f"x={np.abs(dx).max():.1f} m. Los indices del parquet no apuntan "
            f"a las celdas de {Path(ruta).name}."
        )

    fechas = pd.to_datetime(df["_meta_time_label"]).values
    tiempo = ds.time.values
    fuera = (fechas < tiempo[0]) | (fechas > tiempo[-1])
    if fuera.any():
        raise SystemExit(
            f"{fuera.sum()} filas con fecha fuera de {str(tiempo[0])[:10]}"
            f"..{str(tiempo[-1])[:10]}. FIRMS no cubre ese periodo."
        )
    t_idx = np.searchsorted(tiempo, fechas)
    if not (tiempo[t_idx] == fechas).all():
        raise SystemExit("Alguna fecha del parquet no existe en el eje temporal de FIRMS.")

    yi = df["_meta_y_idx"].values
    xi = df["_meta_x_idx"].values
    out = np.empty(len(df), dtype=np.uint8)
    arr = ds[variable]
    dias = np.unique(t_idx)
    print(f"   leyendo {len(dias)} dias de {variable} ...", flush=True)
    for n, t in enumerate(dias):
        sel = t_idx == t
        out[sel] = arr.isel(time=int(t)).values[yi[sel], xi[sel]]
        if (n + 1) % 200 == 0:
            print(f"     {n+1}/{len(dias)}", flush=True)
    return out


def metricas(y, p, etiqueta):
    if y.sum() == 0:
        raise SystemExit(f"{etiqueta}: no hay ni un positivo, no se puede medir.")
    auroc = roc_auc_score(y, p)
    ap = average_precision_score(y, p)
    pcs, rcs, ths = precision_recall_curve(y, p)
    f1 = 2 * pcs * rcs / np.maximum(pcs + rcs, 1e-12)
    i = int(np.nanargmax(f1))
    thr = ths[min(i, len(ths) - 1)]
    tn, fp, fn, tp = confusion_matrix(y, (p >= thr).astype(int), labels=[0, 1]).ravel()
    return {"n": len(y), "positivos": int(y.sum()), "prevalencia": y.mean(),
            "auroc": auroc, "ap": ap, "f1": f1[i], "thr": thr,
            "precision": pcs[i], "recall": rcs[i],
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def linea(nombre, m):
    print(f"   {nombre:<24}{m['n']:>8,}{m['positivos']:>9,}{m['prevalencia']:>8.1%}"
          f"{m['auroc']:>9.4f}{m['ap']:>8.4f}{m['f1']:>8.4f}{m['thr']:>8.3f}"
          f"{m['precision']:>7.3f}{m['recall']:>7.3f}")


def main():
    ap_ = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--model", default="models/SpainXGBoost.pkl")
    ap_.add_argument("--tabular", default=None,
                     help="por defecto <PROCESSED_DIR>/tabular")
    ap_.add_argument("--firms", default=None,
                     help="por defecto <PROCESSED_DIR>/is_fire_firms.nc")
    ap_.add_argument("--label", default="is_new_fire_firms",
                     choices=["is_new_fire_firms", "is_fire_firms"])
    args = ap_.parse_args()

    tabular = Path(args.tabular) if args.tabular else processed_dir() / "tabular"
    firms = Path(args.firms) if args.firms else processed_dir() / "is_fire_firms.nc"

    # El modelo se entreno sobre las features NORMALIZADAS. Pasarle el parquet
    # crudo no falla: predice, y el AUROC cae de 0.93 a 0.55 sin avisar.
    df = pd.read_parquet(tabular / "test_normalized.parquet")
    feats = [c for c in df.columns
             if not c.startswith("_meta") and c not in ("is_fire", "is_near_fire")]

    modelo = joblib.load(args.model)
    if modelo.n_features_in_ != len(feats):
        raise SystemExit(f"{args.model} espera {modelo.n_features_in_} features, "
                         f"el parquet trae {len(feats)}.")
    print(f"🌲 {args.model}  ({len(feats)} features)")
    print(f"📊 {tabular/'test_normalized.parquet'}: {len(df):,} filas\n")

    print(f"🛰️  {firms.name} → {args.label}")
    y_firms = cargar_etiqueta_firms(df, firms, args.label)
    y_cubo = df["is_fire"].values.astype(np.uint8)

    acuerdo = (y_firms == y_cubo).mean()
    print(f"\n🔀 Etiqueta del datacubo vs FIRMS")
    print(f"   is_fire (datacubo): {y_cubo.sum():,} positivos ({y_cubo.mean():.1%})")
    print(f"   {args.label}: {y_firms.sum():,} positivos ({y_firms.mean():.1%})")
    print(f"   coinciden en {acuerdo:.1%} de las filas")
    print(f"   fuego en cubo y no en FIRMS: {int(((y_cubo==1)&(y_firms==0)).sum()):,}")
    print(f"   fuego en FIRMS y no en cubo: {int(((y_cubo==0)&(y_firms==1)).sum()):,}")

    p = modelo.predict_proba(df[feats])[:, 1]

    print(f"\n📈 Metricas")
    print(f"   {'conjunto':<24}{'n':>8}{'pos':>9}{'prev':>8}"
          f"{'AUROC':>9}{'AP':>8}{'F1*':>8}{'thr*':>8}{'P':>7}{'R':>7}")
    linea("cubo 2023-2024", metricas(y_cubo, p, "cubo"))
    linea(f"FIRMS 2023-2024", metricas(y_firms, p, "firms"))
    for anyo in sorted(df["_meta_year"].unique()):
        s = (df["_meta_year"] == anyo).values
        linea(f"FIRMS {anyo}", metricas(y_firms[s], p[s], f"firms {anyo}"))
    print("\n   F1*/thr*/P/R = en el umbral que maximiza F1 en ese conjunto.")


if __name__ == "__main__":
    main()
