#!/usr/bin/env python3
"""Corre la linea base XGBoost de ignicion sobre test y exporta sus predicciones.

Es el gemelo de `export_test_predictions.py`, que hace lo mismo con la ConvLSTM.
Los dos ficheros salen con las MISMAS claves y sobre los MISMOS parches, en el
mismo orden, para que el mapa de `scripts/figuras/e2_mapa_ignicion.py` pueda
comparar los dos modelos punto a punto.

Por que hace falta un segundo recorrido del disco: la ConvLSTM consume el
parche normalizado y XGBoost lo consume EN CRUDO, que es como se ajusto. Ni las
entradas ni los extractores coinciden, asi que no hay forma de sacar las dos
predicciones de una sola lectura sin guardar los parches enteros en memoria.

El extractor y la vista se IMPORTAN de `baselines_ignicion.py` en lugar de
copiarse. Si el vector de rasgos cambiara alli y aqui no, este script produciria
predicciones plausibles de un modelo ajustado sobre otras columnas -- un fallo
mudo, que es la clase de fallo que este proyecto persigue.

El umbral tampoco se elige aqui: se lee de `outputs/baselines_ignicion.json`,
donde quedo tras elegirse en validacion. Elegirlo sobre test convertiria el
conjunto reservado en un segundo validacion.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from pyproj import Transformer
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from baselines_ignicion import ESPERAS_REINTENTO, VISTAS, vector_completo
from src import config
from src.train import indices_existentes
from export_test_predictions import NOTA_TIME_INDEX


def leer_parches(split_dir, indices):
    """Un recorrido, con reintento por fichero.

    El reintento es sobre EL MISMO parche, nunca sobre el siguiente: el disco
    externo falla de forma transitoria bajo carga sostenida, y sustituir un
    parche por un vecino cambiaria en silencio el conjunto que se evalua.
    """
    X, y, cy, cx, ti, ilegibles = [], [], [], [], [], []
    for n in tqdm(indices, desc="leyendo parches"):
        ruta = split_dir / f"patch_{n}.pt"
        d = None
        for espera in ESPERAS_REINTENTO:
            try:
                d = torch.load(ruta, weights_only=False)
                break
            except Exception:
                time.sleep(espera)
        if d is None:
            ilegibles.append(n)
            continue
        X.append(vector_completo(d["x"]))
        y.append(float(d["y"]))
        cy.append(int(d["cy"]))
        cx.append(int(d["cx"]))
        ti.append(int(d["time_index"]))
    return (np.array(X), np.array(y), np.array(cy), np.array(cx),
            np.array(ti), ilegibles)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modelo", default="models/baselines/xgboost_parche.ubj")
    ap.add_argument("--vista", default="parche", choices=sorted(VISTAS))
    ap.add_argument("--split", default="test")
    ap.add_argument("--patches",
                    default=str(config.PROCESSED_DIR / "patches_temporal_strict_FULL"))
    ap.add_argument("--baselines",
                    default=str(config.OUTPUTS_DIR / "baselines_ignicion.json"))
    ap.add_argument("--salida", default="reports/test_predictions_xgboost.json")
    args = ap.parse_args()

    nombre = f"xgboost_{args.vista}"
    registrado = json.loads(Path(args.baselines).read_text())[nombre]
    umbral = float(registrado["umbral"])
    print(f"modelo   : {args.modelo}  (vista '{args.vista}', "
          f"{registrado['n_variables']} variables)")
    print(f"umbral   : {umbral:.4f}  (elegido en validacion, leido del registro)")

    split_dir = Path(args.patches) / args.split
    idx = indices_existentes(split_dir)
    if not idx:
        raise SystemExit(f"No hay parches en {split_dir}")

    X, y, cy, cx, _ti, ilegibles = leer_parches(split_dir, idx)
    tope = max(1, int(0.01 * len(idx)))
    if len(ilegibles) > tope:
        raise SystemExit(
            f"{len(ilegibles)} parches ilegibles de {len(idx)}: mas del 1%. "
            f"La comparacion con la ConvLSTM dejaria de ser sobre el mismo "
            f"conjunto.")
    if ilegibles:
        print(f"   {len(ilegibles)} parches ilegibles, descartados.")

    import xgboost as xgb
    modelo = xgb.XGBClassifier()
    modelo.load_model(args.modelo)
    probs = modelo.predict_proba(X[:, VISTAS[args.vista]])[:, 1]

    auc = float(roc_auc_score(y, probs))
    auprc = float(average_precision_score(y, probs))
    print(f"\nAUC ROC  : {auc:.4f}   (registrado {registrado['auroc']:.4f})")
    print(f"AUPRC    : {auprc:.4f}   (registrado {registrado['auprc']:.4f})")

    # La reproduccion del numero registrado es la verificacion de que el
    # extractor, la vista y el orden de las columnas son los del ajuste. Si no
    # cuadra, las predicciones son de otro modelo y el mapa mentiria.
    if abs(auprc - registrado["auprc"]) > 1e-6:
        raise SystemExit(
            f"El AUPRC no reproduce el registrado ({auprc:.6f} frente a "
            f"{registrado['auprc']:.6f}). El vector de rasgos o su orden no "
            f"son los del ajuste: las predicciones no son comparables.")
    print("   ✓ reproduce el AUPRC registrado: rasgos y orden correctos")

    import xarray as xr
    with xr.open_dataset(config.DATACUBE_PATH) as cubo:
        xs, ys = cubo.x.values, cubo.y.values
    tr = Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
    lon, lat = tr.transform(xs[cx], ys[cy])
    # Ver NOTA_TIME_INDEX: no hay fecha que derivar de time_index.

    pred = (probs >= umbral).astype(int)
    salida = {
        "modelo": args.modelo,
        "vista": args.vista,
        "n_variables": registrado["n_variables"],
        "split": args.split,
        "n": int(len(probs)),
        "prevalencia": float(y.mean()),
        "umbral": umbral,
        "auc": auc,
        "average_precision": auprc,
        "tp": int(((pred == 1) & (y == 1)).sum()),
        "fp": int(((pred == 1) & (y == 0)).sum()),
        "fn": int(((pred == 0) & (y == 1)).sum()),
        "tn": int(((pred == 0) & (y == 0)).sum()),
        "puntos": {
            "lat": np.round(lat, 4).tolist(),
            "lon": np.round(lon, 4).tolist(),
            "prob": np.round(probs, 4).tolist(),
            "real": y.astype(int).tolist(),
        },
        "sin_fecha": NOTA_TIME_INDEX,
    }
    out = Path(args.salida)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(salida))
    print(f"✅ {out}  ({out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
