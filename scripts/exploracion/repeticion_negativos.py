#!/usr/bin/env python3
"""¿Se siguen repitiendo los pixeles negativos de ignicion? Puerta antes de entrenar.

Con default_rng(42) por mes, los negativos salian de 5.507 pixeles fijos y el
99,98 % de los de test estaba en un pixel que ya fue negativo en train
(docs/diagnostico_negativos_ignicion.md de feat/metricas-ignicion). Con la
semilla por fecha (50bd0e3) deberian repartirse por las ~500.000 celdas de
Espanya: al azar, en torno al 10-15 % de los de test caeria en un pixel visto.

Lee solo la cache de scripts/baselines_ignicion.py (444 columnas), no parches.
El pixel se identifica como en src/data/pliegues_pixel.py de feat/metricas-ignicion:
sus 14 variables estaticas en el centro, el ultimo dia.

Sale con codigo 3 si mas del --umbral de los negativos de test esta en pixel visto.

    python scripts/exploracion/repeticion_negativos.py \\
        --cache "/Volumes/Erick /fireeye/data/cache_baselines_ignicion_v3.npz"
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

from src.features import IGNITION_CHANNELS, REGISTRY, Kind  # noqa: E402

C, T = len(IGNITION_CHANNELS), 3
SPLITS = ("train", "val", "test")


def _tipo(canal):
    base = canal if canal in REGISTRY else canal.rsplit("_", 1)[0]
    return REGISTRY[base].kind


ESTATICOS = [i for i, c in enumerate(IGNITION_CHANNELS) if _tipo(c) is Kind.STATIC]
# Bloque "centro", instante t0 (indice 2): columnas 2*C + c.
COLS = [2 * C + c for c in ESTATICOS]


def claves(X):
    est = np.ascontiguousarray(X[:, COLS])
    return est.view(np.dtype((np.void, est.dtype.itemsize * est.shape[1]))).ravel()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--umbral", type=float, default=0.40)
    ap.add_argument("--out", default=str(RAIZ / "outputs" / "repeticion_negativos_v3.json"))
    args = ap.parse_args()

    z = np.load(args.cache)
    neg, pos = {}, {}
    for s in SPLITS:
        k = claves(z[f"{s}_X"])
        y = z[f"{s}_y"].astype(bool)
        neg[s], pos[s] = k[~y], k[y]
    vistos = set(neg["train"].tolist())

    res = {"n_estaticos": len(ESTATICOS)}
    for s in SPLITS:
        res[s] = {"negativos": int(len(neg[s])),
                  "pixeles_negativos_distintos": int(len(np.unique(neg[s]))),
                  "positivos": int(len(pos[s]))}
    for s in ("val", "test"):
        en_visto = np.fromiter((k in vistos for k in neg[s].tolist()), bool, len(neg[s]))
        res[s]["fraccion_negativos_en_pixel_visto_en_train"] = float(en_visto.mean())
    res["antes_5507_pixeles"] = {"test_en_pixel_visto": 0.9998, "val_en_pixel_visto": 0.920,
                                 "pixeles_negativos_train": 5507}

    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))
    f = res["test"]["fraccion_negativos_en_pixel_visto_en_train"]
    if f > args.umbral:
        print(f"El {f:.1%} de los negativos de test esta en un pixel visto: "
              f"el arreglo no ha funcionado. Parado.")
        sys.exit(3)


if __name__ == "__main__":
    main()
