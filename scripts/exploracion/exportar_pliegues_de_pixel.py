"""Escribe el pliegue de pixel de cada parche, para entrenar las redes con el
mismo protocolo de pixeles disjuntos que las lineas base.

Los pliegues los define `asignar_pliegues` (ignicion_pixeles_disjuntos.py) sobre
la cache de las lineas base; aqui solo se les pone el numero de parche, que sale
de la cache de series, y se guardan. `src/train.py --pliegues-pixel` los lee.

Ver docs/diagnostico_negativos_ignicion.md.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.append(str(RAIZ))

from src.data.pliegues_pixel import SPLITS, asignar_pliegues  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--series", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pliegues", type=int, default=5)
    args = ap.parse_args()

    with np.load(args.cache) as z:
        X = {s: z[f"{s}_X"] for s in SPLITS}
        y = {s: z[f"{s}_y"].ravel() > 0.5 for s in SPLITS}
    salida = {"K": np.int64(args.pliegues)}
    with np.load(args.series) as z:
        for s in SPLITS:
            x = z[f"{s}_x"].reshape(len(y[s]), -1)
            if not np.allclose(X[s][:, :x.shape[1]], x, atol=1e-5, equal_nan=True):
                raise SystemExit(f"{s}: las filas de --cache y --series no casan; el "
                                 f"numero de parche no se puede atribuir.")
            salida[f"{s}_parche"] = z[f"{s}_parche"].astype(np.int64)

    _, pliegue, neg_px = asignar_pliegues(X, y, args.pliegues)
    for s in SPLITS:
        salida[f"{s}_pliegue"] = pliegue[s].astype(np.int64)
        salida[f"{s}_y"] = y[s]
        neg = ~y[s]
        print(f"   {s}: negativos por pliegue "
              f"{np.bincount(pliegue[s][neg], minlength=args.pliegues).tolist()} | "
              f"positivos por pliegue "
              f"{np.bincount(pliegue[s][~neg], minlength=args.pliegues).tolist()}")
    print(f"   pixeles negativos distintos: {len(neg_px):,}")

    tmp = Path(args.out).with_suffix(".tmp.npz")
    np.savez(tmp, **salida)
    os.replace(tmp, args.out)
    print(f"escrito {args.out}")


if __name__ == "__main__":
    main()
