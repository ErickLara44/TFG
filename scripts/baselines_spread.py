#!/usr/bin/env python3
"""Las tres lineas base de propagacion, medidas antes de entrenar nada.

  1. Quemar lo detectado  el suelo
  2. Dilatacion calibrada el rival de verdad
  3. Logistica por pixel  las mismas variables, sin estructura espacial

Todo se mide con AUPRC AGRUPADO sobre las celdas evaluables: las que hoy no
arden y cuyo valor no hemos tenido que rellenar.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.models.spread_baselines import (
    auprc_agrupado,
    calibrar_dilatacion,
    distancia_al_fuego,
    probabilidad_por_distancia,
)

# indices dentro de SPREAD_FEATURES + fire_state
SLOPE, CLC_FOREST, CLC_SCRUB, WS_MAX, WIND_U, WIND_V, FWI, NDVI = 1, 5, 6, 14, 15, 16, 18, 19
FIRE = -1


def cargar(split: str, base: Path):
    for f in sorted((base / split).glob("fuego_*.pt")):
        d = torch.load(f, weights_only=False)
        x = d["x"].numpy()
        yield (x,
               d["y"].numpy()[0].astype(bool),
               d["mascara"].numpy()[0].astype(bool))


def rasgos(x, fuego):
    """Distancia, geometria local del frente, viento y variables del pixel.

    Los tres rasgos de vecindad (cuantas celdas arden en 3x3, 5x5 y 7x7) se
    anyadieron despues de ver a la ConvLSTM sacarle 5x a una version que solo
    tenia distancia: sin ellos la logistica no ve la forma del frente, y ganarle
    a un rival ciego no demuestra nada. Con ellos la comparacion es honesta.

    El signo de la alineacion no se afirma: la logistica ajusta su coeficiente y
    el que salga es el que dicen los datos.
    """
    dist, (iy, ix) = ndimage.distance_transform_edt(~fuego, return_indices=True)
    h, w = fuego.shape
    yy, xx = np.mgrid[0:h, 0:w]
    dy, dx = yy - iy, xx - ix
    norma = np.hypot(dy, dx)
    norma[norma == 0] = 1.0
    hoy = x[-1]
    alin = (hoy[WIND_U] * (dx / norma) + hoy[WIND_V] * (dy / norma))
    f = fuego.astype(np.float32)
    v3 = ndimage.uniform_filter(f, size=3, mode="constant") * 9.0
    v5 = ndimage.uniform_filter(f, size=5, mode="constant") * 25.0
    v7 = ndimage.uniform_filter(f, size=7, mode="constant") * 49.0
    return np.stack([
        dist.astype(np.float32), alin.astype(np.float32),
        v3.astype(np.float32), v5.astype(np.float32), v7.astype(np.float32),
        hoy[SLOPE], hoy[FWI], hoy[CLC_FOREST] + hoy[CLC_SCRUB],
        hoy[NDVI], hoy[WS_MAX],
    ], axis=-1)


def recoger(split, base):
    Y, M, D, X = [], [], [], []
    for x, y, m in cargar(split, base):
        fuego = x[-1, FIRE] > 0
        Y.append(y); M.append(m)
        D.append(distancia_al_fuego(fuego))
        X.append(rasgos(x, fuego))
    return Y, M, D, X


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datos", default=str(config.PROCESSED_DIR / "patches" / "spread_effis"))
    ap.add_argument("--out", default=str(config.OUTPUTS_DIR / "baselines_spread.json"))
    args = ap.parse_args()
    base = Path(args.datos)

    datos = {}
    for s in ("train", "val", "test"):
        print(f"📦 leyendo {s}...", flush=True)
        datos[s] = recoger(s, base)
        n = sum(int(m.sum()) for m in datos[s][1])
        pos = sum(int((y & m).sum()) for y, m in zip(datos[s][0], datos[s][1]))
        print(f"   {len(datos[s][0])} muestras | {n} celdas evaluables | {pos} positivas "
              f"({pos/n*100:.3f} %)", flush=True)

    res = {}

    # --- 1. quemar lo detectado -------------------------------------------
    # Predice 1 donde arde hoy; como esas celdas estan fuera de la mascara,
    # sobre las evaluables predice 0. Es el suelo, y se reporta como tal.
    for s in ("val", "test"):
        Y, M, D, _ = datos[s]
        ceros = [np.zeros_like(d) for d in D]
        res.setdefault("quemar_lo_detectado", {})[s] = auprc_agrupado(Y, ceros, M)

    # --- 2. dilatacion calibrada ------------------------------------------
    Yt, Mt, Dt, Xt = datos["train"]
    d_tr = np.concatenate([d[m] for d, m in zip(Dt, Mt)])
    y_tr = np.concatenate([y[m] for y, m in zip(Yt, Mt)])
    tabla = calibrar_dilatacion(d_tr, y_tr)
    print(f"\n🔆 dilatacion calibrada sobre {len(d_tr)} celdas de train")
    for k in sorted(tabla)[:6]:
        print(f"   distancia {k:5.2f} -> p = {tabla[k]:.5f}")
    res["dilatacion_tabla"] = {str(k): v for k, v in sorted(tabla.items())[:40]}
    for s in ("val", "test"):
        Y, M, D, _ = datos[s]
        P = [probabilidad_por_distancia(d, tabla) for d in D]
        res.setdefault("dilatacion_calibrada", {})[s] = auprc_agrupado(Y, P, M)

    # --- 3. logistica por pixel -------------------------------------------
    # Con StandardScaler: la logistica de ignicion no lo llevaba y no convergio,
    # dejando su AUPRC como cota inferior en vez de como medida.
    x_tr = np.concatenate([x[m] for x, m in zip(Xt, Mt)])
    print(f"\n📈 logistica sobre {x_tr.shape[0]} celdas x {x_tr.shape[1]} rasgos")
    finito = np.isfinite(x_tr).all(axis=1)
    modelo = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000, class_weight="balanced"),
    ).fit(x_tr[finito], y_tr[finito])
    for s in ("val", "test"):
        Y, M, _, X = datos[s]
        P = []
        for x, m in zip(X, M):
            p = np.zeros(m.shape, dtype=np.float64)
            plano = x[m]
            ok = np.isfinite(plano).all(axis=1)
            pr = np.zeros(plano.shape[0])
            if ok.any():
                pr[ok] = modelo.predict_proba(plano[ok])[:, 1]
            p[m] = pr
            P.append(p)
        res.setdefault("logistica_por_pixel", {})[s] = auprc_agrupado(Y, P, M)

    for s in ("val", "test"):
        Y, M, _, _ = datos[s]
        n = sum(int(m.sum()) for m in M)
        pos = sum(int((y & m).sum()) for y, m in zip(Y, M))
        res.setdefault("prevalencia", {})[s] = pos / n

    print("\n" + "=" * 58)
    print(f"{'linea base':26s} {'AUPRC val':>12s} {'AUPRC test':>12s}")
    print("-" * 58)
    for k in ("quemar_lo_detectado", "dilatacion_calibrada", "logistica_por_pixel"):
        print(f"{k:26s} {res[k]['val']:12.5f} {res[k]['test']:12.5f}")
    print(f"{'prevalencia (azar)':26s} {res['prevalencia']['val']:12.5f} "
          f"{res['prevalencia']['test']:12.5f}")
    print("=" * 58)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"\n✅ {args.out}")


if __name__ == "__main__":
    main()
