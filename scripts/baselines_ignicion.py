#!/usr/bin/env python3
"""Lineas base de ignicion, para que las metricas de la ConvLSTM signifiquen algo.

Dos, ambas sobre los mismos parches y con el mismo protocolo que la ConvLSTM:
umbral elegido en VALIDACION, aplicado en TEST.

  FWI solo          El indice meteorologico de peligro en el pixel y el dia de
                    la prediccion. Es la referencia operativa que usan los
                    servicios de emergencias y la primera pregunta de un
                    tribunal. Ojo al interpretarla: PHYSICS_RULES ya exige
                    FWI >= 1.0 a positivos y negativos, asi que el margen que le
                    queda dentro del conjunto filtrado es estrecho POR
                    CONSTRUCCION. Se declara junto al numero.

  Logistica         Regresion logistica sobre los 37 canales del pixel central
                    del ultimo dia, sin estructura espacial ni temporal. Aisla
                    la pregunta que importa: aporta algo la maquinaria ConvLSTM,
                    o el trabajo lo hacen las variables?

Si la ConvLSTM no bate claramente a ambas, ESE es el resultado.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data.data_ignition_improved import SoporteDegradado
from src.features import IGNITION_CHANNELS
from src.train import elegir_umbral, indices_existentes

CANAL_FWI = IGNITION_CHANNELS.index("FWI")
CENTRO = 32


def puntuacion_fwi(x: torch.Tensor) -> np.float32:
    """FWI en el pixel etiquetado, el ultimo dia del contexto.

    El ultimo dia porque es el de la prediccion: el parche trae t-2..t y la
    etiqueta es t+1. El pixel central porque la etiqueta es puntual.
    """
    return np.float32(x[-1, CANAL_FWI, CENTRO, CENTRO].item())


def vector_central(x: torch.Tensor) -> np.ndarray:
    """Los 37 canales del pixel etiquetado, el ultimo dia. Sin espacio ni tiempo."""
    return x[-1, :, CENTRO, CENTRO].numpy().astype(np.float32)


def _cargar(split_dir, extractor, limite=None):
    """Carga un split entero y CUENTA lo que no pudo leer.

    El disco externo pierde bloques (263, 349 y 381 parches ilegibles en
    corridas sucesivas sobre el mismo directorio, ver
    PrecomputedIgnitionDataset._cargar_con_reintento), y los ya conocidos como
    malos se filtran en `indices_existentes`, pero pueden aparecer nuevos
    entre una corrida y otra. Descartarlos en silencio dejaria una linea base
    evaluada sobre un subconjunto de tamanyo desconocido, comparada contra una
    ConvLSTM evaluada sobre el split completo -- exactamente el defecto que
    este proyecto lleva corrigiendo. Por eso se cuentan, se informan y, si
    pasan del 1% del split (la misma tolerancia que usa precompute_patches),
    se aborta en vez de seguir con una evaluacion que ya no es comparable.
    """
    idx = indices_existentes(split_dir, verbose=False)
    if limite is not None and len(idx) > limite:
        idx = [idx[i] for i in np.linspace(0, len(idx) - 1, limite).astype(int)]
    intentados = len(idx)
    X, y, ilegibles = [], [], []
    for n in idx:
        try:
            # El try envuelve SOLO la carga: no hay codigo propio entre medias,
            # asi que cualquier excepcion significa "este fichero no sirve" y
            # no puede enmascarar un fallo mio. Mismo criterio que
            # PrecomputedIgnitionDataset._cargar_con_reintento [R60].
            d = torch.load(split_dir / f"patch_{n}.pt", weights_only=False)
        except Exception:
            ilegibles.append(n)
            continue
        X.append(extractor(d["x"]))
        y.append(float(d["y"]))

    if ilegibles:
        print(f"   {split_dir.name}: {len(ilegibles)} de {intentados} parches "
              f"ilegibles, descartados de la evaluacion.")

    if not X:
        raise SystemExit(
            f"no se pudo leer ni un parche de {split_dir} "
            f"({len(ilegibles)} de {intentados} ilegibles)"
        )

    tope = max(1, int(0.01 * intentados))
    if len(ilegibles) > tope:
        raise SoporteDegradado(
            f"{len(ilegibles)} parches ilegibles de {intentados} en "
            f"'{split_dir.name}': mas del 1% del conjunto. El soporte se esta "
            f"degradando demasiado deprisa para que la comparacion con la "
            f"ConvLSTM sea valida."
        )

    return np.array(X), np.array(y), {
        "intentados": intentados, "ilegibles": len(ilegibles), "usados": len(X),
    }


def _metricas(y_true, scores, umbral):
    """Mismas claves y mismo orden que scripts/evaluate_ignition.py.

    Sin `n`/`positivos`/`tp`/`fp`/`fn`/`tn`/`prevalencia_del_conjunto` no hay
    forma de saber, leyendo solo el JSON, sobre cuantas muestras se calculo
    cada linea base ni si su prevalencia coincide con la del split real -- y
    las dos tablas (lineas base y modelo) tienen que poder leerse columna a
    columna, no solo compararse de memoria.
    """
    pred = (scores >= umbral).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": int(len(y_true)), "positivos": int(y_true.sum()),
        "umbral": float(umbral),
        "auprc": float(average_precision_score(y_true, scores)),
        "auroc": float(roc_auc_score(y_true, scores)),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "tpr": recall,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "prevalencia_del_conjunto": float(y_true.mean()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data_dir",
                    default=str(config.PROCESSED_DIR / "patches_temporal_strict_FULL"))
    ap.add_argument("--limite_train", type=int, default=20000,
                    help="submuestra de train para la logistica; leer 94.365 "
                         "parches del disco externo cuesta mucho mas de lo que "
                         "anyade a un modelo de 37 parametros")
    ap.add_argument("--out", default=str(config.OUTPUTS_DIR / "baselines_ignicion.json"))
    args = ap.parse_args()

    base = Path(args.data_dir)
    resultados = {}

    # --- FWI solo ---
    print("FWI solo...")
    fwi_val_X, fwi_val_y, fwi_val_parches = _cargar(base / "val", puntuacion_fwi)
    fwi_test_X, fwi_test_y, fwi_test_parches = _cargar(base / "test", puntuacion_fwi)
    umbral_fwi, _ = elegir_umbral(fwi_val_y, fwi_val_X)
    resultados["fwi_solo"] = _metricas(fwi_test_y, fwi_test_X, umbral_fwi)
    resultados["fwi_solo"]["parches"] = {"val": fwi_val_parches, "test": fwi_test_parches}
    resultados["fwi_solo"]["nota"] = (
        "PHYSICS_RULES ya exige FWI >= 1.0 a positivos y negativos, asi que el "
        "margen de esta linea base dentro del conjunto filtrado es estrecho por "
        "construccion."
    )

    # --- Regresion logistica sobre el pixel central ---
    print(f"Logistica (hasta {args.limite_train:,} de train)...")
    tr_X, tr_y, tr_parches = _cargar(base / "train", vector_central, limite=args.limite_train)
    va_X, va_y, va_parches = _cargar(base / "val", vector_central)
    te_X, te_y, te_parches = _cargar(base / "test", vector_central)

    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
    clf.fit(tr_X, tr_y)
    umbral_log, _ = elegir_umbral(va_y, clf.predict_proba(va_X)[:, 1])
    resultados["logistica_pixel_central"] = _metricas(
        te_y, clf.predict_proba(te_X)[:, 1], umbral_log)
    resultados["logistica_pixel_central"]["n_train"] = int(len(tr_y))
    resultados["logistica_pixel_central"]["parches"] = {
        "train": tr_parches, "val": va_parches, "test": te_parches,
    }

    for nombre, m in resultados.items():
        print(f"\n{nombre}")
        for k, v in m.items():
            print(f"   {k:12s} {v}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(resultados, f, indent=2)
    print(f"\n{args.out}")


if __name__ == "__main__":
    main()
