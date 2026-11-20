"""Cuanta senyal de ignicion es geografia y cuanta es el estado del dia.

Pregunta: los negativos se muestrean al azar en toda Espanya y en cualquier dia
(src/data/data_ignition_improved.py), y los positivos estan donde arde. Con ese
disenyo, un modelo puede acertar aprendiendo solo DONDE suele arder. Aqui se mide
cuanto: el mismo XGBoost de las lineas base, con el mismo protocolo (umbral en
validacion, cifra en test), ajustado sobre subconjuntos de columnas.

Entrada: la cache de scripts/baselines_ignicion.py con el train completo
(`--cache`, 444 columnas por parche). No lee parches ni el cubo.

Disposicion de las 444 columnas (vector_completo de baselines_ignicion.py):
    [  0:111] pixel central, t-2, t-1, t0   (T*C, C = 37)
    [111:222] media del parche
    [222:333] maximo del parche
    [333:444] desviacion tipica del parche
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score

RAIZ = Path(__file__).resolve().parents[2]
sys.path.append(str(RAIZ))

from scripts.baselines_ignicion import _metricas  # noqa: E402
from src.features import IGNITION_CHANNELS, REGISTRY, Kind  # noqa: E402
from src.train import elegir_umbral  # noqa: E402

C = len(IGNITION_CHANNELS)
T = 3
BLOQUES = ("centro", "media", "maximo", "desv")
PUBLICADO = {"central": 0.8642453021042542, "parche": 0.9041}


def _tipo(canal: str) -> Kind:
    base = canal if canal in REGISTRY else canal.rsplit("_", 1)[0]
    return REGISTRY[base].kind


ESTATICOS = [i for i, c in enumerate(IGNITION_CHANNELS) if _tipo(c) is Kind.STATIC]
# is_holiday viene del cubo (DYNAMIC en el registro), pero es calendario.
CALENDARIO = [i for i, c in enumerate(IGNITION_CHANNELS)
              if _tipo(c) is Kind.CALENDAR or c == "is_holiday"]
DINAMICOS = [i for i in range(C) if i not in ESTATICOS and i not in CALENDARIO]
PRESION = IGNITION_CHANNELS.index("surface_pressure_mean")


def columnas(canales, instantes=(2,), bloques=("centro",)) -> list[int]:
    """Indices de columna para esos canales, instantes (0=t-2, 2=t0) y bloques."""
    return [BLOQUES.index(b) * T * C + t * C + c
            for b in bloques for t in instantes for c in canales]


CONFIGURACIONES = {
    # --- pixel central, ultimo dia ---
    "central_todas":               columnas(range(C)),
    "central_solo_estaticas":      columnas(ESTATICOS),
    "central_estaticas_calendario": columnas(ESTATICOS + CALENDARIO),
    "central_solo_dinamicas":      columnas(DINAMICOS),
    "central_dinamicas_sin_presion": columnas([i for i in DINAMICOS if i != PRESION]),
    "central_dinamicas_calendario": columnas(DINAMICOS + CALENDARIO),
    "central_solo_calendario":     columnas(CALENDARIO),
    # --- con el parche (centro, media, maximo y desviacion) ---
    "parche_todas":                list(range(len(BLOQUES) * T * C)),
    # Las estaticas se repiten identicas los tres dias: basta el ultimo.
    "parche_solo_estaticas":       columnas(ESTATICOS, bloques=BLOQUES),
    "parche_solo_dinamicas":       columnas(DINAMICOS, instantes=(0, 1, 2), bloques=BLOQUES),
}


def ajustar(X_tr, y_tr, peso, hilos):
    return xgb.XGBClassifier(
        n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=peso, eval_metric="aucpr",
        n_jobs=hilos, random_state=42, tree_method="hist").fit(X_tr, y_tr)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", required=True,
                    help="cache .npz de baselines_ignicion.py con el train completo")
    ap.add_argument("--out", default=str(RAIZ / "outputs" / "xgb_estaticas_vs_dinamicas.json"))
    ap.add_argument("--hilos", type=int, default=4)
    args = ap.parse_args()

    with np.load(args.cache) as z:
        datos = {s: (z[f"{s}_X"], z[f"{s}_y"]) for s in ("train", "val", "test")}
    for s, (X, y) in datos.items():
        if X.shape[1] != len(BLOQUES) * T * C:
            raise SystemExit(f"{s}: {X.shape[1]} columnas; se esperaban {len(BLOQUES) * T * C}")
        print(f"   {s}: {X.shape[0]:,} x {X.shape[1]} | positivas {y.mean():.4f}")

    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = datos["train"], datos["val"], datos["test"]
    peso = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))

    resultados = {
        "protocolo": "XGBoost de las lineas base; umbral de maximo F1 en validacion; "
                     "cifras en test",
        "cache": args.cache,
        "n_train": int(len(y_tr)),
        "scale_pos_weight": peso,
        "grupos": {
            "estaticas": [IGNITION_CHANNELS[i] for i in ESTATICOS],
            "dinamicas": [IGNITION_CHANNELS[i] for i in DINAMICOS],
            "calendario": [IGNITION_CHANNELS[i] for i in CALENDARIO],
        },
        "configuraciones": {},
    }
    for nombre, cols in CONFIGURACIONES.items():
        modelo = ajustar(X_tr[:, cols], y_tr, peso, args.hilos)
        p_va = modelo.predict_proba(X_va[:, cols])[:, 1]
        p_te = modelo.predict_proba(X_te[:, cols])[:, 1]
        umbral, _ = elegir_umbral(y_va, p_va)
        m = _metricas(y_te, p_te, umbral)
        m["auprc_val"] = float(average_precision_score(y_va, p_va))
        m["n_columnas"] = len(cols)
        resultados["configuraciones"][nombre] = m
        print(f"   {nombre:32s} {len(cols):4d} col | AUPRC test {m['auprc']:.4f} "
              f"val {m['auprc_val']:.4f} | AUROC {m['auroc']:.4f} | F1 {m['f1']:.4f}")

    # Control: las dos configuraciones completas tienen que reproducir lo publicado.
    resultados["control"] = {
        v: {"publicado": PUBLICADO[v],
            "aqui": resultados["configuraciones"][f"{v}_todas"]["auprc"],
            "reproduce": abs(resultados["configuraciones"][f"{v}_todas"]["auprc"]
                             - PUBLICADO[v]) < 2e-3}
        for v in ("central", "parche")
    }
    print("   control:", resultados["control"])

    tmp = Path(args.out).with_suffix(".tmp")
    tmp.write_text(json.dumps(resultados, indent=2, ensure_ascii=False))
    os.replace(tmp, args.out)
    print(f"   escrito {args.out}")


if __name__ == "__main__":
    main()
