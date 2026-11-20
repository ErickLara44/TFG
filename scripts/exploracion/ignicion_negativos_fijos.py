"""Diagnostico: los negativos de ignicion salen de un conjunto fijo de pixeles.

Mide, sobre caches que ya existen (no lee parches ni el cubo):

  1. Cuantos pixeles distintos ocupan positivos y negativos en cada particion, y
     que parte de los negativos de val/test cae en un pixel que ya fue negativo
     en train. El pixel se identifica por sus 14 variables estaticas en el centro.
  2. Cuanto se repiten los pixeles negativos de un mes al mismo mes del anyo
     siguiente.
  3. En validacion, como separa cada modelo los positivos de los negativos en
     pixel YA VISTO y de los negativos en pixel NUEVO, con intervalo de confianza
     por bootstrap pareado para la diferencia entre XGBoost y la ConvLSTM.

Causa, en el codigo: scripts/precompute_data.py crea un IgnitionDataset por mes y
`_generate_spatial_samples` (src/data/data_ignition_improved.py) siembra
`np.random.default_rng(42)` en cada llamada.

Entradas:
  --cache    cache de scripts/baselines_ignicion.py (444 columnas, train completo)
  --series   cache de scripts/extraer_series_ignicion.py (para el mes y el anyo)
  --red      logits por muestra de la ConvLSTM en val, en el orden de --cache
             (los escribe scripts/exploracion/apilado_xgb_convlstm.py)
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

RAIZ = Path(__file__).resolve().parents[2]
sys.path.append(str(RAIZ))

from scripts.exploracion.ignicion_pixeles_disjuntos import clave_de_pixel  # noqa: E402
from scripts.exploracion.xgb_estaticas_vs_dinamicas import ajustar  # noqa: E402
from scripts.validacion_cruzada_temporal import (ANYOS, C, T,  # noqa: E402
                                                 anyos_de_un_split,
                                                 mes_desde_seno_coseno)
from src.features import IGNITION_CHANNELS  # noqa: E402

SPLITS = ("train", "val", "test")


def auprc_a_uno_dos(y, p, pos, neg, rng) -> float:
    """AUPRC con un positivo por cada dos negativos, como el conjunto original."""
    elegidos = rng.choice(pos, size=min(len(pos), len(neg) // 2), replace=False)
    idx = np.concatenate([elegidos, neg])
    return float(average_precision_score(y[idx], p[idx]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--series", required=True)
    ap.add_argument("--red", required=True)
    ap.add_argument("--out", default=str(RAIZ / "outputs" / "ignicion_negativos_fijos.json"))
    ap.add_argument("--hilos", type=int, default=4)
    ap.add_argument("--remuestreos", type=int, default=2000)
    args = ap.parse_args()

    with np.load(args.cache) as z:
        X = {s: z[f"{s}_X"] for s in SPLITS}
        y = {s: z[f"{s}_y"].ravel() > 0.5 for s in SPLITS}
    cortes = np.cumsum([0] + [len(y[s]) for s in SPLITS])
    px_todo = clave_de_pixel(np.concatenate([X[s] for s in SPLITS]))
    px = {s: px_todo[cortes[i]:cortes[i + 1]] for i, s in enumerate(SPLITS)}

    i_sin = IGNITION_CHANNELS.index("day_of_year_sin")
    i_cos = IGNITION_CHANNELS.index("day_of_year_cos")
    mes, anyo = {}, {}
    with np.load(args.series) as z:
        for s, (a0, a1) in ANYOS.items():
            x = z[f"{s}_x"].reshape(-1, T, C)
            if not np.allclose(X[s][:, :T * C], x.reshape(len(x), -1), atol=1e-5,
                               equal_nan=True):
                raise SystemExit(f"{s}: las filas de --cache y --series no casan")
            mes[s] = mes_desde_seno_coseno(x[:, -1, i_sin], x[:, -1, i_cos])
            anyo[s] = anyos_de_un_split(z[f"{s}_parche"], mes[s], a0, a1)

    # --- 1. Cuantos pixeles -------------------------------------------------
    neg_tr = np.unique(px["train"][~y["train"]])
    pos_tr = np.unique(px["train"][y["train"]])
    recuento = {}
    for s in SPLITS:
        pos, neg = px[s][y[s]], px[s][~y[s]]
        recuento[s] = {
            "positivos": int(len(pos)), "pixeles_de_los_positivos": int(len(np.unique(pos))),
            "negativos": int(len(neg)), "pixeles_de_los_negativos": int(len(np.unique(neg))),
            "negativos_en_pixel_negativo_de_train": float(np.isin(neg, neg_tr).mean()),
            "positivos_en_pixel_positivo_de_train": float(np.isin(pos, pos_tr).mean()),
        }
        print(s, recuento[s])
    por_anyo = {}
    for s in ("val", "test"):
        for a in range(ANYOS[s][0], ANYOS[s][1] + 1):
            m = (anyo[s] == a) & ~y[s]
            por_anyo[str(a)] = {"negativos": int(m.sum()),
                                "en_pixel_nuevo": int((~np.isin(px[s][m], neg_tr)).sum())}
    print("negativos en pixel nuevo, por anyo:", por_anyo)

    # --- 2. Repeticion de un mes al mismo mes del anyo siguiente -------------
    solapes = []
    neg = ~y["train"]
    for a in range(ANYOS["train"][0], ANYOS["train"][1]):
        for m in range(1, 13):
            A = np.unique(px["train"][neg & (anyo["train"] == a) & (mes["train"] == m)])
            B = np.unique(px["train"][neg & (anyo["train"] == a + 1) & (mes["train"] == m)])
            if len(A) >= 50 and len(B) >= 50:
                solapes.append(float(np.isin(A, B).sum() / min(len(A), len(B))))
    repeticion = {"pares_de_meses": len(solapes),
                  "mediana": float(np.median(solapes)),
                  "p10": float(np.quantile(solapes, 0.1)),
                  "p90": float(np.quantile(solapes, 0.9))}
    print("fraccion de pixeles negativos compartidos con el mismo mes del anyo siguiente:",
          repeticion)

    # --- 3. Pixel visto frente a pixel nuevo, en validacion ------------------
    with np.load(args.red) as z:
        if (z["val_y"].ravel() > 0.5).tolist() != y["val"].tolist():
            raise SystemExit("--red no esta en el orden de --cache")
        red = z["val_logit"].ravel().astype(np.float64)
    peso = float((~y["train"]).sum() / y["train"].sum())
    xgbp = ajustar(X["train"], y["train"].astype(int), peso, args.hilos
                   ).predict_proba(X["val"])[:, 1]

    yv = y["val"]
    visto = np.isin(px["val"], neg_tr)
    # Los negativos de pixel nuevo son casi todos del ultimo anyo de val: se
    # comparan contra los positivos de ESE anyo, para no mezclar temporadas.
    ultimo = anyo["val"] == ANYOS["val"][1]
    pos = np.where(yv & ultimo)[0]
    grupos = {"pixel_visto": np.where(~yv & ultimo & visto)[0],
              "pixel_nuevo": np.where(~yv & ultimo & ~visto)[0]}
    rng = np.random.default_rng(42)
    comparacion = {"anyo": ANYOS["val"][1], "positivos": int(len(pos))}
    for grupo, negs in grupos.items():
        idx = np.concatenate([pos, negs])
        fila = {"negativos": int(len(negs))}
        for nombre, p in (("xgboost_parche", xgbp), ("convlstm", red)):
            fila[nombre] = {
                "auroc": float(roc_auc_score(yv[idx], p[idx])),
                "auprc_a_1_2": float(np.mean([auprc_a_uno_dos(yv, p, pos, negs, rng)
                                              for _ in range(200)])),
            }
        # Bootstrap pareado de la diferencia de AUROC (red - XGBoost).
        difs = []
        for _ in range(args.remuestreos):
            b = np.concatenate([rng.choice(pos, len(pos)), rng.choice(negs, len(negs))])
            difs.append(roc_auc_score(yv[b], red[b]) - roc_auc_score(yv[b], xgbp[b]))
        fila["auroc_convlstm_menos_xgboost"] = {
            "media": float(np.mean(difs)),
            "ic95": [float(np.quantile(difs, 0.025)), float(np.quantile(difs, 0.975))]}
        comparacion[grupo] = fila
        print(grupo, json.dumps(fila))

    salida = {"causa": "np.random.default_rng(42) dentro de _generate_spatial_samples, "
                       "llamado una vez por mes desde scripts/precompute_data.py",
              "identificador_de_pixel": "las 14 variables estaticas del pixel central",
              "recuento": recuento, "negativos_en_pixel_nuevo_por_anyo": por_anyo,
              "repeticion_entre_anyos": repeticion,
              "validacion_pixel_visto_frente_a_nuevo": comparacion}
    tmp = Path(args.out).with_suffix(".tmp")
    tmp.write_text(json.dumps(salida, indent=2, ensure_ascii=False))
    os.replace(tmp, args.out)
    print(f"escrito {args.out}")


if __name__ == "__main__":
    main()
