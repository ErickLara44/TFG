#!/usr/bin/env python3
"""SHAP de ignicion: la ConvLSTM entregada frente al XGBoost que la bate.

Sustituye a scripts/explain_ignition_shap.py, que no servia por tres motivos:

  1. Reconstruia las muestras desde el datacubo con temporal_context=7 y
     balance_ratio=1.0, cuando el modelo entregado usa 3 instantes y se evaluo
     sobre parches precalculados con ratio 1:2. Explicaba el modelo sobre una
     distribucion que no es la suya.
  2. Fijaba hidden_dims=[64,128] a mano en vez de leerlo del checkpoint, que es
     justo lo que el contrato de src/train.py existe para evitar.
  3. Llamaba a DeepExplainer con check_additivity=False, es decir, desactivaba
     la comprobacion de que la explicacion suma la prediccion. Aqui el residuo
     se MIDE y se escribe en el JSON; no se silencia.

Que produce, y por que estas tres agregaciones: ver src/models/shap_comun.py.

La pregunta del capitulo. En ignicion v3, XGBoost sobre la vista parche (444
columnas: pixel central y estadisticos del parche) saca 0,744 de AUPRC en test
frente a 0,710 de la ConvLSTM, que ve el parche entero. Si la atribucion de la
red se concentra en el centro, queda explicado por que un modelo con resumenes
del parche la alcanza. Si se reparte por el parche, entonces usa el contexto
pero lo aprovecha peor. Las dos respuestas son resultado; por eso se mide en vez
de suponerse. (Las cifras de antes de la v3 eran otras: ver el registro del plan.)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import config
from src.data.data_ignition_improved import (PrecomputedIgnitionDataset,
                                             build_channel_stats_arrays)
from src.features import IGNITION_CHANNELS, IGNITION_FEATURES
from src.models import shap_comun as sc
from src.train import cargar_checkpoint, cargar_stats, indices_existentes

N_CANALES = len(IGNITION_CHANNELS)


class SoloLogit(torch.nn.Module):
    """SHAP espera un tensor, no el dict {'ignition': logit} del modelo.

    Se explica el LOGIT y no la probabilidad a proposito: la sigmoide es no
    lineal, asi que sobre probabilidades la suma de atribuciones no reconstruye
    la salida y el residuo que se mide abajo dejaria de significar nada.
    """

    def __init__(self, modelo):
        super().__init__()
        self.modelo = modelo

    def forward(self, x):
        return self.modelo(x)["ignition"].view(-1, 1)


def tensores(split_dir, stats, n, semilla=42):
    """n parches del split, con EXACTAMENTE el preprocesado de la evaluacion.

    Se usa PrecomputedIgnitionDataset y no una lectura propia porque el dataset
    rellena NaN por canal y normaliza con las stats; alimentar parches crudos a
    la ConvLSTM daria una explicacion de un modelo que nunca vio esas entradas.
    Las lineas base tabulares SI reciben crudo -- los arboles son invariantes a
    escala y la logistica lleva su propio normalizador -- y de ahi que este
    script tenga que hacer explicito lo que baselines_ignicion.py no necesita.
    """
    idx = indices_existentes(split_dir, verbose=False)
    if not idx:
        raise SystemExit(f"no hay parches legibles en {split_dir}")
    rng = np.random.default_rng(semilla)
    elegidos = [idx[i] for i in rng.choice(len(idx), min(n, len(idx)), replace=False)]
    ds = PrecomputedIgnitionDataset(split_dir, indices=elegidos, stats=stats,
                                    augment=False)
    X, Y = [], []
    for i in range(len(ds)):
        x, y = ds[i]
        X.append(x)
        Y.append(float(y))
    return torch.stack(X), np.array(Y)


def residuo_aditividad(envoltorio, fondo, muestras, S):
    """Cuanto se aleja la suma de atribuciones de la diferencia real de salida.

    GradientExplainer aproxima por gradientes esperados: la aditividad se cumple
    solo aproximadamente. Reportar el residuo es lo unico honesto -- ni afirmar
    exactitud que no hay, ni apagar la comprobacion como hacia el script viejo.
    """
    with torch.no_grad():
        base = float(envoltorio(fondo).mean())
        f = envoltorio(muestras).view(-1).numpy()
    suma = S.reshape(S.shape[0], -1).sum(axis=1)
    dif = f - base
    escala = float(np.abs(dif).mean())
    return {
        "salida_media_del_fondo": base,
        "residuo_medio_absoluto": float(np.abs(dif - suma).mean()),
        "residuo_relativo": float(np.abs(dif - suma).mean() / escala) if escala else None,
        "nota": ("GradientExplainer aproxima por gradientes esperados; la "
                 "aditividad no es exacta por construccion. Un residuo relativo "
                 "alto invalida la lectura fina, no el orden de importancias."),
    }


def importancias_xgboost(ruta_modelo, X, canales):
    """|SHAP| exacto de TreeExplainer, agregado de 444 columnas a 37 canales.

    La columna (bloque b, instante t, canal c) vive en b*111 + t*37 + c, que es
    el orden que fija `vector_completo` en baselines_ignicion.py. Se agregan los
    12 bloques de cada canal para poder comparar con la red, que atribuye por
    canal y no por estadistico del parche.
    """
    import shap
    import xgboost as xgb
    modelo = xgb.XGBClassifier()
    modelo.load_model(str(ruta_modelo))
    S = shap.TreeExplainer(modelo).shap_values(X)      # (N, 444)
    if S.shape[1] != 12 * len(canales):
        raise SystemExit(
            f"el modelo guardado atribuye sobre {S.shape[1]} columnas y se "
            f"esperaban {12 * len(canales)}. No es la vista 'parche'."
        )
    mag = np.abs(S).mean(axis=0)                       # (444,)
    por_canal = np.zeros(len(canales))
    for b in range(4):
        for t in range(3):
            por_canal += mag[b * 111 + t * len(canales):
                             b * 111 + (t + 1) * len(canales)]
    detalle = sc.ranking(sc.nombres_vista_parche(canales), mag, top=20)
    return por_canal, detalle


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", default="models/ignition_convlstm_v2.pth")
    ap.add_argument("--data_dir",
                    default=str(config.PROCESSED_DIR / "patches_temporal_strict_FULL"))
    ap.add_argument("--fondo", type=int, default=50,
                    help="parches de TRAIN que definen la referencia de SHAP")
    ap.add_argument("--muestras", type=int, default=100,
                    help="parches de TEST que se explican")
    ap.add_argument("--semilla", type=int, default=7,
                    help="que parches de test se explican; cambiarla y repetir "
                         "es la prueba de estabilidad de la atribucion, la misma "
                         "que se aplico en propagacion")
    ap.add_argument("--nsamples", type=int, default=50, help="pasadas de gradiente por muestra. GradientExplainer usa 200 por defecto; sobre una ConvLSTM en CPU eso son horas. Menos pasadas = mas varianza en la atribucion, no sesgo: el orden de importancias se estabiliza mucho antes que los valores.")
    ap.add_argument("--modelo-tabular", default="models/baselines/xgboost_parche.ubj")
    ap.add_argument("--cache", default=None,
                    help=".npz de baselines_ignicion.py, para el XGBoost sin "
                         "volver a leer el disco externo")
    ap.add_argument("--out", default=str(config.OUTPUTS_DIR / "shap_ignicion.json"))
    args = ap.parse_args()

    import shap
    base = Path(args.data_dir)
    device = torch.device("cpu")          # SHAP + gradientes sobre 64x64x3x37

    print(f"Modelo: {args.modelo}")
    modelo, ck = cargar_checkpoint(args.modelo, device)
    modelo.eval()
    canales = list(ck.get("canales", IGNITION_CHANNELS))
    print(f"   {ck['n_channels']} canales · {ck['temporal_context']} instantes · "
          f"hidden_dims {ck['hidden_dims']} · umbral {ck['umbral']:.4f}")

    stats = build_channel_stats_arrays(IGNITION_FEATURES, cargar_stats())
    print(f"Leyendo {args.fondo} parches de fondo (train) y {args.muestras} de test...")
    fondo, _ = tensores(base / "train", stats, args.fondo)
    muestras, y_test = tensores(base / "test", stats, args.muestras,
                                semilla=args.semilla)
    print(f"   fondo {tuple(fondo.shape)} · muestras {tuple(muestras.shape)} "
          f"· positivas {int(y_test.sum())}/{len(y_test)}")

    envoltorio = SoloLogit(modelo)
    print("GradientExplainer sobre la ConvLSTM...")
    explicador = shap.GradientExplainer(envoltorio, fondo)
    S = explicador.shap_values(muestras, nsamples=args.nsamples)
    if isinstance(S, list):
        S = S[0]
    S = np.asarray(S)
    if S.ndim == 6 and S.shape[-1] == 1:
        S = S[..., 0]
    print(f"   valores SHAP: {S.shape}")

    D = sc.distancias_al_centro(S.shape[0], S.shape[3], S.shape[4])
    conv_canal = sc.por_canal(S)
    salida = {
        "modelo": {
            "ruta": args.modelo, "sha256": sc.sha256(args.modelo),
            "n_channels": ck["n_channels"], "temporal_context": ck["temporal_context"],
            "hidden_dims": list(ck["hidden_dims"]), "umbral": float(ck["umbral"]),
            "epoca": int(ck.get("epoch", -1)),
        },
        "muestreo": {"fondo": int(fondo.shape[0]), "explicadas": int(muestras.shape[0]),
                     "positivas_explicadas": int(y_test.sum()),
                     "explicador": "shap.GradientExplainer",
                     "nsamples": int(args.nsamples), "semilla": int(args.semilla),
                     "objetivo": "logit de ignicion"},
        "aditividad": residuo_aditividad(envoltorio, fondo, muestras, S),
        "convlstm": {
            "por_canal": sc.ranking(canales, conv_canal),
            "por_instante": {f"t{t - 2}": float(v)
                             for t, v in enumerate(sc.por_instante(S))},
            "por_distancia_al_centro": sc.por_distancia(S, D, max_d=12),
        },
    }

    ruta_tab = Path(args.modelo_tabular)
    if ruta_tab.exists():
        print(f"TreeExplainer sobre {ruta_tab}...")
        if args.cache and Path(args.cache).exists():
            X = np.load(args.cache)["test_X"]
            print(f"   matriz de test desde la cache: {X.shape}")
        else:
            from baselines_ignicion import _cargar, vector_completo
            X, _, _ = _cargar(base / "test", vector_completo)
        xgb_canal, detalle = importancias_xgboost(ruta_tab, X, canales)
        salida["xgboost_parche"] = {
            "ruta": str(ruta_tab), "n_muestras": int(X.shape[0]),
            "por_canal": sc.ranking(canales, xgb_canal),
            "top20_columnas": detalle,
        }
        salida["comparacion"] = sc.spearman(salida["convlstm"]["por_canal"],
                                            salida["xgboost_parche"]["por_canal"])
        print(f"   Spearman ConvLSTM vs XGBoost: "
              f"rho = {salida['comparacion']['rho']:.4f} "
              f"(p = {salida['comparacion']['p_valor']:.4g})")
    else:
        print(f"⚠ no existe {ruta_tab}: se omite la comparacion tabular.\n"
              f"  Generalo con: python scripts/baselines_ignicion.py "
              f"--guardar-modelos models/baselines")

    sc.escribir(args.out, salida)
    print("\n  canales mas atribuidos por la ConvLSTM:")
    for k, v in list(salida["convlstm"]["por_canal"].items())[:8]:
        print(f"     {k:34s} {v:.4f}")
    print(f"  atribucion por instante: "
          f"{ {k: round(v, 4) for k, v in salida['convlstm']['por_instante'].items()} }")
    f0 = salida["convlstm"]["por_distancia_al_centro"]["fraccion_hasta_radio"]
    for r in (0, 1, 4):
        if r in f0:
            print(f"  fraccion de atribucion dentro del radio {r}: {f0[r]:.4f}")


if __name__ == "__main__":
    main()
