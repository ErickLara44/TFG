#!/usr/bin/env python3
"""SHAP de propagacion: que mira la ConvLSTM que SI bate a su rival tabular.

Es la contraparte de scripts/explicar_ignicion_shap.py y la mitad interesante
de la comparacion: en propagacion la red saca 3,43x al mejor modelo por pixel,
asi que la pregunta no es por que pierde sino que ve que el otro no ve.

Dos decisiones que condicionan la lectura, y que se declaran por eso:

  El objetivo explicado es el LOGIT MEDIO SOBRE LAS CELDAS EVALUABLES, no sobre
  el parche entero. Las celdas que ya arden hoy estan fuera de la mascara de
  evaluacion -- es la correccion que hizo que la linea base trivial puntuara
  exactamente la prevalencia -- y meterlas en el objetivo explicaria un numero
  que el modelo no se juega. Como la mascara cambia con la muestra, se explica
  muestra a muestra en vez de por lotes.

  El perfil radial se mide contra la DISTANCIA AL FUEGO DE HOY, no al centro del
  parche. En propagacion el centro no significa nada; lo que el modelo tabular
  usa es la distancia al frente, que se lleva el 0,724 de su importancia. Medir
  la atribucion de la red sobre el mismo eje es lo que hace comparables las dos.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import config
from src.features import SPREAD_FEATURES
from src.models import shap_comun as sc
from src.models.prop import RobustFireSpreadModel
from src.models.spread_baselines import distancia_al_fuego
from src.models.spread_checkpoint import cargar_checkpoint
# El mismo normalizador que uso el entrenador, no una copia: el modelo se ajusto
# sobre (x - media) / desv y explicarlo con parches crudos describe a un modelo
# que nunca vio esas entradas. Con datos sin normalizar, la atribucion la acapara
# la variable de mayor escala bruta -- en la prueba, elevation_mean se llevaba el
# 0,634 solo por estar en metros.
from train_spread import tensores_de_normalizacion

CANALES = list(SPREAD_FEATURES) + ["fire_state"]
FIRE = -1


class LogitEnmascarado(torch.nn.Module):
    """Logit medio sobre las celdas evaluables de UNA muestra.

    La mascara viaja en el modulo y no en la entrada porque SHAP llama al modelo
    sobre interpolaciones de x manteniendo el orden del lote: con una muestra por
    llamada, la correspondencia mascara-muestra es exacta por construccion en vez
    de depender de que el explicador conserve el orden.
    """

    def __init__(self, modelo, mascara):
        super().__init__()
        self.modelo = modelo
        self.register_buffer("m", mascara.reshape(1, -1).float())

    def forward(self, x):
        logit = self.modelo(x)["spread_probability"]      # (B, 1, H, W)
        plano = logit.reshape(x.shape[0], -1)
        return ((plano * self.m).sum(dim=1) / self.m.sum()).view(-1, 1)


def cargar_parches(split_dir, n, media, desv, semilla=42):
    """n parches del split, normalizados igual que en el entrenamiento.

    Devuelve tambien el fuego de hoy SIN normalizar, porque el perfil radial se
    mide en celdas y `fire_state` normalizado ya no es un indicador binario.
    """
    ficheros = sorted(Path(split_dir).glob("fuego_*.pt"))
    if not ficheros:
        raise SystemExit(f"no hay parches en {split_dir}")
    rng = np.random.default_rng(semilla)
    sel = rng.choice(len(ficheros), min(n, len(ficheros)), replace=False)
    X, M, Y, F = [], [], [], []
    for i in sorted(sel):
        d = torch.load(ficheros[i], weights_only=False)
        x = d["x"]
        F.append((x[-1, FIRE] > 0).numpy())
        X.append(((x.unsqueeze(0) - media) / desv)[0])
        M.append(d["mascara"][0].bool())
        Y.append(d["y"][0].bool())
    return torch.stack(X), torch.stack(M), torch.stack(Y), np.stack(F)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", default="models/spread_effis_v1.pth")
    ap.add_argument("--datos",
                    default=str(config.PROCESSED_DIR / "patches" / "spread_effis"))
    ap.add_argument("--fondo", type=int, default=40)
    ap.add_argument("--muestras", type=int, default=60)
    ap.add_argument("--semilla", type=int, default=7,
                    help="que parches de test se explican; cambiarla y repetir "
                         "es la prueba de estabilidad de la atribucion")
    ap.add_argument("--nsamples", type=int, default=50, help="pasadas de gradiente por muestra. GradientExplainer usa 200 por defecto; sobre una ConvLSTM en CPU eso son horas. Menos pasadas = mas varianza en la atribucion, no sesgo: el orden de importancias se estabiliza mucho antes que los valores.")
    ap.add_argument("--lineas-base",
                    default=str(config.OUTPUTS_DIR / "baselines_spread.json"))
    ap.add_argument("--out", default=str(config.OUTPUTS_DIR / "shap_propagacion.json"))
    args = ap.parse_args()

    import shap
    base = Path(args.datos)

    print(f"Modelo: {args.modelo}")
    ck = cargar_checkpoint(args.modelo)
    modelo = RobustFireSpreadModel(input_channels=ck["n_channels"],
                                   hidden_dims=ck["hidden_dims"])
    modelo.load_state_dict(ck["model_state_dict"])
    modelo.eval()
    canales = list(ck["canales"])
    print(f"   {ck['n_channels']} canales · hidden_dims {ck['hidden_dims']} "
          f"· umbral {ck['umbral']:.4f}")

    import json as _json
    stats = _json.loads((config.PROCESSED_DIR / "spread_stats.json").read_text())
    media, desv = tensores_de_normalizacion(stats)

    print(f"Leyendo {args.fondo} parches de fondo (train) y {args.muestras} de test...")
    fondo, _, _, _ = cargar_parches(base / "train", args.fondo, media, desv)
    X, M, Y, FUEGO = cargar_parches(base / "test", args.muestras, media, desv,
                                    semilla=args.semilla)
    print(f"   fondo {tuple(fondo.shape)} · muestras {tuple(X.shape)} "
          f"· celdas positivas {int((Y & M).sum())}")

    print("GradientExplainer, muestra a muestra (la mascara cambia con cada una)...")
    S, D, residuos, escalas = [], [], [], []
    for i in range(X.shape[0]):
        env = LogitEnmascarado(modelo, M[i])
        s = shap.GradientExplainer(env, fondo).shap_values(
            X[i:i + 1], nsamples=args.nsamples)
        if isinstance(s, list):
            s = s[0]
        s = np.asarray(s)
        if s.ndim == 6 and s.shape[-1] == 1:
            s = s[..., 0]
        S.append(s[0])
        with torch.no_grad():
            base_i = float(env(fondo).mean())
            f_i = float(env(X[i:i + 1]))
        residuos.append(abs((f_i - base_i) - float(s.sum())))
        escalas.append(abs(f_i - base_i))
        D.append(distancia_al_fuego(FUEGO[i]))
        if (i + 1) % 10 == 0:
            print(f"   {i + 1}/{X.shape[0]}")
    S = np.stack(S)
    D = np.stack(D)
    D[~np.isfinite(D)] = 99          # parches sin fuego hoy: fuera de todo anillo
    print(f"   valores SHAP: {S.shape}")

    conv = sc.por_canal(S)
    salida = {
        "modelo": {"ruta": args.modelo, "sha256": ck.get("sha256", sc.sha256(args.modelo)),
                   "n_channels": ck["n_channels"],
                   "hidden_dims": list(ck["hidden_dims"]),
                   "umbral": float(ck["umbral"])},
        "muestreo": {"fondo": int(fondo.shape[0]), "explicadas": int(X.shape[0]),
                     "celdas_positivas": int((Y & M).sum()),
                     "explicador": "shap.GradientExplainer",
                     "nsamples": int(args.nsamples), "semilla": int(args.semilla),
                     "objetivo": "logit medio sobre las celdas evaluables",
                     "normalizacion": "spread_stats.json, la del entrenador"},
        "aditividad": {
            "residuo_medio_absoluto": float(np.mean(residuos)),
            "escala_media": float(np.mean(escalas)),
            "residuo_relativo": (float(np.mean(residuos) / np.mean(escalas))
                                 if np.mean(escalas) else None),
            "nota": ("GradientExplainer aproxima por gradientes esperados; el "
                     "residuo se mide, no se apaga. El relativo es lo que dice "
                     "si la explicacion sirve: por encima de ~0,3 el reparto "
                     "fino no es interpretable, aunque el orden pueda serlo."),
        },
        "convlstm": {
            "por_canal": sc.ranking(canales, conv),
            "por_instante": {f"t{t - 2}": float(v)
                             for t, v in enumerate(sc.por_instante(S))},
            "por_distancia_al_fuego": sc.por_distancia(S, D, max_d=8),
        },
    }

    lb = Path(args.lineas_base)
    if lb.exists():
        import json
        imp = json.loads(lb.read_text()).get("xgboost_rico", {}).get(
            "importancias_top15", {})
        if imp:
            salida["xgboost_rico_top15"] = imp
            salida["nota_comparacion"] = (
                "Las importancias de xgboost_rico son ganancias del arbol sobre "
                "sus 100 columnas, no |SHAP| por canal, asi que no se calcula "
                "una correlacion de rangos con las de arriba: seria comparar dos "
                "magnitudes distintas. La comparacion que si vale es cualitativa "
                "y esta en el perfil radial: el modelo tabular concentra el 0,911 "
                "de su importancia en geometria del frente. Para una comparacion "
                "numerica hace falta guardar el modelo con "
                "`baselines_spread.py --guardar-modelos`.")

    sc.escribir(args.out, salida)
    print("\n  canales mas atribuidos:")
    for k, v in list(salida["convlstm"]["por_canal"].items())[:8]:
        print(f"     {k:30s} {v:.4f}")
    print(f"  por instante: "
          f"{ {k: round(v, 4) for k, v in salida['convlstm']['por_instante'].items()} }")
    fr = salida["convlstm"]["por_distancia_al_fuego"]["fraccion_hasta_radio"]
    for r in (0, 1, 2, 4):
        if r in fr:
            print(f"  atribucion dentro de {r} celdas del fuego: {fr[r]:.4f}")


if __name__ == "__main__":
    main()
