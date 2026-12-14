#!/usr/bin/env python3
"""SHAP de propagacion sobre los modelos A3 (sin las fugas), ConvLSTM o CNN.

Mismo metodo que scripts/explicar_propagacion_shap.py, y por los mismos motivos:
se explica el LOGIT MEDIO SOBRE LAS CELDAS EVALUABLES de cada muestra, y el
perfil radial se mide contra la DISTANCIA AL FUEGO DE HOY. Lo que cambia es el
modelo y su preprocesado: los checkpoints A3 traen arquitectura, canales del
modelo y canales de los datos, asi que las entradas se construyen con
`MuestrasSpread`, exactamente como en el entrenamiento y la evaluacion.

    .venv/bin/python scripts/exploracion/explicar_propagacion_shap_a3.py --arquitectura convlstm
    .venv/bin/python scripts/exploracion/explicar_propagacion_shap_a3.py --arquitectura cnn
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "scripts"))

from src import config  # noqa: E402
from src.models import shap_comun as sc  # noqa: E402
from src.models.prop import construir_modelo_propagacion  # noqa: E402
from src.models.spread_baselines import distancia_al_fuego  # noqa: E402
from src.models.spread_checkpoint import cargar_checkpoint  # noqa: E402
from explicar_propagacion_shap import LogitEnmascarado  # noqa: E402
from train_spread import MuestrasSpread, tensores_de_normalizacion  # noqa: E402

DATOS = Path("/Volumes/Erick /fireeye/data/patches/spread_firms_a3")

# Objetivos que se pueden explicar. "media" es el original: cuanto se propaga.
# Los otros dos preguntan DONDE: "frente" es el logit medio de las celdas
# evaluables a 0 < d <= CERCA del fuego de hoy, y "contraste" es ese logit
# menos el de las celdas a d >= LEJOS. Con "contraste", la atribucion a
# fire_state mide cuanto usa la red la posicion del fuego para concentrar la
# probabilidad. Las muestras sin celdas en alguno de los dos grupos se saltan.
CERCA, LEJOS = 2.0, 4.0


class LogitPonderado(torch.nn.Module):
    """Suma ponderada del logit por celda de UNA muestra (pesos fijos en el modulo)."""

    def __init__(self, modelo, pesos):
        super().__init__()
        self.modelo = modelo
        self.register_buffer("w", torch.as_tensor(pesos, dtype=torch.float32).reshape(1, -1))

    def forward(self, x):
        logit = self.modelo(x)["spread_probability"]
        return (logit.reshape(x.shape[0], -1) * self.w).sum(dim=1).view(-1, 1)


def pesos_objetivo(objetivo, mascara, dist):
    m = mascara.numpy().astype(bool)
    cerca = m & (dist > 0) & (dist <= CERCA)
    lejos = m & (dist >= LEJOS)
    if objetivo == "frente":
        return cerca / cerca.sum() if cerca.any() else None
    if not (cerca.any() and lejos.any()):
        return None
    return cerca / cerca.sum() - lejos / lejos.sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arquitectura", choices=("convlstm", "cnn"), required=True)
    ap.add_argument("--semilla-modelo", type=int, default=42)
    ap.add_argument("--fondo", type=int, default=40)
    ap.add_argument("--muestras", type=int, default=60)
    ap.add_argument("--semilla", type=int, default=7,
                    help="que incendios de test se explican; cambiarla y repetir es "
                         "la prueba de estabilidad")
    ap.add_argument("--nsamples", type=int, default=50)
    ap.add_argument("--objetivo", choices=("media", "frente", "contraste"), default="media")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    ruta = RAIZ / f"models/spread_a3/spread_firms_a3_{args.arquitectura}_s{args.semilla_modelo}.pth"
    sufijo = "" if args.objetivo == "media" else f"_{args.objetivo}"
    out = Path(args.out or RAIZ / f"outputs/shap_propagacion_a3_{args.arquitectura}"
                                  f"_s{args.semilla_modelo}_m{args.semilla}{sufijo}.json")

    import shap
    ck = cargar_checkpoint(ruta)
    if ck.get("arquitectura", "convlstm") != args.arquitectura:
        raise SystemExit(f"{ruta} es {ck.get('arquitectura')}, no {args.arquitectura}")
    modelo = construir_modelo_propagacion(args.arquitectura, input_channels=ck["n_channels"],
                                          hidden_dims=ck["hidden_dims"])
    modelo.load_state_dict(ck["model_state_dict"])
    modelo.eval()
    canales = list(ck["canales"])
    datos_c = list(ck.get("canales_datos", canales))
    print(f"Modelo: {ruta.name} · {ck['n_channels']} canales · hidden {ck['hidden_dims']}")

    stats = json.loads((config.PROCESSED_DIR / "spread_stats.json").read_text())
    media, desv = tensores_de_normalizacion(stats, rasgos=canales[:-1])
    hacer = lambda s: MuestrasSpread(DATOS / s, media, desv, canales=datos_c,
                                     canales_modelo=canales)
    tr, te = hacer("train"), hacer("test")
    rng_f = np.random.default_rng(42)
    fondo = torch.stack([tr[int(i)][0] for i in
                         sorted(rng_f.choice(len(tr), min(args.fondo, len(tr)), replace=False))])
    rng = np.random.default_rng(args.semilla)
    sel = sorted(rng.choice(len(te), min(args.muestras, len(te)), replace=False))
    i_fuego = datos_c.index("fire_state")
    X = torch.stack([te[int(i)][0] for i in sel])
    Y = torch.stack([te[int(i)][1][0].bool() for i in sel])
    M = torch.stack([te[int(i)][2][0].bool() for i in sel])
    FUEGO = np.stack([(te.items[int(i)][0][-1, i_fuego] > 0).numpy() for i in sel])
    print(f"   fondo {tuple(fondo.shape)} · muestras {tuple(X.shape)} "
          f"· celdas positivas {int((Y & M).sum())}")

    S, D, residuos, escalas, salidas, saltadas = [], [], [], [], [], []
    for k in range(X.shape[0]):
        d_k = distancia_al_fuego(FUEGO[k])
        if args.objetivo == "media":
            env = LogitEnmascarado(modelo, M[k])
        else:
            w = pesos_objetivo(args.objetivo, M[k], d_k)
            if w is None:
                saltadas.append(int(sel[k]))
                continue
            env = LogitPonderado(modelo, w)
        s = shap.GradientExplainer(env, fondo).shap_values(X[k:k + 1], nsamples=args.nsamples)
        s = np.asarray(s[0] if isinstance(s, list) else s)
        if s.ndim == 6 and s.shape[-1] == 1:
            s = s[..., 0]
        S.append(s[0])
        with torch.no_grad():
            base_k = float(env(fondo).mean())
            f_k = float(env(X[k:k + 1]))
        residuos.append(abs((f_k - base_k) - float(s.sum())))
        escalas.append(abs(f_k - base_k))
        salidas.append(f_k)
        D.append(d_k)
        if (k + 1) % 10 == 0:
            print(f"   {k + 1}/{X.shape[0]}", flush=True)
    if saltadas:
        print(f"   {len(saltadas)} incendios sin celdas en algun grupo: no se explican", flush=True)
    S, D = np.stack(S), np.stack(D)
    D[~np.isfinite(D)] = 99

    lb = json.loads((RAIZ / "outputs/baselines_spread_firms_a3.json").read_text())
    salida = {
        "modelo": {"ruta": str(ruta.relative_to(RAIZ)), "sha256": ck.get("sha256", sc.sha256(ruta)),
                   "arquitectura": args.arquitectura, "n_channels": ck["n_channels"],
                   "hidden_dims": list(ck["hidden_dims"]), "auprc_val": float(ck["auprc_val"])},
        "muestreo": {"fondo": int(fondo.shape[0]), "explicadas": int(S.shape[0]),
                     "incendios_test": [int(i) for i in sel if int(i) not in saltadas],
                     "saltadas_sin_celdas_en_un_grupo": saltadas,
                     "celdas_positivas": int((Y & M).sum()),
                     "explicador": "shap.GradientExplainer", "nsamples": int(args.nsamples),
                     "semilla": int(args.semilla),
                     "objetivo": {
                         "media": "logit medio sobre las celdas evaluables",
                         "frente": f"logit medio de las celdas evaluables a 0 < d <= {CERCA} del fuego de hoy",
                         "contraste": f"logit medio a 0 < d <= {CERCA} menos logit medio a d >= {LEJOS}",
                     }[args.objetivo],
                     "salida_media_explicada": float(np.mean(salidas)),
                     "preprocesado": "MuestrasSpread con las estadisticas del entrenador"},
        "aditividad": {
            "residuo_medio_absoluto": float(np.mean(residuos)),
            "escala_media": float(np.mean(escalas)),
            "residuo_relativo": float(np.mean(residuos) / np.mean(escalas)) if np.mean(escalas) else None,
        },
        "red": {
            "por_canal": sc.ranking(canales, sc.por_canal(S)),
            "por_instante": {f"t{t - 2}": float(v) for t, v in enumerate(sc.por_instante(S))},
            "por_distancia_al_fuego": sc.por_distancia(S, D, max_d=8),
        },
        "xgboost_rico_top15_ganancia": lb.get("xgboost_rico", {}).get("importancias_top15", {}),
    }
    sc.escribir(out, salida)
    print("\n  canales mas atribuidos:")
    for k, v in list(salida["red"]["por_canal"].items())[:10]:
        print(f"     {k:34s} {v:.4f}")
    print(f"  por instante: { {k: round(v, 4) for k, v in salida['red']['por_instante'].items()} }")
    fr = salida["red"]["por_distancia_al_fuego"]["concentracion_hasta_radio"]
    print(f"  concentracion junto al fuego (radio 0, 1, 2): "
          f"{[round(fr[r], 2) for r in (0, 1, 2) if r in fr]}")
    print(f"  residuo relativo de aditividad: {salida['aditividad']['residuo_relativo']:.3f}")


if __name__ == "__main__":
    main()
