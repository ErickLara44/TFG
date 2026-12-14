#!/usr/bin/env python3
"""¿Usa la red de propagacion la POSICION del fuego de hoy, o solo el centro de la ventana?

Las ventanas de spread_firms_a3 estan centradas en el incendio, asi que una red
podria concentrar la probabilidad en el centro sin mirar `fire_state`. El SHAP
no lo distingue: el fondo (otros incendios) tambien tiene el fuego en el centro.
Esta prueba es causal y se hace sobre los 327 incendios de test:

  original     la entrada tal cual.
  sin_fuego    fire_state = 0 en los tres dias.
  sin_fuego_ni_lst  ademas LST a su media de train: la LST del dia ve la celda
               que arde, asi que es la otra via por la que la red puede saber
               donde esta el fuego.
  desplazado   fire_state movido S celdas en diagonal (los incendios pares hacia
               abajo-derecha y los impares hacia arriba-izquierda), con relleno de
               ceros. El resto de canales no se toca.

Medidas, todas sobre las celdas evaluables:
  - AUPRC agrupada contra la etiqueta real en cada condicion.
  - seguimiento: desplazamiento del centro de masas de la probabilidad
    (desplazado - original), proyectado en la direccion del desplazamiento y
    dividido por S. 1 = la prediccion se mueve con el fuego; 0 = no se mueve.
  - distancia del centroide del fuego de hoy al centro de la ventana.

    .venv/bin/python scripts/exploracion/ablacion_fuego_propagacion.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "scripts"))

from src import config  # noqa: E402
from src.models.prop import construir_modelo_propagacion  # noqa: E402
from src.models.spread_checkpoint import cargar_checkpoint  # noqa: E402
from train_spread import MuestrasSpread, tensores_de_normalizacion  # noqa: E402

DATOS = Path("/Volumes/Erick /fireeye/data/patches/spread_firms_a3")
OUT = RAIZ / "outputs/ablacion_fuego_propagacion.json"
S = 6
SEMILLAS = (42, 1, 2, 3)


def desplazar(x, d):
    """Mueve el ultimo canal (fire_state) d = (dy, dx) celdas, con ceros."""
    x = x.clone()
    f = x[:, :, -1]
    g = torch.zeros_like(f)
    dy, dx = d
    H, W = f.shape[-2:]
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    g[..., yd, xd] = f[..., ys, xs]
    x[:, :, -1] = g
    return x


def centroide(p):
    H, W = p.shape[-2:]
    yy, xx = np.mgrid[0:H, 0:W]
    s = p.sum(axis=(-2, -1))
    return np.stack([(p * yy).sum(axis=(-2, -1)) / s, (p * xx).sum(axis=(-2, -1)) / s], -1)


@torch.no_grad()
def predecir(modelo, X, lote=32):
    out = [torch.sigmoid(modelo(X[i:i + lote])["spread_probability"][:, 0]) for i in range(0, len(X), lote)]
    return torch.cat(out).numpy()


def main():
    stats = json.loads((config.PROCESSED_DIR / "spread_stats.json").read_text())
    res = {"desplazamiento_celdas": S, "modelos": {}}
    datos = {}
    for arq in ("convlstm", "cnn"):
        for s in SEMILLAS:
            ruta = RAIZ / f"models/spread_a3/spread_firms_a3_{arq}_s{s}.pth"
            if not ruta.exists():
                continue
            ck = cargar_checkpoint(ruta)
            canales = list(ck["canales"])
            assert canales[-1] == "fire_state", canales[-1]
            clave = tuple(canales)
            if clave not in datos:
                media, desv = tensores_de_normalizacion(stats, rasgos=canales[:-1])
                te = MuestrasSpread(DATOS / "test", media, desv,
                                    canales=list(ck.get("canales_datos", canales)), canales_modelo=canales)
                X = torch.stack([te[i][0] for i in range(len(te))])
                Y = torch.stack([te[i][1][0] for i in range(len(te))]).numpy().astype(bool)
                M = torch.stack([te[i][2][0] for i in range(len(te))]).numpy().astype(bool)
                dirs = np.array([(S, S) if i % 2 == 0 else (-S, -S) for i in range(len(X))])
                Xd = torch.cat([desplazar(X[i:i + 1], tuple(dirs[i])) for i in range(len(X))])
                X0 = X.clone()
                X0[:, :, -1] = 0
                # sin fuego NI LST: la LST del dia ve la celda que arde (caliente).
                # LST normalizado a 0 = su media de train.
                X0L = X0.clone()
                X0L[:, :, canales.index("LST")] = 0
                fuego = X[:, -1, -1].numpy() > 0
                hay = fuego.any(axis=(1, 2))
                c = centroide(fuego[hay].astype(float))
                H = fuego.shape[-1]
                datos[clave] = dict(X=X, Xd=Xd, X0=X0, X0L=X0L, Y=Y, M=M, dirs=dirs)
                yy, xx = np.mgrid[0:H, 0:H]
                centro = -np.hypot(yy - (H - 1) / 2, xx - (H - 1) / 2)
                res["linea_base_cercania_al_centro_auprc"] = float(
                    average_precision_score(Y[M], np.broadcast_to(centro, Y.shape)[M]))
                res["fuego_respecto_al_centro"] = {
                    "incendios": int(len(X)), "con_fuego_en_t0": int(hay.sum()),
                    "distancia_media_centroide_al_centro": float(
                        np.linalg.norm(c - (H - 1) / 2, axis=1).mean()),
                    "lado_ventana": int(H)}
            d = datos[clave]
            modelo = construir_modelo_propagacion(arq, input_channels=ck["n_channels"],
                                                  hidden_dims=ck["hidden_dims"])
            modelo.load_state_dict(ck["model_state_dict"])
            modelo.eval()
            P = {k: predecir(modelo, d[x]) for k, x in (("original", "X"), ("sin_fuego", "X0"),
                                                         ("sin_fuego_ni_lst", "X0L"),
                                                         ("desplazado", "Xd"))}
            Y, M = d["Y"], d["M"]
            auprc = {k: float(average_precision_score(Y[M], p[M])) for k, p in P.items()}
            # seguimiento: centro de masas sobre las celdas evaluables
            co = centroide(P["original"] * M)
            cd = centroide(P["desplazado"] * M)
            u = d["dirs"] / np.linalg.norm(d["dirs"], axis=1, keepdims=True)
            seg = ((cd - co) * u).sum(axis=1) / (S * np.sqrt(2))
            seg = seg[np.isfinite(seg)]
            r = {"auprc_val_checkpoint": float(ck.get("auprc_val", np.nan)), "auprc_test": auprc,
                 "seguimiento_medio": float(seg.mean()),
                 "seguimiento_mediana": float(np.median(seg)),
                 "probabilidad_media": {k: float(p[M].mean()) for k, p in P.items()}}
            res["modelos"][f"{arq}_s{s}"] = r
            print(f"  {arq}_s{s}: AUPRC orig {auprc['original']:.4f}  sin fuego {auprc['sin_fuego']:.4f}  "
                  f"sin fuego ni LST {auprc['sin_fuego_ni_lst']:.4f}  "
                  f"desplazado {auprc['desplazado']:.4f}  seguimiento {r['seguimiento_medio']:.2f} "
                  f"(mediana {r['seguimiento_mediana']:.2f})", flush=True)
    print(f"  fuego respecto al centro: {res['fuego_respecto_al_centro']}")
    print(f"  linea base 'cercania al centro de la ventana': AUPRC {res['linea_base_cercania_al_centro_auprc']:.4f}")
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"✓ {OUT}\nFIN", flush=True)


if __name__ == "__main__":
    main()
