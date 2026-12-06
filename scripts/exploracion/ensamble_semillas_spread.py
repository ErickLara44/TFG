#!/usr/bin/env python3
"""Promedio de semillas en propagacion A3, elegido en VALIDACION.

Regla fijada ANTES de correr:
  - Una semilla entra si su AUPRC de validacion (el del checkpoint) pasa de 0,05.
    Deja fuera a la CNN s2, que se quedo en 0,011 (al nivel del azar), y a nadie mas.
  - Candidatos: ConvLSTM (4 semillas), CNN (las que entran), ConvLSTM + CNN, y
    ConvLSTM + CNN + LSTM. Promedio simple de probabilidades.
  - Se elige el de mayor AUPRC agrupado de validacion. Umbral: F1 maximo en
    validacion, aplicado en test.
  - Se dan las cifras de test de todos los candidatos, marcando el elegido.

Los datos se leen una sola vez por split y pasan por los 12 modelos a la vez: el
disco externo esta ocupado con la ConvLSTM de ignicion.

    nice -n 15 .venv/bin/python scripts/exploracion/ensamble_semillas_spread.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "scripts"))

from src import config  # noqa: E402
from src.models.prop import construir_modelo_propagacion  # noqa: E402
from src.models.spread_baselines import auprc_agrupado  # noqa: E402
from src.models.spread_checkpoint import cargar_checkpoint  # noqa: E402
from src.train import elegir_umbral  # noqa: E402
from evaluate_spread import comprobar_rasgos  # noqa: E402
from train_spread import MuestrasSpread, tensores_de_normalizacion  # noqa: E402

DATOS = Path("/Volumes/Erick /fireeye/data/patches/spread_firms_a3")
CK = RAIZ / "models/spread_a3"
CACHE = CK / "preds"
OUT = RAIZ / "outputs/ensamble_semillas_spread_a3.json"
ARQS, SEMS = ("convlstm", "cnn", "lstm"), (42, 1, 2, 3)
MINIMO_VAL = 0.05


def predecir_split(split, cks, disp):
    """Probabilidades de los 12 modelos sobre un split, leyendo cada muestra una vez.

    La LSTM normaliza ademas los rasgos del frente con sus propias estadisticas,
    asi que va en un segundo grupo con su propio DataLoader.
    """
    stats = json.loads((config.PROCESSED_DIR / "spread_stats.json").read_text())
    grupos = {}
    for n, ck in cks.items():
        clave = (tuple(ck["canales"]), tuple(ck.get("canales_datos", ck["canales"])),
                 ck.get("arquitectura") == "lstm")
        grupos.setdefault(clave, []).append(n)
    P, Y, M = {}, None, None
    for (_, _, es_lstm), nombres in grupos.items():
        ck0 = cks[nombres[0]]
        media, desv = tensores_de_normalizacion(stats, rasgos=ck0["canales"][:-1])
        datos = MuestrasSpread(DATOS / split, media, desv,
                               canales=ck0.get("canales_datos", ck0["canales"]),
                               rasgos_frente=comprobar_rasgos(ck0),
                               canales_modelo=ck0["canales"])
        if es_lstm:
            for n in nombres[1:]:
                r = comprobar_rasgos(cks[n])
                if not (torch.equal(r[0], comprobar_rasgos(ck0)[0])
                        and torch.equal(r[1], comprobar_rasgos(ck0)[1])):
                    raise SystemExit(f"{n}: rasgos del frente normalizados distinto que {nombres[0]}")
        modelos = {}
        for n in nombres:
            ck = cks[n]
            m = construir_modelo_propagacion(ck.get("arquitectura", "convlstm"),
                                             input_channels=ck["n_channels"],
                                             hidden_dims=ck["hidden_dims"]).to(disp)
            m.load_state_dict(ck["model_state_dict"]); m.eval()
            modelos[n] = m
        p = {n: [] for n in nombres}; ys, ms = [], []
        with torch.no_grad():
            for x, y, mk in DataLoader(datos, batch_size=16, shuffle=False):
                x = x.to(disp)
                for n, m in modelos.items():
                    p[n].append(torch.sigmoid(m(x)["spread_probability"].cpu())[:, 0].numpy())
                ys.append(y[:, 0].numpy().astype(bool)); ms.append(mk[:, 0].numpy().astype(bool))
        y_g, m_g = np.concatenate(ys), np.concatenate(ms)
        if Y is None:
            Y, M = y_g, m_g
        elif not (np.array_equal(Y, y_g) and np.array_equal(M, m_g)):
            raise SystemExit("las etiquetas o mascaras cambian entre grupos de modelos")
        P.update({n: np.concatenate(v).astype(np.float32) for n, v in p.items()})
    return P, Y, M


def metricas(P, Y, M, umbral):
    y, p = Y[M], P[M]
    pred = p >= umbral
    tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
    return {"auprc": auprc_agrupado(list(Y), list(P), list(M)), "umbral": float(umbral),
            "iou": tp / (tp + fp + fn) if tp + fp + fn else float("nan"),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0}


def main():
    disp = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cks = {f"{a}_s{s}": cargar_checkpoint(CK / f"spread_firms_a3_{a}_s{s}.pth")
           for a in ARQS for s in SEMS}
    if any(ck.get("tta") for ck in cks.values()):
        raise SystemExit("algun checkpoint declara tta=True")
    CACHE.mkdir(parents=True, exist_ok=True)
    pred = {}
    for split in ("val", "test"):
        f = CACHE / f"preds_{split}.npz"
        if f.exists():
            z = np.load(f)
            pred[split] = ({k[2:]: z[k] for k in z.files if k.startswith("p_")}, z["y"], z["m"])
        else:
            P, Y, M = predecir_split(split, cks, disp)
            np.savez_compressed(f, y=Y, m=M, **{f"p_{n}": v for n, v in P.items()})
            pred[split] = (P, Y, M)
        print(f"{split}: {len(pred[split][1])} muestras", flush=True)

    # Comprobacion: cada modelo solo reproduce su AUPRC de test publicado.
    Pt, Yt, Mt = pred["test"]
    comprobacion = {}
    for n in cks:
        a = auprc_agrupado(list(Yt), list(Pt[n]), list(Mt))
        pub = json.loads((RAIZ / f"outputs/resultados_spread_firms_a3_{n}.json").read_text())["auprc"]
        comprobacion[n] = {"auprc_test": a, "publicado": pub, "dif": abs(a - pub)}
        print(f"   {n}: test {a:.4f} (publicado {pub:.4f})", flush=True)
    if max(c["dif"] for c in comprobacion.values()) > 1e-4:
        raise SystemExit("la inferencia no reproduce lo publicado: no se combina nada")

    entra = {n: float(ck["auprc_val"]) > MINIMO_VAL for n, ck in cks.items()}
    sel = lambda *arqs: [n for n in cks if n.rsplit("_s", 1)[0] in arqs and entra[n]]
    candidatos = {
        "convlstm": sel("convlstm"),
        "cnn": sel("cnn"),
        "convlstm+cnn": sel("convlstm", "cnn"),
        "convlstm+cnn+lstm": sel("convlstm", "cnn", "lstm"),
    }
    Pv, Yv, Mv = pred["val"]
    res = {"regla": __doc__.split("\n\n")[1], "comprobacion": comprobacion,
           "excluidos": [n for n, e in entra.items() if not e], "candidatos": {}}
    for nombre, miembros in candidatos.items():
        pv = np.mean([Pv[n] for n in miembros], axis=0)
        pt = np.mean([Pt[n] for n in miembros], axis=0)
        umbral, _ = elegir_umbral(Yv[Mv].astype(int), pv[Mv])
        res["candidatos"][nombre] = {"miembros": miembros,
                                     "auprc_val": auprc_agrupado(list(Yv), list(pv), list(Mv)),
                                     "test": metricas(pt, Yt, Mt, umbral)}
    elegido = max(res["candidatos"], key=lambda k: res["candidatos"][k]["auprc_val"])
    res["elegido_por_val"] = elegido
    OUT.write_text(json.dumps(res, indent=2))
    for k, c in res["candidatos"].items():
        print(f"{'*' if k == elegido else ' '} {k:20s} val {c['auprc_val']:.4f}  "
              f"test {c['test']['auprc']:.4f}  IoU {c['test']['iou']:.4f}  ({len(c['miembros'])} modelos)")
    print(f"\n{OUT}")


if __name__ == "__main__":
    main()
