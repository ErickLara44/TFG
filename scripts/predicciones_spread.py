#!/usr/bin/env python3
"""Cache de predicciones y metadatos de la propagacion, para el diagnostico.

El diagnostico de la ConvLSTM necesita, por checkpoint y split, la probabilidad
de cada celda de cada muestra, y por muestra unos metadatos (fuego por dia,
viento y FWI en t0, anyo). Inferir una sola vez y guardarlo evita releer el disco
externo, que se desconecta bajo carga, en cada analisis.

La inferencia es la de `evaluate_spread.main` sin TTA: sale el mismo AUPRC, y asi
la cache se puede auditar contra el evaluador. Un checkpoint con `tta=True`
congelo su umbral con otro preprocesado, y se rechaza en vez de predecir distinto.

Salida (en --salida): `meta_{split}.npz` una vez por split y
`preds_{NOMBRE}_{split}.npz` por modelo. Es reanudable: lo que ya existe se salta
salvo con --sobrescribir.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.models.prop import construir_modelo_propagacion
from src.models.spread_baselines import auprc_agrupado
from src.models.spread_checkpoint import cargar_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_spread import comprobar_rasgos
from train_spread import MuestrasSpread, tensores_de_normalizacion

SPLITS = ("val", "test", "train")


def _ficheros(dir_split):
    """Mismo orden que MuestrasSpread: de ahi sale la correspondencia con las preds."""
    return sorted(Path(dir_split).glob("fuego_*.pt"))


def metadatos_de_split(dir_split) -> dict:
    """Metadatos por muestra leidos de los .pt crudos (x sin normalizar)."""
    cargas = [torch.load(f, weights_only=False) for f in _ficheros(dir_split)]
    if not cargas:
        raise RuntimeError(f"no hay muestras en {dir_split}")
    fire_id = np.array([int(d["fire_id"]) for d in cargas], dtype=np.int64)

    # Una fila por celda del incendio, todas con el mismo anyo: se colapsa por id.
    ev = pd.read_parquet(config.PROCESSED_DIR / "effis_fire_events.parquet",
                         columns=["fire_id", "year"])
    anyo_de = ev.drop_duplicates("fire_id").set_index("fire_id")["year"]
    faltan = sorted(set(fire_id.tolist()) - set(anyo_de.index.tolist()))
    if faltan:
        raise ValueError(f"fire_id sin anyo en effis_fire_events.parquet: {faltan[:10]}"
                         f"{' ...' if len(faltan) > 10 else ''}")

    c = cargas[0]["canales"]
    fs, iu, iv, iw = (c.index(n) for n in ("fire_state", "wind_u", "wind_v", "FWI"))
    n = len(cargas)
    fuego = np.zeros((n, 3, 32, 32), bool)
    u = np.zeros((n, 32, 32), np.float32); v = np.zeros_like(u)
    fwi = np.full(n, np.nan, np.float32); viento = np.full(n, np.nan, np.float32)
    for i, d in enumerate(cargas):
        x = d["x"]
        fuego[i] = (x[:, fs] > 0).numpy()
        u[i], v[i] = x[-1, iu].numpy(), x[-1, iv].numpy()
        arde = fuego[i, -1]
        if arde.any():
            fwi[i] = x[-1, iw].numpy()[arde].mean()
            viento[i] = np.hypot(u[i], v[i])[arde].mean()
    return {
        "fire_id": fire_id,
        "t_idx": np.array([int(d["t_idx"]) for d in cargas], dtype=np.int64),
        "rellenadas": np.array([int(d["rellenadas"]) for d in cargas], dtype=np.int64),
        "y": np.stack([d["y"][0].numpy() > 0 for d in cargas]),
        "m": np.stack([d["mascara"][0].numpy() > 0 for d in cargas]),
        "fuego": fuego, "u_t0": u, "v_t0": v, "fwi_t0": fwi, "viento_t0": viento,
        "anyo": anyo_de.loc[fire_id].to_numpy().astype(np.int64),
    }


def predecir(ruta_ck, dir_split):
    """(fire_id, P, Y, M, ck) de un checkpoint sobre un split, como evaluate_spread."""
    ck = cargar_checkpoint(ruta_ck)
    if ck.get("tta"):
        raise RuntimeError(f"{ruta_ck} declara tta=True: la cache se hace sin TTA y su "
                           f"umbral se congelo con otro preprocesado")
    stats = json.loads((config.PROCESSED_DIR / "spread_stats.json").read_text())
    rasgos_frente = comprobar_rasgos(ck)
    media, desv = tensores_de_normalizacion(stats, rasgos=ck["canales"][:-1])
    # Como en evaluate_spread: los datos ven `canales_datos` (H7), el modelo `canales`.
    datos = MuestrasSpread(dir_split, media, desv,
                           canales=ck.get("canales_datos", ck["canales"]),
                           rasgos_frente=rasgos_frente, canales_modelo=ck["canales"])
    cargador = DataLoader(datos, batch_size=16, shuffle=False)
    disp = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    modelo = construir_modelo_propagacion(ck.get("arquitectura", "convlstm"),
                                          input_channels=ck["n_channels"],
                                          hidden_dims=ck["hidden_dims"]).to(disp)
    modelo.load_state_dict(ck["model_state_dict"])
    modelo.eval()
    Y, P, M = [], [], []
    with torch.no_grad():
        for x, y, m in cargador:
            logit = modelo(x.to(disp))["spread_probability"].cpu()
            P.append(torch.sigmoid(logit)[:, 0].numpy())
            Y.append(y[:, 0].numpy().astype(bool))
            M.append(m[:, 0].numpy().astype(bool))
    fire_id = np.array([int(torch.load(f, weights_only=False)["fire_id"])
                        for f in _ficheros(dir_split)], dtype=np.int64)
    return (fire_id, np.concatenate(P).astype(np.float32),
            np.concatenate(Y), np.concatenate(M), ck)


def _guardar(ruta, **kw):
    # a un temporal y renombrar: una caida del disco no deja un .npz a medias
    tmp = Path(str(ruta) + ".tmp.npz")
    np.savez_compressed(tmp, **kw)
    tmp.replace(ruta)


def _entrada_json(z, ruta):
    return {"auprc": float(z["auprc"]), "auprc_val_checkpoint": float(z["auprc_val_checkpoint"]),
            "umbral": float(z["umbral"]), "ruta": str(ruta)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modelo", action="append", required=True, metavar="NOMBRE=RUTA")
    ap.add_argument("--split", nargs="+", required=True, choices=SPLITS)
    ap.add_argument("--datos", default=str(config.PROCESSED_DIR / "patches" / "spread_effis"))
    ap.add_argument("--salida", default=str(config.PROCESSED_DIR / "diagnostico_spread"))
    ap.add_argument("--sobrescribir", action="store_true")
    args = ap.parse_args()

    modelos = []
    for s in args.modelo:
        nombre, sep, ruta = s.partition("=")
        if not sep or not nombre or not ruta:
            raise SystemExit(f"--modelo espera NOMBRE=RUTA, no {s!r}")
        modelos.append((nombre, ruta))
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    resumen = {}

    for split in args.split:
        dir_split = Path(args.datos) / split
        f_meta = salida / f"meta_{split}.npz"
        if f_meta.exists() and not args.sobrescribir:
            print(f"salta {f_meta} (ya existe)")
        else:
            _guardar(f_meta, **metadatos_de_split(dir_split))
            print(f"escrito {f_meta}")
        meta = np.load(f_meta)

        for nombre, ruta in modelos:
            f = salida / f"preds_{nombre}_{split}.npz"
            if f.exists() and not args.sobrescribir:
                print(f"salta {f} (ya existe)")
            else:
                fire_id, P, Y, M, ck = predecir(ruta, dir_split)
                if not np.array_equal(fire_id, meta["fire_id"]):
                    raise RuntimeError(f"{nombre}/{split}: fire_id de las preds distinto "
                                       f"del de {f_meta.name}")
                if not (np.array_equal(Y, meta["y"]) and np.array_equal(M, meta["m"])):
                    raise RuntimeError(f"{nombre}/{split}: y/m del DataLoader distintas "
                                       f"de las de {f_meta.name}")
                auprc = auprc_agrupado(list(Y), list(P), list(M))
                av = ck.get("auprc_val")
                _guardar(f, fire_id=fire_id, p=P, checkpoint=str(ruta),
                         sha256=ck.get("sha256") or "", umbral=ck["umbral"],
                         arquitectura=ck.get("arquitectura", "convlstm"), auprc=auprc,
                         auprc_val_checkpoint=float("nan") if av is None else float(av))
                print(f"escrito {f}")
            resumen.setdefault(nombre, {})[split] = _entrada_json(np.load(f), f)

    for nombre, por_split in resumen.items():
        for split, e in por_split.items():
            print(f"{nombre:14s} {split:5s} auprc {e['auprc']:.7f} "
                  f"(val del checkpoint {e['auprc_val_checkpoint']:.5f}) umbral {e['umbral']:.5f}")
    ruta_json = config.OUTPUTS_DIR / "predicciones_spread_auprc.json"
    previo = json.loads(ruta_json.read_text()) if ruta_json.exists() else {}
    for nombre, por_split in resumen.items():
        previo.setdefault(nombre, {}).update(por_split)
    ruta_json.write_text(json.dumps(previo, indent=2, sort_keys=True))
    print(f"✅ {ruta_json}")


if __name__ == "__main__":
    main()
