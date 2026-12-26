#!/usr/bin/env python3
"""Evaluacion en test del modelo de propagacion.

El umbral se LEE del checkpoint. No se busca aqui: reajustarlo sobre el propio
conjunto que se reporta es el defecto que la Task 5 de ignicion cerro, y el que
hacia que el F1 de 0,8863 de la v1 midiera lo bien que se mueve un umbral.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.models.prop import construir_modelo_propagacion
from src.models.spread_baselines import auprc_agrupado
from src.models.spread_checkpoint import cargar_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_spread import (MuestrasSpread, predecir_con_tta,
                          tensores_de_normalizacion)


def comprobar_rasgos(ck):
    """(media5, desv5) de los rasgos del frente si el checkpoint los necesita.

    Una LSTM sin ellos no se puede evaluar: normalizar con otras estadisticas
    daria scores sin sentido y sin error. Las demas arquitecturas devuelven None.
    """
    if ck.get("arquitectura") != "lstm":
        return None
    if "rasgos_media" not in ck or "rasgos_desv" not in ck:
        raise SystemExit("el checkpoint es de la LSTM y no trae rasgos_media / "
                         "rasgos_desv: no se pueden normalizar los rasgos del frente")
    return (torch.tensor(ck["rasgos_media"], dtype=torch.float32),
            torch.tensor(ck["rasgos_desv"], dtype=torch.float32))


def comprobar_tta_lstm(ck, pedido: bool):
    """La LSTM no admite --tta: el TTA diedrico no transforma sus 5 rasgos del frente."""
    if pedido and ck.get("arquitectura") == "lstm":
        raise SystemExit(
            "--tta no existe con un checkpoint lstm: el TTA diedrico rota las "
            "entradas sin recalcular los 5 rasgos del frente, que quedarian "
            "desalineados sin avisar"
        )


def comprobar_tta(ck, pedido: bool) -> bool:
    """El preprocesado con el que se evalua tiene que ser el que congelo el umbral."""
    # .get en ambas: los checkpoints minimos del contrato TTA no traen canales
    # y deben seguir viendo sus propios errores ("no declara" / "congelo").
    if pedido and ck.get("canales_datos", ck.get("canales")) != ck.get("canales"):
        raise SystemExit(
            "--tta no existe con un checkpoint con canales excluidos: el TTA "
            "diedrico rota el lote ya seleccionado con indices de los canales "
            "completos y rotaria los canales equivocados sin avisar")
    if "tta" not in ck:
        if pedido:
            raise RuntimeError(
                "se pide --tta pero el checkpoint no declara la clave `tta`: es "
                "anterior al contrato, y su umbral se congelo SIN promediar las "
                "ocho vistas. Evaluarlo con TTA aplicaria ese umbral a otra "
                "distribucion de scores."
            )
        return False
    if ck["tta"] != pedido:
        raise RuntimeError(
            f"el checkpoint declara tta={ck['tta']} y se esta evaluando con "
            f"tta={pedido}. El umbral se congelo con un preprocesado y se "
            f"estaria aplicando a otro."
        )
    return bool(pedido)




def cargar_baselines(ruta):
    """Lineas base del MISMO conjunto que se evalua; si faltan, no se inventan."""
    ruta = Path(ruta)
    if not ruta.exists():
        raise SystemExit(f"faltan las lineas base: {ruta}")
    return json.loads(ruta.read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=str(Path("models") / "spread_effis_v1.pth"))
    ap.add_argument("--datos", default=str(config.PROCESSED_DIR / "patches" / "spread_effis"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=str(config.OUTPUTS_DIR / "resultados_spread_v2.json"))
    ap.add_argument("--baselines", default=str(config.OUTPUTS_DIR / "baselines_spread.json"),
                    help="JSON de lineas base del mismo conjunto que --datos")
    ap.add_argument("--tta", action="store_true",
                    help="promedia las ocho transformaciones diedricas en inferencia")
    args = ap.parse_args()

    ck = cargar_checkpoint(args.checkpoint)
    comprobar_tta_lstm(ck, args.tta)
    tta = comprobar_tta(ck, args.tta)
    umbral = ck["umbral"]
    print(f"📄 {args.checkpoint}")
    print(f"   canales {ck['n_channels']} | hidden {ck['hidden_dims']} | "
          f"umbral {umbral:.5f} (leido, no recalculado)")

    stats = json.loads((config.PROCESSED_DIR / "spread_stats.json").read_text())
    # Los canales y la normalizacion salen del checkpoint, no del dataset por
    # defecto (v2): el entregado tiene 24 canales y evaluarlo con 30 fallaba.
    rasgos_frente = comprobar_rasgos(ck)
    # `canales_datos` solo existe si se excluyeron canales (H7): los ficheros y el
    # espejo ven los de los datos, el modelo y la normalizacion solo `canales`.
    # Los checkpoints anteriores no la traen y se evaluan como siempre.
    media, desv = tensores_de_normalizacion(stats, rasgos=ck["canales"][:-1])
    datos = MuestrasSpread(Path(args.datos) / args.split, media, desv,
                           canales=ck.get("canales_datos", ck["canales"]),
                           rasgos_frente=rasgos_frente, canales_modelo=ck["canales"])
    cargador = DataLoader(datos, batch_size=16, shuffle=False)

    disp = torch.device("cuda" if torch.cuda.is_available() else
                        "mps" if torch.backends.mps.is_available() else "cpu")
    modelo = construir_modelo_propagacion(ck.get("arquitectura", "convlstm"),
                                          input_channels=ck["n_channels"],
                                          hidden_dims=ck["hidden_dims"]).to(disp)
    modelo.load_state_dict(ck["model_state_dict"])
    modelo.eval()

    Y, P, M = [], [], []
    with torch.no_grad():
        for x, y, m in cargador:
            if tta:
                p_lote = predecir_con_tta(modelo, x, disp)[:, 0].numpy()
            else:
                logit = modelo(x.to(disp))["spread_probability"].cpu()
                p_lote = torch.sigmoid(logit)[:, 0].numpy()
            Y.append(y[:, 0].numpy().astype(bool))
            P.append(p_lote)
            M.append(m[:, 0].numpy().astype(bool))
    Y = np.concatenate(Y); P = np.concatenate(P); M = np.concatenate(M)

    auprc = auprc_agrupado(list(Y), list(P), list(M))
    yv, pv = Y[M], P[M]
    pred = pv >= umbral
    tp = int((pred & yv).sum()); fp = int((pred & ~yv).sum())
    fn = int((~pred & yv).sum()); tn = int((~pred & ~yv).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else float("nan")

    etiqueta = f"{ck.get('arquitectura', 'convlstm')} (este modelo)"
    linea = cargar_baselines(args.baselines)
    res = {
        "checkpoint": args.checkpoint, "sha256": ck.get("sha256"), "split": args.split,
        "umbral_leido_del_checkpoint": umbral, "tta": tta,
        "celdas_evaluables": int(M.sum()), "positivas": int(yv.sum()),
        "prevalencia": float(yv.mean()),
        "auprc": auprc, "precision": prec, "recall": rec, "f1": f1, "iou": iou,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "lineas_base": {k: linea[k][args.split] for k in
                        ("quemar_lo_detectado", "dilatacion_calibrada", "logistica_por_pixel")},
    }
    Path(args.out).write_text(json.dumps(res, indent=2))

    print(f"\n{'':28s}{'AUPRC':>10s}")
    print(f"{'quemar lo detectado':28s}{res['lineas_base']['quemar_lo_detectado']:10.5f}")
    print(f"{'dilatacion calibrada':28s}{res['lineas_base']['dilatacion_calibrada']:10.5f}")
    print(f"{'logistica por pixel':28s}{res['lineas_base']['logistica_por_pixel']:10.5f}")
    print(f"{etiqueta:28s}{auprc:10.5f}")
    print(f"\nal umbral {umbral:.5f}: precision {prec:.4f}  recall {rec:.4f}  "
          f"F1 {f1:.4f}  IoU {iou:.4f}")
    print(f"  TP {tp} | FP {fp} | FN {fn} | TN {tn}")
    print(f"\n✅ {args.out}")


if __name__ == "__main__":
    main()
