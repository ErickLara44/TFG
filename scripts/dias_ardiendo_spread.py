#!/usr/bin/env python
"""Cuantos dias arde cada incendio de las muestras de propagacion.

La etiqueta es la huella final de EFFIS menos lo ya ardido en t0, y EFFIS
asigna toda la huella a la fecha de inicio: la etiqueta no declara horizonte.
Para estratificar el AUPRC en "1 dia" frente a "mas de 1 dia" hace falta el
dato por incendio. Se cruza cada perimetro con `is_fire` diario (d = 0..9).

`is_fire` esta troceado en (781, 115, 149) y comprimido: se lee por bloques
temporales y de cada bloque solo se extraen los (t, y, x) que importan.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

VENTANA = 10
BLOQUE = 781
SPLITS = ("train", "val", "test")
AUDITORIA = {"fraccion_un_dia": 0.735, "mediana": 1, "media": 1.44, "p99": 6, "max": 10}
DEFINICION = ("Dias d=0..9 desde t0 con is_fire>0 en al menos una celda del perimetro "
              "EFFIS; n_dias = cuantos, consecutivos = racha que empieza en d=0.")


def fire_id_desde_nombre(nombre) -> int:
    """Inversa de `nombre_de_fichero` (fuego_%06d.pt): evita abrir los .pt."""
    m = re.fullmatch(r"fuego_(\d+)\.pt", Path(nombre).name)
    if not m:
        raise ValueError(f"nombre de muestra no reconocido: {nombre}")
    return int(m.group(1))


def contar_dias(m: np.ndarray) -> tuple:
    """(n_dias, consecutivos) de una matriz (dias, celdas) bool."""
    dia = m.any(axis=1)
    n = int(dia.sum())
    sin = np.flatnonzero(~dia)
    return n, int(sin[0]) if len(sin) else int(len(dia))


def fue_truncado(n_t: int, t0: int, ventana: int = VENTANA) -> bool:
    """La ventana se sale del eje temporal."""
    return t0 + ventana > n_t


def leer_detecciones(ds, incendios: dict, bloque: int = BLOQUE, ventana: int = VENTANA) -> dict:
    """Matriz (dias, celdas) bool por incendio, leyendo `is_fire` por bloques.

    incendios: fire_id -> (t0, ys, xs). Un incendio puede cruzar la frontera
    entre bloques; cada bloque aporta solo los dias que le tocan y se libera.
    """
    n_t = ds.sizes["time"]
    mats = {f: np.zeros((max(0, min(ventana, n_t - t0)), len(ys)), bool)
            for f, (t0, ys, xs) in incendios.items()}
    for b0 in range(0, n_t, bloque):
        b1 = min(b0 + bloque, n_t)
        tocan = [f for f, (t0, _, _) in incendios.items()
                 if t0 < b1 and t0 + mats[f].shape[0] > b0]
        if not tocan:
            continue
        blo = ds["is_fire"].isel(time=slice(b0, b1)).values
        for f in tocan:
            t0, ys, xs = incendios[f]
            a, z = max(t0, b0), min(t0 + mats[f].shape[0], b1)
            mats[f][a - t0:z - t0] = blo[a - b0:z - b0][:, ys, xs] > 0
        del blo
    return mats


def resumir(n_dias, consecutivos) -> dict:
    n = np.asarray(n_dias)
    c = np.asarray(consecutivos)
    return {"incendios": int(len(n)),
            "fraccion_un_dia": float((n == 1).mean()),
            "fraccion_un_dia_consecutivos": float((c == 1).mean()),
            "mediana": float(np.median(n)), "media": float(n.mean()),
            "p99": float(np.percentile(n, 99)), "max": int(n.max())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--salida", default="outputs/dias_ardiendo_spread.json")
    args = ap.parse_args()

    raiz = config.PROCESSED_DIR / "patches" / "spread_effis"
    split_de = {}
    for s in SPLITS:
        for p in (raiz / s).glob("fuego_*.pt"):
            split_de[fire_id_desde_nombre(p)] = s
    print(f"muestras: {len(split_de)}")

    ev = pd.read_parquet(config.PROCESSED_DIR / "effis_fire_events.parquet",
                         columns=["fire_id", "t_idx", "y_idx", "x_idx"])
    ev = ev[ev.fire_id.isin(split_de)]
    incendios = {int(f): (int(g.t_idx.iloc[0]), g.y_idx.to_numpy(), g.x_idx.to_numpy())
                 for f, g in ev.groupby("fire_id")}
    faltan = set(split_de) - set(incendios)
    if faltan:
        raise SystemExit(f"{len(faltan)} muestras sin perimetro en el parquet")

    ds = xr.open_dataset(config.DATACUBE_PATH)
    n_t = ds.sizes["time"]
    mats = leer_detecciones(ds, incendios)

    por, sin0, trunc = {}, 0, 0
    for f, m in mats.items():
        n, c = contar_dias(m)
        sin0 += int(c == 0)
        trunc += int(fue_truncado(n_t, incendios[f][0]))
        por[str(f)] = {"n_dias": n, "consecutivos": c, "split": split_de[f]}

    resumen = {}
    for s in (*SPLITS, "todos"):
        v = [x for x in por.values() if s == "todos" or x["split"] == s]
        resumen[s] = resumir([x["n_dias"] for x in v], [x["consecutivos"] for x in v])

    out = {"definicion": DEFINICION, "ventana_dias": VENTANA,
           "fuente": f"is_fire de {config.DATACUBE_PATH} x perimetros de effis_fire_events.parquet",
           "por_incendio": por, "resumen": resumen,
           "sin_deteccion_en_t0": sin0, "truncados": trunc, "auditoria": AUDITORIA}
    Path(args.salida).parent.mkdir(parents=True, exist_ok=True)
    Path(args.salida).write_text(json.dumps(out, indent=1))

    print(f"sin deteccion en t0: {sin0} | truncados: {trunc}")
    for s, r in resumen.items():
        print(f"{s:6s} {r}")
    t = resumen["todos"]
    print(f"auditoria: {AUDITORIA}")
    print(f"aqui     : un_dia={t['fraccion_un_dia']:.3f} mediana={t['mediana']} "
          f"media={t['media']:.2f} p99={t['p99']} max={t['max']}")
    if abs(t["fraccion_un_dia"] - AUDITORIA["fraccion_un_dia"]) > 0.10:
        print("AVISO: diferencia > 10 puntos en fraccion_un_dia con la auditoria")


if __name__ == "__main__":
    main()
