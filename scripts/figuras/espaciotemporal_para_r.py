#!/usr/bin/env python3
"""Escribe outputs/espaciotemporal.json: los datos de las figuras t1, t2 y t3 de graficas.R.

  t1  igniciones de 2012-2024 por mes y cuadro de 25 km
  t2  igniciones por decena del anyo y latitud (diagrama de Hovmoller), y las de prueba que
      detecta la combinacion elegida, por mes y latitud
  t3  los seis incendios de prueba con mas celdas nuevas: probabilidad de la ConvLSTM
      (media de sus cuatro semillas) y celdas que ardieron al dia siguiente

La cache de ignicion no guarda la celda de cada muestra: se recupera casando sus variables
estaticas con las del cubo, como en scripts/exploracion/fallos_ignicion.py. El dia sale de
sus dos columnas de calendario, y en prueba se contrasta con la fecha guardada.

Uso (models/ solo esta en el arbol principal):
    .venv/bin/python scripts/figuras/espaciotemporal_para_r.py --modelos models
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
from src.features import IGNITION_CHANNELS as CANALES  # noqa: E402

C = len(CANALES)
CLAVES = ["elevation_mean", "slope_mean", "dist_to_roads_mean", "dist_to_railways_mean", "dist_to_waterways_mean"]
CUADRO = 25         # km
SEMILLAS = (42, 1, 2, 3)
N_INCENDIOS = 6
NORTE = (3, 6, 12, 16)      # Asturias, Cantabria, Galicia y Pais Vasco, como en fallos_ignicion.py
TEMPORADAS = {"febrero_abril": (2, 3, 4), "julio_octubre": (7, 8, 9, 10)}    # los dos maximos de t1
B, SEMILLA = 2000, 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelos", type=Path, default=RAIZ / "models")
    a = ap.parse_args()
    cache = np.load(a.modelos / "negv3/cache_baselines_ignicion_v3.npz")

    with xr.open_dataset(RAIZ / "data/datacube_static.nc") as s:
        esp = s["is_spain"].values > 0.5
        est = np.stack([np.log1p(np.clip(s[k].values[esp], 0, None)) if k.startswith("dist") else s[k].values[esp]
                        for k in CLAVES], 1).astype(np.float64)
        xs, ys = s["x"].values / 1e3, s["y"].values / 1e3
        norte = np.isin(np.nan_to_num(s["AutonomousCommunities"].values[esp]).astype(int), NORTE)
    fy, fx = np.where(esp)
    escala = est.std(0)
    arbol = cKDTree(est / escala)
    lat_tierra = Transformer.from_crs(3035, 4326, always_xy=True).transform(1e3 * xs[fx], 1e3 * ys[fy])[1]

    def sitio_y_dia(X):
        """Indice de la celda de tierra y dia del anyo de la ignicion (el siguiente al ultimo de la entrada)."""
        ult = X[:, 2 * C:3 * C]
        d, i = arbol.query(ult[:, [CANALES.index(k) for k in CLAVES]].astype(np.float64) / escala, k=2)
        if (d[:, 0] > 1e-4).any() or (d[:, 1] < 1e-4).any():
            raise SystemExit("algun parche no casa con una unica celda")
        ang = np.arctan2(ult[:, CANALES.index("day_of_year_sin")], ult[:, CANALES.index("day_of_year_cos")])
        dia = np.round((ang % (2 * np.pi)) / (2 * np.pi) * 365.25).astype(int)
        return i[:, 0], dia % 366 + 1

    celdas, dias = [], []
    for parte in ("train", "val", "test"):
        i, d = sitio_y_dia(cache[f"{parte}_X"][cache[f"{parte}_y"] > 0.5])
        celdas.append(i), dias.append(d)
    y = cache["test_y"] > 0.5
    fecha = pd.to_datetime([pd.Timestamp.fromordinal(int(f)) for f in
                            np.load(a.modelos / "negv3/preds/meta_test.npz")["fecha"][y] + 1])
    desfase = np.abs(dias[2] - fecha.dayofyear.values)
    desfase = np.minimum(desfase, 366 - desfase).max()
    if desfase > 1:
        raise SystemExit(f"el dia recuperado difiere de la fecha guardada en hasta {desfase} dias")

    i, dia = np.concatenate(celdas), np.concatenate(dias)
    mes = pd.to_datetime(2019 * 1000 + np.minimum(dia, 365), format="%Y%j").month.values
    x, yy, lat = xs[fx[i]], ys[fy[i]], lat_tierra[i]

    # t1: cuadros de 25 km
    cx, cy = (np.floor(v / CUADRO) * CUADRO + CUADRO / 2 for v in (x, yy))
    t1 = pd.DataFrame({"mes": mes, "x": cx, "y": cy}).value_counts().rename("n").reset_index().sort_values(["mes", "x", "y"])

    # t2: latitud en bandas de medio grado, por 1000 km2 de tierra; las Baleares y la peninsula juntas
    bordes = np.arange(36, 44.01, 0.5)
    area = np.histogram(lat_tierra, bordes)[0] / 1000
    decena = np.minimum((dia - 1) // 10, 35)
    dens = [[float(((decena == k) & (lat >= b) & (lat < b + 0.5)).sum() / q) for k in range(36)] for b, q in zip(bordes, area)]
    pub = json.loads((RAIZ / "outputs/ensamble_ignicion_v3.json").read_text())["candidatos"]["xgb+convlstm+cnn"]["test"]
    avisa = np.load(a.modelos / "negv3/preds/ensamble_xgb+convlstm+cnn.npz")["test"][y] >= pub["umbral"]
    if avisa.sum() != pub["tp"]:
        raise SystemExit("la combinacion no reproduce sus aciertos publicados")
    lat_p, mes_p = lat_tierra[celdas[2]], fecha.month.values
    det = []
    for g in range(36, 44):
        for m in range(1, 13):
            q = (np.floor(lat_p) == g) & (mes_p == m)
            det.append({"lat": g, "mes": m, "igniciones": int(q.sum()), "detectadas": int((q & avisa).sum())})

    # Las dos temporadas: parte de las igniciones en el norte, y deteccion en el norte y en el resto
    temporadas = {n: {"igniciones": int(np.isin(mes, ms).sum()), "fraccion_norte": float(norte[i][np.isin(mes, ms)].mean())}
                  for n, ms in TEMPORADAS.items()}
    ens = np.load(a.modelos / "negv3/preds/ensamble_xgb+convlstm+cnn.npz")["test"]
    marca, zona = ens >= pub["umbral"], norte[sitio_y_dia(cache["test_X"])[0]]
    ord_ = np.load(a.modelos / "negv3/preds/meta_test.npz")["fecha"] + 1
    mes_t = np.array([pd.Timestamp.fromordinal(int(f)).month for f in ord_])
    _, u = np.unique(ord_, return_inverse=True)
    U = u.max() + 1
    W = np.random.default_rng(SEMILLA).multinomial(U, np.full(U, 1 / U), B)     # dias remuestreados, los mismos para todo

    def tasa(q):
        r = W @ np.bincount(u, marca & q, U) / (W @ np.bincount(u, q, U))
        return float(marca[q].mean()), r

    for nz, z in (("norte", zona), ("resto", ~zona)):
        reparto = {}
        for n, ms in TEMPORADAS.items():
            q = z & np.isin(mes_t, ms)
            (d, rd), (f, rf) = tasa(q & y), tasa(q & ~y)
            reparto[n] = rd
            temporadas[n][nz] = {"igniciones": int((q & y).sum()), "negativos": int((q & ~y).sum()),
                                 "deteccion": {"valor": d, "ic95": np.percentile(rd, [2.5, 97.5]).tolist()},
                                 "falsos_positivos": {"valor": f, "ic95": np.percentile(rf, [2.5, 97.5]).tolist()},
                                 "auroc": float(roc_auc_score(y[q], ens[q]))}
        dif = reparto["julio_octubre"] - reparto["febrero_abril"]
        temporadas[f"diferencia_deteccion_{nz}"] = {
            "valor": temporadas["julio_octubre"][nz]["deteccion"]["valor"] - temporadas["febrero_abril"][nz]["deteccion"]["valor"],
            "ic95": np.percentile(dif, [2.5, 97.5]).tolist()}

    # t3: los incendios con mas celdas nuevas
    z = np.load(a.modelos / "spread_a3/preds/preds_test.npz")
    nuevas, mascara = z["y"] & z["m"], z["m"]
    p = np.mean([z[f"p_convlstm_s{s}"] for s in SEMILLAS], 0)
    auprc = average_precision_score(nuevas[mascara], p[mascara])
    publicado = json.loads((RAIZ / "outputs/remuestreo_pareado.json").read_text())["propagacion"]["incendio"]["modelos"]["convlstm"]["auprc"]["valor"]
    if abs(auprc - publicado) > 5e-4:
        raise SystemExit(f"la media de semillas da {auprc:.4f} y lo publicado es {publicado:.4f}")
    cuenta = nuevas.sum((1, 2))
    incendios = [{"muestra": int(k), "nuevas": int(cuenta[k]), "p": np.round(p[k], 4).tolist(),
                  "arde": nuevas[k].astype(int).tolist(), "evaluada": mascara[k].astype(int).tolist()}
                 for k in np.argsort(-cuenta, kind="stable")[:N_INCENDIOS]]

    salida = RAIZ / "outputs/espaciotemporal.json"
    salida.write_text(json.dumps({
        "igniciones": int(len(i)), "igniciones_prueba": int(y.sum()), "cuadro_km": CUADRO,
        "mes_cuadro": {k: [round(float(v), 1) if k in "xy" else int(v) for v in t1[k]] for k in t1},
        "latitudes": bordes[:-1].tolist(), "decena_latitud_por_1000_km2": [[round(v, 3) for v in f] for f in dens],
        "deteccion_mes_latitud": det, "temporadas": temporadas, "incendios_prueba": int(len(cuenta)), "celdas_nuevas_prueba": int(cuenta.sum()),
        "auprc_convlstm": float(auprc), "incendios": incendios}, separators=(",", ":")) + "\n")
    print(f"{len(i)} igniciones; por mes {np.bincount(mes, minlength=13)[1:].tolist()}; AUPRC {auprc:.4f}; {salida.stat().st_size / 1024:.0f} KB")
    print(json.dumps(temporadas, indent=1))
    k = np.argsort(-cuenta, kind="stable")[:N_INCENDIOS]
    print("prob. en las celdas nuevas de los seis:", [round(float(np.mean(t(p[k][nuevas[k]]))), 3) for t in (lambda v: v > 0.4, lambda v: v < 0.01)])
    d = pd.DataFrame(det)
    print((100 * d.pivot(index="lat", columns="mes", values="detectadas") / d.pivot(index="lat", columns="mes", values="igniciones").where(lambda t: t >= 10)).round(0).iloc[::-1].to_string())
    print(d.pivot(index="lat", columns="mes", values="igniciones").iloc[::-1].to_string())


if __name__ == "__main__":
    main()
