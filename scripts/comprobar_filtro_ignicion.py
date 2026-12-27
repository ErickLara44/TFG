#!/usr/bin/env python3
"""Que se pierde con el filtro fisico de ignicion y que contesta el modelo fuera de el.

El conjunto de ignicion solo tiene celdas-dia con FWI >= 1, SWI_001 <= 80 y
RH_min <= 90 el dia objetivo, tanto en positivos como en negativos. Este script
responde a dos preguntas sobre test (2023-2024):

  1. Cuantas igniciones reales descarta el filtro, y por que regla.
  2. Que nota ponen los modelos de la memoria a las celdas-dia descartadas.

Reglas fijadas antes de mirar ningun resultado:

  - Misma definicion de ignicion y de dominio que el generador (fuego FIRMS
    nuevo, sin fuego a 2 celdas el dia anterior, en Espanya, dias objetivo del 2
    al ultimo de cada mes). Lo unico que cambia es el filtro.
  - Fuera del filtro se puntuan TODAS las igniciones descartadas y N negativos
    por mes sorteados al azar entre todas las celdas-dia descartadas sin fuego.
    Cada negativo pesa lo que representa: negativos de su mes / sorteados.
  - Umbrales: los elegidos en validacion que ya estan publicados.
  - El modelo "acierta fuera" si su tasa de falsos positivos fuera es menor que
    dentro. Es lo que la memoria da por hecho al decir que son negativos faciles
    y que la tasa publicada es una cota superior.
  - Se cuenta lo que salga.

Cada mes se comprueba contra lo publicado (igniciones, tamanyo del dominio y
entradas y notas de los primeros parches) y se guarda en --salida; si se corta, el mismo
comando sigue por donde iba.

    python scripts/comprobar_filtro_ignicion.py --salida DIR --cache_cubo DIR
"""
import argparse
import calendar
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
import xgboost as xgb
from scipy.ndimage import binary_dilation
from sklearn.metrics import roc_auc_score

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "scripts"))

from baselines_ignicion import N_CANALES, VISTAS, vector_completo  # noqa: E402
from precompute_data import BUFFER_DIAS, variables_necesarias  # noqa: E402
from src import config  # noqa: E402
from src.cubo_cache import CuboPorVentanas  # noqa: E402
from src.data.data_ignition_improved import (IgnitionDataset,  # noqa: E402
                                             build_channel_stats_arrays)
from src.data.preprocessing import compute_derived_features  # noqa: E402
from src.features import IGNITION_CHANNELS, IGNITION_FEATURES  # noqa: E402, F401
from src.train import cargar_checkpoint, cargar_stats  # noqa: E402

REGLAS = IgnitionDataset.PHYSICS_RULES
RADIO = IgnitionDataset.RADIO_FUEGO_ACTIVO
ESTADOS = ("cumple", "no cumple", "sin dato")
N_CODIGOS = len(ESTADOS) ** len(REGLAS)
MESES = [f"{a}-{m:02d}" for a in (2023, 2024) for m in range(1, 13)]
DATOS = RAIZ / "colab/datos/modelos_v3"
PESOS = {"convlstm_s42": "ignition_convlstm_v2_negv3.pth",
         "convlstm_s1": "ignition_convlstm_v2_negv3_s1.pth",
         "cnn": "ignition_cnn_v2_negv3.pth"}
MIEMBROS = ("xgboost", *PESOS)
MODELOS = ("ensamble", "xgboost", "convlstm", "cnn")
CONTROL, IGNICION, NEGATIVO = 0, 1, 2
N_CONTROL, TOLERANCIA = 40, 5e-3
# Redondeo admitido en las entradas: el mismo que en comprobar_parches.py.
TOLERANCIA_ENTRADAS = 1e-5
LOTE = 32
REMUESTRAS, SEMILLA = 1000, 0


# --- 1. el filtro, celda a celda ----------------------------------------------
def codigos(ds, d):
    """Que hace cada regla en cada celda el dia objetivo `d`, en base 3: 0 cumple,
    1 no cumple, 2 sin dato. El codigo 0 es lo que deja pasar el generador."""
    cod = np.zeros((ds.sizes["y"], ds.sizes["x"]), np.uint8)
    for i, (var, op, u) in enumerate(REGLAS):
        a = ds[var].values[d]
        pasa = (a >= u) if op == "ge" else (a <= u)
        cod += np.where(np.isnan(a), 2, np.where(pasa, 0, 1)).astype(np.uint8) * 3 ** i
    return cod


def estado(codigo, i):
    """Estado (0, 1, 2) de la regla `i` en un codigo o array de codigos."""
    return np.asarray(codigo) // 3 ** i % 3


def describir(codigo):
    return {v: ESTADOS[int(estado(codigo, i))] for i, (v, *_) in enumerate(REGLAS)}


def recorrer_mes(ds, indices, espanya, n_negativos, rng):
    """Cuenta el dominio y las igniciones por codigo, y saca las muestras de fuera.

    `indices` son los dias t del mes; el objetivo es t + 1, y el ultimo dia no
    tiene objetivo dentro del trozo, igual que en el generador.
    """
    dominio = np.zeros(N_CODIGOS, np.int64)
    igniciones = np.zeros(N_CODIGOS, np.int64)
    filas, descartados = [], []
    ancho, lado = ds.sizes["x"], np.ones((2 * RADIO + 1,) * 2, bool)
    fuego = ds["is_fire_firms"].values > 0
    for t in indices:
        if t + 1 >= ds.sizes["time"]:
            continue
        cod = codigos(ds, t + 1)
        base = espanya & ~binary_dilation(fuego[t], lado)
        nuevo = base & fuego[t + 1]
        dominio += np.bincount(cod[base], minlength=N_CODIGOS)
        igniciones += np.bincount(cod[nuevo], minlength=N_CODIGOS)
        for y, x in zip(*np.nonzero(nuevo & (cod > 0))):
            filas.append((t, int(y), int(x), 1, int(cod[y, x])))
        celdas = np.flatnonzero(base & ~fuego[t + 1] & (cod > 0)).astype(np.int32)
        descartados.append((t, celdas, cod.ravel()[celdas]))
    # Un sorteo simple sobre todas las celdas-dia descartadas del mes.
    fin = np.cumsum([len(c) for _, c, _ in descartados])
    n = min(n_negativos, int(fin[-1]))
    for k in np.sort(rng.choice(fin[-1], size=n, replace=False)):
        j = int(np.searchsorted(fin, k, side="right"))
        t, celdas, cods = descartados[j]
        i = int(k - (fin[j - 1] if j else 0))
        filas.append((t, *divmod(int(celdas[i]), ancho), 0, int(cods[i])))
    return {"dominio": dominio, "igniciones": igniciones, "negativos_fuera": int(fin[-1]),
            "muestras": pd.DataFrame(filas, columns=["t", "y", "x", "label", "codigo"])}


# --- 2. los modelos de la memoria ---------------------------------------------
class Modelos:
    """Los cuatro miembros del ensamble elegido, sobre parches en unidades crudas."""

    def __init__(self, dispositivo):
        self.dev = torch.device(dispositivo)
        self.redes = {k: cargar_checkpoint(DATOS / f, self.dev)[0] for k, f in PESOS.items()}
        self.arboles = xgb.Booster(model_file=str(DATOS / "xgboost_parche_ajustado_v3.ubj"))
        s = build_channel_stats_arrays(IGNITION_FEATURES, cargar_stats())
        self.media, self.desv = (s[k].view(1, 1, -1, 1, 1).to(self.dev) for k in ("mean", "std"))

    def puntuar(self, x):
        """x: (B, T, C, 64, 64) tal como la da IgnitionDataset, ya sin NaN."""
        X = np.stack([vector_completo(p)[VISTAS["parche"]] for p in x])
        r = {"xgboost": self.arboles.predict(xgb.DMatrix(X))}
        z = (x.to(self.dev) - self.media) / self.desv
        with torch.no_grad():
            for k, red in self.redes.items():
                r[k] = torch.sigmoid(red(z)["ignition"]).cpu().numpy().ravel()
        return r


def juntar(d):
    """Notas de los cuatro modelos de la memoria a partir de las de los miembros."""
    c = (d["convlstm_s42"] + d["convlstm_s1"]) / 2
    return {"ensamble": (d["xgboost"] + c + d["cnn"]) / 3, "xgboost": d["xgboost"],
            "convlstm": c, "cnn": d["cnn"]}


def umbrales():
    """Elegidos en validacion y ya publicados."""
    ens = json.loads((RAIZ / "outputs/ensamble_ignicion_v3.json").read_text())["candidatos"]
    cnn = torch.load(DATOS / PESOS["cnn"], map_location="cpu", weights_only=False)["umbral"]
    return {"ensamble": ens["xgb+convlstm+cnn"]["test"]["umbral"],
            "xgboost": ens["xgb"]["test"]["umbral"],
            "convlstm": ens["convlstm"]["test"]["umbral"], "cnn": float(cnn)}


def a_mes(fechas):
    return [date.fromordinal(int(o)).strftime("%Y-%m") for o in fechas]


def predicciones_publicadas():
    with np.load(DATOS / "predicciones_test_v3.npz") as z:
        d = pd.DataFrame({k: z[k] for k in z.files})
    d["mes"] = a_mes(d["fecha_t"])
    return d


def entradas_publicadas():
    """{mes: (40, 444)}: lo que vio XGBoost en los primeros parches de cada mes."""
    with np.load(DATOS / "entradas_control_v3.npz") as z:
        X, fila = z["X"], z["fila"]
    mes = predicciones_publicadas()["mes"].to_numpy()[fila]
    return {m: X[mes == m] for m in MESES}


def nombre_columna(j):
    """Nombre de una columna de `vector_completo`."""
    que, resto = divmod(int(j), 3 * N_CANALES)
    t, c = divmod(resto, N_CANALES)
    return f"{('centro', 'media', 'maximo', 'desviacion')[que]} de {IGNITION_CHANNELS[c]}, dia {t - 2}"


def comprobar_control(mes, X, notas, publicado, ref, arboles):
    """Los primeros parches del mes tienen que ser los de la memoria.

    Se exige a las entradas y a las redes, no a la nota de XGBoost: va a
    escalones, y el ultimo decimal de una media, que cambia con el procesador,
    puede moverla varias centesimas. Para XGBoost basta con que las entradas
    sean las mismas y que el modelo de la nota publicada con las de la memoria.
    """
    n = len(X)
    pub = {k: publicado[k].to_numpy()[:n] for k in MIEMBROS}
    # Relativa al valor, con suelo 1, como en comprobar_parches.py.
    dif = np.abs(X.astype(np.float64) - ref[:n]) / np.maximum(np.abs(ref[:n]), 1)
    malas = ~(dif <= TOLERANCIA_ENTRADAS)            # tambien si es NaN
    if malas.any():
        orden = np.argsort(-np.where(np.isnan(dif), np.inf, dif), axis=None)[:min(8, malas.sum())]
        lista = "; ".join(f"parche {i}, {nombre_columna(j)}: {X[i, j]:.7g} y en la memoria "
                          f"{ref[i, j]:.7g}" for i, j in zip(*np.unravel_index(orden, dif.shape)))
        raise SystemExit(f"{mes}: hay datos distintos de los de la memoria en "
                         f"{malas.any(axis=1).sum()} de {n} parches. {lista}")
    redes = {k: float(np.abs(notas[k][:n] - pub[k]).max()) for k in PESOS}
    k = max(redes, key=redes.get)
    if not redes[k] <= TOLERANCIA:
        raise SystemExit(f"{mes}: {k} no reproduce las notas de la memoria ({redes[k]:.4f}).")
    modelo = float(np.abs(arboles.predict(xgb.DMatrix(ref[:n])) - pub["xgboost"]).max())
    if not modelo <= 1e-5:
        raise SystemExit(f"{mes}: XGBoost no da las notas de la memoria con sus mismas "
                         f"entradas ({modelo:.4f}).")
    salto = np.abs(notas["xgboost"][:n] - pub["xgboost"])
    i, j = np.unravel_index(dif.argmax(), dif.shape)
    print(f"   control: {n} parches iguales salvo redondeo (hasta {dif[i, j]:.0e}, "
          f"{nombre_columna(j)}). Redes: {redes[k]:.0e}. XGBoost cambia de rama en "
          f"{(salto > 1e-4).sum()} (hasta {salto.max():.4f}).")


# --- 3. un mes -----------------------------------------------------------------
def procesar_mes(mes, lector, modelos, n_negativos, salida, publicado, dominio_publicado=None,
                 entradas=None):
    anyo, m = map(int, mes.split("-"))
    ini = pd.Timestamp(anyo, m, 1)
    fin = pd.Timestamp(anyo, m, calendar.monthrange(anyo, m)[1])
    with xr.open_dataset(lector.ruta_cubo) as meta:
        variables = variables_necesarias(meta) + ["is_fire_firms"]
    ds = lector.trozo(dict.fromkeys(variables),
                      str((ini - pd.Timedelta(days=BUFFER_DIAS)).date()), str(fin.date()))
    ds = compute_derived_features(ds, lst_units="K")
    dias = pd.to_datetime(ds.time.values)
    indices = [i for i, d in enumerate(dias) if ini <= d <= fin]
    espanya = ds["is_spain"].values > 0.5

    r = recorrer_mes(ds, indices, espanya, n_negativos, np.random.default_rng([SEMILLA, anyo, m]))
    # El mismo dataset que genero los parches: sirve de control y da los parches.
    d = IgnitionDataset(ds, [{"time_index": i} for i in indices], spatial_mask=espanya,
                        samples_per_epoch=0, max_fires_per_day=None)
    etiquetas = np.array([s["label"] for s in d.samples])
    fechas = np.array([dias[s["time_index"]].toordinal() for s in d.samples])
    if publicado is not None and not (
            np.array_equal(etiquetas, publicado["y"]) and np.array_equal(fechas, publicado["fecha_t"])
            and r["igniciones"][0] == publicado["y"].sum()
            and dominio_publicado in (None, r["dominio"][0])):
        raise SystemExit(f"{mes}: no reproduce el conjunto de la memoria "
                         f"({r['igniciones'][0]} igniciones y {r['dominio'][0]} celdas-dia dentro "
                         f"del filtro; publicado {publicado['y'].sum()} y {dominio_publicado}).")
    fuera = r["muestras"]
    d.samples = d.samples[:N_CONTROL] + [
        {"time_index": f.t, "y": f.y, "x": f.x, "label": float(f.label)}
        for f in fuera.itertuples()]
    n_control = len(d) - len(fuera)
    notas, control = {k: [] for k in MIEMBROS}, []
    for i in range(0, len(d), LOTE):
        x = torch.stack([d[j][0] for j in range(i, min(i + LOTE, len(d)))])
        control += [vector_completo(p)[VISTAS["parche"]] for p in x[:max(0, n_control - i)]]
        for k, v in modelos.puntuar(x).items():
            notas[k].append(v)
    notas = {k: np.concatenate(v) for k, v in notas.items()}
    if publicado is not None:
        comprobar_control(mes, np.stack(control), notas, publicado, entradas, modelos.arboles)
    t = np.array([s["time_index"] for s in d.samples])
    tmp = Path(f"{salida}.tmp.npz")
    np.savez_compressed(
        tmp, dominio=r["dominio"], igniciones=r["igniciones"], negativos_fuera=r["negativos_fuera"],
        grupo=np.r_[np.full(n_control, CONTROL), np.where(fuera.label == 1, IGNICION, NEGATIVO)],
        codigo=np.r_[np.zeros(n_control, int), fuera.codigo],
        fecha_t=np.array([dias[i].toordinal() for i in t]),
        fila=np.array([s["y"] for s in d.samples]), columna=np.array([s["x"] for s in d.samples]),
        **{v: np.array([ds[v].values[i + 1, s["y"], s["x"]] for i, s in zip(t, d.samples)])
           for v, *_ in REGLAS}, **notas)
    os.replace(tmp, salida)
    return r


# --- 4. resumen ----------------------------------------------------------------
def conteo(h):
    """Reparto de un histograma por codigo entre dentro y fuera, y por regla."""
    h, cod = np.asarray(h), np.arange(N_CODIGOS)
    solo = lambda i: sum(h[s * 3 ** i] for s in (1, 2))
    return {"total": int(h.sum()), "descartadas": int(h[1:].sum()),
            "porcentaje": float(100 * h[1:].sum() / h.sum()) if h.sum() else 0.0,
            "por_regla": {v: {"no_cumple": int(h[estado(cod, i) == 1].sum()),
                              "sin_dato": int(h[estado(cod, i) == 2].sum()),
                              "solo_esta_regla": int(solo(i))}
                          for i, (v, *_) in enumerate(REGLAS)}}


def pesos(d, n_mes):
    """1 cada ignicion; cada negativo, los negativos reales de su mes / sorteados."""
    neg = d["y"] == 0
    w = d["mes"].map(n_mes) / d["mes"].map(d[neg].groupby("mes").size())
    return np.where(neg, w, 1.0)


def _tasa(p, u, w, donde):
    donde = np.asarray(donde)
    return float(np.average(np.asarray(p)[donde] >= u, weights=w[donde])) if w[donde].sum() else None


def comparar(dentro, fuera, n_dentro, n_fuera, umbral):
    """Falsos positivos y aciertos a un lado y a otro del filtro, con pesos reales."""
    wd, wf = pesos(dentro, n_dentro), pesos(fuera, n_fuera)
    neg = fuera["y"] == 0
    return {"umbral": umbral,
            "fpr_dentro": _tasa(dentro["p"], umbral, wd, dentro["y"] == 0),
            "fpr_fuera": _tasa(fuera["p"], umbral, wf, neg),
            "recall_dentro": _tasa(dentro["p"], umbral, wd, dentro["y"] == 1),
            "recall_descartadas": _tasa(fuera["p"], umbral, wf, ~neg),
            "auroc_dentro": float(roc_auc_score(dentro["y"], dentro["p"], sample_weight=wd)),
            "auroc_fuera": (float(roc_auc_score(fuera["y"], fuera["p"], sample_weight=wf))
                            if fuera["y"].nunique() == 2 else None),
            "fpr_fuera_por_regla": {v: _tasa(fuera["p"], umbral, wf,
                                             neg & (estado(fuera["codigo"], i) == 1))
                                    for i, (v, *_) in enumerate(REGLAS)}}


def captura(y, p, w, q):
    """Fraccion de igniciones en el q de celdas-dia con mas nota."""
    o = np.argsort(-p, kind="mergesort")
    k = int(np.searchsorted(np.cumsum(w[o]) / w.sum(), q, side="right"))
    return float(y[o][:k].sum() / y.sum())


def _intervalo(valores):
    v = [x for x in valores if x is not None]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def resumir(carpeta):
    z = {}
    for mes in MESES:
        with np.load(Path(carpeta) / f"{mes}.npz") as f:
            z[mes] = {k: f[k] for k in f.files}
    dom, ig = (np.sum([d[k] for d in z.values()], axis=0) for k in ("dominio", "igniciones"))
    pub = predicciones_publicadas()
    n_dentro = {m: int(d["dominio"][0] - d["igniciones"][0]) for m, d in z.items()}
    n_fuera = {m: int(d["negativos_fuera"]) for m, d in z.items()}
    filas = []
    for m, d in z.items():
        s = d["grupo"] != CONTROL
        filas.append(pd.DataFrame({"mes": m, "fecha_t": d["fecha_t"][s],
                                   "y": (d["grupo"][s] == IGNICION).astype(int),
                                   "codigo": d["codigo"][s], **{k: d[k][s] for k in MIEMBROS}}))
    fuera = pd.concat(filas, ignore_index=True)
    dentro = pub.assign(y=pub["y"].astype(int))
    nd, nf = juntar(dentro), juntar(fuera)
    u = umbrales()

    y = np.r_[dentro["y"], fuera["y"]]
    es_fuera = np.r_[np.zeros(len(dentro), bool), np.ones(len(fuera), bool)]
    w = np.r_[pesos(dentro, n_dentro), pesos(fuera, n_fuera)]
    res = {"igniciones": conteo(ig), "celdas_dia": conteo(dom),
           "combinaciones": {str(describir(c)): {"igniciones": int(ig[c]), "celdas_dia": int(dom[c])}
                             for c in range(N_CODIGOS) if ig[c] or dom[c]},
           "por_mes": {m: {"igniciones": int(d["igniciones"].sum()),
                           "descartadas": int(d["igniciones"][1:].sum()),
                           "celdas_dia_fuera_pct": float(100 * d["dominio"][1:].sum()
                                                         / d["dominio"].sum())}
                       for m, d in z.items()},
           "negativos_puntuados_fuera": int((fuera["y"] == 0).sum()), "modelos": {}}
    for k in MODELOS:
        r = comparar(dentro.assign(p=nd[k]), fuera.assign(p=nf[k]), n_dentro, n_fuera, u[k])
        p = np.r_[nd[k], nf[k]]
        r["nota_mediana"] = {
            "negativos_dentro": float(np.median(nd[k][dentro["y"] == 0])),
            "negativos_fuera": float(np.median(nf[k][fuera["y"] == 0])),
            "igniciones_dentro": float(np.median(nd[k][dentro["y"] == 1])),
            "igniciones_descartadas": (float(np.median(nf[k][fuera["y"] == 1]))
                                       if fuera["y"].any() else None)}
        for q in (0.01, 0.05, 0.10):
            r[f"captura_top_{int(100 * q)}pct"] = {
                "solo_dentro": captura(y[~es_fuera], p[~es_fuera], w[~es_fuera], q),
                "todo_el_territorio": captura(y, p, w, q),
                "todo_con_fuera_al_final": captura(y, np.where(es_fuera, -1.0, p), w, q)}
        res["modelos"][k] = r

    # Intervalos por remuestreo de dias: los fuegos de un mismo dia van juntos.
    rng = np.random.default_rng(SEMILLA)
    dia = np.r_[dentro["fecha_t"], fuera["fecha_t"]]
    unicos, inv = np.unique(dia, return_inverse=True)
    ac = {k: {"fpr_dentro": [], "fpr_fuera": [], "fpr_diferencia": [], "recall_descartadas": [],
              "captura_1pct_todo": []} for k in MODELOS}
    pct = []
    notas = {k: np.r_[nd[k], nf[k]] for k in MODELOS}
    for _ in range(REMUESTRAS):
        v = np.bincount(rng.integers(0, len(unicos), len(unicos)), minlength=len(unicos))[inv]
        wv = w * v
        pct.append(100 * v[es_fuera & (y == 1)].sum() / max(1, v[y == 1].sum()))
        for k, p in notas.items():
            a, b = (_tasa(p, u[k], wv, (y == 0) & s) for s in (~es_fuera, es_fuera))
            ac[k]["fpr_dentro"].append(a)
            ac[k]["fpr_fuera"].append(b)
            ac[k]["fpr_diferencia"].append(b - a)
            ac[k]["recall_descartadas"].append(_tasa(p, u[k], wv, (y == 1) & es_fuera))
            s = v > 0
            ac[k]["captura_1pct_todo"].append(captura(y[s] * v[s], p[s], wv[s], 0.01))
    res["igniciones"]["porcentaje_ic95"] = _intervalo(pct)
    for k in MODELOS:
        res["modelos"][k]["ic95"] = {m: _intervalo(x) for m, x in ac[k].items()
                                     if any(e is not None for e in x)}
    return res


def imprimir(r):
    pc = lambda x: "  -  " if x is None else f"{100 * x:5.1f} %"
    i, c = r["igniciones"], r["celdas_dia"]
    print(f"\n1. IGNICIONES 2023-2024: {i['total']}. El filtro descarta {i['descartadas']} "
          f"({i['porcentaje']:.1f} %, IC95 {i['porcentaje_ic95'][0]:.1f}-{i['porcentaje_ic95'][1]:.1f}).")
    print(f"   Celdas-dia sin fuego cerca: {c['total']:,}. Descarta el {c['porcentaje']:.1f} %.")
    for v, d in i["por_regla"].items():
        print(f"   {v:8s} no cumple {d['no_cumple']:5d}   sin dato {d['sin_dato']:5d}   "
              f"solo por esta regla {d['solo_esta_regla']:5d}")
    print("   Por mes (descartadas/total): " + "  ".join(
        f"{m} {d['descartadas']}/{d['igniciones']}" for m, d in r["por_mes"].items()))
    print(f"\n2. NOTAS FUERA DEL FILTRO ({r['negativos_puntuados_fuera']} negativos sorteados)")
    print(f"   {'':10s}{'falsos positivos':>22s}{'fuegos detectados':>24s}{'captura del 1 %':>28s}")
    print(f"   {'':10s}{'dentro':>11s}{'fuera':>11s}{'dentro':>12s}{'descart.':>12s}"
          f"{'dentro':>10s}{'todo':>9s}{'fuera al final':>16s}")
    for k, d in r["modelos"].items():
        q = d["captura_top_1pct"]
        print(f"   {k:10s}{pc(d['fpr_dentro']):>11s}{pc(d['fpr_fuera']):>11s}"
              f"{pc(d['recall_dentro']):>12s}{pc(d['recall_descartadas']):>12s}"
              f"{pc(q['solo_dentro']):>10s}{pc(q['todo_el_territorio']):>9s}"
              f"{pc(q['todo_con_fuera_al_final']):>16s}")
    for k, d in r["modelos"].items():
        lo, hi = d["ic95"]["fpr_diferencia"]
        que = "acierta fuera" if hi < 0 else "falla mas fuera" if lo > 0 else "sin diferencia clara"
        print(f"   {k}: fuera menos dentro, IC95 {100 * lo:+.1f} a {100 * hi:+.1f} puntos: {que}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--salida", required=True, help="carpeta con un .npz por mes (Drive)")
    ap.add_argument("--cache_cubo", help="carpeta local, hasta unos 50 GB")
    ap.add_argument("--trabajadores", type=int, default=1)
    ap.add_argument("--negativos", type=int, default=400, help="por mes")
    ap.add_argument("--solo_resumen", action="store_true")
    args = ap.parse_args()
    carpeta = Path(args.salida)
    carpeta.mkdir(parents=True, exist_ok=True)
    faltan = [m for m in MESES if not (carpeta / f"{m}.npz").exists()]
    if faltan and not args.solo_resumen:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Faltan {len(faltan)} de {len(MESES)} meses. Modelos en {dev}.", flush=True)
        modelos, pub, entradas = Modelos(dev), predicciones_publicadas(), entradas_publicadas()
        dominio = json.loads((RAIZ / "outputs/prevalencia_real_ignicion.json").read_text()
                             )["por_mes"]["test"]
        lector = CuboPorVentanas(config.DATACUBE_PATH, config.PROCESSED_DIR / "is_fire_firms.nc",
                                 args.cache_cubo, args.trabajadores)
        for mes in faltan:
            t0 = time.time()
            print(f"\n=== {mes}", flush=True)
            r = procesar_mes(mes, lector, modelos, args.negativos, carpeta / f"{mes}.npz",
                             pub[pub["mes"] == mes].reset_index(drop=True),
                             dominio[mes]["dominio"], entradas[mes])
            print(f"   {mes}: {r['igniciones'].sum()} igniciones, {r['igniciones'][1:].sum()} fuera "
                  f"del filtro. {(time.time() - t0) / 60:.1f} min", flush=True)
    res = resumir(carpeta)
    (carpeta / "filtro_ignicion.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    imprimir(res)
    print(f"\nGuardado en {carpeta / 'filtro_ignicion.json'}")


if __name__ == "__main__":
    main()
