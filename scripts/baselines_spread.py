#!/usr/bin/env python3
"""Las lineas base de propagacion, medidas antes de entrenar nada.

  1. Quemar lo detectado  el suelo
  2. Dilatacion calibrada el rival de verdad
  3. Logistica por pixel  las mismas variables, sin estructura espacial
  4. XGBoost 10 rasgos    los MISMOS rasgos que la logistica: aisla la no linealidad
  5. XGBoost rico         100 rasgos, el mejor tiro posible de un modelo tabular

Las dos ultimas se anyadieron el 25/09/2026, despues de que en ignicion CUALQUIER
modelo tabular sobre los mismos parches batiera a la ConvLSTM -- incluido uno que
solo veia 37 variables del pixel central, sin espacio ni tiempo. Si eso se repite
aqui, la arquitectura profunda no se justifica en ninguna de las dos tareas; si no
se repite, el contraste es el resultado: el modelo profundo gana donde el problema
es espacial y pierde donde no lo es.

Todo se mide con AUPRC AGRUPADO sobre las celdas evaluables: las que hoy no
arden y cuyo valor no hemos tenido que rellenar. El umbral se elige en VAL con la
misma `umbral_por_f1` del entrenador, no con una copia parecida, y se reporta en
TEST -- para poder poner estas filas al lado de outputs/resultados_spread_v2.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import xgboost as xgb
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import config
from src.models.spread_baselines import (
    auprc_agrupado,
    calibrar_dilatacion,
    distancia_al_fuego,
    probabilidad_por_distancia,
    rasgos_por_pixel,
)
# Un solo criterio de umbral en todo el proyecto: el del entrenador.
from train_spread import umbral_por_f1

# Los canales vienen con cada muestra (d["canales"]): v1 trae 23 + fire_state y
# v2 trae 29 + fire_state, asi que no hay indices ni listas fijas aqui.
FIRE = "fire_state"


def arbol(peso):
    """Los MISMOS hiperparametros que en baselines_ignicion.py.

    Si se tocan aqui y no alli, la comparacion entre las dos tareas deja de medir
    la tarea y empieza a medir el ajuste de hiperparametros.
    """
    return xgb.XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=peso, eval_metric="aucpr",
                             n_jobs=-1, random_state=42, tree_method="hist")


def bosque():
    """Random Forest con los MISMOS hiperparametros que en baselines_ignicion.py.

    Igual que `arbol()`: la tesis defiende que no se reajustan entre tareas, para
    que la comparacion mida la tarea y no el ajuste. `class_weight="balanced"` es
    el equivalente del scale_pos_weight del XGBoost.
    """
    return RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                  n_jobs=-1, random_state=42)


def aplanar(Y, P, M):
    """Los tres arrays planos que espera `umbral_por_f1`, en el mismo orden."""
    return (np.concatenate([y.ravel() for y in Y]),
            np.concatenate([p.ravel() for p in P]),
            np.concatenate([m.ravel() for m in M]))


def cargar(split: str, base: Path):
    for f in sorted((base / split).glob("fuego_*.pt")):
        d = torch.load(f, weights_only=False)
        x = d["x"].numpy()
        yield (x,
               list(d["canales"]),
               d["y"].numpy()[0].astype(bool),
               d["mascara"].numpy()[0].astype(bool))


def nombres_ricos(canales):
    """Los 100 nombres, en el mismo orden que los construye `rasgos_ricos`."""
    nom = [f"{c}_t{t}" for t in (-2, -1, 0) for c in canales]
    nom += ["distancia", "alineacion_viento", "vecinos_3x3", "vecinos_5x5",
            "vecinos_7x7"]
    nom += [f"{c}_media3x3" for c in canales[:-1]]
    return nom


def rasgos_ricos(x, fuego, canales):
    """El mejor tiro posible de un modelo tabular: 100 rasgos por pixel.

      72  los 24 canales en los 3 instantes, en el propio pixel
       5  la geometria del frente (los mismos que ve la logistica)
      23  media 3x3 de los canales no-fuego hoy

    El punto de esta vista es que nadie pueda decir que se manio al rival: si
    aun asi pierde contra la ConvLSTM, la diferencia es estructura espacial que
    un modelo por pixel no alcanza, no falta de variables.

    Los bordes: las medias de covariables usan `nearest`, porque fuera del
    parche el terreno sigue existiendo; el conteo de vecinos ardiendo usa
    `constant`, porque fuera del parche no consta que arda nada. Rellenar los
    dos igual metria un sesgo de borde en direcciones opuestas.
    """
    t, c, h, w = x.shape
    propio = np.transpose(x, (2, 3, 0, 1)).reshape(h, w, t * c)
    geom = rasgos_por_pixel(x, fuego, canales)[:, :, :5]   # dist, alin, v3, v5, v7
    hoy = x[-1]
    medias = np.stack(
        [ndimage.uniform_filter(hoy[k], size=3, mode="nearest")
         for k in range(c - 1)], axis=-1)   # todos menos fire_state
    return np.concatenate([propio, geom, medias], axis=-1).astype(np.float32)


def sin_inf(a):
    """inf -> NaN. XGBoost rechaza infinitos, pero trata los NaN como ausentes.

    `distancia_al_fuego` devuelve inf en los parches donde hoy no arde nada. La
    logistica descartaba esas filas con isfinite; aqui se conservan y se marcan
    como ausentes, que es mas informativo que tirarlas.
    """
    return np.where(np.isfinite(a), a, np.nan).astype(np.float32)


def recoger(split, base, tasa_neg=None, semilla=42):
    """Lee un split y construye las dos vistas en UNA sola pasada de disco.

    El volumen externo se desconecta (mato una corrida de 11 h), asi que no se
    releen los 2.141 ficheros una vez por modelo.

    `tasa_neg` solo se usa en train: conserva todos los positivos y cada negativo
    con esa probabilidad, para que la matriz rica (2 M celdas x 100) no tenga que
    estar entera en RAM. Es un submuestreo Bernoulli, no un recorte del split:
    val y test se evaluan SIEMPRE sobre todas las celdas evaluables, que es lo
    que hace comparable el AUPRC con el de la ConvLSTM.
    """
    rng = np.random.default_rng(semilla)
    Y, M, D, X, XR, YR = [], [], [], [], [], []
    canales_vistos = None
    for x, canales, y, m in cargar(split, base):
        # Una sola lista de canales por split: nombres_ricos la necesita y
        # mezclar muestras de v1 y v2 daria columnas que no significan lo mismo.
        if canales_vistos is None:
            canales_vistos = canales
        elif canales != canales_vistos:
            raise ValueError(f"el split {split} mezcla listas de canales distintas")
        fuego = x[-1, canales.index(FIRE)] > 0
        Y.append(y); M.append(m)
        D.append(distancia_al_fuego(fuego))
        X.append(rasgos_por_pixel(x, fuego, canales))
        r, yr = rasgos_ricos(x, fuego, canales)[m], y[m]
        if tasa_neg is not None:
            sel = yr | (rng.random(yr.shape[0]) < tasa_neg)
            r, yr = r[sel], yr[sel]
        XR.append(r); YR.append(yr)
    return Y, M, D, X, XR, YR, canales_vistos


def metricas_en_umbral(Y, P, M, umbral):
    """Precision, recall, F1 e IoU sobre las celdas evaluables agrupadas.

    Mismas cuatro cifras que reporta el checkpoint de la ConvLSTM, calculadas
    igual, para que la tabla se pueda leer en una sola direccion.
    """
    y = np.concatenate([yi[mi] for yi, mi in zip(Y, M)])
    p = np.concatenate([pi[mi] for pi, mi in zip(P, M)])
    pred = p >= umbral
    tp = int((pred & y).sum()); fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum()); tn = int((~pred & ~y).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "auprc": float(average_precision_score(y, p)),
        "precision": prec, "recall": rec,
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "umbral": float(umbral),
    }


def mapas(modelo, XR, M):
    """Predice por parche y devuelve mapas (h, w), para reusar auprc_agrupado."""
    P = []
    for r, m in zip(XR, M):
        pm = np.zeros(m.shape, dtype=np.float64)
        if r.shape[0]:
            pm[m] = modelo.predict_proba(sin_inf(r))[:, 1]
        P.append(pm)
    return P


def evaluar_rico(nombre, modelo, xr, yr, datos, canales, res, tasa_neg):
    """Ajusta un modelo sobre la vista rica y lo evalua igual que el resto.

    Un solo camino para XGBoost y Random Forest: si cada uno tuviera su copia, la
    comparacion podria diferir en el umbral o en la mascara sin que se notara. El
    umbral sale de VAL con `umbral_por_f1`; val y test se puntuan completos.
    """
    modelo.fit(sin_inf(xr), yr)
    for s in ("val", "test"):
        Y, M = datos[s][:2]
        P = mapas(modelo, datos[s][4], M)
        if s == "val":
            umbral, f1v = umbral_por_f1(*aplanar(Y, P, M))
            print(f"   umbral {umbral:.5f} (F1 val {f1v:.4f})")
        res.setdefault(nombre, {})[s] = metricas_en_umbral(Y, P, M, umbral)
    res[nombre]["n_variables"] = int(xr.shape[1])
    res[nombre]["n_train"] = int(xr.shape[0])
    res[nombre]["tasa_negativos_train"] = tasa_neg
    imp = sorted(zip(nombres_ricos(canales), modelo.feature_importances_.tolist()),
                 key=lambda kv: -kv[1])[:15]
    res[nombre]["importancias_top15"] = {k: float(v) for k, v in imp}
    print("   rasgos mas usados:")
    for k, v in imp[:8]:
        print(f"      {k:28s} {v:.4f}")


REFERENCIA_EFFIS = config.OUTPUTS_DIR / "resultados_spread_v2.json"
SALIDA_EFFIS = config.OUTPUTS_DIR / "baselines_spread.json"


def resolver_referencia(valor):
    """Ruta del JSON de la ConvLSTM para la fila final, o None si no hay fila.

    "" la salta a proposito; una ruta que no existe tambien la salta (como antes).
    """
    if not valor:
        return None
    ruta = Path(valor)
    return ruta if ruta.exists() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datos", default=str(config.PROCESSED_DIR / "patches" / "spread_effis"))
    ap.add_argument("--out", default=str(SALIDA_EFFIS))
    ap.add_argument("--referencia", default=None,
                    help="JSON de la ConvLSTM para la fila de comparacion final. "
                         "Por defecto el del conjunto EFFIS, y SOLO si --out es "
                         "el de EFFIS: con otro conjunto esa fila pondria un modelo "
                         "entrenado en otras etiquetas junto a estas lineas base. "
                         '"" la salta.')
    ap.add_argument("--tasa-neg", type=float, default=0.20,
                    help="fraccion de negativos de TRAIN que entra en la vista "
                         "rica (todos los positivos entran siempre)")
    ap.add_argument("--solo-rf", action="store_true",
                    help="salta las secciones 1-5 y anyade solo random_forest_rico "
                         "al JSON de --out, que debe existir")
    args = ap.parse_args()
    base = Path(args.datos)
    # Se comprueba ANTES de leer datos: el disco externo se desconecta y no tiene
    # sentido tardar minutos en descubrir que falta el JSON al que anadir.
    if args.solo_rf and not Path(args.out).exists():
        raise SystemExit(f"--solo-rf necesita el JSON existente y no esta: {args.out}")

    datos = {}
    for s in ("train", "val", "test"):
        print(f"📦 leyendo {s}...", flush=True)
        datos[s] = recoger(s, base,
                           tasa_neg=args.tasa_neg if s == "train" else None)
        n = sum(int(m.sum()) for m in datos[s][1])
        pos = sum(int((y & m).sum()) for y, m in zip(datos[s][0], datos[s][1]))
        print(f"   {len(datos[s][0])} muestras | {n} celdas evaluables | {pos} positivas "
              f"({pos/n*100:.3f} %)", flush=True)

    if args.solo_rf:
        xr = np.concatenate(datos["train"][4]); yr = np.concatenate(datos["train"][5])
        res = json.loads(Path(args.out).read_text())
        print(f"\n🌲 random_forest_rico sobre {xr.shape[0]} celdas x {xr.shape[1]} rasgos")
        evaluar_rico("random_forest_rico", bosque(), xr, yr, datos,
                     datos["train"][6], res, args.tasa_neg)
        Path(args.out).write_text(json.dumps(res, indent=2))
        print(f"\n✅ {args.out}")
        return

    res = {}

    # --- 1. quemar lo detectado -------------------------------------------
    # Predice 1 donde arde hoy; como esas celdas estan fuera de la mascara,
    # sobre las evaluables predice 0. Es el suelo, y se reporta como tal.
    for s in ("val", "test"):
        Y, M, D = datos[s][:3]
        ceros = [np.zeros_like(d) for d in D]
        res.setdefault("quemar_lo_detectado", {})[s] = auprc_agrupado(Y, ceros, M)

    # --- 2. dilatacion calibrada ------------------------------------------
    Yt, Mt, Dt, Xt, XRt, YRt, canales = datos["train"]
    d_tr = np.concatenate([d[m] for d, m in zip(Dt, Mt)])
    y_tr = np.concatenate([y[m] for y, m in zip(Yt, Mt)])
    tabla = calibrar_dilatacion(d_tr, y_tr)
    print(f"\n🔆 dilatacion calibrada sobre {len(d_tr)} celdas de train")
    for k in sorted(tabla)[:6]:
        print(f"   distancia {k:5.2f} -> p = {tabla[k]:.5f}")
    res["dilatacion_tabla"] = {str(k): v for k, v in sorted(tabla.items())[:40]}
    for s in ("val", "test"):
        Y, M, D = datos[s][:3]
        P = [probabilidad_por_distancia(d, tabla) for d in D]
        res.setdefault("dilatacion_calibrada", {})[s] = auprc_agrupado(Y, P, M)

    # --- 3. logistica por pixel -------------------------------------------
    # Con StandardScaler: la logistica de ignicion no lo llevaba y no convergio,
    # dejando su AUPRC como cota inferior en vez de como medida.
    x_tr = np.concatenate([x[m] for x, m in zip(Xt, Mt)])
    print(f"\n📈 logistica sobre {x_tr.shape[0]} celdas x {x_tr.shape[1]} rasgos")
    finito = np.isfinite(x_tr).all(axis=1)
    modelo = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000, class_weight="balanced"),
    ).fit(x_tr[finito], y_tr[finito])
    for s in ("val", "test"):
        Y, M, _, X = datos[s][:4]
        P = []
        for x, m in zip(X, M):
            p = np.zeros(m.shape, dtype=np.float64)
            plano = x[m]
            ok = np.isfinite(plano).all(axis=1)
            pr = np.zeros(plano.shape[0])
            if ok.any():
                pr[ok] = modelo.predict_proba(plano[ok])[:, 1]
            p[m] = pr
            P.append(p)
        res.setdefault("logistica_por_pixel", {})[s] = auprc_agrupado(Y, P, M)

    # --- 4. XGBoost sobre los MISMOS 10 rasgos -----------------------------
    # Unica variable que cambia frente a la linea 3: la no linealidad. En
    # ignicion este mismo paso subio el AUPRC de 0,6188 a 0,8021 y se llevo por
    # delante la conclusion del capitulo.
    peso = float((~y_tr[finito]).sum() / max(y_tr[finito].sum(), 1))
    print(f"\n🌳 xgboost_10_rasgos sobre {int(finito.sum())} celdas x 10 rasgos "
          f"| scale_pos_weight = {peso:.1f}")
    x10 = arbol(peso).fit(sin_inf(x_tr[finito]), y_tr[finito])
    for s in ("val", "test"):
        Y, M, _, X = datos[s][:4]
        P = mapas(x10, [x[m] for x, m in zip(X, M)], M)
        if s == "val":
            umbral, f1v = umbral_por_f1(*aplanar(Y, P, M))
            print(f"   umbral {umbral:.5f} (F1 val {f1v:.4f})")
        res.setdefault("xgboost_10_rasgos", {})[s] = metricas_en_umbral(
            Y, P, M, umbral)
    res["xgboost_10_rasgos"]["n_variables"] = 10
    res["xgboost_10_rasgos"]["n_train"] = int(finito.sum())

    # --- 5. XGBoost rico: 100 rasgos --------------------------------------
    # El mejor tiro posible de un modelo por pixel. Si aun asi pierde, lo que le
    # falta no son variables.
    xr = np.concatenate(XRt); yr = np.concatenate(YRt)
    peso_r = float((~yr).sum() / max(yr.sum(), 1))
    print(f"\n🌳 xgboost_rico sobre {xr.shape[0]} celdas x {xr.shape[1]} rasgos "
          f"| {int(yr.sum())} positivas | scale_pos_weight = {peso_r:.1f}")
    print(f"   (negativos submuestreados al {args.tasa_neg:.0%}; val y test, "
          f"completos)")
    evaluar_rico("xgboost_rico", arbol(peso_r), xr, yr, datos, canales, res,
                 args.tasa_neg)
    print(f"\n🌲 random_forest_rico sobre {xr.shape[0]} celdas x {xr.shape[1]} rasgos")
    evaluar_rico("random_forest_rico", bosque(), xr, yr, datos, canales, res,
                 args.tasa_neg)

    for s in ("val", "test"):
        Y, M = datos[s][:2]
        n = sum(int(m.sum()) for m in M)
        pos = sum(int((y & m).sum()) for y, m in zip(Y, M))
        res.setdefault("prevalencia", {})[s] = pos / n

    print("\n" + "=" * 58)
    print(f"{'linea base':26s} {'AUPRC val':>12s} {'AUPRC test':>12s}")
    print("-" * 58)
    for k in ("quemar_lo_detectado", "dilatacion_calibrada", "logistica_por_pixel",
              "xgboost_10_rasgos", "xgboost_rico", "random_forest_rico"):
        v, t = res[k]["val"], res[k]["test"]
        v = v["auprc"] if isinstance(v, dict) else v
        t = t["auprc"] if isinstance(t, dict) else t
        print(f"{k:26s} {v:12.5f} {t:12.5f}")
    print(f"{'prevalencia (azar)':26s} {res['prevalencia']['val']:12.5f} "
          f"{res['prevalencia']['test']:12.5f}")
    if args.referencia is not None:
        valor_ref = args.referencia
    else:
        valor_ref = str(REFERENCIA_EFFIS) if Path(args.out) == SALIDA_EFFIS else ""
    ref = resolver_referencia(valor_ref)
    if ref is not None:
        c = json.loads(ref.read_text())
        print("-" * 58)
        print(f"{'CONVLSTM (checkpoint)':26s} {'—':>12s} {c['auprc']:12.5f}")
        print(f"\n{'modelo':26s} {'AUPRC':>8s} {'prec':>7s} {'recall':>7s} "
              f"{'F1':>7s} {'IoU':>7s}")
        filas = [("CONVLSTM", c)] + [
            (k, res[k]["test"]) for k in ("xgboost_10_rasgos", "xgboost_rico",
                         "random_forest_rico")]
        for k, m in filas:
            print(f"{k:26s} {m['auprc']:8.4f} {m['precision']:7.4f} "
                  f"{m['recall']:7.4f} {m['f1']:7.4f} {m['iou']:7.4f}")
    print("=" * 58)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"\n✅ {args.out}")


if __name__ == "__main__":
    main()
