#!/usr/bin/env python3
"""Intervalos de confianza y p-valores en TEST, por remuestreo pareado por bloques.

Regla fijada ANTES de ver ningun resultado:
  - Unidad de remuestreo. Ignicion: el DIA del parche (los parches de un mismo
    dia comparten meteorologia y no son independientes). Sensibilidad: la
    SEMANA. Propagacion: el INCENDIO (cada muestra de spread_firms_a3 es un
    incendio distinto).
  - B = 2000 remuestreos, semilla 0. Los mismos remuestreos para todos los
    modelos de una tarea: es un remuestreo PAREADO.
  - IC 95 % por percentiles (2,5 y 97,5).
  - p-valor bilateral de cada diferencia con la distribucion centrada:
    p = (1 + #{|d* - d| >= |d|}) / (B + 1). Correccion de Holm sobre las
    comparaciones de cada tarea y metrica.
  - Modelos: los de las tablas del capitulo, con las predicciones de test ya
    guardadas o reajustando las lineas base sobre los mismos datos. Cada
    modelo tiene que reproducir su AUPRC publicado (tolerancia 1e-4) o no se
    remuestrea nada.
  - Comparaciones fijadas: ver COMPARACIONES_IGNICION y COMPARACIONES_PROPAGACION.

    .venv/bin/python scripts/exploracion/remuestreo_pareado.py
"""
import calendar
import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "scripts"))

import xgboost as xgb  # noqa: E402

from baselines_ignicion import VISTAS, puntuacion_fwi  # noqa: E402

B, SEMILLA, TOL = 2000, 0, 1e-4
OUT = RAIZ / "outputs/remuestreo_pareado.json"

# --- ignicion -----------------------------------------------------------------
PARCHES = Path("/Volumes/Erick /fireeye/data/patches_temporal_strict_FULL_v3")
M_IGN = RAIZ / "models/negv3"
LOG_GENERACION = RAIZ / "logs/regenerar_v3_lanzador.log"
BUFFER_DIAS = 25  # src/... precompute_data.py: contexto 3 + 2 + retardo de vegetacion 20
COMPARACIONES_IGNICION = [
    ("ensamble_elegido", "xgboost_parche_ajustado"),
    ("xgboost_parche_ajustado", "convlstm"),
    ("ensamble_elegido", "convlstm"),
    ("convlstm", "cnn"),
    ("convlstm", "lstm"),
    ("xgboost_parche", "xgboost_temporal"),
    ("xgboost_temporal", "xgboost_central"),
]
# --- propagacion --------------------------------------------------------------
SPREAD = Path("/Volumes/Erick /fireeye/data/patches/spread_firms_a3")
M_SP = RAIZ / "models/spread_a3"
COMPARACIONES_PROPAGACION = [
    ("cnn", "logistica_por_pixel"),
    ("cnn", "xgboost_rico"),
    ("convlstm", "xgboost_rico"),
    ("convlstm", "cnn"),
    ("convlstm", "lstm"),
    ("logistica_por_pixel", "dilatacion_calibrada"),
]


# --- metricas ponderadas: un remuestreo con reemplazo = pesos enteros por unidad ---
class Ordenado:
    """Ordena UNA vez por puntuacion; cada remuestreo solo cambia los pesos.

    Con pesos enteros (veces que sale cada unidad) da exactamente el AUPRC y el
    AUROC de sklearn sobre la muestra con duplicados: los duplicados tienen la
    misma puntuacion y caen en el mismo grupo de empates.
    """

    def __init__(self, y, p, unidad):
        o = np.argsort(-p, kind="mergesort")
        self.y = y[o].astype(np.float64)
        self.u = unidad[o]
        ps = p[o]
        self.fin = np.r_[np.nonzero(np.diff(ps))[0], len(ps) - 1]

    def metricas(self, peso_unidad):
        w = peso_unidad[self.u]
        tp = np.cumsum(w * self.y)[self.fin]
        fp = np.cumsum(w * (1 - self.y))[self.fin]
        P, N = tp[-1], fp[-1]
        prec = tp / np.maximum(tp + fp, 1e-300)
        rec = tp / P
        ap = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
        tpr, fpr = np.r_[0.0, rec], np.r_[0.0, fp / N]
        auroc = float(np.trapezoid(tpr, fpr))
        return ap, auroc


def remuestrear(y, P, unidad, comparaciones, metricas_nombres, rng):
    """P: {modelo: probabilidades}. unidad: entero 0..U-1 por fila."""
    U = int(unidad.max()) + 1
    ords = {n: Ordenado(y, p, unidad) for n, p in P.items()}
    uno = np.ones(U)
    for n, p in P.items():  # la version ponderada tiene que dar lo mismo que sklearn
        ap, au = ords[n].metricas(uno)
        assert abs(ap - average_precision_score(y, p)) < 1e-9, n
        assert abs(au - roc_auc_score(y, p)) < 1e-9, n
    punto = {n: dict(zip(("auprc", "auroc"), o.metricas(uno))) for n, o in ords.items()}
    boot = {n: {m: np.empty(B) for m in metricas_nombres} for n in P}
    for b in range(B):
        w = np.bincount(rng.integers(0, U, U), minlength=U).astype(np.float64)
        for n, o in ords.items():
            ap, au = o.metricas(w)
            boot[n]["auprc"][b] = ap
            if "auroc" in metricas_nombres:
                boot[n]["auroc"][b] = au
    res = {"modelos": {}, "comparaciones": {}}
    for n in P:
        res["modelos"][n] = {m: {"valor": punto[n][m],
                                 "ic95": np.percentile(boot[n][m], [2.5, 97.5]).tolist()}
                             for m in metricas_nombres}
    for m in metricas_nombres:
        filas = []
        for a, c in comparaciones:
            d = punto[a][m] - punto[c][m]
            dd = boot[a][m] - boot[c][m]
            p = (1 + np.sum(np.abs(dd - d) >= abs(d))) / (B + 1)
            filas.append({"a": a, "b": c, "diferencia": d,
                          "ic95": np.percentile(dd, [2.5, 97.5]).tolist(), "p": float(p)})
        for f, ph in zip(filas, holm([f["p"] for f in filas])):
            f["p_holm"] = ph
        res["comparaciones"][m] = filas
    return res


def holm(ps):
    orden = np.argsort(ps)
    k = len(ps)
    aj = np.empty(k)
    acumulado = 0.0
    for r, i in enumerate(orden):
        acumulado = max(acumulado, min(1.0, (k - r) * ps[i]))
        aj[i] = acumulado
    return aj.tolist()


def comprobar(nombre, valor, publicado):
    print(f"   {nombre:26s} AUPRC {valor:.6f} (publicado {publicado:.6f})", flush=True)
    if abs(valor - publicado) > TOL:
        raise SystemExit(f"{nombre}: no reproduce lo publicado")


# --- ignicion -----------------------------------------------------------------
def meses_de_test():
    """[(primer_id, n, anyo, mes)] de los parches de test, del registro de generacion."""
    mes, filas = None, []
    for linea in LOG_GENERACION.read_text(errors="replace").splitlines():
        m = re.search(r"Procesando Mes: (\d{4})-(\d{2})", linea)
        if m:
            mes = (int(m[1]), int(m[2]))
        m = re.search(r"Pre-computando (\d+) parches en .*/(\w+) \(Start ID: (\d+)\)", linea)
        if m and m[2] == "test":
            filas.append((int(m[3]), int(m[1]), *mes))
    return filas


def fechas_ignicion(idx):
    """Fecha de cada parche de test: mes por su numero, dia por su time_index."""
    cache = M_IGN / "preds/meta_test.npz"
    if cache.exists():
        z = np.load(cache)
        if np.array_equal(z["idx"], idx):
            return z["fecha"], z["fwi"]
    meses = meses_de_test()
    siguiente = 0
    for inicio, n, *_ in meses:
        if inicio != siguiente:
            raise SystemExit(f"el registro de generacion no es contiguo en {inicio}")
        siguiente = inicio + n
    if siguiente != PARCHES_TEST_TOTAL:
        raise SystemExit(f"el registro suma {siguiente} parches y test tiene {PARCHES_TEST_TOTAL}")
    inicios = np.array([m[0] for m in meses])
    fecha, fwi = np.empty(len(idx), dtype=np.int64), np.empty(len(idx), dtype=np.float32)
    for k, i in enumerate(idx):
        d = torch.load(PARCHES / "test" / f"patch_{i}.pt", mmap=True, weights_only=False)
        _, _, anyo, mes = meses[np.searchsorted(inicios, i, side="right") - 1]
        t = int(d["time_index"])
        if not BUFFER_DIAS <= t < BUFFER_DIAS + calendar.monthrange(anyo, mes)[1]:
            raise SystemExit(f"patch_{i}: time_index {t} fuera de {anyo}-{mes:02d}")
        f = date(anyo, mes, 1) - timedelta(days=BUFFER_DIAS) + timedelta(days=t)
        fecha[k] = f.toordinal()
        fwi[k] = puntuacion_fwi(d["x"])
        if k % 2000 == 0:
            print(f"   fechas: {k:,}/{len(idx):,}", flush=True)
    np.savez_compressed(cache, idx=idx, fecha=fecha, fwi=fwi)
    return fecha, fwi


PARCHES_TEST_TOTAL = 10254


def lineas_base_ignicion():
    """Las de outputs/baselines_ignicion_v3.json, reajustadas igual sobre la cache."""
    cache = M_IGN / "preds/lineas_base_test.npz"
    if cache.exists():
        return dict(np.load(cache))
    z = np.load(M_IGN / "cache_baselines_ignicion_v3.npz")
    Xtr, ytr, Xte = z["train_X"], z["train_y"], z["test_X"]
    out = {}
    c = VISTAS["central"]
    print("   logistica_pixel_central...", flush=True)
    out["logistica_pixel_central"] = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced",
                                             random_state=42)
    ).fit(Xtr[:, c], ytr).predict_proba(Xte[:, c])[:, 1]
    print("   random_forest_central...", flush=True)
    out["random_forest_central"] = RandomForestClassifier(
        n_estimators=400, class_weight="balanced", n_jobs=-1, random_state=42
    ).fit(Xtr[:, c], ytr).predict_proba(Xte[:, c])[:, 1]
    pos = float(ytr.sum()); peso = (len(ytr) - pos) / pos
    for vista in ("central", "temporal", "parche"):
        print(f"   xgboost_{vista}...", flush=True)
        col = VISTAS[vista]
        out[f"xgboost_{vista}"] = xgb.XGBClassifier(
            n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=peso, eval_metric="aucpr",
            n_jobs=-1, random_state=42, tree_method="hist"
        ).fit(Xtr[:, col], ytr).predict_proba(Xte[:, col])[:, 1]
    np.savez_compressed(cache, **out)
    return out


def ignicion(rng):
    print("\n== IGNICION ==", flush=True)
    redes = np.load(M_IGN / "preds/preds_test.npz")
    y, idx = redes["y"].astype(int), redes["idx"]
    xa = np.load(M_IGN / "preds_xgb_ajustado_v3.npz")
    cache = np.load(M_IGN / "cache_baselines_ignicion_v3.npz")
    if not (np.array_equal(y, xa["test_y"]) and np.array_equal(y, cache["test_y"])):
        raise SystemExit("las filas de las redes, de XGBoost y de la cache no casan")
    fecha, fwi = fechas_ignicion(idx)
    base = lineas_base_ignicion()
    media = lambda *ks: np.mean([redes[k] for k in ks], axis=0)
    P = {
        "convlstm": media("p_convlstm_s42", "p_convlstm_s1"),
        "cnn": redes["p_cnn_s42"],
        "lstm": media("p_lstm_s42", "p_lstm_s1", "p_lstm_s2"),
        "xgboost_parche_ajustado": xa["test"],
        **{k: v for k, v in base.items()},
        "fwi_solo": fwi,
    }
    P["ensamble_elegido"] = np.mean([P["xgboost_parche_ajustado"], P["convlstm"], P["cnn"]], axis=0)
    P["logistica"] = P.pop("logistica_pixel_central")
    P["random_forest"] = P.pop("random_forest_central")

    print("Comprobacion frente a lo publicado:", flush=True)
    bl = json.loads((RAIZ / "outputs/baselines_ignicion_v3.json").read_text())
    ens = json.loads((RAIZ / "outputs/ensamble_ignicion_v3.json").read_text())["candidatos"]
    pub = {
        "ensamble_elegido": ens["xgb+convlstm+cnn"]["test"]["auprc"],
        "xgboost_parche_ajustado": ens["xgb"]["test"]["auprc"],
        "convlstm": ens["convlstm"]["test"]["auprc"],
        "cnn": json.loads((RAIZ / "outputs/test_results_cnn_negv3.json").read_text())["auprc"],
        "xgboost_parche": bl["xgboost_parche"]["auprc"],
        "xgboost_temporal": bl["xgboost_temporal"]["auprc"],
        "xgboost_central": bl["xgboost_central"]["auprc"],
        "random_forest": bl["random_forest_central"]["auprc"],
        "logistica": bl["logistica_pixel_central"]["auprc"],
        "fwi_solo": bl["fwi_solo"]["auprc"],
    }
    for n, v in pub.items():
        comprobar(n, average_precision_score(y, P[n]), v)
    for s in ("s42", "s1", "s2"):  # la LSTM media no se publico; sus semillas si
        r = json.loads((RAIZ / f"outputs/test_results_lstm_negv3_{s}.json").read_text())["auprc"]
        comprobar(f"lstm_{s}", average_precision_score(y, redes[f"p_lstm_{s}"]), r)

    res = {}
    for nombre, bloque in (("dia", fecha), ("semana", fecha // 7)):
        _, unidad = np.unique(bloque, return_inverse=True)
        print(f"\nremuestreo por {nombre}: {unidad.max() + 1} bloques, {len(y):,} parches",
              flush=True)
        r = remuestrear(y, P, unidad, COMPARACIONES_IGNICION, ("auprc", "auroc"), rng)
        r["bloques"] = int(unidad.max() + 1)
        res[nombre] = r
    res["n"] = int(len(y))
    res["positivos"] = int(y.sum())
    res["periodo"] = [date.fromordinal(int(fecha.min())).isoformat(),
                      date.fromordinal(int(fecha.max())).isoformat()]
    return res


# --- propagacion --------------------------------------------------------------
def lineas_base_propagacion(y_ref, m_ref):
    cache = M_SP / "preds/lineas_base_test.npz"
    if cache.exists():
        return dict(np.load(cache))
    from baselines_spread import arbol, mapas, recoger
    from src.models.spread_baselines import calibrar_dilatacion, probabilidad_por_distancia
    print("   leyendo train y test de spread_firms_a3...", flush=True)
    Yt, Mt, Dt, Xt, XRt, YRt, _ = recoger("train", SPREAD, tasa_neg=0.20)
    Y, M, D, X, XR, _, _ = recoger("test", SPREAD)
    if not (np.array_equal(np.stack(Y), y_ref) and np.array_equal(np.stack(M), m_ref)):
        raise SystemExit("las etiquetas o mascaras de test no casan con las de las redes")
    out = {}
    d_tr = np.concatenate([d[m] for d, m in zip(Dt, Mt)])
    y_tr = np.concatenate([y[m] for y, m in zip(Yt, Mt)])
    tabla = calibrar_dilatacion(d_tr, y_tr)
    out["dilatacion_calibrada"] = np.stack([probabilidad_por_distancia(d, tabla) for d in D])
    x_tr = np.concatenate([x[m] for x, m in zip(Xt, Mt)])
    fin = np.isfinite(x_tr).all(axis=1)
    print("   logistica_por_pixel...", flush=True)
    log = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced")
                        ).fit(x_tr[fin], y_tr[fin])
    Pl = []
    for x, m in zip(X, M):
        p = np.zeros(m.shape); plano = x[m]; ok = np.isfinite(plano).all(axis=1)
        pr = np.zeros(plano.shape[0])
        if ok.any():
            pr[ok] = log.predict_proba(plano[ok])[:, 1]
        p[m] = pr; Pl.append(p)
    out["logistica_por_pixel"] = np.stack(Pl)
    print("   xgboost_rico...", flush=True)
    from baselines_spread import sin_inf
    xr, yr = np.concatenate(XRt), np.concatenate(YRt)
    peso = float((~yr).sum() / max(yr.sum(), 1))
    modelo = arbol(peso).fit(sin_inf(xr), yr)
    out["xgboost_rico"] = np.stack(mapas(modelo, XR, M))
    np.savez_compressed(cache, **out)
    return out


def propagacion(rng):
    print("\n== PROPAGACION ==", flush=True)
    z = np.load(M_SP / "preds/preds_test.npz")
    y3, m3 = z["y"].astype(bool), z["m"].astype(bool)
    base = lineas_base_propagacion(y3, m3)
    sel = json.loads((RAIZ / "outputs/ensamble_semillas_spread_a3.json").read_text())
    excl = set(sel["excluidos"])
    fam = lambda a: [k for k in z.files if k.startswith(f"p_{a}_") and k[2:] not in excl]
    mapas3 = {a: np.mean([z[k] for k in fam(a)], axis=0) for a in ("convlstm", "cnn", "lstm")}
    mapas3.update(base)
    unidad3 = np.broadcast_to(np.arange(len(y3))[:, None, None], y3.shape)
    y, unidad = y3[m3].astype(int), unidad3[m3]
    P = {n: v[m3].astype(np.float64) for n, v in mapas3.items()}

    print("Comprobacion frente a lo publicado:", flush=True)
    bl = json.loads((RAIZ / "outputs/baselines_spread_firms_a3.json").read_text())
    pub = {"cnn": sel["candidatos"]["cnn"]["test"]["auprc"],
           "convlstm": sel["candidatos"]["convlstm"]["test"]["auprc"]}
    for k in ("dilatacion_calibrada", "logistica_por_pixel", "xgboost_rico"):
        t = bl[k]["test"]
        pub[k] = t["auprc"] if isinstance(t, dict) else t
    for n, v in pub.items():
        comprobar(n, average_precision_score(y, P[n]), v)
    print(f"   miembros: { {a: [k[2:] for k in fam(a)] for a in ('convlstm', 'cnn', 'lstm')} }")

    print(f"\nremuestreo por incendio: {len(y3)} incendios, {len(y):,} celdas evaluables",
          flush=True)
    r = remuestrear(y, P, unidad, COMPARACIONES_PROPAGACION, ("auprc",), rng)
    r.update({"bloques": int(len(y3)), "celdas": int(len(y)), "positivas": int(y.sum()),
              "miembros": {a: [k[2:] for k in fam(a)] for a in ("convlstm", "cnn", "lstm")}})
    return {"incendio": r}


def main():
    rng = np.random.default_rng(SEMILLA)
    res = {"regla": __doc__.split("\n\n")[1], "B": B, "semilla": SEMILLA}
    res["ignicion"] = ignicion(rng)
    res["propagacion"] = propagacion(rng)
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    for tarea, bloque in (("ignicion", "dia"), ("ignicion", "semana"), ("propagacion", "incendio")):
        r = res[tarea][bloque]
        print(f"\n{tarea} por {bloque} ({r['bloques']} bloques)")
        for n, v in sorted(r["modelos"].items(), key=lambda kv: -kv[1]["auprc"]["valor"]):
            a = v["auprc"]
            print(f"   {n:26s} {a['valor']:.4f} [{a['ic95'][0]:.4f}, {a['ic95'][1]:.4f}]")
        for m, filas in r["comparaciones"].items():
            for f in filas:
                print(f"   {m} {f['a']:>24s} - {f['b']:<24s} {f['diferencia']:+.4f} "
                      f"[{f['ic95'][0]:+.4f}, {f['ic95'][1]:+.4f}]  p={f['p']:.4f}  "
                      f"Holm={f['p_holm']:.4f}")
    print(f"\n{OUT}")


if __name__ == "__main__":
    main()
