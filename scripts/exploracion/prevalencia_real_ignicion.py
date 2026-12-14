#!/usr/bin/env python3
"""Proporcion REAL de ignicion y metricas de test a esa proporcion.

El conjunto de ignicion v3 tiene 1 positivo por cada 2 negativos en CADA mes
(balance_ratio = 2). La AUPRC y la precision dependen de esa proporcion
artificial. Este script:

  1. Cuenta, con el disco, el dominio completo del que se sortearon los
     negativos, con las MISMAS reglas que IgnitionDataset._generate_spatial_samples:
     dia objetivo d = t + 1, con t del dia 1 al penultimo del mes (el ultimo dia
     no es objetivo porque d se sale del trozo mensual); celda en is_spain;
     FWI >= 1, SWI_001 <= 80 y RH_min <= 90 en d (NaN no pasa); y ninguna celda
     con fuego en t a <= RADIO_FUEGO_ACTIVO celdas (cuadrado 5 x 5).
     Positivos = las celdas de ese dominio con is_fire_firms en d.
     Comprobacion dura: los positivos contados por mes tienen que coincidir con
     los de los parches de test (max_fires_per_day = None: estan todos).

  2. Sin disco: repesa los negativos de test MES A MES, w_m = N_m / n_neg_m,
     porque se sortearon en proporcion a los positivos de cada mes y no al
     tamano del dominio. Con esos pesos da la AUPRC, la precision en el umbral
     elegido en val y la precision a la proporcion real, mas la calibracion de
     la probabilidad corregida a priori (global y por mes del calendario,
     ambas con la proporcion de VAL, sin mirar test).

    caffeinate -dimsu .venv/bin/python scripts/exploracion/prevalencia_real_ignicion.py
"""
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter
from sklearn.metrics import average_precision_score, roc_auc_score

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

from src import config  # noqa: E402
from src.data.data_ignition_improved import IgnitionDataset  # noqa: E402
from src.firms import abrir_con_etiqueta  # noqa: E402

M_IGN = RAIZ / "models/negv3"
CONTEOS = M_IGN / "preds/prevalencia_conteos.npz"
BANDAS = M_IGN / "preds/prevalencia_bandas"
OUT = RAIZ / "outputs/prevalencia_real_ignicion.json"

REGLAS = IgnitionDataset.PHYSICS_RULES
R = IgnitionDataset.RADIO_FUEGO_ACTIVO
assert REGLAS == (("FWI", "ge", 1.0), ("SWI_001", "le", 80.0), ("RH_min", "le", 90.0)), REGLAS
SPLITS = {"val": (2021, 2022), "test": (2023, 2024)}
FILAS = 77          # alto del trozo del .nc: cada franja lee trozos enteros


# --- 1. conteo con el disco ---------------------------------------------------
def contar():
    if CONTEOS.exists():
        z = np.load(CONTEOS)
        return z["fecha_objetivo"], z["dominio"], z["positivos"]
    ds = abrir_con_etiqueta(config.DATACUBE_PATH, config.PROCESSED_DIR / "is_fire_firms.nc")
    tiempos = pd.to_datetime(ds.time.values)
    i0 = int(np.searchsorted(tiempos, pd.Timestamp("2021-01-01")))
    i1 = int(np.searchsorted(tiempos, pd.Timestamp("2024-12-31"))) + 1
    dias = tiempos[i0:i1]
    assert dias[0] == pd.Timestamp("2021-01-01") and dias[-1] == pd.Timestamp("2024-12-31")
    espanya = ds["is_spain"].values > 0.5
    H = espanya.shape[0]
    BANDAS.mkdir(parents=True, exist_ok=True)
    dom = np.zeros(len(dias), np.int64)
    pos = np.zeros(len(dias), np.int64)
    for y0 in range(0, H, FILAS):
        y1 = min(H, y0 + FILAS)
        f = BANDAS / f"banda_{y0:04d}.npz"
        if f.exists():
            z = np.load(f)
        else:
            print(f"   filas {y0}-{y1} de {H}...", flush=True)
            fis = np.ones((len(dias), y1 - y0, espanya.shape[1]), bool)
            for var, op, u in REGLAS:
                a = ds[var].isel(time=slice(i0, i1), y=slice(y0, y1)).values
                fis &= (a >= u) if op == "ge" else (a <= u)   # NaN -> False
                del a
            h0, h1 = max(0, y0 - R), min(H, y1 + R)
            fuego = ds["is_fire_firms"].isel(time=slice(i0, i1), y=slice(h0, h1)).values > 0
            cerca = maximum_filter(fuego.view(np.uint8), size=(1, 2 * R + 1, 2 * R + 1),
                                   mode="constant", cval=0).astype(bool)
            fuego = fuego[:, y0 - h0:y0 - h0 + (y1 - y0)]
            cerca = cerca[:, y0 - h0:y0 - h0 + (y1 - y0)]
            # dia objetivo k usa el fuego del dia k-1 para "lejos"
            d = np.zeros(len(dias), np.int64)
            p = np.zeros(len(dias), np.int64)
            m = fis[1:] & ~cerca[:-1] & espanya[y0:y1]
            d[1:] = m.sum(axis=(1, 2))
            p[1:] = (m & fuego[1:]).sum(axis=(1, 2))
            np.savez(f, dominio=d, positivos=p)
            z = {"dominio": d, "positivos": p}
            del fis, fuego, cerca, m
        dom += z["dominio"]
        pos += z["positivos"]
    fecha = np.array([x.toordinal() for x in dias.date])
    np.savez(CONTEOS, fecha_objetivo=fecha, dominio=dom, positivos=pos)
    return fecha, dom, pos


def por_mes(fecha_obj, dom, pos, anyos):
    """Dominio y positivos por mes con los dias objetivo del generador (2..ultimo)."""
    f = pd.to_datetime([date.fromordinal(int(o)) for o in fecha_obj])
    ok = (f.year >= anyos[0]) & (f.year <= anyos[1]) & (f.day != 1)
    df = pd.DataFrame({"mes": f[ok].to_period("M"), "D": dom[ok], "P": pos[ok]})
    return df.groupby("mes")[["D", "P"]].sum()


# --- 2. metricas a la proporcion real -----------------------------------------
def predicciones_test():
    redes = np.load(M_IGN / "preds/preds_test.npz")
    meta = np.load(M_IGN / "preds/meta_test.npz")
    base = np.load(M_IGN / "preds/lineas_base_test.npz")
    xa = np.load(M_IGN / "preds_xgb_ajustado_v3.npz")
    y = redes["y"].astype(int)
    assert np.array_equal(meta["idx"], redes["idx"]) and np.array_equal(y, xa["test_y"])
    media = lambda *ks: np.mean([redes[k] for k in ks], axis=0)
    P = {
        "convlstm": media("p_convlstm_s42", "p_convlstm_s1"),
        "cnn": redes["p_cnn_s42"],
        "xgboost_parche_ajustado": xa["test"],
        "logistica": base["logistica_pixel_central"],
        "fwi_solo": meta["fwi"],
    }
    P["ensamble_elegido"] = np.mean([P["xgboost_parche_ajustado"], P["convlstm"], P["cnn"]], axis=0)
    mes = pd.to_datetime([date.fromordinal(int(o)) for o in meta["fecha"]]).to_period("M")
    return y, P, np.asarray(mes)


def umbrales():
    """Umbrales elegidos en VAL que ya estan publicados."""
    ens = json.loads((RAIZ / "outputs/ensamble_ignicion_v3.json").read_text())["candidatos"]
    return {"ensamble_elegido": ens["xgb+convlstm+cnn"]["test"]["umbral"],
            "xgboost_parche_ajustado": ens["xgb"]["test"]["umbral"],
            "convlstm": ens["convlstm"]["test"]["umbral"]}


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibracion(y, p, w, bins=10):
    """Fiabilidad ponderada por cuantiles de p (pesos = poblacion real)."""
    corte = np.quantile(p, np.linspace(0, 1, bins + 1))
    b = np.clip(np.searchsorted(corte, p, side="right") - 1, 0, bins - 1)
    filas, ece = [], 0.0
    for k in range(bins):
        s = b == k
        if not s.any():
            continue
        pm = np.average(p[s], weights=w[s])
        om = np.average(y[s], weights=w[s])
        filas.append({"p_media": float(pm), "frecuencia_observada": float(om), "peso": float(w[s].sum())})
        ece += w[s].sum() * abs(pm - om)
    return {"ece": float(ece / w.sum()), "deciles": filas}


CUANTILES = (0.01, 0.05, 0.10, 0.20)
B, SEMILLA = 1000, 0


def captura(y, p, w, qs=CUANTILES):
    """Fraccion de igniciones que cae en el q % de celdas-dia de mas riesgo (pesos = poblacion)."""
    o = np.argsort(-p, kind="mergesort")
    acum = np.cumsum(w[o]) / w.sum()
    tp = np.cumsum(y[o])
    return {f"top_{int(q * 100)}pct": float(tp[np.searchsorted(acum, q, side="right") - 1] / y.sum())
            for q in qs}


def intervalos(y, P, w, dia, rng):
    """IC 95 % por remuestreo de DIAS (como remuestreo_pareado), pesos de poblacion fijos."""
    u, inv = np.unique(dia, return_inverse=True)
    dif = (("xgboost_parche_ajustado", "ensamble_elegido"), ("ensamble_elegido", "convlstm"),
           ("xgboost_parche_ajustado", "convlstm"))
    acum = {k: {"auprc_real": [], **{c: [] for c in captura(y, P[k], w)}} for k in P}
    for _ in range(B):
        n = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv]
        s = n > 0
        ws = (w * n)[s]
        for k, p in P.items():
            acum[k]["auprc_real"].append(average_precision_score(y[s], p[s], sample_weight=ws))
            for c, v in captura(y[s], p[s], ws).items():
                acum[k][c].append(v)
    ic = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    out = {k: {m: ic(v) for m, v in d.items()} for k, d in acum.items()}
    out["diferencias_auprc_real"] = {}
    for a, b in dif:
        d = np.array(acum[a]["auprc_real"]) - np.array(acum[b]["auprc_real"])
        obs = average_precision_score(y, P[a], sample_weight=w) - average_precision_score(y, P[b], sample_weight=w)
        p = (1 + np.sum(np.abs(d - obs) >= abs(obs))) / (B + 1)
        out["diferencias_auprc_real"][f"{a}-{b}"] = {"diferencia": float(obs), "ic95": ic(d), "p": float(p)}
    return out


def main():
    fecha_obj, dom, pos = contar()
    meses = {s: por_mes(fecha_obj, dom, pos, a) for s, a in SPLITS.items()}

    y, P, mes = predicciones_test()
    # comprobacion dura: positivos por mes iguales a los de los parches
    t = meses["test"]
    parches = pd.Series(y, index=mes).groupby(level=0).agg(["sum", "count"])
    for m in t.index:
        if int(t.loc[m, "P"]) != int(parches.loc[m, "sum"]):
            raise SystemExit(f"{m}: el conteo da {t.loc[m, 'P']} positivos y los parches "
                             f"{int(parches.loc[m, 'sum'])}. Las reglas no reproducen el generador.")
    yv = np.load(M_IGN / "preds/preds_val.npz")["y"]
    if int(meses["val"]["P"].sum()) != int(yv.sum()):
        raise SystemExit(f"val: {meses['val']['P'].sum()} positivos contados y {int(yv.sum())} en parches")
    print("Positivos por mes reproducidos en test y total en val.", flush=True)

    pi = {s: float(v["P"].sum() / v["D"].sum()) for s, v in meses.items()}
    # peso de cada negativo de test: celdas negativas reales de su mes / negativos sorteados
    n_neg = parches["count"] - parches["sum"]
    w_mes = (t["D"] - t["P"]) / n_neg.reindex(t.index)
    w = np.where(y == 1, 1.0, w_mes.reindex(mes).to_numpy())
    assert np.isclose(w[y == 0].sum(), (t["D"] - t["P"]).sum())

    u = umbrales()
    pi_s = float(y.mean())
    modelos = {}
    for k, p in P.items():
        r = {"auprc_conjunto": float(average_precision_score(y, p)),
             "auprc_real": float(average_precision_score(y, p, sample_weight=w)),
             "auroc_real": float(roc_auc_score(y, p, sample_weight=w)),
             "captura_real": captura(y, p, w)}
        if k in u:
            pr = p >= u[k]
            tp = float(pr[y == 1].sum())
            fp_real = float(w[(y == 0) & pr].sum())
            tpr = tp / (y == 1).sum()
            fpr = fp_real / w[y == 0].sum()
            r.update({"umbral_val": u[k], "recall": tpr, "fpr_real": fpr,
                      "precision_conjunto": float(y[pr].mean()),
                      "precision_real": tp / (tp + fp_real),
                      "alertas_por_acierto": (tp + fp_real) / tp})
        modelos[k] = r
        print(f"  {k:26s} AUPRC conjunto {r['auprc_conjunto']:.4f}  real {r['auprc_real']:.4f}  "
              f"(azar {pi['test']:.5f}, x{r['auprc_real'] / pi['test']:.1f})", flush=True)

    # correccion a priori de la probabilidad, con la proporcion de VAL (sin mirar test)
    v = meses["val"]
    pi_val_mes = (v.groupby(v.index.month)["P"].sum() / v.groupby(v.index.month)["D"].sum())
    pe = P["ensamble_elegido"]
    base = logit(pe) - np.log(pi_s / (1 - pi_s))
    corr_global = 1 / (1 + np.exp(-(base + np.log(pi["val"] / (1 - pi["val"])))))
    pim = pi_val_mes.reindex(pd.PeriodIndex(mes).month).to_numpy()
    corr_mes = 1 / (1 + np.exp(-(base + np.log(pim / (1 - pim)))))
    cal = {"sin_corregir": calibracion(y, pe, w),
           "corregida_pi_val_global": calibracion(y, corr_global, w),
           "corregida_pi_val_por_mes_del_calendario": calibracion(y, corr_mes, w)}

    res = {
        "regla": __doc__.split("\n\n")[1:3],
        "proporcion_real": pi,
        "proporcion_del_conjunto_test": pi_s,
        "por_mes": {s: {str(m): {"dominio": int(r.D), "positivos": int(r.P),
                                 "proporcion": float(r.P / r.D)} for m, r in v_.iterrows()}
                    for s, v_ in meses.items()},
        "peso_negativo_por_mes_test": {str(m): float(x) for m, x in w_mes.items()},
        "modelos_test": modelos,
        "ic95_por_dia_test": intervalos(y, P, w, np.load(M_IGN / "preds/meta_test.npz")["fecha"],
                                        np.random.default_rng(SEMILLA)),
        "calibracion_ensamble_test": cal,
    }
    for k, r in modelos.items():
        print(f"  {k:26s} captura {r['captura_real']}  IC AUPRC real "
              f"{res['ic95_por_dia_test'][k]['auprc_real']}", flush=True)
    for k, d in res["ic95_por_dia_test"]["diferencias_auprc_real"].items():
        print(f"  {k}: {d['diferencia']:+.4f} {d['ic95']} p = {d['p']:.3f}", flush=True)
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"\nproporcion real: val {pi['val']:.6f}  test {pi['test']:.6f}  "
          f"(1 de cada {1 / pi['test']:,.0f}); conjunto {pi_s:.3f}")
    for k, c in cal.items():
        print(f"  ECE ensamble {k}: {c['ece']:.5f}")
    print(f"✓ {OUT}\nFIN", flush=True)


if __name__ == "__main__":
    main()
