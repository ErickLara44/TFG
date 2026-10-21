#!/usr/bin/env python3
"""Pasos 0 y 1 e H1 del plan de depuracion de la ConvLSTM de propagacion.

No entrena nada: lee la cache de `scripts/predicciones_spread.py` y la biblioteca
`src/models/diagnostico_spread.py` hace todas las cuentas; aqui solo se cablea.
El POR QUE: antes de tocar el modelo hay que saber (paso 0) cuanto ruido tiene el
AUPRC y que parte de la etiqueta es alcanzable por un modelo local, y (paso 1)
donde gana o pierde la ConvLSTM frente a la CNN, que es lo que distingue una
hipotesis de otra. Un documento posterior interpreta los numeros.

Salida: `outputs/diagnostico_propagacion.json` y, en `outputs/diagnostico_propagacion/`,
`fn_top20.png` y `fp_top20.png`. El split de test solo entra en `paso0`.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.models import diagnostico_spread as dg

CACHE_DEFECTO = config.PROCESSED_DIR / "diagnostico_spread"
DIAS_DEFECTO = config.OUTPUTS_DIR / "dias_ardiendo_spread.json"
JSON_DEFECTO = config.OUTPUTS_DIR / "diagnostico_propagacion.json"
FIGURAS_DEFECTO = config.OUTPUTS_DIR / "diagnostico_propagacion"
REFERENCIA_H1 = ("convlstm_s1", "convlstm_s2", "convlstm_s3")
BINS_VIENTO = ((-1.0, -0.5), (-0.5, 0.0), (0.0, 0.5), (0.5, 1.0))


# --------------------------------------------------------------------------- E/S
def cargar_meta(cache, split) -> dict:
    z = np.load(Path(cache) / f"meta_{split}.npz")
    return {k: z[k] for k in z.files}


def cargar_preds(cache, split, meta) -> dict:
    """{nombre: {"p", "umbral"}} de los modelos con cache en `split`, por nombre.

    Se descubren por los ficheros presentes; un fire_id distinto del de meta
    significa otro orden de muestras y las celdas no corresponderian.
    """
    salida = {}
    for f in sorted(Path(cache).glob(f"preds_*_{split}.npz")):
        nombre = f.name[len("preds_"):-len(f"_{split}.npz")]
        z = np.load(f)
        if not np.array_equal(z["fire_id"], meta["fire_id"]):
            raise ValueError(f"{f.name}: fire_id distinto del de meta_{split}.npz")
        salida[nombre] = {"p": z["p"], "umbral": float(z["umbral"])}
    return salida


def _nombres(preds, prefijo):
    return [n for n in preds if n.startswith(prefijo + "_")]


def horizonte_de(meta, dias_json) -> np.ndarray:
    """"1 dia" / ">1 dia" por muestra, desde dias_ardiendo; un fire_id ausente falla."""
    por = dias_json["por_incendio"]
    faltan = sorted({int(f) for f in meta["fire_id"] if str(int(f)) not in por})
    if faltan:
        raise ValueError(f"fire_id sin n_dias en dias_ardiendo: {faltan[:10]}"
                         f"{' ...' if len(faltan) > 10 else ''}")
    n = np.array([por[str(int(f))]["n_dias"] for f in meta["fire_id"]])
    return np.where(n == 1, "1 dia", ">1 dia")


def _limpio(x):
    """numpy -> tipos de json (los NaN se quedan: el estrato vacio es un dato)."""
    if isinstance(x, dict):
        return {str(k): _limpio(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_limpio(v) for v in x]
    if isinstance(x, np.ndarray):
        return _limpio(x.tolist())
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _media_sd(valores):
    v = np.asarray([x for x in valores if np.isfinite(x)], dtype=float)
    return (float(v.mean()) if v.size else float("nan"),
            float(v.std(ddof=1)) if v.size > 1 else float("nan"))


# ------------------------------------------------------------------------ paso 0
def techo_una_celda(Y, M, fuego_t0, sel=None) -> dict:
    """AUPRC del oraculo "el fuego solo avanza una celda".

    Acierta perfecto a distancia 1 y diagonal (score 1 a las positivas, 0 a las
    negativas) y no sabe nada mas alla (0,5 a todo lo demas). Es el maximo que
    puede sacar un modelo que solo ve el frente inmediato; si la etiqueta tiene
    mucho fuera de ese anillo, el techo es bajo por construccion.
    """
    est = dg.estrato_distancia(fuego_t0)
    cerca = (est == "1") | (est == "diag")
    score = np.where(cerca, np.asarray(Y, dtype=float), 0.5)
    return dg.auprc_celdas(Y, score, M, sel=sel)


def _agrega(por_modelo: dict) -> dict:
    """{modelo: {estrato: res}} -> {estrato: {por_modelo, media, sd, positivas, celdas}}."""
    estratos = sorted({e for r in por_modelo.values() for e in r})
    salida = {}
    for e in estratos:
        aps = {m: r[e]["auprc"] for m, r in por_modelo.items() if e in r}
        media, sd = _media_sd(aps.values())
        ref = next(r[e] for r in por_modelo.values() if e in r)
        salida[e] = {"por_modelo": aps, "media": media, "sd": sd,
                     "positivas": ref["positivas"], "celdas": ref["celdas"],
                     "incendios": ref.get("incendios")}
    return salida


def paso0_split(meta, preds, horizonte, n_boot) -> dict:
    cl = {n: preds[n]["p"] for n in _nombres(preds, "convlstm")}
    Y, M, fuego = meta["y"], meta["m"], meta["fuego"][:, 2]
    por_h = {n: dg.auprc_por_estrato_muestra(Y, p, M, horizonte) for n, p in cl.items()}
    techo_h = {}
    for h in sorted(set(horizonte.tolist())):
        sel = np.broadcast_to((horizonte == h)[:, None, None], Y.shape)
        techo_h[h] = techo_una_celda(Y, M, fuego, sel=sel)
    por_horizonte = _agrega(por_h)
    for h, t in techo_h.items():
        por_horizonte[h]["techo_una_celda"] = t
    return {
        "modelos": sorted(cl),
        "ic_bootstrap": dg.bootstrap_por_incendio(Y, cl, M, n=n_boot, semilla=0),
        "alcanzables": dg.alcanzables(Y, M, fuego),
        "techo_una_celda": techo_una_celda(Y, M, fuego),
        "por_horizonte": por_horizonte,
    }


# ------------------------------------------------------------------------ paso 1
def _estratos_muestra(meta, horizonte):
    fuego = meta["fuego"]
    previo = fuego[:, 0].any(axis=(1, 2)) | fuego[:, 1].any(axis=(1, 2))
    fwi, cortes_fwi = dg.terciles(meta["fwi_t0"])
    vien, cortes_vien = dg.terciles(meta["viento_t0"])
    return {
        "casillas_nuevas": dg.estrato_casillas_nuevas(meta["y"], meta["m"]),
        "horizonte": horizonte,
        "fuego_previo": np.where(previo, "si", "no"),
        "fwi_terciles": fwi, "viento_terciles": vien,
        "anyo": meta["anyo"].astype(str),
    }, {"fwi_terciles": cortes_fwi, "viento_terciles": cortes_vien}


def paso1(meta, preds, horizonte) -> dict:
    Y, M = meta["y"], meta["m"]
    modelos = {a: _nombres(preds, a) for a in ("convlstm", "cnn")}
    muestra, cortes = _estratos_muestra(meta, horizonte)
    est_celda = dg.estrato_distancia(meta["fuego"][:, 2])
    salida = {"modelos": modelos, "cortes": cortes,
              "muestras_fuego_previo": {k: int((muestra["fuego_previo"] == k).sum())
                                        for k in ("si", "no")},
              "muestras": int(len(Y))}
    for nombre, etiquetas in list(muestra.items()) + [("distancia", est_celda)]:
        f = dg.auprc_por_estrato_celda if nombre == "distancia" else dg.auprc_por_estrato_muestra
        arq = {}
        for a, nombres in modelos.items():
            if nombres:
                arq[a] = _agrega({n: f(Y, preds[n]["p"], M, etiquetas) for n in nombres})
        bloque = dict(arq)
        if len(arq) == 2:
            bloque["diferencia_convlstm_menos_cnn"] = {
                e: arq["convlstm"][e]["media"] - arq["cnn"][e]["media"]
                for e in arq["convlstm"] if e in arq["cnn"]}
        salida[nombre] = bloque
    return salida


def _mayoria(preds, nombres, minimo=2):
    return sum((preds[n]["p"] >= preds[n]["umbral"]).astype(int) for n in nombres) >= minimo


def errores(meta, preds, dias_json) -> dict:
    """FN/FP por incendio (media de los ConvLSTM) y los tres agregados de val."""
    Y, M, fuego = meta["y"], meta["m"], meta["fuego"][:, 2]
    nombres = _nombres(preds, "convlstm")
    ee = [dg.errores_por_incendio(Y, preds[n]["p"], M, preds[n]["umbral"]) for n in nombres]
    fn = np.mean([e["fn"] for e in ee], axis=0)
    fp = np.mean([e["fp"] for e in ee], axis=0)
    pos = (Y & M).reshape(len(Y), -1).sum(axis=1)
    n_dias = [dias_json["por_incendio"][str(int(f))]["n_dias"] for f in meta["fire_id"]]

    def top(v):
        return [{"indice": int(i), "fire_id": int(meta["fire_id"][i]), "anyo": int(meta["anyo"][i]),
                 "n_dias": int(n_dias[i]), "positivas": int(pos[i]),
                 "fn_medio": float(fn[i]), "fp_medio": float(fp[i])}
                for i in np.argsort(-v, kind="stable")[:20]]

    pred = _mayoria(preds, nombres)
    est = dg.estrato_distancia(fuego)
    alin = dg.alineacion_viento(fuego, meta["u_t0"], meta["v_t0"])
    tp, fn_m, fp_m = Y & M & pred, Y & M & ~pred, ~Y & M & pred
    neg = ~Y & M

    def frac_lejos(m):
        return float((m & (est == ">=2")).sum() / m.sum()) if m.sum() else float("nan")

    sotavento = {}
    for e in ("1", "diag"):
        a, b = alin[fp_m & (est == e)], alin[neg & (est == e)]
        sotavento[e] = {"fp": float(np.nanmean(a)) if np.isfinite(a).any() else float("nan"),
                        "negativas": float(np.nanmean(b)) if np.isfinite(b).any() else float("nan"),
                        "n_fp": int(np.isfinite(a).sum()), "n_negativas": int(np.isfinite(b).sum())}
    return {
        "modelos": nombres,
        "top20_fn": top(fn), "top20_fp": top(fp),
        "fn_lejos": {"fn": frac_lejos(fn_m), "tp": frac_lejos(tp),
                     "n_fn": int(fn_m.sum()), "n_tp": int(tp.sum())},
        "fp_borde": {"fp": dg.fraccion_en_borde(fp_m), "negativas": dg.fraccion_en_borde(neg),
                     "n_fp": int(fp_m.sum())},
        "fp_sotavento": sotavento,
    }


def viento(meta, preds) -> dict:
    """Si la p(arder) empirica sube con la alineacion y la del modelo no, lo ignora."""
    Y, M, fuego = meta["y"], meta["m"], meta["fuego"][:, 2]
    nombres = _nombres(preds, "convlstm")
    pm = np.mean([preds[n]["p"] for n in nombres], axis=0)
    est = dg.estrato_distancia(fuego)
    alin = dg.alineacion_viento(fuego, meta["u_t0"], meta["v_t0"])
    sel = M & ((est == "1") | (est == "diag")) & np.isfinite(alin)
    a, y, p = alin[sel], Y[sel].astype(float), pm[sel]
    bins = []
    for i, (lo, hi) in enumerate(BINS_VIENTO):
        m = (a >= lo) & ((a <= hi) if i == len(BINS_VIENTO) - 1 else (a < hi))
        bins.append({"bin": f"[{lo:g},{hi:g}{']' if i == len(BINS_VIENTO) - 1 else ')'}",
                     "celdas": int(m.sum()),
                     "p_arder": float(y[m].mean()) if m.any() else float("nan"),
                     "p_modelo": float(p[m].mean()) if m.any() else float("nan")})

    def rho(x, z):
        if len(x) < 3 or np.ptp(x) == 0 or np.ptp(z) == 0:
            return {"rho": float("nan"), "p": float("nan"), "n": int(len(x))}
        r = spearmanr(x, z)
        return {"rho": float(r.statistic), "p": float(r.pvalue), "n": int(len(x))}

    return {"modelos": nombres, "bins": bins,
            "spearman_alineacion_modelo": rho(a, p), "spearman_alineacion_etiqueta": rho(a, y)}


# --------------------------------------------------------------------------- H1
def h1_ensemble(meta, preds) -> dict:
    Y, M = meta["y"], meta["m"]
    nombres = sorted(_nombres(preds, "convlstm"))
    ind = {n: dg.auprc_celdas(Y, preds[n]["p"], M)["auprc"] for n in nombres}

    def ens(grupo):
        return dg.auprc_celdas(Y, np.mean([preds[n]["p"] for n in grupo], axis=0), M)["auprc"]

    de3 = {"+".join(g): ens(g) for g in itertools.combinations(nombres, 3)}
    m3, s3 = _media_sd(de3.values())
    mi, si = _media_sd(ind.values())
    ref = _media_sd([ind[n] for n in REFERENCIA_H1 if n in ind])[0]
    return {"individuales": ind, "individuales_media": mi, "individuales_sd": si,
            "ensembles_de_3": de3, "ensembles_de_3_media": m3, "ensembles_de_3_sd": s3,
            "ensemble_de_todos": ens(nombres) if nombres else float("nan"),
            "referencia_plan_media_s1_s3": ref,
            "mejora_sobre_referencia": m3 - ref, "supera_0_03": bool(m3 - ref >= 0.03)}


# ---------------------------------------------------------------------- figuras
def figura_top(meta, preds, filas, ruta, titulo):
    """Una fila por incendio: fuego previo, etiqueta, probabilidad y TP/FP/FN."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    nombres = _nombres(preds, "convlstm")
    pm = np.mean([preds[n]["p"] for n in nombres], axis=0)
    mayo = _mayoria(preds, nombres)
    cm_fuego = ListedColormap(["white", "#fdd0a2", "#fd8d3c", "#a63603"])
    cm_etiq = ListedColormap(["white", "#a63603", "#2171b5"])
    cm_tipo = ListedColormap(["white", "#bdbdbd", "#31a354", "#de2d26", "#3182bd"])
    fig, ejes = plt.subplots(len(filas), 4, figsize=(8, 2.0 * len(filas)), squeeze=False)
    fig.suptitle(titulo, fontsize=10)
    for r, f in enumerate(filas):
        i = f["indice"]
        fu = meta["fuego"][i]
        y, m = meta["y"][i] & meta["m"][i], meta["m"][i]
        pred = mayo[i]
        t0 = fu[2]
        previo = np.zeros(t0.shape, int)
        previo[fu[0]], previo[fu[1]], previo[fu[2]] = 1, 2, 3
        etiq = np.where(y, 2, t0.astype(int))
        tipo = np.zeros(t0.shape, int)
        tipo[t0] = 1
        tipo[m & y & pred], tipo[m & ~y & pred], tipo[m & y & ~pred] = 2, 3, 4
        ax = ejes[r]
        ax[0].imshow(previo, cmap=cm_fuego, vmin=0, vmax=3, interpolation="nearest")
        ax[1].imshow(etiq, cmap=cm_etiq, vmin=0, vmax=2, interpolation="nearest")
        ax[2].imshow(np.where(m, pm[i], np.nan), cmap="viridis", vmin=0, vmax=1,
                     interpolation="nearest")
        ax[3].imshow(tipo, cmap=cm_tipo, vmin=0, vmax=4, interpolation="nearest")
        if t0.any():
            fi, ci = np.nonzero(t0)
            u, v = meta["u_t0"][i][t0].mean(), meta["v_t0"][i][t0].mean()
            n = np.hypot(u, v)
            if n > 0:
                k = 6.0 / n
                # v hacia el norte = arriba; en imshow las filas crecen hacia abajo
                ax[3].annotate("", xy=(ci.mean() + u * k, fi.mean() - v * k),
                               xytext=(ci.mean(), fi.mean()),
                               arrowprops={"arrowstyle": "->", "color": "black", "lw": 1.5})
        for a in ax:
            a.set_xticks([]); a.set_yticks([])
        ax[0].set_ylabel(f"{f['fire_id']}\n{f['n_dias']}d FN {f['fn_medio']:.1f} FP {f['fp_medio']:.1f}",
                         fontsize=6, rotation=0, ha="right", va="center")
        if r == 0:
            for a, t in zip(ax, ("fuego t0-2/-1/0", "etiqueta nueva", "p media", "TP verde FP rojo FN azul")):
                a.set_title(t, fontsize=6)
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.08, 0, 1, 0.98))
    fig.savefig(ruta, dpi=70)
    plt.close(fig)


# ------------------------------------------------------------------------ main
def diagnostico(cache, dias_json, n_boot=1000) -> dict:
    cache = Path(cache)
    meta = {s: cargar_meta(cache, s) for s in ("val", "test")}
    preds = {s: cargar_preds(cache, s, meta[s]) for s in meta}
    hor = {s: horizonte_de(meta[s], dias_json) for s in meta}
    err = errores(meta["val"], preds["val"], dias_json)
    resultado = {
        "paso0": {s: paso0_split(meta[s], preds[s], hor[s], n_boot) for s in ("test", "val")},
        "paso1": paso1(meta["val"], preds["val"], hor["val"]),
        "errores": err,
        "viento": viento(meta["val"], preds["val"]),
        "h1_ensemble": h1_ensemble(meta["val"], preds["val"]),
        "modelos_usados": {s: sorted(preds[s]) for s in preds},
    }
    return resultado, meta["val"], preds["val"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default=str(CACHE_DEFECTO))
    ap.add_argument("--dias", default=str(DIAS_DEFECTO))
    ap.add_argument("--json", default=str(JSON_DEFECTO))
    ap.add_argument("--figuras", default=str(FIGURAS_DEFECTO))
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    dias = json.loads(Path(args.dias).read_text())
    res, meta_val, preds_val = diagnostico(args.cache, dias, args.n_boot)
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(_limpio(res), indent=2))
    fig = Path(args.figuras)
    figura_top(meta_val, preds_val, res["errores"]["top20_fn"], fig / "fn_top20.png",
               "20 incendios con mas FN (val, ConvLSTM)")
    figura_top(meta_val, preds_val, res["errores"]["top20_fp"], fig / "fp_top20.png",
               "20 incendios con mas FP (val, ConvLSTM)")
    print(f"escrito {args.json} y figuras en {fig}")


if __name__ == "__main__":
    main()
