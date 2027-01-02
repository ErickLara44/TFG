#!/usr/bin/env python3
"""Que igniciones de prueba (2023-2024) no detecta la combinacion elegida, y donde.

Las 3.418 igniciones de prueba se separan con el umbral de la combinacion, elegido en
validacion. La cache de baselines_ignicion.py no guarda la celda de cada parche: se
recupera casando sus variables estaticas con las del cubo (tienen que casar todas).

  - Deteccion y falsos positivos por zona, por comunidad y por numero de igniciones de
    entrenamiento (2012-2020) a 10 km o menos. IC 95 % por remuestreo de dias.
  - Que variables separan las detectadas de las perdidas: diferencia de SHAP medio
    (TreeSHAP, exacto) en el XGBoost de hiperparametros fijos, por canal y por familia.
  - Lo mismo por zona en 2025, con ese XGBoost y su umbral.

    python scripts/exploracion/fallos_ignicion.py --negv3 models/negv3 --estaticas data/datacube_static.nc
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import xarray as xr
import xgboost as xgb
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
from src.features import IGNITION_CHANNELS as CANALES  # noqa: E402

B, SEMILLA, RADIO_KM = 2000, 0, 10
C = len(CANALES)
CLAVES = ["elevation_mean", "slope_mean", "dist_to_roads_mean", "dist_to_railways_mean", "dist_to_waterways_mean"]
NOMBRES = {1: "Andalucía", 2: "Aragón", 3: "Asturias", 4: "Illes Balears", 6: "Cantabria", 7: "Castilla y León",
           8: "Castilla-La Mancha", 9: "Cataluña", 10: "Comunitat Valenciana", 11: "Extremadura", 12: "Galicia",
           13: "Madrid", 14: "Murcia", 15: "Navarra", 16: "País Vasco", 17: "La Rioja"}
NORTE = (3, 6, 12, 16)
TRAMOS = ((0, 0), (1, 5), (6, 20), (21, 60), (61, None))
MIN_IGNICIONES = 50     # comunidades con menos no entran en la correlacion


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--negv3", default=str(RAIZ / "models/negv3"))
    ap.add_argument("--estaticas", default=str(RAIZ / "data/datacube_static.nc"))
    ap.add_argument("--preds-2025", default=str(RAIZ / "outputs/predicciones_ignicion_2025.npz"))
    ap.add_argument("--out", default=str(RAIZ / "outputs/fallos_ignicion.json"))
    a = ap.parse_args()
    M = Path(a.negv3)

    cache = np.load(M / "cache_baselines_ignicion_v3.npz")
    X, y = cache["test_X"], cache["test_y"] > 0.5
    fecha = np.load(M / "preds/meta_test.npz")["fecha"] + 1
    ens = np.load(M / "preds/ensamble_xgb+convlstm+cnn.npz")["test"]
    pub = json.loads((RAIZ / "outputs/ensamble_ignicion_v3.json").read_text())["candidatos"]["xgb+convlstm+cnn"]["test"]
    avisa = ens >= pub["umbral"]
    if ((avisa & y).sum(), (avisa & ~y).sum()) != (pub["tp"], pub["fp"]):
        raise SystemExit("la combinacion no reproduce sus aciertos y falsos positivos publicados")

    # --- celda de cada parche --------------------------------------------------
    s = xr.open_dataset(a.estaticas)
    esp = s["is_spain"].values > 0.5
    com = np.nan_to_num(s["AutonomousCommunities"].values).astype(int)
    fy, fx = np.where(esp)
    est = np.stack([np.log1p(np.clip(s[k].values[esp], 0, None)) if k.startswith("dist") else s[k].values[esp]
                    for k in CLAVES], 1).astype(np.float64)
    escala = est.std(0)
    arbol = cKDTree(est / escala)

    def celdas(Z):
        ult = Z[:, 2 * C:3 * C][:, [CANALES.index(k) for k in CLAVES]].astype(np.float64)
        d, i = arbol.query(ult / escala, k=2)
        if (d[:, 0] > 1e-4).any() or (d[:, 1] < 1e-4).any():
            raise SystemExit("algun parche no casa con una unica celda")
        return fy[i[:, 0]], fx[i[:, 0]]

    cy, cx = celdas(X)
    tr = cache["train_y"] > 0.5
    ty, tx = celdas(cache["train_X"][tr])
    cerca = np.array([len(q) for q in cKDTree(np.c_[ty, tx]).query_ball_point(np.c_[cy, cx], RADIO_KM)])
    zona = com[cy, cx]
    norte = np.isin(zona, NORTE)

    rng = np.random.default_rng(SEMILLA)

    def grupo(q):
        """Deteccion y falsos positivos en un grupo, con su IC por dias."""
        out = {"igniciones": int((q & y).sum()), "negativos": int((q & ~y).sum())}
        for n, sel in (("deteccion", q & y), ("falsos_positivos", q & ~y)):
            if sel.sum() < 20:
                continue
            _, u = np.unique(fecha[sel], return_inverse=True)
            U = u.max() + 1
            si, tot = np.bincount(u, avisa[sel], U), np.bincount(u, minlength=U)
            W = rng.integers(0, U, (B, U))
            out[n] = {"valor": float(avisa[sel].mean()),
                      "ic95": np.percentile(si[W].sum(1) / tot[W].sum(1), [2.5, 97.5]).tolist()}
        return out

    def con_auroc(q):
        return {**grupo(q), "auroc": float(roc_auc_score(y[q], ens[q]))}

    todo = np.ones(len(y), bool)
    en_tramo = lambda t: (cerca >= t[0]) & (cerca <= (t[1] if t[1] is not None else cerca.max()))
    por_com = {}
    for k, n in NOMBRES.items():
        dens = 1000 * float((com[ty, tx] == k).sum() / ((com == k) & esp).sum())
        por_com[n] = {**grupo(zona == k), "igniciones_entrenamiento_por_1000_km2": dens}
    grandes = [v for v in por_com.values() if v["igniciones"] >= MIN_IGNICIONES]
    rho = spearmanr([v["igniciones_entrenamiento_por_1000_km2"] for v in grandes],
                    [v["deteccion"]["valor"] for v in grandes])

    # --- por que: SHAP exacto del XGBoost de hiperparametros fijos ---------------
    mod = xgb.Booster()
    mod.load_model(str(M / "baselines_ignicion_v3/xgboost_parche.ubj"))
    phi = mod.predict(xgb.DMatrix(X), pred_contribs=True)
    p_xgb = 1 / (1 + np.exp(-phi.sum(1)))
    guardada = np.load(M / "preds/lineas_base_test.npz")["xgboost_parche"]
    if np.abs(p_xgb - guardada).max() > 1e-4:
        raise SystemExit("las atribuciones no suman la nota del modelo")
    canal = np.stack([phi[:, [i + C * j for j in range(12)]].sum(1) for i in range(C)], 1)
    hueco = canal[y & avisa].mean(0) - canal[y & ~avisa].mean(0)
    fam_def = json.loads((RAIZ / "outputs/shap_por_familias.json").read_text())
    fam = {f: float(sum(hueco[i] for i, c in enumerate(CANALES) if re.search(r, c)) / hueco.sum())
           for f, r in fam_def["familias"].items() if f != "fuego_de_hoy"}
    if abs(sum(fam.values()) - 1) > 1e-6:
        raise SystemExit("las familias no cubren todos los canales")

    # --- 2025, con XGBoost -------------------------------------------------------
    z = np.load(a.preds_2025)
    u_xgb = json.loads((RAIZ / "outputs/baselines_ignicion_v3.json").read_text())["xgboost_parche"]["umbral"]
    y25, av25 = z["y"] > 0.5, z["xgboost"] >= u_xgb
    n25 = np.isin(com[z["cy"], z["cx"]], NORTE)
    zona25 = {n: {"igniciones": int((q & y25).sum()), "deteccion": float(av25[q & y25].mean()),
                  "falsos_positivos": float(av25[q & ~y25].mean())} for n, q in (("norte", n25), ("resto", ~n25))}

    res = {
        "umbral": pub["umbral"], "B": B, "semilla": SEMILLA, "radio_km": RADIO_KM,
        "igniciones": int(y.sum()), "detectadas": int((y & avisa).sum()), "perdidas": int((y & ~avisa).sum()),
        "norte": [NOMBRES[k] for k in NORTE],
        "zonas": {"norte": con_auroc(norte), "resto": con_auroc(~norte), "total": con_auroc(todo)},
        "comunidades": por_com,
        "spearman_densidad_deteccion": {"rho": float(rho[0]), "p": float(rho[1]), "comunidades": len(grandes),
                                        "min_igniciones": MIN_IGNICIONES},
        "por_igniciones_cercanas": [{"desde": t[0], "hasta": t[1], **grupo(en_tramo(t))} for t in TRAMOS],
        "por_igniciones_cercanas_resto": [{"desde": t[0], "hasta": t[1], **grupo(en_tramo(t) & ~norte)} for t in TRAMOS],
        "shap_hueco": {"modelo": "xgboost_parche", "logit": float(hueco.sum()),
                       "por_canal": {CANALES[i]: float(hueco[i] / hueco.sum()) for i in np.argsort(-hueco)},
                       "por_familia": fam, "estaticas": float(sum(fam[f] for f in fam_def["estaticas"]))},
        "xgboost_2025_por_zona": zona25,
    }
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    pc = lambda g, n="deteccion": f"{100 * g[n]['valor']:.0f} [{100 * g[n]['ic95'][0]:.0f}; {100 * g[n]['ic95'][1]:.0f}]" if n in g else "--"
    for k, g in res["zonas"].items():
        print(k, g["igniciones"], "det", pc(g), "fp", pc(g, "falsos_positivos"), "auroc", round(g["auroc"], 3))
    for n in ("por_igniciones_cercanas", "por_igniciones_cercanas_resto"):
        print(n, *[f"\n  {g['desde']}-{g['hasta']}: n={g['igniciones']} det {pc(g)} fp {pc(g, 'falsos_positivos')}" for g in res[n]])
    print("Castilla-La Mancha", pc(por_com["Castilla-La Mancha"]), "rho", res["spearman_densidad_deteccion"])
    print("SHAP", {k: round(v, 3) for k, v in list(res["shap_hueco"]["por_canal"].items())[:6]}, fam, "estaticas", res["shap_hueco"]["estaticas"])
    print("2025", zona25)


if __name__ == "__main__":
    main()
