"""Validacion cruzada temporal progresiva de los modelos tabulares de ignicion (B6).

La propuesta del TFG pide validacion cruzada de series temporales. Para las redes
se justifica una particion unica por coste (~11 h por entrenamiento); para los
modelos tabulares se hace aqui, con ventana creciente por anyos:

    pliegue Y:  se ajusta con todos los anyos < Y  y se mide en el anyo Y

sobre train + validacion (2012-2022). Test (2023-2024) no entra en ningun pliegue.
Ademas se mide, con la particion oficial (ajuste en 2012-2020), el AUPRC de cada
anyo de validacion y de test por separado: es el "AUPRC de val por anyo" que B8
dejo pendiente.

Entradas, las dos ya en disco y ninguna es el cubo ni los parches:
  --series  cache de scripts/extraer_series_ignicion.py: pixel central, 3 dias,
            37 canales, con el numero de parche de cada fila.
  --cache   (opcional) cache de scripts/baselines_ignicion.py con las 444 columnas
            del parche. Solo se usa si sus filas casan una a una con las de
            --series; si no, la vista "parche" se omite y se dice.

El anyo de cada muestra no esta guardado en ninguna de las dos. Se reconstruye:
los parches se generaron mes a mes en orden cronologico, asi que, recorridos por
numero de parche, el mes (que sale del canal day_of_year) solo retrocede al
cambiar de anyo. La reconstruccion se comprueba: tiene que dar exactamente los
anyos de cada particion, ni uno mas ni uno menos.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[1]
sys.path.append(str(RAIZ))

from src.features import IGNITION_CHANNELS  # noqa: E402
from src.metrics import resumen_semillas  # noqa: E402

C = len(IGNITION_CHANNELS)
T = 3
ANYOS = {"train": (2012, 2020), "val": (2021, 2022), "test": (2023, 2024)}
DIAS_ACUMULADOS = np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
PRIMER_PLIEGUE = 2016   # cuatro anyos de ajuste como minimo


def mes_desde_seno_coseno(seno, coseno) -> np.ndarray:
    """Mes (1-12) a partir de day_of_year_sin/cos, que valen sin/cos(2*pi*doy/365.25).

    El 31-12 de un anyo bisiesto es el dia 366, que con periodo 365,25 da la vuelta
    y se decodifica como 0,75: menos que el 1 de enero (1,0). Se devuelve a
    diciembre, porque leido como enero pareceria un cambio de anyo que no existe.
    """
    if not np.allclose(np.square(seno) + np.square(coseno), 1.0, atol=1e-3):
        raise SystemExit("day_of_year_sin/cos no estan en crudo (sin^2 + cos^2 != 1): "
                         "la cache esta normalizada y el mes no se puede decodificar.")
    doy = (np.arctan2(seno, coseno) % (2 * np.pi)) * 365.25 / (2 * np.pi)
    doy = np.where(doy < 0.875, 365.0, np.clip(np.rint(doy), 1, 365))
    return np.searchsorted(DIAS_ACUMULADOS, doy, side="left") + 1


def anyos_de_un_split(parche, mes, primer_anyo: int, ultimo_anyo: int) -> np.ndarray:
    """Anyo de cada fila, reconstruido del orden de generacion.

    Recorriendo las filas por numero de parche, el mes es no decreciente dentro de
    un anyo (salvo un dia de holgura: el 29-02 se decodifica como marzo, y dentro
    de un mes las muestras van barajadas). Un retroceso de mas de 6 meses solo
    puede ser un cambio de anyo.
    """
    orden = np.argsort(parche, kind="stable")
    anyo = np.empty(len(parche), dtype=np.int64)
    actual, maximo = primer_anyo, 0
    for i in orden:
        if mes[i] < maximo - 6:
            actual, maximo = actual + 1, 0
        maximo = max(maximo, int(mes[i]))
        anyo[i] = actual
    if actual != ultimo_anyo:
        raise SystemExit(
            f"La reconstruccion de anyos acaba en {actual} y la particion acaba en "
            f"{ultimo_anyo}: el supuesto de orden cronologico no se cumple.")
    return anyo


def cargar(ruta_series, ruta_cache):
    """Devuelve (X por vista, y, anyo, notas) con train+val+test concatenados."""
    with np.load(ruta_series) as z:
        canales = [str(c) for c in z["canales"]]
        if canales != list(IGNITION_CHANNELS):
            raise SystemExit("Los canales de la cache de series no son los del registro.")
        i_sin = canales.index("day_of_year_sin")
        i_cos = canales.index("day_of_year_cos")
        xs, ys, anyos, cortes = [], [], [], {}
        for split, (a0, a1) in ANYOS.items():
            x = z[f"{split}_x"].reshape(-1, T, C).astype(np.float32)
            mes = mes_desde_seno_coseno(x[:, -1, i_sin], x[:, -1, i_cos])
            anyo = anyos_de_un_split(z[f"{split}_parche"], mes, a0, a1)
            cortes[split] = len(x)
            xs.append(x), ys.append(z[f"{split}_y"].astype(np.int64).ravel()), anyos.append(anyo)
    x = np.concatenate(xs)
    vistas = {"central": x[:, -1, :], "temporal": x.reshape(len(x), T * C)}
    notas = {}

    if ruta_cache:
        with np.load(ruta_cache) as z:
            Xp = np.concatenate([z[f"{s}_X"] for s in ANYOS])
        casa = (Xp.shape[0] == len(x)
                and np.allclose(Xp[:, :T * C], vistas["temporal"], rtol=0, atol=1e-5,
                                equal_nan=True))
        if casa:
            vistas["parche"] = Xp
        notas["parche"] = ("las filas de --cache casan una a una con las de --series"
                           if casa else
                           "OMITIDA: las filas de --cache no casan con las de --series")
    return vistas, np.concatenate(ys), np.concatenate(anyos), notas


def modelos(hilos: int) -> dict:
    """{nombre: (vista, fabrica(peso))}. Hiperparametros de scripts/baselines_ignicion.py.

    `peso` es neg/pos del tramo de ajuste: solo lo usa XGBoost (scale_pos_weight);
    la logistica y el bosque equilibran con class_weight.
    """
    def xgboost(peso):
        return xgb.XGBClassifier(
            n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=peso, eval_metric="aucpr",
            n_jobs=hilos, random_state=42, tree_method="hist")

    def logistica(_peso):
        return make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=42))

    def bosque(_peso):
        return RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                      n_jobs=hilos, random_state=42)

    return {
        "logistica_central": ("central", logistica),
        "random_forest_central": ("central", bosque),
        "xgboost_central": ("central", xgboost),
        "xgboost_temporal": ("temporal", xgboost),
        "xgboost_parche": ("parche", xgboost),
    }


def ajustar(fabrica, X, y):
    peso = float((y == 0).sum() / max(1, (y == 1).sum()))
    return fabrica(peso).fit(X, y)


def medir(modelo, X, y) -> dict:
    p = modelo.predict_proba(X)[:, 1]
    return {"n": int(len(y)), "positivos": int(y.sum()),
            "auprc": float(average_precision_score(y, p)),
            "auroc": float(roc_auc_score(y, p))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--series", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", default=str(RAIZ / "outputs" / "validacion_cruzada_temporal.json"))
    ap.add_argument("--hilos", type=int, default=4)
    args = ap.parse_args()

    vistas, y, anyo, notas = cargar(args.series, args.cache)
    por_anyo = {int(a): {"n": int((anyo == a).sum()), "positivos": int(y[anyo == a].sum())}
                for a in np.unique(anyo)}
    print("muestras por anyo:", por_anyo)

    ultimo_cv = ANYOS["val"][1]
    resultados = {
        "protocolo": f"ventana creciente por anyos: pliegue Y = ajuste en anyos < Y, "
                     f"medida en Y; Y de {PRIMER_PLIEGUE} a {ultimo_cv}. Test no entra.",
        "series": args.series, "cache": args.cache, "notas": notas,
        "muestras_por_anyo": por_anyo, "modelos": {},
    }

    for nombre, (vista, fabrica) in modelos(args.hilos).items():
        if vista not in vistas:
            continue
        X = vistas[vista]

        pliegues = {}
        for Y in range(PRIMER_PLIEGUE, ultimo_cv + 1):
            tr, va = anyo < Y, anyo == Y
            pliegues[str(Y)] = medir(ajustar(fabrica, X[tr], y[tr]), X[va], y[va])
            pliegues[str(Y)]["n_ajuste"] = int(tr.sum())
            print(f"   {nombre:24s} {Y}: AUPRC {pliegues[str(Y)]['auprc']:.4f} "
                  f"AUROC {pliegues[str(Y)]['auroc']:.4f} (ajuste {tr.sum():,})")

        # Particion oficial: ajuste en train (2012-2020), medida anyo a anyo.
        tr = anyo <= ANYOS["train"][1]
        oficial = ajustar(fabrica, X[tr], y[tr])
        por_anyo_oficial = {str(a): medir(oficial, X[anyo == a], y[anyo == a])
                            for a in range(ANYOS["val"][0], ANYOS["test"][1] + 1)}
        for split in ("val", "test"):
            m = (anyo >= ANYOS[split][0]) & (anyo <= ANYOS[split][1])
            por_anyo_oficial[split] = medir(oficial, X[m], y[m])
        print(f"   {nombre:24s} oficial:",
              {k: round(v["auprc"], 4) for k, v in por_anyo_oficial.items()})

        resultados["modelos"][nombre] = {
            "vista": vista, "n_columnas": int(X.shape[1]),
            "pliegues": pliegues,
            "auprc_cv": resumen_semillas([p["auprc"] for p in pliegues.values()]),
            "auroc_cv": resumen_semillas([p["auroc"] for p in pliegues.values()]),
            "particion_oficial_por_anyo": por_anyo_oficial,
        }

    tmp = Path(args.out).with_suffix(".tmp")
    tmp.write_text(json.dumps(resultados, indent=2, ensure_ascii=False))
    os.replace(tmp, args.out)
    print(f"escrito {args.out}")


if __name__ == "__main__":
    main()
