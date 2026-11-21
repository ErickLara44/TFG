#!/usr/bin/env python3
"""Lineas base de ignicion, para que las metricas de la ConvLSTM signifiquen algo.

Dos, ambas sobre los mismos parches y con el mismo protocolo que la ConvLSTM:
umbral elegido en VALIDACION, aplicado en TEST.

  FWI solo          El indice meteorologico de peligro en el pixel y el dia de
                    la prediccion. Es la referencia operativa que usan los
                    servicios de emergencias y la primera pregunta de un
                    tribunal. Ojo al interpretarla: PHYSICS_RULES ya exige
                    FWI >= 1.0 a positivos y negativos, asi que el margen que le
                    queda dentro del conjunto filtrado es estrecho POR
                    CONSTRUCCION. Se declara junto al numero.

  Logistica         Regresion logistica sobre los 37 canales del pixel central
                    del ultimo dia, sin estructura espacial ni temporal. Aisla
                    la pregunta que importa: aporta algo la maquinaria ConvLSTM,
                    o el trabajo lo hacen las variables?

Si la ConvLSTM no bate claramente a ambas, ESE es el resultado.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.paths import esperar_soporte
from src.data.data_ignition_improved import SoporteDegradado
from src.features import IGNITION_CHANNELS
from src.train import elegir_umbral, indices_existentes

# Esperas entre reintentos de lectura, en segundos. Crecen porque el disco
# tarda en volver: con una sola espera corta, la rafaga de fallos se repite.
ESPERAS_REINTENTO = (0.0, 0.5, 2.0, 5.0)

CANAL_FWI = IGNITION_CHANNELS.index("FWI")
CENTRO = 32


def puntuacion_fwi(x: torch.Tensor) -> np.float32:
    """FWI en el pixel etiquetado, el ultimo dia del contexto.

    El ultimo dia porque es el de la prediccion: el parche trae t-2..t y la
    etiqueta es t+1. El pixel central porque la etiqueta es puntual.
    """
    return np.float32(x[-1, CANAL_FWI, CENTRO, CENTRO].item())


def vector_central(x: torch.Tensor) -> np.ndarray:
    """Los 37 canales del pixel etiquetado, el ultimo dia. Sin espacio ni tiempo."""
    return x[-1, :, CENTRO, CENTRO].numpy().astype(np.float32)


N_CANALES = len(IGNITION_CHANNELS)


def vector_completo(x: torch.Tensor) -> np.ndarray:
    """Todo lo que cualquiera de las variantes tabulares puede necesitar, en UNA
    lectura de disco.

    El coste de estas lineas base es leer el parche, no ajustar el modelo. Si
    cada variante usara su propio extractor habria que recorrer los 57.368
    parches una vez por variante. Aqui se recorre una sola vez y cada variante
    se queda con las columnas que le tocan (ver VISTAS).

    Distribucion, con T=3 instantes y C=37 canales:
        [   0 : 111 ]  pixel central, los tres instantes   (T*C)
        [ 111 : 222 ]  media del parche por canal e instante
        [ 222 : 333 ]  maximo del parche
        [ 333 : 444 ]  desviacion tipica del parche
    """
    centro = x[:, :, CENTRO, CENTRO].numpy().ravel()
    media = x.mean(dim=(2, 3)).numpy().ravel()
    maximo = x.amax(dim=(2, 3)).numpy().ravel()
    desv = x.std(dim=(2, 3)).numpy().ravel()
    return np.concatenate([centro, media, maximo, desv]).astype(np.float32)


# Que columnas ve cada variante. El orden importa: es una ESCALERA, cada peldanyo
# anyade contexto al anterior, de modo que la diferencia entre dos peldanyos
# mide exactamente lo que ese contexto aporta.
VISTAS = {
    "central":  slice(2 * N_CANALES, 3 * N_CANALES),  # ultimo instante, 37
    "temporal": slice(0, 3 * N_CANALES),              # tres instantes, 111
    "parche":   slice(0, 12 * N_CANALES),             # + estadisticos, 444
}


def _guardar_modelo(modelo, nombre, destino):
    """Persiste el modelo ya ajustado, junto a la vista con la que se ajusto.

    Sin la vista, el fichero no basta para volver a usarlo: 'xgboost_parche.ubj'
    no dice que espera 444 columnas en el orden de `vector_completo`.
    """
    import json as _json
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    if hasattr(modelo, "save_model"):          # XGBoost
        ruta = destino / f"{nombre}.ubj"
        modelo.save_model(str(ruta))
    else:                                      # sklearn
        import joblib
        ruta = destino / f"{nombre}.joblib"
        joblib.dump(modelo, ruta)
    return ruta


def _ajustar_y_evaluar(nombre, modelo, vista, datos, resultados, extra=None,
                       guardar_en=None):
    """Entrena en train, elige umbral en VAL, reporta en TEST. Nunca al reves."""
    (tr_X, tr_y, tr_p), (va_X, va_y, va_p), (te_X, te_y, te_p) = datos
    col = VISTAS[vista]
    print(f"   {nombre}: {col.stop - col.start} variables...")

    modelo.fit(tr_X[:, col], tr_y)
    umbral, _ = elegir_umbral(va_y, modelo.predict_proba(va_X[:, col])[:, 1])
    m = _metricas(te_y, modelo.predict_proba(te_X[:, col])[:, 1], umbral)
    m["vista"] = vista
    m["n_variables"] = int(col.stop - col.start)
    m["n_train"] = int(len(tr_y))
    m["parches"] = {"train": tr_p, "val": va_p, "test": te_p}
    if extra:
        m.update(extra)
    if guardar_en:
        ruta = _guardar_modelo(modelo, nombre, guardar_en)
        m["modelo_guardado"] = str(ruta)
        print(f"      guardado en {ruta}")
    resultados[nombre] = m
    print(f"      AUPRC {m['auprc']:.4f}  AUROC {m['auroc']:.4f}")
    return m


def _cargar(split_dir, extractor, limite=None):
    """Carga un split entero y CUENTA lo que no pudo leer.

El disco externo se cae bajo carga sostenida y vuelve: dos corridas seguidas
    del 25/09/2026 dieron 5.187 y 7.433 parches "ilegibles" de 13.059 en test,
    y sin embargo 300 lecturas al azar inmediatamente despues funcionaron al
    100%, con el volumen montado y los 13.059 ficheros presentes. El fallo es
    TRANSITORIO, no danyo del dato, asi que cada lectura se reintenta con
    espera creciente antes de darla por perdida.

    El reintento es sobre EL MISMO fichero, no sobre el siguiente. Sustituirlo
    por un vecino -- que es lo que hace `_cargar_con_reintento` del dataset, y
    ahi esta bien porque entrena -- cambiaria en silencio el conjunto sobre el
    que se evalua.

    Los parches ya conocidos como malos se filtran en `indices_existentes`,
    pero pueden aparecer nuevos entre una corrida y otra. Descartarlos en silencio dejaria una linea base
    evaluada sobre un subconjunto de tamanyo desconocido, comparada contra una
    ConvLSTM evaluada sobre el split completo -- exactamente el defecto que
    este proyecto lleva corrigiendo. Por eso se cuentan, se informan y, si
    pasan del 1% del split (la misma tolerancia que usa precompute_patches),
    se aborta en vez de seguir con una evaluacion que ya no es comparable.
    """
    idx = indices_existentes(split_dir, verbose=False)
    if limite is not None and len(idx) > limite:
        idx = [idx[i] for i in np.linspace(0, len(idx) - 1, limite).astype(int)]
    intentados = len(idx)
    X, y, ilegibles, reintentados = [], [], [], 0
    for n in idx:
        ruta = split_dir / f"patch_{n}.pt"
        d = None
        for intento, espera in enumerate(ESPERAS_REINTENTO):
            try:
                # El try envuelve SOLO la carga: no hay codigo propio entre
                # medias, asi que cualquier excepcion significa "este fichero no
                # se pudo leer" y no puede enmascarar un fallo mio.
                d = torch.load(ruta, weights_only=False)
                break
            except Exception:
                # Si el volumen se ha desmontado, se espera a que vuelva; el
                # siguiente intento lee el mismo fichero. Ver esperar_soporte.
                esperar_soporte(split_dir)
                time.sleep(espera)
        if d is None:
            # Ultimo intento sin red: si tambien falla, el parche se descarta.
            try:
                d = torch.load(ruta, weights_only=False)
            except Exception:
                ilegibles.append(n)
                continue
        reintentados += intento > 0
        X.append(extractor(d["x"]))
        y.append(float(d["y"]))

    if reintentados:
        print(f"   {split_dir.name}: {reintentados} parches necesitaron "
              f"reintento y se leyeron bien.")
    if ilegibles:
        print(f"   {split_dir.name}: {len(ilegibles)} de {intentados} parches "
              f"ilegibles, descartados de la evaluacion.")

    if not X:
        raise SystemExit(
            f"no se pudo leer ni un parche de {split_dir} "
            f"({len(ilegibles)} de {intentados} ilegibles)"
        )

    tope = max(1, int(0.01 * intentados))
    if len(ilegibles) > tope:
        raise SoporteDegradado(
            f"{len(ilegibles)} parches ilegibles de {intentados} en "
            f"'{split_dir.name}': mas del 1% del conjunto. El soporte se esta "
            f"degradando demasiado deprisa para que la comparacion con la "
            f"ConvLSTM sea valida."
        )

    return np.array(X), np.array(y), {
        "intentados": intentados, "ilegibles": len(ilegibles), "usados": len(X),
    }


def _metricas(y_true, scores, umbral):
    """Mismas claves y mismo orden que scripts/evaluate_ignition.py.

    Sin `n`/`positivos`/`tp`/`fp`/`fn`/`tn`/`prevalencia_del_conjunto` no hay
    forma de saber, leyendo solo el JSON, sobre cuantas muestras se calculo
    cada linea base ni si su prevalencia coincide con la del split real -- y
    las dos tablas (lineas base y modelo) tienen que poder leerse columna a
    columna, no solo compararse de memoria.
    """
    pred = (scores >= umbral).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": int(len(y_true)), "positivos": int(y_true.sum()),
        "umbral": float(umbral),
        "auprc": float(average_precision_score(y_true, scores)),
        "auroc": float(roc_auc_score(y_true, scores)),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "tpr": recall,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "prevalencia_del_conjunto": float(y_true.mean()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data_dir",
                    default=str(config.PROCESSED_DIR / "patches_temporal_strict_FULL"))
    ap.add_argument("--limite_train", type=int, default=20000,
                    help="submuestra de train para la logistica; leer 94.365 "
                         "parches del disco externo cuesta mucho mas de lo que "
                         "anyade a un modelo de 37 parametros")
    ap.add_argument("--out", default=str(config.OUTPUTS_DIR / "baselines_ignicion.json"))
    ap.add_argument("--guardar-modelos", default=None,
                    help="directorio donde persistir los modelos tabulares ya "
                         "ajustados, para poder explicarlos despues sin releer "
                         "el disco externo ni reajustarlos (lo que daria otro "
                         "modelo, no EL modelo que produjo estas cifras)")
    ap.add_argument("--cache", default=None,
                    help="ruta .npz de las matrices leidas. Si el fichero YA "
                         "existe se lee de ahi y no se toca el disco externo; "
                         "si no existe, se escribe tras la lectura. Antes solo "
                         "escribia, de modo que la ayuda prometia algo que el "
                         "codigo no hacia y reentrenar exigia releer el disco.")
    args = ap.parse_args()

    base = Path(args.data_dir)
    resultados = {}
    publicado = {}
    desde_cache = bool(args.cache) and Path(args.cache).exists()

    if desde_cache:
        # Partimos de lo ya publicado para no perder las entradas que esta
        # corrida no recalcula (FWI vive en el disco externo, no en la cache).
        # Sin esto, escribir el JSON borraria fwi_solo en silencio.
        if Path(args.out).exists():
            with open(args.out) as f:
                resultados = json.load(f)
            print(f"Partiendo de {args.out} ({len(resultados)} entradas previas).")
        publicado = {k: v.get("auprc") for k, v in resultados.items()
                     if isinstance(v, dict) and "auprc" in v}
        print(f"Cache encontrada en {args.cache}: no se toca el disco externo.")
        print("   se OMITE la linea base FWI, que solo existe en el disco.")

    # --- FWI solo ---
    if not desde_cache:
        print("FWI solo...")
        fwi_val_X, fwi_val_y, fwi_val_parches = _cargar(base / "val", puntuacion_fwi)
        fwi_test_X, fwi_test_y, fwi_test_parches = _cargar(base / "test", puntuacion_fwi)
        umbral_fwi, _ = elegir_umbral(fwi_val_y, fwi_val_X)
        resultados["fwi_solo"] = _metricas(fwi_test_y, fwi_test_X, umbral_fwi)
        resultados["fwi_solo"]["parches"] = {"val": fwi_val_parches, "test": fwi_test_parches}
        resultados["fwi_solo"]["nota"] = (
            "PHYSICS_RULES ya exige FWI >= 1.0 a positivos y negativos, asi que el "
            "margen de esta linea base dentro del conjunto filtrado es estrecho por "
            "construccion."
        )

    # --- Una sola pasada de disco para todas las variantes tabulares ---
    if desde_cache:
        z = np.load(args.cache)
        datos = tuple(
            (z[f"{s}_X"], z[f"{s}_y"],
             {"usados": int(len(z[f"{s}_y"])), "origen": "cache local"})
            for s in ("train", "val", "test")
        )
        for s, (X, y, _) in zip(("train", "val", "test"), datos):
            print(f"   {s}: {X.shape[0]:,} x {X.shape[1]} | "
                  f"positivas {int(y.sum()):,} ({y.mean():.4f})")
    else:
        print(f"\nLeyendo parches (hasta {args.limite_train:,} de train)...")
        datos = (
            _cargar(base / "train", vector_completo, limite=args.limite_train),
            _cargar(base / "val", vector_completo),
            _cargar(base / "test", vector_completo),
        )
    if args.cache and not desde_cache:
        np.savez_compressed(args.cache,
                            **{f"{s}_{k}": v for s, (X, y, _) in
                               zip(("train", "val", "test"), datos)
                               for k, v in (("X", X), ("y", y))})
        print(f"   copia local en {args.cache}")

    # --- Logistica sobre el pixel central --------------------------------
    # CORREGIDO: antes se ajustaba SIN normalizar y no se comprobaba la
    # convergencia. Con 37 variables en escalas dispares (elevacion en metros,
    # NDVI en [-1,1], poblacion por km2) el ajuste no converge, y su AUPRC era
    # una cota inferior -- lo que convertia la ventaja de la ConvLSTM en una
    # cota superior. Ahora normaliza y ABORTA si no converge, en vez de
    # reportar en silencio un numero sesgado.
    print("\nLineas base tabulares (mismos parches, mismo protocolo):")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        log = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=5000, class_weight="balanced",
                               random_state=42),
        )
        try:
            m = _ajustar_y_evaluar("logistica_pixel_central", log, "central",
                                   datos, resultados,
                                   extra={"normalizada": True})
        except ConvergenceWarning as exc:
            raise SystemExit(
                f"La regresion logistica NO convergio: {exc}\n"
                "Su AUPRC seria una cota inferior y la ventaja de la ConvLSTM "
                "una cota superior. Sube max_iter o revisa la normalizacion."
            ) from None
    m["convergida"] = True
    m["n_iter"] = int(log[-1].n_iter_[0])

    # --- Random Forest y XGBoost sobre las mismas columnas ---------------
    _ajustar_y_evaluar(
        "random_forest_central",
        RandomForestClassifier(n_estimators=400, class_weight="balanced",
                               n_jobs=-1, random_state=42),
        "central", datos, resultados, guardar_en=args.guardar_modelos)

    import xgboost as xgb
    pos = float(datos[0][1].sum())
    peso = (len(datos[0][1]) - pos) / pos
    for vista in ("central", "temporal", "parche"):
        _ajustar_y_evaluar(
            f"xgboost_{vista}",
            xgb.XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.05,
                              subsample=0.8, colsample_bytree=0.8,
                              scale_pos_weight=peso, eval_metric="aucpr",
                              n_jobs=-1, random_state=42, tree_method="hist"),
            vista, datos, resultados,
            extra={"scale_pos_weight": peso},
            guardar_en=args.guardar_modelos)

    # --- El modelo persistido debe ser EL modelo que dio las cifras -------
    # Si reajustar sobre la cache no reprodujera el AUPRC publicado, el .ubj
    # guardado explicaria un modelo distinto del que sostiene el capitulo, y
    # la interpretabilidad estaria describiendo otra cosa. Se comprueba.
    if desde_cache and publicado:
        print("\nReproducibilidad frente a lo ya publicado:")
        desvios = []
        for nombre, antes in publicado.items():
            ahora = resultados.get(nombre, {}).get("auprc")
            if antes is None or ahora is None:
                continue
            d = abs(ahora - antes)
            estado = "=" if d < 1e-9 else ("~" if d < 1e-4 else "DISTINTO")
            print(f"   {nombre:28} {antes:.6f} -> {ahora:.6f}  [{estado}]")
            if d >= 1e-4:
                desvios.append((nombre, antes, ahora, d))
        if desvios:
            raise SystemExit(
                "El reajuste NO reproduce las cifras publicadas:\n" +
                "\n".join(f"  {n}: {a:.6f} -> {b:.6f} (dif {d:.2e})"
                           for n, a, b, d in desvios) +
                "\nLos modelos guardados no son los que sostienen el capitulo. "
                "No los uses para explicar nada hasta entender la diferencia."
            )
        print("   todas coinciden: los modelos guardados son los del capitulo.")

    for nombre, m in resultados.items():
        print(f"\n{nombre}")
        for k, v in m.items():
            print(f"   {k:12s} {v}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(resultados, f, indent=2)
    print(f"\n{args.out}")


if __name__ == "__main__":
    main()
