#!/usr/bin/env python3
"""Matriz de correlacion de los 37 canales de ignicion, para la memoria.

Sustituye a la de pruebas/martrizcorrelacion.py, que estaba construida sobre la
lista de variables de octubre de 2025 (is_near_fire, SWI_010, popdens_2018,
coordenadas) y que ademas no calculaba una matriz variable x variable:
`xr.corr(arr, arr, dim=("x", "y"))` correlaciona cada variable consigo misma.

Que se mide, y por que asi:

  - Los 37 canales del pixel central, el ultimo dia del contexto: exactamente el
    vector que recibe la logistica de las lineas base (`vector_central`). Un
    punto por muestra, el que lleva la etiqueta. Usar las 64x64 celdas del
    parche meteria replicas autocorrelacionadas en el espacio que inflan n sin
    anyadir informacion.
  - Sobre ENTRENAMIENTO, y con la misma submuestra que la logistica (20.000
    parches espaciados uniformemente sobre los indices ordenados). Las
    decisiones de seleccion de variables se toman con datos de entrenamiento;
    medir sobre prueba seria mirar el conjunto que se reserva para el final.
  - Los canales ya llevan las transformaciones del registro (log1p en
    distancias y poblacion, seno y coseno en los angulos), que es lo que ve el
    modelo. El z-score posterior no cambia ninguna correlacion de Pearson.
  - Pearson y Spearman. Se dibuja Pearson; Spearman queda en el JSON para
    comprobar que ninguna conclusion depende de suponer relacion lineal.

La correlacion con la etiqueta se guarda aparte y NO mide importancia: los
negativos se muestrean en el mismo mes que los positivos y con FWI >= 1,
SWI_001 <= 80 y RH_min <= 90, asi que las variables meteorologicas tienen poco
margen para separar las clases por construccion.

    python scripts/correlacion_ignicion.py
    python scripts/correlacion_ignicion.py --cache /ruta/vectores.npz   # sin disco la 2a vez
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.baselines_ignicion import _cargar, vector_central
from src import config
from src.features import IGNITION_CHANNELS, REGISTRY, Transform

ETIQUETA = "is_fire"
UMBRAL_FUERTE = 0.7


def enmascarar_relleno(df: pd.DataFrame) -> dict[str, int]:
    """Convierte en NaN los valores de relleno y devuelve cuantos habia por canal.

    Un valor fuera del rango fisico que declara el registro no es un dato, es un
    hueco relleno: en los parches de entrenamiento, LST trae 0 K en el 0,13 % de
    los pixeles centrales (el relleno generico a 0 de los NaN), y esos pocos
    puntos a 270 K de la nube bastan para bajar su Pearson con t2m_mean de 0,92
    a 0,59. En las variables con clip_fill, ademas, el valor clavado en el tope
    es relleno recortado. La correlacion se calcula sin ellos (por pares).
    """
    contados = {}
    for c in df.columns:
        f = REGISTRY.get(c)
        if f is None or f.transform is not Transform.NONE:
            continue
        # El margen absorbe el redondeo de float32 (una proporcion de 1,0000001).
        fuera = (df[c] < f.vmin - 1e-4) | (df[c] > f.vmax + 1e-4)
        if f.clip_fill:
            fuera |= (df[c] <= f.vmin) | (df[c] >= f.vmax)
        if fuera.any():
            contados[c] = int(fuera.sum())
            df.loc[fuera, c] = np.nan
    return contados


def pares_fuertes(m: pd.DataFrame, umbral: float) -> list[dict]:
    """Pares distintos con |r| >= umbral, de mayor a menor |r|."""
    cols = list(m.columns)
    out = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = float(m.loc[a, b])
            if abs(r) >= umbral:
                out.append({"a": a, "b": b, "r": r})
    return sorted(out, key=lambda p: -abs(p["r"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data_dir",
                    default=str(config.PROCESSED_DIR / "patches_temporal_strict_FULL"))
    ap.add_argument("--limite", type=int, default=20000,
                    help="parches de train; 20.000 es la submuestra de la logistica")
    ap.add_argument("--cache", default=None,
                    help="ruta .npz de los vectores leidos. Si existe se lee de "
                         "ahi y no se toca el disco externo; si no, se escribe.")
    ap.add_argument("--out", default=str(config.OUTPUTS_DIR / "correlacion_ignicion.json"))
    args = ap.parse_args()

    split = Path(args.data_dir) / "train"
    if args.cache and Path(args.cache).exists():
        z = np.load(args.cache)
        X, y = z["X"], z["y"]
        lectura = {"usados": int(len(y)), "origen": "cache local"}
        print(f"Cache {args.cache}: {X.shape[0]:,} vectores, no se toca el disco.")
    else:
        print(f"Leyendo hasta {args.limite:,} parches de {split} ...")
        X, y, lectura = _cargar(split, vector_central, limite=args.limite)
        if args.cache:
            np.savez_compressed(args.cache, X=X, y=y)
            print(f"   copia local en {args.cache}")

    df = pd.DataFrame(X, columns=IGNITION_CHANNELS)
    relleno = enmascarar_relleno(df)
    df[ETIQUETA] = y
    huecos = {c: int(n) for c, n in df.isna().sum().items() if n}
    constantes = [c for c in df.columns if df[c].nunique(dropna=True) < 2]
    if constantes:
        raise SystemExit(f"canales constantes en la muestra, sin correlacion definida: {constantes}")

    pearson = df.corr(method="pearson")
    spearman = df.corr(method="spearman")
    canales = IGNITION_CHANNELS
    p_c, s_c = pearson.loc[canales, canales], spearman.loc[canales, canales]
    discrepancia = (p_c - s_c).abs()
    i, j = np.unravel_index(np.nanargmax(discrepancia.values), discrepancia.shape)

    resultado = {
        "fecha": date.today().isoformat(),
        "split": "train",
        "data_dir": str(Path(args.data_dir).name),
        "muestreo": (f"{lectura['usados']:,} parches de entrenamiento espaciados "
                     "uniformemente sobre los indices ordenados (misma submuestra "
                     "que la logistica de las lineas base)"),
        "vector": "pixel central, ultimo dia del contexto, 37 canales transformados",
        "lectura": lectura,
        "n": int(len(df)),
        "positivos": int(df[ETIQUETA].sum()),
        "prevalencia": float(df[ETIQUETA].mean()),
        "relleno_excluido_por_canal": relleno,
        "huecos_por_canal": huecos,
        "canales": canales,
        "pearson": p_c.round(4).values.tolist(),
        "spearman": s_c.round(4).values.tolist(),
        "con_etiqueta": {
            c: {"pearson": round(float(pearson.loc[c, ETIQUETA]), 4),
                "spearman": round(float(spearman.loc[c, ETIQUETA]), 4)}
            for c in canales
        },
        "pares_fuertes_pearson": pares_fuertes(p_c, UMBRAL_FUERTE),
        "umbral_fuerte": UMBRAL_FUERTE,
        "max_discrepancia_pearson_spearman": {
            "a": canales[i], "b": canales[j], "valor": round(float(discrepancia.iat[i, j]), 4),
            "pearson": round(float(p_c.iat[i, j]), 4), "spearman": round(float(s_c.iat[i, j]), 4),
        },
    }
    Path(args.out).write_text(json.dumps(resultado, indent=2, ensure_ascii=False))
    print(f"\n{resultado['n']:,} muestras, prevalencia {resultado['prevalencia']:.4f}")
    print(f"Pares con |r| >= {UMBRAL_FUERTE}:")
    for p in resultado["pares_fuertes_pearson"]:
        print(f"   {p['r']:+.3f}  {p['a']}  ~  {p['b']}")
    print(f"Mayor |Pearson - Spearman|: {resultado['max_discrepancia_pearson_spearman']}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
