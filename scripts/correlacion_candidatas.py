#!/usr/bin/env python3
"""Matriz de correlacion de las variables CANDIDATAS del datacubo.

Es la matriz que justifica la seleccion: para defender que una variable se
descarto por ser "casi la misma" que otra, la descartada tiene que estar en la
matriz. La de scripts/correlacion_ignicion.py solo contiene las 37 que se
quedaron, asi que muestra la redundancia que queda, no la que se elimino.

Que es candidata. De las 261 variables del cubo se excluyen, con su motivo:

  - las 132 clases CORINE una a una (44 x 3 anyos): el trabajo usa las
    proporciones agregadas por diseno, no las clases;
  - las proporciones CORINE de 2006 y 2012 y la poblacion de 2009 a 2019: son la
    misma variable en otro anyo. Se deja UN representante de cada (bosque 2006 y
    poblacion 2008) para medir cuanto se parecen entre anyos;
  - identificadores y mascaras (x/y, is_spain, is_sea, AutonomousCommunities):
    no describen el territorio, lo localizan; con ellas el modelo memorizaria
    donde arde en vez de por que;
  - is_fire, que es la etiqueta, e is_near_fire, que se deriva de ella (la
    Fuga 1 de la memoria).

Se anyaden las tres de calendario que no estan en el cubo (fin de semana y dia
del anyo en seno y coseno), porque son candidatas de pleno derecho.

Muestra. Celdas de tierra (is_spain y no is_sea), dias de 2012 a 2020: los
anyos de entrenamiento de ignicion. NO es la distribucion de los parches, que
esta filtrada (negativos de temporada con FWI >= 1): la redundancia entre dos
variables es una propiedad de las variables sobre el territorio, y se mide
sobre el territorio.

Lectura por bloques. El cubo esta troceado en (521 dias, 77, 99) y comprimido:
leer un dia suelto obliga a descomprimir 521. Por eso se eligen bloques
enteros -- una tesela espacial con tierra y un trozo temporal dentro de
2012-2020 -- y de cada uno se toma una submuestra de celdas-dia al azar.

Transformaciones: las del registro (src/features.py) para las registradas:
log1p en distancias y poblacion, seno y coseno en los angulos. Las que no estan
registradas reciben la de su hermana (log1p a las desviaciones de distancia y a
popdens_2008). El desplazamiento de t2m_range es una constante y no afecta.

    python scripts/correlacion_candidatas.py
    python scripts/correlacion_candidatas.py --cache /ruta/muestra.parquet
"""
import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from scripts.correlacion_ignicion import enmascarar_relleno
import torch

from src.features import IGNITION_CHANNELS, REGISTRY, apply_transform

DINAMICAS = [
    "t2m_mean", "t2m_max", "t2m_min", "t2m_range",
    "RH_mean", "RH_max", "RH_min", "RH_range",
    "surface_pressure_mean", "surface_pressure_max", "surface_pressure_min",
    "surface_pressure_range", "total_precipitation_mean",
    "wind_speed_mean", "wind_speed_max", "wind_direction_mean", "wind_direction_at_max_speed",
    "NDVI", "LAI", "FAPAR", "LST",
    "SWI_001", "SWI_005", "SWI_010", "SWI_020", "FWI",
    "is_holiday",
]
CLC = ["urban_fabric", "industrial", "mine", "artificial_vegetation", "artificial",
       "arable_land", "permanent_crops", "heterogeneous_agriculture", "agricultural",
       "forest", "scrub", "open_space", "forest_and_semi_natural",
       "inland_wetlands", "maritime_wetlands", "wetlands",
       "inland_waters", "marine_waters", "waterbody"]
ESTATICAS = [
    "elevation_mean", "elevation_stdev", "slope_mean", "slope_stdev",
    "roughness_mean", "roughness_stdev",
    *[f"aspect_{k}" for k in range(1, 9)], "aspect_NODATA",
    *[f"CLC_2018_{c}_proportion" for c in CLC], "CLC_2006_forest_proportion",
    "dist_to_roads_mean", "dist_to_roads_stdev",
    "dist_to_railways_mean", "dist_to_railways_stdev",
    "dist_to_waterways_mean", "dist_to_waterways_stdev",
    "popdens_2020", "popdens_2008", "is_natura2000", "is_waterbody",
]
LOG1P_SIN_REGISTRO = {"dist_to_roads_stdev", "dist_to_railways_stdev",
                      "dist_to_waterways_stdev", "popdens_2008"}

ANYO_INI, ANYO_FIN = 2012, 2020
UMBRAL_FUERTE = 0.7


def transformar(nombre, arr):
    """Devuelve {columna: valores}. Un angulo da dos columnas."""
    if nombre in REGISTRY:
        out = apply_transform(nombre, arr)
        if isinstance(out, tuple):
            return {f"{nombre}_sin": out[0], f"{nombre}_cos": out[1]}
        return {nombre: out}
    if nombre in LOG1P_SIN_REGISTRO:
        return {nombre: np.log1p(np.clip(arr, 0.0, None)).astype(np.float32)}
    return {nombre: arr.astype(np.float32)}


def calendario(fechas):
    fechas = pd.DatetimeIndex(fechas)
    doy = fechas.dayofyear.values
    # Mismo periodo que compute_derived_features: 365,25 dias.
    ang = 2 * np.pi * doy / 365.25
    return {"is_weekend": (fechas.dayofweek.values >= 5).astype(np.float32),
            "day_of_year_sin": np.sin(ang).astype(np.float32),
            "day_of_year_cos": np.cos(ang).astype(np.float32)}


def elegir_bloques(ds, n_bloques, rng):
    ty, tx = ds["t2m_mean"].encoding["chunksizes"][1:]
    tt = ds["t2m_mean"].encoding["chunksizes"][0]
    tierra = ((ds["is_spain"] == 1) & (ds["is_sea"] == 0)).values
    teselas = [(y0, x0) for y0 in range(0, tierra.shape[0], ty)
               for x0 in range(0, tierra.shape[1], tx)
               if tierra[y0:y0 + ty, x0:x0 + tx].mean() >= 0.25]
    anyos = ds["time"].dt.year.values
    en_train = np.flatnonzero((anyos >= ANYO_INI) & (anyos <= ANYO_FIN))
    trozos, dias_por_trozo = np.unique(en_train // tt * tt, return_counts=True)
    # Los trozos de los bordes solo tienen unos meses de 2012 o de 2020: elegirlos
    # con la misma probabilidad que uno completo sobrerrepresentaria esa estacion.
    peso = dias_por_trozo / dias_por_trozo.sum()
    # Una tesela distinta por bloque mientras alcancen, para cubrir territorio.
    orden = rng.permutation(len(teselas))
    n_bloques = n_bloques or len(teselas)
    bloques = []
    for k in range(n_bloques):
        y0, x0 = teselas[orden[k % len(teselas)]]
        t0 = rng.choice(trozos, p=peso)
        bloques.append((int(t0), int(y0), int(x0)))
    return bloques, (tt, ty, tx), tierra, en_train, len(teselas)


def leer_bloque(ds, bloque, tam, tierra, en_train, por_bloque, rng):
    t0, y0, x0 = bloque
    tt, ty, tx = tam
    ts = slice(t0, t0 + tt)
    ys, xs = slice(y0, y0 + ty), slice(x0, x0 + tx)
    dias = np.arange(t0, min(t0 + tt, ds.sizes["time"]))
    dias_ok = np.isin(dias, en_train)
    yy, xx = np.nonzero(tierra[ys, xs])
    # Todas las celdas-dia validas del bloque, y de ellas una submuestra.
    cand_t = np.repeat(np.flatnonzero(dias_ok), len(yy))
    cand_c = np.tile(np.arange(len(yy)), dias_ok.sum())
    k = min(por_bloque, len(cand_t))
    sel = rng.choice(len(cand_t), size=k, replace=False)
    it, ic = cand_t[sel], cand_c[sel]
    iy, ix = yy[ic], xx[ic]

    cols = {}
    for v in DINAMICAS:
        bloque_v = ds[v].isel(time=ts, y=ys, x=xs).values
        cols.update(transformar(v, bloque_v[it, iy, ix]))
    for v in ESTATICAS:
        cols.update(transformar(v, ds[v].isel(y=ys, x=xs).values[iy, ix]))
    cols.update(calendario(ds["time"].values[dias[it]]))
    return pd.DataFrame(cols)


def pares_fuertes(m, umbral):
    cols = list(m.columns)
    out = [{"a": a, "b": b, "r": float(m.loc[a, b])}
           for i, a in enumerate(cols) for b in cols[i + 1:]
           if abs(m.loc[a, b]) >= umbral]
    return sorted(out, key=lambda p: -abs(p["r"]))


def descartadas(pearson, spearman, conservadas):
    """Cada candidata descartada con la conservada que mas se le parece.

    Es la tabla que justifica un descarte por redundancia. Una descartada cuya
    mayor |r| con las conservadas es baja NO se justifica por la matriz: si se
    excluyo fue por otro motivo, y el texto tiene que decir cual.
    """
    cons = [c for c in pearson.columns if c in conservadas]
    out = []
    for v in pearson.columns:
        if v in conservadas:
            continue
        fila = pearson.loc[v, cons]
        w = fila.abs().idxmax()
        otras = pearson.loc[v].drop(v)
        g = otras.abs().idxmax()
        out.append({"variable": v, "conservada_mas_parecida": w,
                    "pearson": round(float(fila[w]), 4),
                    "spearman": round(float(spearman.loc[v, w]), 4),
                    "mas_parecida_entre_todas": g,
                    "pearson_entre_todas": round(float(otras[g]), 4)})
    return sorted(out, key=lambda d: -abs(d["pearson"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cubo", default=str(config.DATACUBE_PATH) if hasattr(config, "DATACUBE_PATH")
                    else None)
    ap.add_argument("--bloques", type=int, default=None,
                    help="por defecto, uno por cada tesela con tierra")
    ap.add_argument("--por-bloque", type=int, default=2000)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--modelo-propagacion", default=str(config.PROJECT_ROOT / "models" / "spread_effis_v1.pth"),
                    help="checkpoint ENTREGADO de propagacion; sus canales deciden la marca P. "
                         "No se usa SPREAD_FEATURES porque desde la ablacion de orientacion "
                         "lleva nueve sectores, y el modelo que describe la memoria lleva tres.")
    ap.add_argument("--cache", default=None,
                    help="parquet con la muestra; si existe no se toca el disco")
    ap.add_argument("--out", default=str(config.OUTPUTS_DIR / "correlacion_candidatas.json"))
    args = ap.parse_args()

    rng = np.random.default_rng(args.semilla)
    if args.cache and Path(args.cache).exists():
        df = pd.read_parquet(args.cache)
        meta = json.loads(Path(args.cache + ".meta.json").read_text())
        bloques, n_teselas = meta["bloques"], meta["teselas_con_tierra"]
        print(f"Cache {args.cache}: {len(df):,} filas, no se toca el disco.")
    else:
        ds = xr.open_dataset(args.cubo)
        bloques, tam, tierra, en_train, n_teselas = elegir_bloques(ds, args.bloques, rng)
        print(f"{len(bloques)} bloques de {tam}, {n_teselas} teselas con tierra")
        partes = []
        for k, b in enumerate(bloques, 1):
            t = time.time()
            partes.append(leer_bloque(ds, b, tam, tierra, en_train, args.por_bloque, rng))
            print(f"   bloque {k}/{len(bloques)} {b}: {len(partes[-1]):,} filas, "
                  f"{time.time() - t:.0f} s", flush=True)
            if args.cache:  # persistir por bloque: el disco se cae bajo carga
                pd.concat(partes, ignore_index=True).to_parquet(args.cache)
                Path(args.cache + ".meta.json").write_text(json.dumps(
                    {"bloques": bloques[:k], "teselas_con_tierra": n_teselas}))
        df = pd.concat(partes, ignore_index=True)

    relleno = enmascarar_relleno(df)
    constantes = [c for c in df.columns if df[c].nunique(dropna=True) < 2]
    if constantes:
        raise SystemExit(f"constantes en la muestra: {constantes}")
    pearson = df.corr(method="pearson")
    spearman = df.corr(method="spearman")
    variables = list(df.columns)
    en_ign = [v for v in variables if v in IGNITION_CHANNELS]
    # Propagacion usa la cobertura VIGENTE de bosque, matorral y agricola: es la
    # misma variable que la de 2018 en otro anyo, asi que cuenta como conservada.
    canales_spr = torch.load(args.modelo_propagacion, map_location="cpu",
                             weights_only=False)["canales"]
    vigente = {c.replace("CLC_current_", "CLC_2018_") for c in canales_spr
               if c.startswith("CLC_current_")}
    en_spr = [v for v in variables if v in canales_spr or v in vigente]
    conservadas = set(en_ign) | set(en_spr)

    resultado = {
        "fecha": date.today().isoformat(),
        "muestra": (f"celdas de tierra, dias de {ANYO_INI} a {ANYO_FIN}; "
                    f"{len(bloques) if bloques else '?'} bloques del troceado del cubo, "
                    f"{args.por_bloque} celdas-dia al azar por bloque"),
        "semilla": args.semilla,
        "bloques": bloques,
        "teselas_con_tierra": n_teselas,
        "n": int(len(df)),
        "relleno_excluido_por_variable": relleno,
        "rango_observado": {c: [float(df[c].min()), float(df[c].max())] for c in df.columns},
        "huecos_por_variable": {c: int(n) for c, n in df.isna().sum().items() if n},
        "variables": variables,
        "en_ignicion": en_ign,
        "en_propagacion": en_spr,
        "modelo_propagacion": Path(args.modelo_propagacion).name,
        "pearson": pearson.round(4).values.tolist(),
        "spearman": spearman.round(4).values.tolist(),
        "umbral_fuerte": UMBRAL_FUERTE,
        "pares_fuertes_pearson": pares_fuertes(pearson, UMBRAL_FUERTE),
        "descartadas": descartadas(pearson, spearman, conservadas),
        "festivo_y_fin_de_semana": {
            "p_festivo_si_fin_de_semana": round(float(df.loc[df.is_weekend == 1, "is_holiday"].mean()), 4),
            "p_fin_de_semana_si_festivo": round(float(df.loc[df.is_holiday == 1, "is_weekend"].mean()), 4),
            "fraccion_dias_festivo_entre_semana": round(float(((df.is_holiday == 1) & (df.is_weekend == 0)).mean()), 4),
        },
    }
    Path(args.out).write_text(json.dumps(resultado, indent=2, ensure_ascii=False))
    print(f"\n{len(df):,} filas x {len(variables)} variables -> {args.out}")
    for p in resultado["pares_fuertes_pearson"][:40]:
        print(f"   {p['r']:+.3f}  {p['a']}  ~  {p['b']}")


if __name__ == "__main__":
    main()
