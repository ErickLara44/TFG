#!/usr/bin/env python3
"""La etiqueta de ignicion de los dias posteriores al cubo (2025 en adelante).

Es la misma definicion que scripts/build_firms_label.py -- MODIS y VIIRS S-NPP,
type 0, confianza, grupos de al menos dos celdas-dia -- con dos diferencias:

  - Los datos salen de los ficheros anuales por pais de la NASA, que no piden
    clave. Se bajan solos.
  - Los sitios fijos (industrias) se calculan con 2012-2024, el periodo de la
    etiqueta original, y se aplican a los dias nuevos.

Antes de escribir nada rehace la etiqueta de 2024 y la compara con la
publicada (--referencia): si no coinciden, para.

    python scripts/etiqueta_firms_nueva.py --estaticas datos/datacube_static.nc \\
        --desde 2025-07-01 --hasta 2025-08-31 --out datos/is_fire_firms.nc \\
        --referencia colab/datos/is_fire_firms.nc
"""
import argparse
import datetime
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.firms import (a_rejilla, cargar, filtrar_por_grupo, quitar_sitios_fijos,
                       sitios_fijos)

URL = "https://firms.modaps.eosdis.nasa.gov/data/country/{s}/{a}/{s}_{a}_Spain.csv"
SENSORES = (("modis", "MODIS"), ("viirs-snpp", "VIIRS"))
PRIMER_DIA = "2012-01-20"        # el de VIIRS S-NPP, como en la etiqueta original
FIN_HISTORICO = "2024-12-31"
ACUERDO_MINIMO = 0.98


def ficheros(anyos):
    return tuple((f"{s}_{a}_Spain.csv", nombre) for a in anyos for s, nombre in SENSORES)


def bajar(destino, anyos):
    import requests

    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    for a in anyos:
        for s, _ in SENSORES:
            ruta = destino / f"{s}_{a}_Spain.csv"
            if ruta.exists():
                continue
            r = requests.get(URL.format(s=s, a=a), timeout=120)
            if r.status_code == 404:
                raise SystemExit(f"La NASA todavia no publica {ruta.name}: la etiqueta "
                                 f"solo puede llegar hasta {a - 1}-12-31.")
            r.raise_for_status()
            if not r.text.startswith("latitude,"):
                raise SystemExit(f"{ruta.name} no es el CSV esperado: {r.text[:80]!r}")
            tmp = ruta.with_suffix(".tmp")
            tmp.write_text(r.text)
            tmp.replace(ruta)


def rejilla_con_tiempo(estaticas, desde, hasta):
    """Lo unico que `a_rejilla` mira del cubo: ejes, is_spain y dias."""
    return estaticas[["is_spain"]].assign_coords(time=pd.date_range(desde, hasta))


def celdas_con_fuego(d):
    return filtrar_por_grupo(list(set(zip(d["t"].tolist(), d["fil"].tolist(),
                                          d["col"].tolist()))))


def etiquetar(df, estaticas, desde, hasta, fijos):
    """is_fire_firms (time, y, x) de `desde` a `hasta`, los dos incluidos.

    Se agrupa con un dia de mas por cada lado, para que un fuego que empieza la
    vispera no pierda a su vecino en el borde.
    """
    desde, hasta = pd.Timestamp(desde), pd.Timestamp(hasta)
    dia = pd.Timedelta(days=1)
    ds = rejilla_con_tiempo(estaticas, desde - dia, hasta + dia)
    d = quitar_sitios_fijos(a_rejilla(df, ds, verbose=False), fijos=fijos, verbose=False)
    dias = pd.date_range(desde, hasta)
    lab = np.zeros((len(dias), ds.sizes["y"], ds.sizes["x"]), dtype=np.uint8)
    for t, y, x in celdas_con_fuego(d):
        if 1 <= t <= len(dias):
            lab[t - 1, y, x] = 1
    return xr.DataArray(lab, dims=("time", "y", "x"),
                        coords={"time": dias, "y": ds.y, "x": ds.x}, name="is_fire_firms")


def acuerdo(nueva, referencia):
    """Celdas-dia en comun / celdas-dia en cualquiera de las dos (IoU)."""
    a, b = np.asarray(nueva) > 0, np.asarray(referencia) > 0
    union = int((a | b).sum())
    return (int((a & b).sum()) / union if union else 1.0), int(a.sum()), int(b.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estaticas", required=True)
    ap.add_argument("--desde", type=datetime.date.fromisoformat, required=True)
    ap.add_argument("--hasta", type=datetime.date.fromisoformat, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--referencia", required=True,
                    help="is_fire_firms.nc de 2012-2024, para comprobar 2024")
    ap.add_argument("--firms-dir", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    if out.resolve() == Path(args.referencia).resolve():
        raise SystemExit("--out y --referencia son el mismo fichero: se perderia la referencia.")

    firms = Path(args.firms_dir) if args.firms_dir else out.parent / "firms_pais"
    anyos = range(2012, args.hasta.year + 1)
    bajar(firms, anyos)
    df = cargar(firms, verbose=False, ficheros=ficheros(anyos))
    estaticas = xr.open_dataset(args.estaticas)

    historico = a_rejilla(df, rejilla_con_tiempo(estaticas, PRIMER_DIA, FIN_HISTORICO),
                          verbose=False)
    fijos = sitios_fijos(historico)
    print(f"sitios fijos de 2012-2024: {len(fijos)} celdas")

    with xr.open_dataset(args.referencia) as ref:
        ref24 = ref["is_fire_firms"].sel(time=slice("2024-01-01", "2024-12-30")).values
    iou, n, m = acuerdo(etiquetar(df, estaticas, "2024-01-01", "2024-12-30", fijos).values, ref24)
    print(f"comprobacion con 2024: {n:,} celdas-dia frente a {m:,}, acuerdo {iou:.4f}")
    if iou < ACUERDO_MINIMO:
        raise SystemExit(f"La etiqueta de 2024 no sale igual (minimo {ACUERDO_MINIMO}): no se escribe.")

    lab = etiquetar(df, estaticas, args.desde, args.hasta, fijos)
    ultimo = df["acq_date"].max()
    if ultimo < pd.Timestamp(args.hasta) - pd.Timedelta(days=7):
        raise SystemExit(f"Los datos de la NASA llegan al {ultimo:%Y-%m-%d}, no al {args.hasta}.")
    out.parent.mkdir(parents=True, exist_ok=True)
    lab.to_dataset().to_netcdf(out, encoding={"is_fire_firms": {"zlib": True, "complevel": 4}})
    por_mes = lab.sum(("y", "x")).resample(time="1MS").sum()
    for t, v in zip(por_mes.time.values, por_mes.values):
        print(f"   {str(t)[:7]}  {int(v):>7,} celdas-dia con fuego")
    print(f"escrito {out}")


if __name__ == "__main__":
    main()
