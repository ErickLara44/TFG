#!/usr/bin/env python3
"""Une los meses de construir_cubo.py y las estaticas en un cubo como IberFire.nc.

    python scripts/ensamblar_cubo_nuevo.py --meses DIR --desde 2025-07 --hasta 2025-08 \\
        --estaticas datos/datacube_static.nc --out datos/IberFire_2025.nc
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ingesta.cubo import VARIABLES_DINAMICAS


def ficheros_de(directorio, desde, hasta):
    """Un fichero por mes. Solo el ultimo puede estar a medias (cubo_AAAAMM_hastaDD)."""
    rutas = []
    meses = pd.period_range(desde, hasta, freq="M")
    for m in meses:
        entero = Path(directorio) / f"cubo_{m.strftime('%Y%m')}.nc"
        if entero.exists():
            rutas.append(entero)
            continue
        parciales = sorted(Path(directorio).glob(f"cubo_{m.strftime('%Y%m')}_hasta*.nc"))
        if parciales and m == meses[-1]:
            rutas.append(parciales[-1])
            continue
        raise SystemExit(f"Falta el mes {m} en {directorio}.")
    return rutas


def ensamblar(rutas, estaticas, out):
    meses = [xr.open_dataset(r, chunks={"time": 8}) for r in rutas]
    dinamicas = xr.concat(meses, dim="time")
    dias = pd.DatetimeIndex(dinamicas.time.values)
    if not dias.equals(pd.date_range(dias[0], dias[-1])):
        raise SystemExit("Los meses no forman una serie diaria sin huecos.")
    est = xr.open_dataset(estaticas)
    for eje in ("y", "x"):
        if not np.array_equal(est[eje].values, dinamicas[eje].values):
            raise SystemExit(f"El eje {eje} de los meses no es el de las estaticas.")
    faltan = set(VARIABLES_DINAMICAS) - set(dinamicas.data_vars)
    if faltan:
        raise SystemExit(f"Faltan variables: {sorted(faltan)}")
    cubo = est.drop_vars([v for v in est.data_vars if v in dinamicas]).load()
    cubo = cubo.assign({v: dinamicas[v] for v in VARIABLES_DINAMICAS})
    troceado = (min(31, len(dias)), min(230, cubo.sizes["y"]), min(297, cubo.sizes["x"]))
    for v in cubo.variables:
        cubo[v].encoding = {}
    out = Path(out)
    tmp = out.with_suffix(".tmp")
    cubo.to_netcdf(tmp, encoding={v: {"zlib": True, "complevel": 1, "chunksizes": troceado}
                                  for v in VARIABLES_DINAMICAS})
    tmp.replace(out)
    return dias


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for n in ("--meses", "--desde", "--hasta", "--estaticas", "--out"):
        ap.add_argument(n, required=True)
    a = ap.parse_args()
    dias = ensamblar(ficheros_de(a.meses, a.desde, a.hasta), a.estaticas, a.out)
    print(f"{a.out}: {len(dias)} dias, {dias[0]:%Y-%m-%d} a {dias[-1]:%Y-%m-%d}, "
          f"{Path(a.out).stat().st_size / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
