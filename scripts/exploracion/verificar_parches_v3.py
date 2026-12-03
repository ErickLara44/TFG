#!/usr/bin/env python3
"""Los parches v3 llevan lo que dice su contrato, comprobado contra el cubo (03-12).

Para los primeros parches de train (2012), en el pixel central:
  - la fecha t0 se recupera casando la serie de t2m_mean (3 dias) con el cubo;
  - NDVI y LAI son los del cubo en t0-20 .. t0-2-20 (RETARDO_VEGETACION);
  - los canales CLC_2018_* llevan CLC_2006 (inventario de 2012);
  - surface_pressure_mean no esta a 0 hPa (relleno por la media);
  - un positivo arde en t0+1 y no ardia en t0, y nada ardia en t0 a <= 2 celdas;
    un negativo no arde en t0+1 ni tiene fuego en t0 a <= 2 celdas.

    python scripts/exploracion/verificar_parches_v3.py --n 60
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import xarray as xr

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

from src import config  # noqa: E402
from src.data.data_ignition_improved import IgnitionDataset  # noqa: E402
from src.features import (IGNITION_CHANNELS, RETARDO_VEGETACION,  # noqa: E402
                          apply_transform, inventario_clc)

PARCHES = Path("/Volumes/Erick /fireeye/data/patches_temporal_strict_FULL_v3/train")
CUBO = "/Volumes/Erick /fireeye/data/IberFire.nc"
DESDE, HASTA = "2011-12-15", "2012-04-30"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    args = ap.parse_args()

    ds = xr.open_dataset(CUBO).sel(time=slice(DESDE, HASTA))
    fuego = xr.open_dataset(config.PROCESSED_DIR / "is_fire_firms.nc")["is_fire_firms"] \
        .sel(time=slice(DESDE, HASTA))
    t2m = apply_transform("t2m_mean", ds["t2m_mean"].values.astype(np.float32))
    veg = {v: ds[v].values.astype(np.float32) for v in ("NDVI", "LAI")}
    dias = ds.time.values
    fdias = {d: i for i, d in enumerate(fuego.time.values)}
    fz = fuego.values > 0
    c = {n: IGNITION_CHANNELS.index(n) for n in
         ("t2m_mean", "NDVI", "LAI", "CLC_2018_forest_proportion", "surface_pressure_mean")}
    R = IgnitionDataset.RADIO_FUEGO_ACTIVO
    r = RETARDO_VEGETACION

    fallos, comprobados, sin_fecha = [], 0, 0
    for k in range(args.n):
        p = PARCHES / f"patch_{k}.pt"
        if not p.exists():
            continue
        d = torch.load(p, weights_only=False)
        x, y, cy, cx = d["x"].numpy(), float(d["y"]), d["cy"], d["cx"]
        serie = x[:, c["t2m_mean"], 32, 32]
        cands = [t for t in range(2 + r, len(dias) - 1)
                 if np.allclose(t2m[t - 2:t + 1, cy, cx], serie, atol=1e-3)]
        if len(cands) != 1:
            sin_fecha += 1
            continue
        t = cands[0]
        comprobados += 1
        anyo = int(str(dias[t])[:4])
        e = []
        for v in ("NDVI", "LAI"):
            cubo = veg[v][t - 2 - r:t + 1 - r, cy, cx]
            ok = ~np.isnan(cubo)
            if ok.any() and not np.allclose(x[:, c[v], 32, 32][ok], cubo[ok], atol=1e-4):
                e.append(f"{v} no es el de t0-{r}")
        clc = float(ds[f"{inventario_clc(anyo)}_forest_proportion"].values[cy, cx])
        if not np.isnan(clc) and abs(float(x[-1, c["CLC_2018_forest_proportion"], 32, 32]) - clc) > 1e-4:
            e.append(f"CLC no es {inventario_clc(anyo)}")
        if float(x[:, c["surface_pressure_mean"]].min()) < 500:
            e.append("presion < 500 hPa")
        tf = fdias.get(dias[t])
        if tf is None or tf + 1 >= len(fz):
            e.append("sin etiqueta FIRMS en t0")
        else:
            cerca = fz[tf, max(cy - R, 0):cy + R + 1, max(cx - R, 0):cx + R + 1].any()
            arde = bool(fz[tf + 1, cy, cx])
            if cerca:
                e.append("fuego activo a <= 2 celdas en t0")
            if (y == 1.0) != arde:
                e.append(f"etiqueta {y} pero FIRMS en t0+1 = {arde}")
        if e:
            fallos.append((k, str(dias[t])[:10], e))

    print(f"{comprobados} parches comprobados, {sin_fecha} sin fecha unica, {len(fallos)} con fallos")
    for f in fallos[:20]:
        print("  ", f)
    return 1 if fallos or not comprobados else 0


if __name__ == "__main__":
    sys.exit(main())
