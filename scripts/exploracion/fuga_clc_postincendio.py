#!/usr/bin/env python3
"""¿El CORINE de 2018 ya trae quemados los incendios de 2016-2017? (A3, 21-11)

Ignicion usa CLC_2018_* como estatica para todos los anyos. Las imagenes de
CLC 2018 son de 2017-2018, asi que una celda que ardio en 2016-2017 puede salir
en el inventario como matorral o con menos bosque. Los positivos de esos anyos
estan justo en celdas que ardieron, los negativos no: la variable delataria la
etiqueta en train (no en test, 2023-24, que es posterior).

Medida: cambio de proporcion de bosque y matorral entre CLC_2012 y CLC_2018 en
las celdas de Espanya que ardieron (EFFIS, `is_fire`) en cada anyo, frente a las
que no ardieron. Control: los fuegos de 2019-2020, posteriores a las imagenes,
no pueden estar en CLC 2018, asi que su caida debe parecerse a la de fondo.

Lee del cubo las estaticas CLC y `is_fire` por anyos (troceado por bloques).
"""
import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

RAIZ = Path(__file__).resolve().parents[2]
CUBO = "/Volumes/Erick /fireeye/data/IberFire.nc"
ANYOS = (2012, 2013, 2016, 2017, 2019, 2020)


def main():
    ds = xr.open_dataset(CUBO)
    esp = ds["is_spain"].values > 0.5
    clases = [c for c in ("forest_proportion", "scrub_proportion", "agricultural_proportion")
              if f"CLC_2012_{c}" in ds and f"CLC_2018_{c}" in ds]
    disponibles = sorted(v for v in ds.data_vars if v.startswith("CLC_20"))
    d = {c: ds[f"CLC_2018_{c}"].values - ds[f"CLC_2012_{c}"].values for c in clases}
    anyo = ds["time.year"].values
    res = {"variables_clc_en_el_cubo": disponibles, "por_anyo": {}}
    for a in ANYOS:
        idx = np.where(anyo == a)[0]
        if not len(idx):
            continue
        quemada = np.zeros(esp.shape, bool)
        for i in range(idx[0], idx[-1] + 1, 31):          # por bloques de un mes
            bloque = ds["is_fire"].isel(time=slice(i, min(i + 31, idx[-1] + 1))).values
            quemada |= (np.nan_to_num(bloque) > 0).any(axis=0)
        q, f = quemada & esp, ~quemada & esp
        fila = {"celdas_quemadas": int(q.sum())}
        for c in clases:
            fila[f"delta_{c}_quemadas"] = float(np.nanmean(d[c][q])) if q.any() else None
            fila[f"delta_{c}_resto"] = float(np.nanmean(d[c][f]))
        res["por_anyo"][str(a)] = fila
        print(a, json.dumps(fila), flush=True)
    out = RAIZ / "outputs" / "fuga_clc_postincendio.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"Escrito {out}")


if __name__ == "__main__":
    sys.exit(main())
