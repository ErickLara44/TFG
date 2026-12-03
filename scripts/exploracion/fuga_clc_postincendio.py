#!/usr/bin/env python3
"""¿El CORINE de 2018 ya trae quemados los incendios de train? (A3, 21-11)

Ignicion usa CLC_2018_* como estatica para todos los anyos. Las imagenes de
CLC 2018 son de 2017-2018, asi que una celda que ardio antes puede salir en el
inventario como matorral, con menos bosque o directamente como «zona quemada»
(clase 334, la 33 del cubo). Los positivos de train (2012-2020) estan justo en
celdas que ardieron, los negativos no: la variable delataria la etiqueta en
train (no en test, 2023-24, que es posterior a las imagenes).

Medida, por anyo de incendio:
  - cambio de proporcion de bosque, matorral, agricola y de transicion
    bosque-matorral (clase 324, la 29) entre CLC_2012 y CLC_2018, en las celdas
    de Espanya que ardieron (EFFIS, `is_fire`) frente a las que no;
  - proporcion de «zona quemada» (334) en CLC_2012 y CLC_2018 en esas celdas.
Control: los fuegos de 2019-2020, posteriores a las imagenes de 2018, no pueden
estar en CLC 2018, asi que su cambio debe parecerse al de fondo (salvo por las
celdas que arden mas de una vez).

Lee `is_fire` de un anyo de una vez (~400 MB en uint8): el cubo esta troceado en
bloques de 781 dias y leer por meses descomprimiria el mismo bloque 12 veces.

Con --etiqueta firms mide sobre la etiqueta real de ignicion: las celdas con
fuego NUEVO de FIRMS (`is_new_fire_firms`) en el anyo, en vez del area quemada
de EFFIS.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

RAIZ = Path(__file__).resolve().parents[2]
CUBO = "/Volumes/Erick /fireeye/data/IberFire.nc"
ANYOS = tuple(range(2012, 2021))
CLASES = {"bosque": "forest_proportion", "matorral": "scrub_proportion",
          "agricola": "agricultural_proportion", "transicion_324": "29"}
QUEMADA = "33"   # 334, zonas quemadas


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--etiqueta", choices=("effis", "firms"), default="effis")
    args = ap.parse_args()
    ds = xr.open_dataset(CUBO)
    if args.etiqueta == "firms":
        sys.path.insert(0, str(RAIZ))
        from src import config
        fuego = xr.open_dataset(config.PROCESSED_DIR / "is_fire_firms.nc")["is_new_fire_firms"]
    else:
        fuego = ds["is_fire"]
    esp = ds["is_spain"].values > 0.5
    disponibles = sorted(v for v in ds.data_vars if v.startswith("CLC_20")
                         and not v.split("_")[-1].isdigit())
    d = {c: ds[f"CLC_2018_{v}"].values - ds[f"CLC_2012_{v}"].values
         for c, v in CLASES.items()}
    q12, q18 = ds[f"CLC_2012_{QUEMADA}"].values, ds[f"CLC_2018_{QUEMADA}"].values
    anyo = fuego["time.year"].values
    res = {"etiqueta": args.etiqueta, "variables_clc_en_el_cubo": disponibles, "por_anyo": {}}
    for a in ANYOS:
        idx = np.where(anyo == a)[0]
        if not len(idx):
            continue
        bloque = fuego.isel(time=slice(idx[0], idx[-1] + 1)).values
        quemada = bloque.any(axis=0)
        del bloque
        q, f = quemada & esp, ~quemada & esp
        fila = {"celdas_quemadas": int(q.sum())}
        for c in CLASES:
            fila[f"delta_{c}_quemadas"] = float(np.nanmean(d[c][q])) if q.any() else None
            fila[f"delta_{c}_resto"] = float(np.nanmean(d[c][f]))
        for nombre, capa in (("2012", q12), ("2018", q18)):
            fila[f"zona_quemada_clc{nombre}_quemadas"] = float(np.nanmean(capa[q])) if q.any() else None
            fila[f"zona_quemada_clc{nombre}_resto"] = float(np.nanmean(capa[f]))
        res["por_anyo"][str(a)] = fila
        print(a, json.dumps(fila), flush=True)
    sufijo = "" if args.etiqueta == "effis" else "_firms"
    out = RAIZ / "outputs" / f"fuga_clc_postincendio{sufijo}.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"Escrito {out}")


if __name__ == "__main__":
    sys.exit(main())
