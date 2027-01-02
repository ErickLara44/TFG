#!/usr/bin/env python3
"""Escribe outputs/contornos_ccaa.json: los bordes de las comunidades, en km, para graficas.R.

R dibuja el mapa de r5 con lattice y no necesita asi ni el datacubo ni paquetes espaciales.

Uso (necesita data/datacube_static.nc):
    .venv/bin/python scripts/figuras/contornos_para_r.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import xarray as xr

import _estilo as E
from m_mapas_datos import contornos

SALIDA = E.OUTPUTS / "contornos_ccaa.json"


def main() -> None:
    with xr.open_dataset(E.RAIZ / "data" / "datacube_static.nc") as ds:
        ccaa = contornos(ds[["AutonomousCommunities"]].load())
    ccaa["geometry"] = ccaa.geometry.simplify_coverage(4000)
    salida = {}
    for _, c in ccaa.iterrows():
        partes = getattr(c.geometry, "geoms", [c.geometry])
        p = c.geometry.representative_point()
        salida[c.nombre] = {
            "area_km2": round(c.geometry.area / 1e6),
            "rotulo": [round(p.x / 1e3, 1), round(p.y / 1e3, 1)],
            "anillos": [[[round(x / 1e3, 1), round(y / 1e3, 1)] for x, y in g.exterior.coords]
                        for g in partes if g.area > 2e7],
        }
    SALIDA.write_text(json.dumps(salida, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"  ✓ {SALIDA.relative_to(E.RAIZ)}  ({len(salida)} comunidades, {SALIDA.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
