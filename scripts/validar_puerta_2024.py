#!/usr/bin/env python3
"""La puerta: reconstruye feb/jul/oct de 2024 y compara contra el cubo publicado.

    ./.venv/bin/python scripts/validar_puerta_2024.py

Codigo de salida 0 si pasa (con o sin aviso), 1 si para. Escribe el detalle en
outputs/validacion_2024_reconstruido.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.ingesta.cubo import VARIABLES_DINAMICAS
from src.ingesta.puerta import comparar_variable, veredicto
from src.paths import processed_dir

MESES_DE_CONTROL = [(2024, 2), (2024, 7), (2024, 10)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reconstruido", default=None,
                    help="directorio con los cubo_2024MM.nc de construir_cubo.py")
    args = ap.parse_args()

    reconstruido = Path(args.reconstruido) if args.reconstruido \
        else processed_dir() / "cubo_nuevo"
    referencia = xr.open_dataset(config.DATACUBE_PATH)
    stats = json.loads((processed_dir() / "ignition_stats.json").read_text())
    mascara_espana = referencia["is_spain"].values.astype(bool)

    resultados: list[dict] = []
    informativos: list[dict] = []   # no entran en el veredicto, se reportan
    for anyo, mes in MESES_DE_CONTROL:
        ruta = reconstruido / f"cubo_{anyo}{mes:02d}.nc"
        if not ruta.exists():
            raise SystemExit(
                f"Falta {ruta}. Reconstruye los meses de control primero:\n"
                f"  ./.venv/bin/python scripts/construir_cubo.py "
                f"--desde {anyo}-{mes:02d} --hasta {anyo}-{mes:02d}")
        nuevo = xr.open_dataset(ruta)
        dias = nuevo.time.values

        for nombre in VARIABLES_DINAMICAS:
            a = nuevo[nombre].values
            b = referencia[nombre].sel(time=dias).values
            # La mascara 2D se repite por dia para casar con (time, y, x).
            mascara = np.broadcast_to(mascara_espana, a.shape)
            r = comparar_variable(a, b, mascara, nombre,
                                  stats.get(nombre, {"mean": 0.0, "std": 1.0}))
            r["mes"] = f"{anyo}-{mes:02d}"
            resultados.append(r)
            print(f"   {r['mes']}  {nombre:28s} {r['veredicto']}")

        # LST se ingiere por las dos colecciones (ver ruling en la Task 5). La vieja ya se
        # ha comparado arriba como criterio; la nueva se mide en sigmas y se REPORTA, sin
        # entrar en el veredicto: un cambio de producto no es un fallo de la cadena.
        ruta_v3 = reconstruido / f"cubo_{anyo}{mes:02d}_lst_v3.nc"
        if ruta_v3.exists():
            lst_v3 = xr.open_dataset(ruta_v3)["LST"].values
            b = referencia["LST"].sel(time=dias).values
            mascara = np.broadcast_to(mascara_espana, lst_v3.shape)
            sigma = stats.get("LST", {"std": 1.0})["std"] or 1.0
            finitos = np.isfinite(lst_v3) & np.isfinite(b) & mascara
            desviacion = float(np.median(np.abs(lst_v3[finitos] - b[finitos])) / sigma)
            informativos.append({"mes": f"{anyo}-{mes:02d}", "variable": "LST (3 km V3)",
                                 "desviacion_sigma": desviacion, "veredicto": "informativo"})
            print(f"   {anyo}-{mes:02d}  {'LST (3 km V3)':28s} "
                  f"{desviacion:.3f} sigma (informativo)")

    global_ = veredicto(resultados)
    salida = config.OUTPUTS_DIR / "validacion_2024_reconstruido.json"
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(
        {"meses": [f"{a}-{m:02d}" for a, m in MESES_DE_CONTROL],
         "veredicto": global_, "variables": resultados,
         "informativos": informativos},
        indent=2, ensure_ascii=False))

    print(f"\nveredicto: {global_}  ->  {salida}")
    if global_ == "para":
        culpables = sorted({r["variable"] for r in resultados
                            if r["veredicto"] == "para"})
        print(f"Variables que paran la ejecucion: {', '.join(culpables)}")
        print("Si son NDVI o LAI, la spec manda pasar al enfoque B "
              "(homogeneizar 2023-26). Si son de ERA5, la cadena esta mal.")
        if "RH_min" in culpables or "RH_max" in culpables:
            print("RH_min/RH_max no reproduce: sospecha primero la variante de la "
                  "constante de Magnus -- el paper dice 'formula de Magnus' sin fijar "
                  "constantes -- antes que el huso horario o la regrilla.")
    return 1 if global_ == "para" else 0


if __name__ == "__main__":
    raise SystemExit(main())
