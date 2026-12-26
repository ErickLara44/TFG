#!/usr/bin/env python3
"""Comprueba que los parches generados en Colab son los del conjunto v3.

Compara cada .tar mensual con una referencia sacada de los parches con los que
se hizo la memoria: cuantos parches tiene cada mes y split, con que numeros, y
unas cuantas muestras enteras. Se acepta una diferencia de redondeo (los senos y
cosenos de otro procesador pueden cambiar en la ultima cifra) y se informa.

    python scripts/comprobar_parches.py --tars DIR --referencia referencia_v3.pt
"""
import argparse
import io
import sys
import tarfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.parche_comprimido import descomprimir

TOLERANCIA = 1e-5


def _abrir(datos):
    if "x_zip" in datos:
        datos["x"] = descomprimir(datos.pop("x_zip"), datos.pop("x_forma"))
    return datos


def comprobar(tar_dir, referencia):
    """(lista de fallos, resumen)."""
    fallos = []
    resumen = {"meses": 0, "parches": 0, "parches_comparados": 0, "identicos": 0,
               "diferencia_maxima": 0.0}
    for mes, splits in referencia["meses"].items():
        ruta = Path(tar_dir) / f"{mes}.tar"
        if not ruta.exists():
            fallos.append(f"{mes}: falta el .tar")
            continue
        resumen["meses"] += 1
        with tarfile.open(ruta) as t:
            nombres = set(t.getnames())
            resumen["parches"] += len(nombres)
            for split, (ini, n) in splits.items():
                esperados = {f"{split}/patch_{i}.pt" for i in range(ini, ini + n)}
                hay = {x for x in nombres if x.startswith(f"{split}/")}
                if hay != esperados:
                    fallos.append(f"{mes}: {split} tiene {len(hay)} parches y la "
                                  f"referencia {n}, desde el {ini}")
            for nombre, ref in referencia["parches"].get(mes, {}).items():
                if nombre not in nombres:
                    fallos.append(f"{mes}: no esta {nombre}")
                    continue
                p = _abrir(torch.load(io.BytesIO(t.extractfile(nombre).read())))
                ref = _abrir(dict(ref))
                resumen["parches_comparados"] += 1
                distintas = [k for k in ("time_index", "cy", "cx") if p[k] != ref[k]]
                if not torch.equal(p["y"], ref["y"]):
                    distintas.append("y")
                if distintas:
                    fallos.append(f"{mes}: {nombre} es otra muestra "
                                  f"({', '.join(distintas)} no coincide)")
                    continue
                if torch.equal(p["x"], ref["x"]):
                    resumen["identicos"] += 1
                    continue
                if p["x"].shape != ref["x"].shape:
                    fallos.append(f"{mes}: {nombre} tiene forma {tuple(p['x'].shape)}")
                    continue
                # Relativa a la magnitud del valor, con suelo 1 (los canales van
                # de senos en [-1, 1] a presiones de 1.000).
                dif = ((p["x"] - ref["x"]).abs() / ref["x"].abs().clamp(min=1)).max().item()
                resumen["diferencia_maxima"] = max(resumen["diferencia_maxima"], dif)
                if not dif <= TOLERANCIA:   # tambien si es NaN
                    fallos.append(f"{mes}: {nombre} difiere hasta {dif:.3g}")
    return fallos, resumen


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tars", required=True)
    ap.add_argument("--referencia", required=True)
    args = ap.parse_args()
    fallos, r = comprobar(args.tars, torch.load(args.referencia))
    print(f"{r['meses']} meses, {r['parches']:,} parches. Comparados enteros "
          f"{r['parches_comparados']}: {r['identicos']} identicos bit a bit, diferencia "
          f"relativa maxima {r['diferencia_maxima']:.2g}")
    for f in fallos[:20]:
        print(f"❌ {f}")
    if fallos:
        sys.exit(f"{len(fallos)} fallos: no entrenes con estos parches.")
    print("✅ Son los parches v3.")


if __name__ == "__main__":
    main()
