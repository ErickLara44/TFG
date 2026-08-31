#!/usr/bin/env python3
"""Verifica los parches precomputados contra el registro de variables.

Por que hace falta
------------------
El disco externo tiene el mapa de objetos de APFS corrupto y bloques que no se
leen. Comprobado empiricamente: `torch.load` NO detecta la corrupcion -- se le
dio un .pt con 256 bytes alterados en el centro y devolvio un tensor con la
forma correcta, sin NaN, y con los valores mal. Es decir, un parche danyado
entra al entrenamiento sin avisar.

Que comprueba
-------------
  1. Que el fichero se lee (los bloques danyados dan OSError)
  2. Que la forma es (T, C, 64, 64) con C = numero de canales del registro
  3. Que no hay valores no finitos
  4. Que cada canal cae dentro de un sobre generoso alrededor de su rango
     fisico, tomado de src/features.py y con las transformaciones aplicadas

El punto 4 detecta corrupcion GRUESA, que es la que producen los bytes
aleatorios: temperaturas de 1.500, humedades negativas. Corrupcion que caiga
dentro de rango pasa el filtro; esto no es una garantia, es el limite de lo que
se puede comprobar sin haber guardado una suma de verificacion al generar.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import (IGNITION_CHANNELS, IGNITION_FEATURES, REGISTRY,
                          Transform, channel_names)

HOLGURA = 10.0   # el sobre es 10x el rango fisico: buscamos disparates, no matices


def sobres():
    """(min, max) admisible por canal, ya con la transformacion aplicada."""
    lo, hi = [], []
    for nombre in IGNITION_FEATURES:
        f = REGISTRY[nombre]
        if f.transform is Transform.CIRCULAR_DEG:
            for _ in range(2):
                lo.append(-1.5); hi.append(1.5)
            continue
        a, b = f.vmin, f.vmax
        if f.transform is Transform.LOG1P:
            a, b = np.log1p(max(a, 0.0)), np.log1p(b)
        elif f.transform is Transform.OFFSET_K:
            a, b = a + 273.15, b + 273.15
        margen = HOLGURA * max(abs(b - a), 1.0)
        lo.append(a - margen); hi.append(b + margen)
    return np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="directorio patches_*_FULL")
    ap.add_argument("--limite", type=int, default=0,
                    help="verificar solo N por split (0 = todos)")
    args = ap.parse_args()

    lo, hi = sobres()
    nombres = channel_names(IGNITION_FEATURES)
    base = Path(args.dir)
    print(f"canales esperados: {len(IGNITION_CHANNELS)}\n")

    total_mal = 0
    exclusiones = {}
    for split in ("train", "val", "test"):
        d = base / split
        if not d.is_dir():
            continue
        ficheros = sorted(d.glob("patch_*.pt"))
        if args.limite:
            ficheros = ficheros[:args.limite]
        ilegibles, forma_mal, no_finitos, fuera = [], [], [], []

        for i, f in enumerate(ficheros):
            if i % 5000 == 0:
                print(f"  {split}: {i:,}/{len(ficheros):,}", flush=True)
            try:
                x = torch.load(f, weights_only=False)["x"]
            except Exception as e:
                ilegibles.append((f.name, type(e).__name__))
                continue
            if x.ndim != 4 or x.shape[1] != len(IGNITION_CHANNELS) or x.shape[2:] != (64, 64):
                forma_mal.append((f.name, tuple(x.shape)))
                continue
            a = x.numpy().astype(np.float64)
            if not np.isfinite(a).all():
                no_finitos.append(f.name)
                continue
            mn = a.min(axis=(0, 2, 3)); mx = a.max(axis=(0, 2, 3))
            malos = np.where((mn < lo) | (mx > hi))[0]
            if len(malos):
                c = int(malos[0])
                fuera.append((f.name, nombres[c], float(mn[c]), float(mx[c])))

        # La lista se escribe para que el entrenamiento pueda descartarlos sin
        # repetir esta pasada, que son 230 GB de lectura. [R58]
        malos_ids = []
        for lista in (ilegibles, forma_mal):
            malos_ids += [int(x[0].split("_")[1].split(".")[0]) for x in lista]
        malos_ids += [int(n.split("_")[1].split(".")[0]) for n in no_finitos]
        malos_ids += [int(x[0].split("_")[1].split(".")[0]) for x in fuera]
        if malos_ids:
            exclusiones[split] = sorted(set(malos_ids))

        mal = len(ilegibles) + len(forma_mal) + len(no_finitos) + len(fuera)
        total_mal += mal
        print(f"\n{split}: {len(ficheros):,} parches, {mal} con problemas")
        for etiqueta, lista in (("ilegibles", ilegibles), ("forma incorrecta", forma_mal),
                                ("valores no finitos", no_finitos), ("fuera de rango", fuera)):
            if lista:
                print(f"  {etiqueta}: {len(lista)}")
                for x in lista[:5]:
                    print(f"     {x}")
        print()

    if exclusiones:
        destino = base / "parches_ilegibles.json"
        destino.write_text(json.dumps(exclusiones, indent=2))
        print(f"📝 Lista de exclusiones escrita en {destino}")

    print("=" * 60)
    print("✅ Sin problemas detectados." if total_mal == 0
          else f"⚠️  {total_mal} parches con problemas.")
    print("Recuerda: esto detecta corrupcion gruesa. Un bloque danyado que caiga\n"
          "dentro de rango pasaria inadvertido.")
    return 1 if total_mal else 0


if __name__ == "__main__":
    sys.exit(main())
