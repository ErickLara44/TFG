"""Un .tar por mes de parches, para generarlos en Colab.

El disco de Colab se borra al cerrar la sesion y Drive va muy lento con cien mil
ficheros sueltos. Cada mes terminado se guarda en un .tar en Drive, junto a
estado.json, y la sesion siguiente sigue por donde iba.
"""
import os
import shutil
import tarfile
from pathlib import Path


def empaquetar_mes(out_dir, tar_dir, anyo: int, mes: int, rangos: dict) -> Path:
    """Mueve los parches del mes a `tar_dir/AAAA-MM.tar`.

    `rangos` es {split: (primer indice, siguiente al ultimo)}. Los ficheros
    locales se borran solo cuando el .tar ya esta entero en su sitio.
    """
    out_dir, tar_dir = Path(out_dir), Path(tar_dir)
    tar_dir.mkdir(parents=True, exist_ok=True)
    destino = tar_dir / f"{anyo}-{mes:02d}.tar"
    parcial = tar_dir / f"{destino.name}.tmp"
    ficheros = [p for split, (ini, fin) in rangos.items()
                for i in range(ini, fin)
                if (p := out_dir / split / f"patch_{i}.pt").exists()]
    with tarfile.open(parcial, "w") as t:
        for p in ficheros:
            t.add(p, arcname=f"{p.parent.name}/{p.name}")
    os.replace(parcial, destino)
    for p in ficheros:
        p.unlink()
    return destino


def recuperar_estado(out_dir, tar_dir) -> bool:
    """Trae estado.json de `tar_dir` a `out_dir`. False si no hay ninguno."""
    guardado = Path(tar_dir) / "estado.json"
    if not guardado.exists():
        return False
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(guardado, Path(out_dir) / "estado.json")
    return True
