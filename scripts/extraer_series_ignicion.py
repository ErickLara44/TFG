"""Extrae, de una pasada, la serie del pixel central de cada parche de ignicion.

La LSTM solo usa el pixel etiquetado (32, 32). Leer los ~132k parches cada epoca
desde el disco externo cuesta horas; leerlos UNA vez y guardar (T, C) por parche
deja el entrenamiento en memoria. Lo consume src/data/series_ignicion.py.

Uso: python scripts/extraer_series_ignicion.py [--salida RUTA]
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from baselines_ignicion import ESPERAS_REINTENTO
from src import config
from src.data.data_ignition_improved import build_channel_stats_arrays
from src.features import IGNITION_CHANNELS, IGNITION_FEATURES
from src.paths import esperar_soporte
from src.train import cargar_stats, indices_existentes


def _leer_estricto(ruta):
    """Lee EL MISMO fichero reintentando con espera; None si no hay forma.

    El disco externo falla de forma transitoria bajo carga (ver `_cargar` en
    baselines_ignicion.py). Sustituir el parche por un vecino cambiaria en
    silencio las muestras de la cache, asi que no se sustituye: se cuenta.
    """
    for espera in ESPERAS_REINTENTO:
        try:
            return torch.load(ruta, weights_only=False)
        except Exception:
            # Volumen desmontado: se espera y el siguiente intento lee el mismo
            # fichero. Ver src.paths.esperar_soporte.
            esperar_soporte(Path(ruta).parent)
            time.sleep(espera)
    try:
        return torch.load(ruta, weights_only=False)
    except Exception:
        return None


def extraer_split(split_dir: Path, fill: torch.Tensor, max_fraccion: float = 0.01) -> dict:
    """Serie central de cada parche de `split_dir`.

    Devuelve x (N, T, C) float32, y (N,) float32, parche (N,) int64 con el
    numero de cada parche leido, e ilegibles (lista de numeros no leidos). Si los
    ilegibles superan `max_fraccion` de los intentados se lanza RuntimeError: una
    cache con huecos de tamanyo desconocido no es comparable con las demas.
    """
    idx = indices_existentes(split_dir, verbose=False)
    xs, ys, parches, ilegibles = [], [], [], []
    for n in idx:
        d = _leer_estricto(split_dir / f"patch_{n}.pt")
        if d is None:
            ilegibles.append(n)
            continue
        x = d["x"]
        # El relleno es sobre el parche entero y ANTES de cortar, igual que en
        # PrecomputedIgnitionDataset: asi el valor central es identico.
        x = torch.where(torch.isnan(x), fill.view(1, -1, 1, 1), x)
        h, w = x.shape[-2:]
        xs.append(x[:, :, h // 2, w // 2].numpy().astype(np.float32))
        ys.append(float(d["y"]))
        parches.append(n)

    if ilegibles:
        print(f"   {split_dir.name}: {len(ilegibles)} de {len(idx)} parches ilegibles")
    if not xs or len(ilegibles) > max(1, int(max_fraccion * len(idx))):
        raise RuntimeError(
            f"{len(ilegibles)} parches ilegibles de {len(idx)} en "
            f"'{split_dir.name}': mas del {100 * max_fraccion:.0f}% del conjunto."
        )
    return {"x": np.stack(xs), "y": np.array(ys, dtype=np.float32),
            "parche": np.array(parches, dtype=np.int64), "ilegibles": ilegibles}


def _guardar_atomico(ruta: Path, **arrays) -> None:
    """np.savez a un temporal y os.replace: un corte del disco externo a mitad
    de escritura no deja un npz truncado con el nombre definitivo."""
    tmp = ruta.with_name(ruta.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, ruta)


def ensamblar(salida: Path, patches: Path, fill: torch.Tensor,
              max_fraccion: float = 0.01) -> None:
    """Extrae los tres splits y escribe la cache final.

    Cada split se guarda en `<salida>.<split>.npz` en cuanto se extrae: una
    desconexion del disco o un RuntimeError en test no tiran horas de train y
    val. En una nueva corrida los splits ya guardados se reutilizan sin leer
    ni un parche. El fichero final solo aparece con los tres presentes.
    """
    splits = ("train", "val", "test")
    for split in splits:
        parcial = salida.with_name(f"{salida.stem}.{split}.npz")
        if parcial.exists():
            print(f"{split}: ya extraido en {parcial}, se reutiliza")
            continue
        r = extraer_split(patches / split, fill, max_fraccion)
        _guardar_atomico(parcial, x=r["x"], y=r["y"], parche=r["parche"])
        print(f"{split}: {len(r['y']):,} series, {len(r['ilegibles'])} ilegibles")

    out = {"canales": np.array(IGNITION_CHANNELS)}
    for split in splits:
        with np.load(salida.with_name(f"{salida.stem}.{split}.npz")) as f:
            out[f"{split}_x"], out[f"{split}_y"], out[f"{split}_parche"] = (
                f["x"], f["y"], f["parche"])
    _guardar_atomico(salida, **out)
    print(f"Escrito {salida}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--patches",
                    default=str(config.PROCESSED_DIR / "patches_temporal_strict_FULL"))
    ap.add_argument("--salida", default=str(config.PROCESSED_DIR / "series_ignicion.npz"))
    args = ap.parse_args()

    fill = build_channel_stats_arrays(IGNITION_FEATURES, cargar_stats())["fill"]
    ensamblar(Path(args.salida), Path(args.patches), fill)


if __name__ == "__main__":
    main()
