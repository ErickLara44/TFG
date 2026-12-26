#!/usr/bin/env python3
"""Busqueda de la configuracion de la ConvLSTM de ignicion, pensada para Colab.

Las reglas se fijan antes de entrenar, para que la cifra final se pueda defender:

  Ronda 1. Las configuraciones de CONFIGURACIONES, semilla 42. `base` es la de la
           memoria, repetida aqui para comparar en la misma maquina.
  Ronda 2. Las dos mejores en validacion y la base, con las semillas 1 y 2. Entre
           las dos semillas de la memoria hay 0,012 de AUPRC de validacion: con
           una sola se elegiria por suerte.
  Elegida. La de mayor AUPRC MEDIO de validacion de las tres semillas.
  Test.    Se mira una sola vez, con la elegida y la base.

Cada entrenamiento terminado deja su JSON en --modelos-dir y no se repite: si la
sesion se corta, se relanza el mismo comando.

    python scripts/buscar_convlstm.py --ronda 1 --patches DIR --modelos-dir DIR
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

BASE = {"epochs": 30, "paciencia": 5, "lr": 1e-3, "weight-decay": 0.01,
        "hidden": "64,128", "dropout": 0.2, "calentamiento": 0, "batch-size": 16}
# La base se sobreajusta desde la epoca 3. Todas las demas parten de un lr menor
# que sube una epoca y baja a cero en 12, y cambian como mucho una cosa mas.
LENTA = {"lr": 3e-4, "calentamiento": 1, "epochs": 12}
CONFIGURACIONES = {
    "base": {},
    "lenta": LENTA,
    "pequena": {**LENTA, "hidden": "32,64"},
    "dropout": {**LENTA, "dropout": 0.4},
    "muy_lenta": {**LENTA, "lr": 1e-4},
    "minima": {**LENTA, "hidden": "16,32"},
    "decaimiento": {**LENTA, "weight-decay": 0.1},
    "corta": {**LENTA, "lr": 1e-3, "epochs": 8},
}
SEMILLA_1, SEMILLAS_2 = 42, (1, 2)
N_FINALISTAS = 2


def argumentos(nombre, semilla):
    """Argumentos de src.train para una configuracion."""
    pares = {**BASE, **CONFIGURACIONES[nombre], "semilla": semilla}
    return [str(t) for k, v in pares.items() for t in (f"--{k}", v)]


def leer_resultados(modelos_dir):
    """{(configuracion, semilla): metricas}."""
    res = {}
    for nombre in CONFIGURACIONES:
        for semilla in (SEMILLA_1, *SEMILLAS_2):
            f = Path(modelos_dir) / f"metricas_{nombre}_s{semilla}.json"
            if f.exists():
                res[nombre, semilla] = json.loads(f.read_text())
    return res


def finalistas(res):
    """La base y las dos mejores de la ronda 1, de mejor a peor."""
    otras = sorted((n for n in CONFIGURACIONES if n != "base"),
                   key=lambda n: -res[n, SEMILLA_1]["auprc"])
    return ["base", *otras[:N_FINALISTAS]]


def pendientes(ronda, modelos_dir):
    res = leer_resultados(modelos_dir)
    faltan = [(n, SEMILLA_1) for n in CONFIGURACIONES if (n, SEMILLA_1) not in res]
    if ronda == 1:
        return faltan
    if faltan:
        raise SystemExit(f"Termina antes la ronda 1: faltan {[n for n, _ in faltan]}")
    return [(n, s) for s in SEMILLAS_2 for n in finalistas(res) if (n, s) not in res]


def medias(res):
    """AUPRC medio de validacion de las configuraciones con las tres semillas."""
    semillas = (SEMILLA_1, *SEMILLAS_2)
    return {n: sum(res[n, s]["auprc"] for s in semillas) / len(semillas)
            for n in CONFIGURACIONES if all((n, s) in res for s in semillas)}


def ganadora(res):
    m = medias(res)
    if len(m) < 1 + N_FINALISTAS:
        raise SystemExit("Termina antes la ronda 2: no hay tres semillas de cada finalista.")
    return max(m, key=lambda n: (m[n], n == "base"))


def preparar_parches(tar_dir, referencia, destino, splits):
    """Extrae de los .tar mensuales los splits pedidos y comprueba el recuento."""
    tar_dir, destino = Path(tar_dir), Path(destino)
    meses = {m: {s: r for s, r in d.items() if s in splits}
             for m, d in referencia["meses"].items()}
    meses = {m: d for m, d in meses.items() if d}
    faltan = [m for m in meses if not (tar_dir / f"{m}.tar").exists()]
    if faltan:
        raise SystemExit(f"La generacion de parches no ha terminado: faltan {len(faltan)} "
                         f"de {len(meses)} meses, desde {faltan[0]}.")
    destino.mkdir(parents=True, exist_ok=True)
    for mes, d in meses.items():
        hecho = destino / f".{mes}_{'_'.join(sorted(d))}"
        if hecho.exists():
            continue
        with tarfile.open(tar_dir / f"{mes}.tar") as t:
            t.extractall(destino, filter="data",
                         members=[x for x in t if x.name.split("/")[0] in d])
        for split, (ini, n) in d.items():
            hay = sum((destino / split / f"patch_{i}.pt").exists() for i in range(ini, ini + n))
            if hay != n:
                raise SystemExit(f"{mes}: {split} tiene {hay} parches y deberia tener {n}.")
        hecho.touch()
    shutil.copyfile(tar_dir / "estado.json", destino / "estado.json")


def tabla(res):
    print(f"\n{'configuracion':14s}{'semilla':>8s}{'AUPRC val':>11s}{'epoca':>7s}{'minutos':>9s}")
    for (n, s), d in sorted(res.items(), key=lambda x: -x[1]["auprc"]):
        print(f"{n:14s}{s:8d}{d['auprc']:11.4f}{d['epoca_elegida'] + 1:7d}"
              f"{d.get('minutos', float('nan')):9.0f}")
    for n, m in sorted(medias(res).items(), key=lambda x: -x[1]):
        print(f"media de 3 semillas, {n}: {m:.4f}")


def entrenar(nombre, semilla, args):
    etiqueta = f"_colab_{nombre}_s{semilla}"
    print(f"\n=== {nombre}, semilla {semilla}: {CONFIGURACIONES[nombre] or 'la de la memoria'}",
          flush=True)
    t0 = time.time()
    # --sobrescribir: si hay checkpoint sin JSON, la corrida se corto al cerrar.
    subprocess.run([sys.executable, "-u", "-m", "src.train", "--arquitectura", "convlstm",
                    "--patches", args.patches, "--modelos-dir", args.modelos_dir,
                    "--aumento-centrado", "--etiqueta", etiqueta, "--sobrescribir",
                    "--workers", str(args.workers), *(["--amp"] if args.amp else []),
                    *argumentos(nombre, semilla)], cwd=RAIZ, check=True)
    m = json.loads((RAIZ / "outputs" / f"ignition_metrics_v2{etiqueta}.json").read_text())
    m["minutos"] = (time.time() - t0) / 60
    (Path(args.modelos_dir) / f"metricas_{nombre}_s{semilla}.json").write_text(
        json.dumps(m, indent=2))


def evaluar_test(args):
    res = leer_resultados(args.modelos_dir)
    elegida = ganadora(res)
    print(f"Elegida en validacion: {elegida}")
    for nombre in dict.fromkeys([elegida, "base"]):
        valores = []
        for s in (SEMILLA_1, *SEMILLAS_2):
            out = Path(args.modelos_dir) / f"test_{nombre}_s{s}.json"
            if not out.exists():
                ck = Path(args.modelos_dir) / f"ignition_convlstm_v2_colab_{nombre}_s{s}.pth"
                subprocess.run([sys.executable, "scripts/evaluate_ignition.py", "--data_dir",
                                args.patches, "--model_path", str(ck), "--split", "test",
                                "--out", str(out)], cwd=RAIZ, check=True)
            valores.append(json.loads(out.read_text())["auprc"])
        print(f"TEST {nombre}: media {sum(valores) / len(valores):.4f}  "
              f"semillas {[round(v, 4) for v in valores]}")
    print("Referencias de la memoria: ConvLSTM 0,710 por semilla, XGBoost 0,744.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ronda", choices=["preparar", "1", "2", "test", "tabla"], required=True)
    ap.add_argument("--modelos-dir", required=True)
    ap.add_argument("--patches", default="/content/parches")
    ap.add_argument("--tars", help="con --ronda preparar y test")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--amp", action="store_true", help="precision mixta (solo GPU)")
    args = ap.parse_args()
    Path(args.modelos_dir).mkdir(parents=True, exist_ok=True)
    if args.ronda in ("preparar", "test"):
        import torch
        ref = torch.load(RAIZ / "colab" / "datos" / "referencia_v3.pt")
        if args.ronda == "test":
            ganadora(leer_resultados(args.modelos_dir))   # antes de extraer nada
        splits = ("train", "val") if args.ronda == "preparar" else ("test",)
        preparar_parches(args.tars, ref, args.patches, splits)
        print(f"Parches listos en {args.patches}: {', '.join(splits)}")
    if args.ronda in ("1", "2"):
        cola = pendientes(int(args.ronda), args.modelos_dir)
        for i, (nombre, semilla) in enumerate(cola):
            entrenar(nombre, semilla, args)
            tabla(leer_resultados(args.modelos_dir))
            print(f"Quedan {len(cola) - i - 1} entrenamientos en esta ronda.", flush=True)
    if args.ronda == "test":
        evaluar_test(args)
    if args.ronda == "tabla" or (args.ronda in ("1", "2") and not cola):
        tabla(leer_resultados(args.modelos_dir))


if __name__ == "__main__":
    main()
