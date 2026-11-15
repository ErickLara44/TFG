#!/usr/bin/env python3
"""Reune los resultados por semilla en outputs/ablaciones_{tarea}.json.

Las Tasks 9-12 escriben un JSON pequenyo por corrida; aqui se resumen como
media y sigma (ddof=1) entre semillas. La Task 13 construye las tablas y la
figura de la memoria a partir de este fichero.

Si falta un fichero esperado el script se detiene nombrandolo: un resumen de 3
semillas presentado como de 4 seria un numero equivocado en la memoria.

Uso:
    python scripts/resumen_ablaciones.py --tarea {ignicion,propagacion}
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.metrics import resumen_semillas

MET_IGNICION = ("auprc", "auroc", "precision", "recall", "f1", "fpr", "tp", "fp", "fn", "tn")
MET_PROPAGACION = ("auprc", "precision", "recall", "f1", "iou", "tp", "fp", "fn")

# arquitectura -> [(semilla, test, validacion)] relativos a outputs/
SEMILLAS_IGNICION = {
    "convlstm": [(42, "test_results_v2.json", "ignition_metrics_v2.json")],
    "cnn": [(42, "test_results_cnn.json", "ignition_metrics_cnn.json")],
    "lstm": [
        (s, f"test_results_lstm_s{s}.json", f"ignition_metrics_lstm_s{s}.json")
        for s in (42, 1, 2)
    ],
}


def _exige_claves(ruta: Path, d: dict, claves) -> None:
    for k in claves:
        if k not in d:
            raise SystemExit(f"falta la clave {k!r} en {ruta}")


def _leer_json(ruta: Path, claves=()) -> dict:
    if not ruta.exists():
        raise SystemExit(f"falta el fichero esperado: {ruta}")
    d = json.loads(ruta.read_text())
    _exige_claves(ruta, d, claves)
    return d


def _leer_auprc_val_pth(ruta: Path) -> float:
    if not ruta.exists():
        raise SystemExit(f"falta el fichero esperado: {ruta}")
    import torch
    ck = torch.load(ruta, map_location="cpu", weights_only=False)
    _exige_claves(ruta, ck, ("auprc_val",))
    return float(ck["auprc_val"])


def _resumir(corridas: list[tuple[int, dict, float]], metricas) -> dict:
    """corridas: [(semilla, test, auprc_val)] -> {metrica: resumen, ..., semillas}."""
    res = {m: resumen_semillas([t[m] for _, t, _ in corridas]) for m in metricas}
    res["auprc_val"] = resumen_semillas([v for _, _, v in corridas])
    res["semillas"] = [s for s, _, _ in corridas]
    return res


def resumir_ignicion(outputs_dir: Path) -> dict:
    out = {}
    for arq, corridas in SEMILLAS_IGNICION.items():
        datos = [
            (s, _leer_json(outputs_dir / test, MET_IGNICION),
            float(_leer_json(outputs_dir / val, ("auprc",))["auprc"]))
            for s, test, val in corridas
        ]
        out[arq] = _resumir(datos, MET_IGNICION)
    return out


def resumir_propagacion(outputs_dir: Path, modelos_dir: Path, repo_dir: Path,
                        variante: str = "effis") -> dict:
    if variante not in ("effis", "firms"):
        raise SystemExit(f"variante desconocida: {variante!r}")
    out = {}
    for arq in ("convlstm", "cnn", "lstm"):
        datos = []
        if variante == "firms":
            # conjunto nuevo: las cuatro semillas se entrenan, no hay modelo
            # entregado que reutilizar (el entregado salio de las etiquetas EFFIS)
            for s in (42, 1, 2, 3):
                datos.append((
                    s,
                    _leer_json(outputs_dir / f"resultados_spread_firms_{arq}_s{s}.json",
                               MET_PROPAGACION),
                    _leer_auprc_val_pth(modelos_dir / f"spread_firms_{arq}_s{s}.pth"),
                ))
            out[arq] = _resumir(datos, MET_PROPAGACION)
            continue
        if arq == "convlstm":
            # semilla 42: el modelo entregado, sin reentrenar
            datos.append((
                42,
                _leer_json(outputs_dir / "resultados_spread_v2.json", MET_PROPAGACION),
                _leer_auprc_val_pth(repo_dir / "models" / "spread_effis_v1.pth"),
            ))
            semillas = (1, 2, 3)
        else:
            semillas = (42, 1, 2, 3)
        for s in semillas:
            datos.append((
                s,
                _leer_json(outputs_dir / f"resultados_spread_{arq}_s{s}.json", MET_PROPAGACION),
                _leer_auprc_val_pth(modelos_dir / f"spread_{arq}_v1_s{s}.pth"),
            ))
        out[arq] = _resumir(datos, MET_PROPAGACION)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tarea", required=True, choices=["ignicion", "propagacion"])
    ap.add_argument("--modelos-dir", type=Path,
                    default=config.PROCESSED_DIR / "modelos_ablaciones")
    ap.add_argument("--variante", choices=["effis", "firms"], default="effis",
                    help="conjunto de propagacion; firms escribe a un fichero aparte")
    args = ap.parse_args()

    if args.tarea == "ignicion" and args.variante != "effis":
        raise SystemExit("--variante solo existe para propagacion, no para ignicion")
    if args.tarea == "ignicion":
        resumen = resumir_ignicion(config.OUTPUTS_DIR)
    else:
        resumen = resumir_propagacion(
            config.OUTPUTS_DIR, args.modelos_dir, config.PROJECT_ROOT, args.variante)

    sufijo = "_firms" if args.variante == "firms" else ""
    destino = config.OUTPUTS_DIR / f"ablaciones_{args.tarea}{sufijo}.json"
    destino.write_text(json.dumps(resumen, indent=2))
    print(f"escrito {destino}")


if __name__ == "__main__":
    main()
