#!/usr/bin/env python3
"""Regenera todas las figuras del capitulo de Resultados.

Cada figura es independiente: si una falla, las demas se generan igual y el
runner informa de cual fallo y por que. Ninguna cifra esta escrita a mano; si
un JSON de `outputs/` cambia, basta con volver a ejecutar esto.

    python3 scripts/figuras/generar_todas.py
    python3 scripts/figuras/generar_todas.py a1 a4     # solo algunas
"""
import importlib
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

FIGURAS = {
    "a1": ("a1_curva_operativa", "Curva operativa a prevalencia de despliegue"),
    "a2": ("a2_auprc_ignicion", "AUPRC de ignición frente a líneas base"),
    "a3": ("a3_auprc_propagacion", "AUPRC de propagación frente a líneas base"),
    "a4": ("a4_historial_corrida", "Historial de la corrida de ignición"),
    "a5": ("a5_alcance_propagacion", "Alcance de la propagación"),
    "a6": ("a6_roc_ignicion", "ROC de ignición (opcional)"),
    "a7": ("a7_historial_propagacion", "Historial de la corrida de propagación"),
    "a8": ("a8_sensibilidad_umbral", "Sensibilidad al umbral de decisión"),
    "a9": ("a9_comparativa_tareas", "Las dos tareas frente a la misma familia de rivales"),
    "a10": ("a10_ablaciones_propagacion_firms", "Propagación FIRMS: tres arquitecturas x 4 semillas"),
}


def main() -> int:
    pedidas = [a.lower() for a in sys.argv[1:]] or list(FIGURAS)
    desconocidas = [p for p in pedidas if p not in FIGURAS]
    if desconocidas:
        print(f"✗ No existen: {', '.join(desconocidas)}")
        print(f"  Disponibles: {', '.join(FIGURAS)}")
        return 2

    fallos = []
    for clave in pedidas:
        modulo, titulo = FIGURAS[clave]
        print(f"\n[{clave.upper()}] {titulo}")
        try:
            importlib.import_module(modulo).main()
        except Exception as exc:
            fallos.append((clave, exc))
            print(f"  ✗ FALLÓ: {type(exc).__name__}: {exc}")
            traceback.print_exc(limit=2)

    print("\n" + "─" * 62)
    if fallos:
        print(f"{len(pedidas) - len(fallos)}/{len(pedidas)} generadas. Fallaron: "
              f"{', '.join(c for c, _ in fallos)}")
        return 1
    print(f"{len(pedidas)}/{len(pedidas)} figuras generadas en docs/memoria/figuras/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
