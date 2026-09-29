#!/usr/bin/env python3
"""A1 — Curva operativa a prevalencia de despliegue.

La figura mas importante del capitulo. La tabla de §6.1.4 da DOS puntos: la
precision medida en test (0,6055) y la reponderada (8,57e-05). Dos numeros
invitan a pensar que existe un umbral mejor. La curva demuestra que no lo hay:
recorriendo los 60 umbrales medidos, no aparece ninguno que combine recall util
con precision util.

Eje Y logaritmico porque la precision real recorre cuatro ordenes de magnitud.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from _estilo import (ACENTO, MUTED, OUTPUTS, TINTA, TINTA_2, aplicar_estilo,
                     cientifica, coma, eje_con_coma, figura_simple, guardar,
                     leer, rejilla)

FUENTE = OUTPUTS / "test_results_v2.json"


def main() -> None:
    aplicar_estilo()

    curva = leer(FUENTE, "curva_operativa")
    tpr = [p["tpr"] for p in curva]
    prec = [p["precision_real"] for p in curva]

    op_tpr = leer(FUENTE, "recall")
    op_prec = leer(FUENTE, "precision_a_prevalencia_real")
    op_umbral = leer(FUENTE, "umbral")
    prevalencia = leer(FUENTE, "prevalencia_real")

    fig, ax = figura_simple(alto=3.6)
    rejilla(ax, "both")

    ax.plot(tpr, prec, color=ACENTO, linewidth=2.0, zorder=4,
            solid_capstyle="round")

    # Azar a prevalencia de despliegue: una linea horizontal en la prevalencia.
    ax.axhline(prevalencia, color=TINTA_2, linewidth=1.1, zorder=3)
    ax.annotate(f"azar = prevalencia real ({cientifica(prevalencia)})",
                xy=(0.02, prevalencia), xytext=(0, 5),
                textcoords="offset points", fontsize=8, color=TINTA_2,
                ha="left", va="bottom")

    # Punto de operacion entregado
    ax.plot([op_tpr], [op_prec], marker="o", markersize=9, color=ACENTO,
            markeredgecolor="white", markeredgewidth=1.5, zorder=6)
    ax.annotate(
        f"punto de operación\nθ = {coma(op_umbral, 4)}\n"
        f"recall {coma(op_tpr, 3)} · precisión {cientifica(op_prec)}",
        xy=(op_tpr, op_prec), xytext=(-12, 34), textcoords="offset points",
        fontsize=8, color=TINTA, ha="right", va="bottom", linespacing=1.5,
        arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.9,
                        shrinkA=0, shrinkB=5),
    )

    # El otro extremo util: maxima precision con recall no degenerado
    cand = [(t, p) for t, p in zip(tpr, prec) if t > 0.02]
    x_alt, y_alt = max(cand, key=lambda tp: tp[1])
    ax.plot([x_alt], [y_alt], marker="s", markersize=7, color=MUTED,
            markeredgecolor="white", markeredgewidth=1.2, zorder=6)
    ax.annotate(
        f"precisión máxima practicable\n{cientifica(y_alt)} con recall {coma(x_alt, 3)}",
        xy=(x_alt, y_alt), xytext=(16, -4), textcoords="offset points",
        fontsize=8, color=TINTA_2, ha="left", va="center", linespacing=1.5,
        arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.9,
                        shrinkA=0, shrinkB=4),
    )

    ax.set_yscale("log")
    ax.set_xlabel("Sensibilidad (fracción de igniciones detectadas)")
    ax.set_ylabel("Precisión a prevalencia de despliegue")
    ax.set_xlim(0, 0.88)
    eje_con_coma(ax, "x", 1)
    ax.set_title("Ningún umbral combina recall y precisión utilizables",
                 loc="left", pad=8)

    guardar(fig, "a1_curva_operativa", FUENTE.name)


if __name__ == "__main__":
    main()
