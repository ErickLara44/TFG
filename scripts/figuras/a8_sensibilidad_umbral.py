#!/usr/bin/env python3
"""A8 — Analisis de sensibilidad al umbral de decision.

Complementa a A1. Aquella enfrenta recall contra precision; esta muestra ambos
CONTRA EL UMBRAL, que es lo que un operador manipula de verdad.

Dos paneles y no dos ejes: las tasas viven en [0,1] y la precision real recorre
cuatro ordenes de magnitud. Superponerlas en un eje compartido alinearia dos
escalas de forma arbitraria.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from _estilo import (ACENTO, ALTO_DOBLE, ESTILOS_LINEA, MUTED, OUTPUTS, SERIE,
                     TINTA, TINTA_2, aplicar_estilo, cientifica, coma,
                     eje_con_coma, etiqueta_directa, guardar, leer,
                     paneles_apilados, rejilla)

FUENTE = OUTPUTS / "test_results_v2.json"


def main() -> None:
    aplicar_estilo()

    curva = leer(FUENTE, "curva_operativa")
    u = [p["umbral"] for p in curva]
    tpr = [p["tpr"] for p in curva]
    fpr = [p["fpr"] for p in curva]
    prec = [p["precision_real"] for p in curva]

    op_u = leer(FUENTE, "umbral")
    op_tpr = leer(FUENTE, "recall")
    op_prec = leer(FUENTE, "precision_a_prevalencia_real")
    prevalencia = leer(FUENTE, "prevalencia_real")

    fig, (ax1, ax2) = paneles_apilados(alto=ALTO_DOBLE, ratios=(1, 1))

    # ---- Panel superior: las dos tasas, ambas en [0,1] ----------------
    rejilla(ax1, "y")
    ax1.plot(u, tpr, color=SERIE[0], linestyle=ESTILOS_LINEA[0], zorder=4)
    ax1.plot(u, fpr, color=SERIE[1], linestyle=ESTILOS_LINEA[1], zorder=4)
    # Etiquetas DENTRO del area: fuera pisaban el rotulo del eje.
    # Se colocan donde las dos curvas estan bien separadas.
    i = min(range(len(u)), key=lambda k: abs(u[k] - 0.62))
    ax1.annotate("sensibilidad", xy=(u[i], tpr[i]), xytext=(0, 8),
                 textcoords="offset points", fontsize=8.5, color=SERIE[0],
                 fontweight="bold", ha="center", va="bottom")
    ax1.annotate("tasa de falsos positivos", xy=(u[i], fpr[i]), xytext=(0, -9),
                 textcoords="offset points", fontsize=8.5, color=SERIE[1],
                 fontweight="bold", ha="center", va="top")
    ax1.set_ylabel("Tasa")
    ax1.set_ylim(-0.04, 0.92)
    eje_con_coma(ax1, "y", 1)
    ax1.set_title("Qué se gana y qué se pierde al mover el umbral",
                  loc="left", pad=8)

    # ---- Panel inferior: la precision real, en logaritmica ------------
    rejilla(ax2, "y")
    ax2.plot(u, prec, color=SERIE[2], linestyle=ESTILOS_LINEA[0], zorder=4)
    ax2.axhline(prevalencia, color=TINTA_2, linewidth=1.0, zorder=3)
    ax2.annotate(f"azar ({cientifica(prevalencia)})", xy=(u[-1], prevalencia),
                 xytext=(-2, 5), textcoords="offset points", fontsize=7.5,
                 color=TINTA_2, ha="right", va="bottom")
    ax2.set_yscale("log")
    ax2.set_ylabel("Precisión a\nprevalencia real")
    ax2.set_xlabel("Umbral de decisión")

    # ---- El punto entregado, marcado en los dos paneles ---------------
    for ax, y, texto in ((ax1, op_tpr, f"sensibilidad {coma(op_tpr, 3)}"),
                         (ax2, op_prec, f"precisión {cientifica(op_prec)}")):
        ax.axvline(op_u, color=ACENTO, linewidth=1.0, linestyle=(0, (3, 3)),
                   zorder=3)
        ax.plot([op_u], [y], marker="o", markersize=7, color=ACENTO,
                markeredgecolor="white", markeredgewidth=1.3, zorder=6)
        ax.annotate(texto, xy=(op_u, y), xytext=(9, 0),
                    textcoords="offset points", fontsize=8, color=ACENTO,
                    ha="left", va="center", fontweight="bold")

    ax1.annotate(f"umbral entregado\nθ = {coma(op_u, 4)}", xy=(op_u, 0.86),
                 xytext=(9, 0), textcoords="offset points", fontsize=7.5,
                 color=TINTA, ha="left", va="top", linespacing=1.5)

    eje_con_coma(ax2, "x", 1)
    ax2.set_xlim(min(u) - 0.01, max(u) + 0.01)

    guardar(fig, "a8_sensibilidad_umbral", FUENTE.name)


if __name__ == "__main__":
    main()
