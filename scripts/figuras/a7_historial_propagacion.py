#!/usr/bin/env python3
"""A7 — Historial de la corrida de propagacion (40 epocas).

Figura de contraste con A4. Alli la corrida se interrumpio en la sexta de
quince y el modelo optimo fue el de la primera; aqui la corrida se completo y
el optimo llega en la epoca 35. Puestas una al lado de la otra explican por que
el resultado de propagacion soporta mejor el examen.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from _estilo import (ACENTO, ALTO_DOBLE, ESTILOS_LINEA, OUTPUTS, SERIE,
                     aplicar_estilo, coma, eje_con_coma, etiqueta_directa,
                     guardar, leer, paneles_apilados, rejilla)

HIST = OUTPUTS / "historial_spread.json"
MODELO = OUTPUTS / "resultados_spread_v2.json"


def main() -> None:
    aplicar_estilo()

    hist = leer(HIST)
    ep = [e["epoca"] for e in hist]
    perdida = [e["perdida"] for e in hist]
    auprc = [e["auprc_val"] for e in hist]
    auprc_test = leer(MODELO, "auprc")

    i_mejor = max(range(len(auprc)), key=lambda i: auprc[i])

    fig, (ax1, ax2) = paneles_apilados(alto=ALTO_DOBLE, ratios=(2, 3))

    rejilla(ax1, "y")
    ax1.plot(ep, perdida, color=SERIE[1], linestyle=ESTILOS_LINEA[0], zorder=4)
    ax1.set_ylabel("Pérdida")
    ax1.set_title("La corrida se completó; el óptimo llega en la época "
                  f"{ep[i_mejor]}", loc="left", pad=8)
    eje_con_coma(ax1, "y", 2)

    rejilla(ax2, "y")
    ax2.plot(ep, auprc, color=SERIE[2], linestyle=ESTILOS_LINEA[0], zorder=4)
    ax2.plot([ep[i_mejor]], [auprc[i_mejor]], marker="o", markersize=10,
             markerfacecolor="none", markeredgecolor=ACENTO,
             markeredgewidth=1.8, zorder=6)
    etiqueta_directa(ax2, ep[i_mejor], auprc[i_mejor],
                     f"val {coma(auprc[i_mejor], 4)}  ", ACENTO,
                     dx=-1.2, dy=-0.055, ha="right")

    # El test, que es el dato que cierra el argumento de no-sobreajuste
    ax2.axhline(auprc_test, color=ACENTO, linewidth=1.1, linestyle="--", zorder=3)
    ax2.annotate(f"AUPRC en prueba = {coma(auprc_test, 4)}\n"
                 f"diferencia con validación: {coma(abs(auprc[i_mejor] - auprc_test), 4)}",
                 xy=(ep[len(ep) // 2], max(auprc) * 0.30),
                 fontsize=8, color=ACENTO, ha="center", va="center",
                 linespacing=1.6)

    ax2.set_ylabel("AUPRC (validación)")
    ax2.set_xlabel("Época")
    ax2.set_xlim(0, max(ep) + 1)
    eje_con_coma(ax2, "y", 2)

    guardar(fig, "a7_historial_propagacion", f"{HIST.name} + {MODELO.name}")


if __name__ == "__main__":
    main()
