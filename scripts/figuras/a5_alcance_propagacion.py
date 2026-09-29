#!/usr/bin/env python3
"""A5 — Alcance de la propagacion, en su geometria y en su magnitud.

La version anterior eran tres barras. Pero el dato es ESPACIAL: la probabilidad
de que una celda arda en funcion de donde esta respecto al frente. Mostrarlo
sobre la rejilla, que es su forma natural, explica el hallazgo sin que haya que
traducir mentalmente "distancia 1,414" a "diagonal".

Dos paneles: la vecindad 5x5 con su valor en cada celda, y la caida cuantitativa
al lado. El primero da la intuicion; el segundo, la magnitud exacta.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from _estilo import (ACENTO, ANCHO, MUTED, OUTPUTS, REJILLA, TINTA, TINTA_2,
                     aplicar_estilo, coma, eje_con_coma, guardar, leer, rejilla)

FUENTE = OUTPUTS / "baselines_spread.json"
R = 2  # radio de la vecindad dibujada -> rejilla 5x5


def main() -> None:
    aplicar_estilo()

    tabla = {float(k): v for k, v in leer(FUENTE, "dilatacion_tabla").items()}

    def p_de(dx: int, dy: int) -> float:
        d = round((dx * dx + dy * dy) ** 0.5, 3)
        for clave, valor in tabla.items():
            if abs(clave - d) < 0.02:
                return valor
        return 0.0

    vmax = max(tabla.values())
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(ANCHO, 3.3), gridspec_kw={"width_ratios": (1.05, 1)})
    fig.subplots_adjust(wspace=0.32, top=0.80, bottom=0.14)

    # ---------- Panel izquierdo: la vecindad ---------------------------
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            centro = dx == 0 and dy == 0
            p = p_de(dx, dy)
            if centro:
                cara, texto, etiqueta = TINTA, "white", "arde\nen $t_0$"
            else:
                # Rampa secuencial de un solo tono: magnitud, no identidad
                cara = plt.matplotlib.colors.to_rgba(ACENTO, alpha=p / vmax if vmax else 0)
                texto = TINTA if p / vmax > 0.45 else TINTA_2
                # Tres decimales, no cuatro: a cuatro las celdas contiguas se
                # tocan. El valor exacto esta en el panel derecho y en la tabla.
                etiqueta = coma(p, 3) if p > 0 else "0"
            ax1.add_patch(Rectangle((dx - 0.46, dy - 0.46), 0.92, 0.92,
                                    facecolor=cara, edgecolor=REJILLA,
                                    linewidth=0.8, zorder=2))
            ax1.text(dx, dy, etiqueta, ha="center", va="center",
                     fontsize=6.8 if centro else (7.6 if p > 0 else 7),
                     color=texto,
                     fontweight="bold" if p > 0 and not centro else "normal",
                     linespacing=1.3, zorder=3)

    ax1.set_xlim(-R - 0.6, R + 0.6)
    ax1.set_ylim(-R - 0.6, R + 0.6)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title("Vecindad de una celda en llamas", loc="left", fontsize=9, pad=10)
    ax1.annotate("cada casilla es 1 km² · p(arder) a tres decimales",
                 xy=(0, 1.005), xycoords="axes fraction",
                 fontsize=6.8, color=MUTED, ha="left", va="bottom")

    # ---------- Panel derecho: la caida --------------------------------
    no_nulos = sorted(((d, v) for d, v in tabla.items() if v > 0))
    nulos = [d for d, v in tabla.items() if v == 0]
    etiquetas = ["contigua\n(1 km)", "diagonal\n(1,41 km)",
                 f"≥ 2 km\n({len(nulos)} distancias)"]
    valores = [v for _, v in no_nulos] + [0.0]

    rejilla(ax2, "y")
    barras = ax2.bar(range(3), valores, width=0.46,
                     color=[ACENTO, ACENTO, MUTED], zorder=3, linewidth=0)
    for b, v in zip(barras, valores):
        ax2.annotate(coma(v, 4), xy=(b.get_x() + b.get_width() / 2, v),
                     xytext=(0, 4), textcoords="offset points", ha="center",
                     va="bottom", fontsize=8.5,
                     fontweight="bold" if v > 0 else "normal",
                     color=TINTA if v > 0 else TINTA_2)

    caida = valores[0] / valores[1]
    ax2.annotate("", xy=(0, valores[0] * 0.52), xytext=(1, valores[0] * 0.52),
                 arrowprops=dict(arrowstyle="<->", color=MUTED, linewidth=0.9))
    ax2.annotate(f"×{coma(caida, 1)}", xy=(0.5, valores[0] * 0.56), ha="center",
                 va="bottom", fontsize=8.5, color=TINTA_2)

    ax2.set_xticks(range(3))
    ax2.set_xticklabels(etiquetas, fontsize=7.8)
    ax2.set_ylabel("p(arder)")
    ax2.set_ylim(0, max(valores) * 1.30)
    eje_con_coma(ax2, "y", 2)
    ax2.tick_params(axis="x", length=0)
    ax2.set_title("Caída con la distancia", loc="left", fontsize=9, pad=10)
    ax2.annotate(f"{len(tabla)} distancias tabuladas", xy=(0, 1.005),
                 xycoords="axes fraction", fontsize=6.8, color=MUTED,
                 ha="left", va="bottom")

    fig.suptitle("El fuego no salta: más allá de la celda diagonal, la probabilidad es cero",
                 x=0.012, y=0.995, ha="left", fontsize=10, color=TINTA)

    guardar(fig, "a5_alcance_propagacion", FUENTE.name)


if __name__ == "__main__":
    main()
