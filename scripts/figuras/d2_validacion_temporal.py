#!/usr/bin/env python3
"""D2 -- Esquema de validacion temporal progresiva.

Sustituye a una figura de terceros sin procedencia. Ademas de resolver la
atribucion, la version original tiene una ventaja: dibuja EL protocolo QUE ESTE
TRABAJO USA, con sus anyos reales, en lugar de un esquema generico.

El punto de la figura es el hueco: entre entrenamiento y prueba nunca hay
solape, y la prueba siempre va DESPUES en el tiempo. Eso es lo que impide que
el modelo vea el futuro.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from _estilo import ACENTO, MUTED, TINTA, TINTA_2, aplicar_estilo, guardar

ANYOS = list(range(2016, 2025))
# (etiqueta, indice donde acaba train, indice donde acaba val)
PLIEGUES = [("Pliegue 1", 4, 5), ("Pliegue 2", 5, 6),
            ("Pliegue 3", 6, 7), ("Pliegue 4", 7, 8)]
GRIS_TRAIN, GRIS_VAL = "#c9c6c0", "#8f8c86"


def main() -> None:
    aplicar_estilo()
    fig, ax = plt.subplots(figsize=(6.6, 3.0))

    for fila, (nombre, fin_tr, fin_val) in enumerate(PLIEGUES):
        y = len(PLIEGUES) - fila - 1
        for i in range(len(ANYOS)):
            if i < fin_tr:
                color, borde = GRIS_TRAIN, "white"
            elif i < fin_val:
                color, borde = GRIS_VAL, "white"
            elif i == fin_val:
                color, borde = ACENTO, "white"
            else:
                continue
            ax.add_patch(Rectangle((i, y - 0.32), 0.92, 0.64, facecolor=color,
                                   edgecolor=borde, linewidth=1.2, zorder=3))
        ax.text(-0.35, y, nombre, ha="right", va="center", fontsize=8.5,
                color=TINTA_2)

    ax.set_xlim(-2.6, len(ANYOS))
    ax.set_ylim(-1.15, len(PLIEGUES) - 0.35)
    ax.set_xticks([i + 0.46 for i in range(len(ANYOS))])
    ax.set_xticklabels(ANYOS, fontsize=8)
    ax.set_yticks([])
    for lado in ("left", "right", "top"):
        ax.spines[lado].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.spines["bottom"].set_color(MUTED)

    ax.legend(handles=[
        Patch(facecolor=GRIS_TRAIN, label="Entrenamiento"),
        Patch(facecolor=GRIS_VAL, label="Validación (umbral)"),
        Patch(facecolor=ACENTO, label="Prueba"),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, frameon=False,
        fontsize=8)

    ax.set_title("La prueba siempre va después en el tiempo: el modelo nunca "
                 "ve el futuro", loc="left", pad=10, color=TINTA)
    guardar(fig, "d2_validacion_temporal", "figura original, sin dependencias")


if __name__ == "__main__":
    main()
