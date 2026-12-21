#!/usr/bin/env python3
"""D1 -- Funciones de activacion.

Sustituye a una figura de terceros cuya procedencia no constaba. Al generarla
aqui, la figura pasa a ser original y el problema de atribucion desaparece.

Se dibujan las cuatro que NUMERA el Marco teorico, en su mismo orden, para que
figura y texto no se contradigan. La linea de trazos en y=0 importa: hace
visible que ReLU anula la mitad del dominio, que es la propiedad por la que se
usa.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from _estilo import MUTED, SERIE, TINTA_2, aplicar_estilo, figura_simple, guardar, rejilla


def main() -> None:
    aplicar_estilo()
    x = np.linspace(-4, 4, 400)
    # Las MISMAS cuatro que numera el texto del Marco teorico, en su orden.
    # La lineal se distingue por trazo y no por color: son tres colores en la
    # paleta, y ademas asi la figura sobrevive a una impresion en blanco y negro.
    fs = [
        ("Sigmoide", 1 / (1 + np.exp(-x)), SERIE[0], "-"),
        ("Tangente hiperbólica", np.tanh(x), SERIE[1], "-"),
        ("ReLU", np.maximum(0, x), SERIE[2], "-"),
        ("Lineal", x, TINTA_2, "--"),
    ]
    fig, ax = figura_simple(alto=3.6)
    rejilla(ax)
    for nombre, y, color, trazo in fs:
        ax.plot(x, y, linewidth=2, color=color, linestyle=trazo,
                label=nombre, zorder=3)
    ax.axhline(0, color=MUTED, linewidth=0.9, linestyle="--", zorder=2)
    ax.axvline(0, color=MUTED, linewidth=0.9, linestyle="--", zorder=2)
    ax.set_xlim(-4, 4)
    ax.set_ylim(-2.6, 2.6)
    ax.set_xlabel("$z$")
    ax.set_ylabel("$\\sigma(z)$")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.set_title("Las cuatro funciones de activación que describe el texto",
                 loc="left", pad=8)
    guardar(fig, "d1_funciones_activacion", "figura original, sin dependencias")


if __name__ == "__main__":
    main()
