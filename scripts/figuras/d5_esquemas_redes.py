#!/usr/bin/env python3
"""D5-D8 -- Esquemas del Marco teorico y del Estado del arte.

Sustituyen a cuatro figuras de terceros cuya procedencia no constaba
(neuronab.png, neuronf.png, CNN.png y CNN2.png). Al generarlas aqui, pasan a
ser originales y el problema de atribucion desaparece, como con D1.

    d5_neurona_biologica    esquema de la neurona biologica
    d6_neurona_artificial   y = f(sum w_i x_i + b), con la notacion del texto
    d7_convolucion          I * K = S con numeros calculados, no dibujados
    d8_estructura_datos     forma de la entrada en cada familia de modelos,
                            con las dimensiones de ESTE trabajo

En D7 el nucleo es simetrico respecto a su centro. El texto define la
convolucion con el nucleo volteado, I(i-m, j-n) K(m,n), y las bibliotecas de
aprendizaje profundo calculan la correlacion cruzada; con un nucleo simetrico
las dos coinciden y la figura es correcta con cualquiera de las dos lecturas.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from _estilo import ACENTO, ANCHO, MUTED, SERIE, SUPERFICIE, TINTA, TINTA_2, aplicar_estilo, guardar

RELLENO = "#dbe8f7"      # el azar de la serie, aclarado: celdas y soma
RELLENO_2 = "#f1f0ec"    # gris muy claro para celdas sin resaltar
PROCEDENCIA = "esquema, sin datos"


def lienzo(ancho, alto, xlim, ylim):
    fig, ax = plt.subplots(figsize=(ancho, alto))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def flecha(ax, a, b, color=TINTA_2, ancho=1.1, cabeza=9, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=cabeza,
                                 color=color, linewidth=ancho, shrinkA=0, shrinkB=0, **kw))


def rotulo(ax, xy, xytext, texto, ha="center", va="center"):
    ax.annotate(texto, xy=xy, xytext=xytext, ha=ha, va=va, fontsize=8.5, color=TINTA,
                arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.7,
                                shrinkA=2, shrinkB=1))


# --- D5 ------------------------------------------------------------------------

def rama(ax, x, y, angulo, largo, grosor, nivel, rng):
    """Dendrita: segmento y dos hijas, cada vez mas finas y cortas."""
    x2 = x + largo * np.cos(angulo)
    y2 = y + largo * np.sin(angulo)
    ax.plot([x, x2], [y, y2], color=ACENTO, linewidth=grosor, solid_capstyle="round", zorder=2)
    if nivel == 0:
        return
    for d in (-0.45, 0.45):
        rama(ax, x2, y2, angulo + d + rng.uniform(-0.08, 0.08), largo * 0.62,
             grosor * 0.65, nivel - 1, rng)


def neurona_biologica():
    fig, ax = lienzo(ANCHO, 2.6, (-0.4, 13.5), (-2.55, 2.1))
    rng = np.random.default_rng(3)
    cx, cy, r = 3.0, 0.0, 0.85

    for ang in np.deg2rad([130, 158, 186, 214]):
        rama(ax, cx + r * np.cos(ang), cy + r * np.sin(ang), ang, 0.75, 2.6, 2, rng)

    ax.add_patch(Circle((cx, cy), r, facecolor=RELLENO, edgecolor=ACENTO, linewidth=1.6, zorder=3))
    ax.add_patch(Circle((cx - 0.1, cy + 0.05), 0.3, facecolor=ACENTO, edgecolor="none", zorder=4))

    x_fin = 10.3
    ax.plot([cx + r, x_fin], [0, 0], color=ACENTO, linewidth=2.2, zorder=2)
    for x0 in (4.45, 5.75, 7.05, 8.35):
        ax.add_patch(FancyBboxPatch((x0, -0.2), 1.05, 0.4, boxstyle="round,pad=0,rounding_size=0.18",
                                    facecolor=SUPERFICIE, edgecolor=ACENTO, linewidth=1.3, zorder=3))

    for dy in (-0.95, -0.35, 0.35, 0.95):
        xt, yt = x_fin + 0.95, dy
        ax.plot([x_fin, xt], [0, yt], color=ACENTO, linewidth=1.5, zorder=2)
        ax.add_patch(Circle((xt + 0.12, yt), 0.13, facecolor=ACENTO, edgecolor="none", zorder=3))

    rotulo(ax, (2.2, 0.94), (1.0, 1.85), "Dendritas")
    rotulo(ax, (cx + 0.55, 0.62), (4.0, 1.55), "Soma")
    rotulo(ax, (cx + 0.1, -0.2), (4.1, -1.3), "Núcleo")
    rotulo(ax, (6.3, 0.2), (6.3, 1.4), "Vaina de mielina")
    rotulo(ax, (7.65, -0.02), (7.65, -1.3), "Axón")
    rotulo(ax, (11.4, 0.95), (11.6, 1.75), "Terminales sinápticos")

    flecha(ax, (0.6, -2.45), (12.4, -2.45), color=MUTED, ancho=0.9)
    ax.text(6.5, -2.3, "Sentido del impulso: las dendritas reciben, el axón transmite",
            ha="center", va="bottom", fontsize=8, color=TINTA_2)
    guardar(fig, "d5_neurona_biologica", PROCEDENCIA)


# --- D6 ------------------------------------------------------------------------

def neurona_artificial():
    fig, ax = lienzo(ANCHO, 3.1, (-0.9, 10.4), (-3.35, 2.55))
    entradas = [(0.0, 1.6, r"$x_1$", r"$w_1$"), (0.0, 0.55, r"$x_2$", r"$w_2$"),
                (0.0, -1.45, r"$x_n$", r"$w_n$")]
    sx, sy, sr = 4.2, 0.0, 0.55

    for x, y, nx, nw in entradas:
        ax.add_patch(Circle((x, y), 0.3, facecolor=RELLENO_2, edgecolor=TINTA_2, linewidth=1.1, zorder=3))
        ax.text(x, y, nx, ha="center", va="center", fontsize=10, color=TINTA, zorder=4)
        a = np.array([x + 0.3, y])
        b = np.array([sx, sy])
        u = (b - a) / np.linalg.norm(b - a)
        flecha(ax, tuple(a), tuple(b - u * sr), color=TINTA_2)
        m = a + 0.3 * (b - a)
        ax.text(m[0], m[1] + 0.22, nw, ha="center", va="bottom", fontsize=10, color=ACENTO)
    ax.text(0.0, -0.45, r"$\vdots$", ha="center", va="center", fontsize=12, color=TINTA_2)

    ax.add_patch(Circle((sx, sy), sr, facecolor=RELLENO, edgecolor=ACENTO, linewidth=1.6, zorder=3))
    ax.text(sx, sy, r"$\Sigma$", ha="center", va="center", fontsize=14, color=TINTA, zorder=4)
    ax.text(sx, 1.85, r"$b$", ha="center", va="center", fontsize=11, color=ACENTO)
    flecha(ax, (sx, 1.6), (sx, sy + sr), color=ACENTO)

    bx, bw, bh = 6.0, 1.3, 0.9
    flecha(ax, (sx + sr, 0), (bx, 0), color=TINTA_2)
    ax.add_patch(FancyBboxPatch((bx, -bh / 2), bw, bh, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor=RELLENO, edgecolor=ACENTO, linewidth=1.6, zorder=3))
    ax.text(bx + bw / 2, 0, r"$f(\cdot)$", ha="center", va="center", fontsize=11, color=TINTA, zorder=4)
    flecha(ax, (bx + bw, 0), (9.1, 0), color=TINTA_2)
    ax.text(9.35, 0, r"$y$", ha="left", va="center", fontsize=12, color=TINTA)

    for x, t in ((0.0, "Entradas"), (2.1, "Pesos"), (sx, "Suma ponderada"),
                 (bx + bw / 2, "Activación"), (9.5, "Salida")):
        ax.text(x, -2.05, t, ha="center", va="center", fontsize=8.5, color=TINTA_2)
    ax.text(4.75, -2.9, r"$y = f\,\left(\sum_{i=1}^{n} w_i\,x_i + b\right)$",
            ha="center", va="center", fontsize=10.5, color=TINTA)
    guardar(fig, "d6_neurona_artificial", PROCEDENCIA)


# --- D7 ------------------------------------------------------------------------

def rejilla_numerica(ax, x0, y0, m, resaltadas=(), color=RELLENO, titulo=""):
    """Dibuja la matriz m con la esquina superior izquierda en (x0, y0)."""
    filas, cols = m.shape
    for i in range(filas):
        for j in range(cols):
            rell = color if (i, j) in resaltadas else RELLENO_2
            ax.add_patch(Rectangle((x0 + j, y0 - i - 1), 1, 1, facecolor=rell,
                                   edgecolor=SUPERFICIE, linewidth=1.5, zorder=2))
            ax.text(x0 + j + 0.5, y0 - i - 0.5, f"{m[i, j]:d}", ha="center", va="center",
                    fontsize=8.5, color=TINTA, zorder=3)
    ax.text(x0 + cols / 2, y0 + 0.45, titulo, ha="center", va="bottom", fontsize=9, color=TINTA)


def convolucion():
    rng = np.random.default_rng(7)
    entrada = rng.integers(0, 4, size=(6, 6))
    nucleo = np.array([[1, 0, 1], [0, 2, 0], [1, 0, 1]])
    assert (nucleo == nucleo[::-1, ::-1]).all(), "el nucleo tiene que ser simetrico (ver docstring)"
    salida = np.array([[int((entrada[i:i + 3, j:j + 3] * nucleo).sum()) for j in range(4)]
                       for i in range(4)])
    fi, fj = 1, 2
    ventana = {(fi + a, fj + b) for a in range(3) for b in range(3)}

    fig, ax = lienzo(ANCHO, 2.3, (-0.3, 17.3), (-6.3, 1.3))
    rejilla_numerica(ax, 0, 0, entrada, ventana, titulo=r"Entrada $I$")
    ax.add_patch(Rectangle((fj, -fi - 3), 3, 3, fill=False, edgecolor=ACENTO, linewidth=1.8, zorder=4))
    ax.text(6.75, -3, r"$\ast$", ha="center", va="center", fontsize=16, color=TINTA_2)
    rejilla_numerica(ax, 7.5, -1.5, nucleo, {(a, b) for a in range(3) for b in range(3)},
                     titulo=r"Núcleo $K$")
    ax.text(11.25, -3, r"$=$", ha="center", va="center", fontsize=14, color=TINTA_2)
    rejilla_numerica(ax, 12.0, -1.0, salida, {(fi, fj)}, titulo=r"Salida $S$")
    ax.add_patch(Rectangle((12.0 + fj, -1.0 - fi - 1), 1, 1, fill=False, edgecolor=ACENTO,
                           linewidth=1.8, zorder=4))
    guardar(fig, "d7_convolucion", PROCEDENCIA)


# --- D8 ------------------------------------------------------------------------

def cara(ax, x, y, w, h, dx, dy, rell, n_filas=0, n_cols=0, borde=ACENTO, lw=1.0, z=2):
    """Prisma en perspectiva caballera: frente w x h y fondo desplazado (dx, dy)."""
    ax.add_patch(Polygon([(x, y + h), (x + dx, y + h + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                         closed=True, facecolor=SUPERFICIE, edgecolor=borde, linewidth=lw, zorder=z))
    ax.add_patch(Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                         closed=True, facecolor=RELLENO_2, edgecolor=borde, linewidth=lw, zorder=z))
    ax.add_patch(Rectangle((x, y), w, h, facecolor=rell, edgecolor=borde, linewidth=lw, zorder=z + 0.1))
    for k in range(1, n_filas):
        ax.plot([x, x + w], [y + h * k / n_filas] * 2, color=SUPERFICIE, linewidth=0.8, zorder=z + 0.2)
    for k in range(1, n_cols):
        ax.plot([x + w * k / n_cols] * 2, [y, y + h], color=SUPERFICIE, linewidth=0.8, zorder=z + 0.2)


def mapa(ax, x, y, lado, capas, z=2):
    """Imagen multicanal: capas apiladas en profundidad, la de delante con rejilla."""
    for k in reversed(range(capas)):
        d = 0.16 * k
        rell = RELLENO if k == 0 else RELLENO_2
        n = 6 if k == 0 else 0
        cara(ax, x + d, y + d, lado, lado, 0.0, 0.0, rell, n, n, z=z + (capas - k) * 0.5)


def estructura_datos():
    fig, axes = plt.subplots(2, 2, figsize=(ANCHO, 4.6))
    for ax in axes.flat:
        ax.set_xlim(0, 10)
        ax.set_ylim(-1.6, 6.2)
        ax.set_aspect("equal")
        ax.axis("off")
    (a, b), (c, d) = axes

    def titulo(ax, t, modelos, forma):
        ax.text(5, 6.0, t, ha="center", va="top", fontsize=9.5, color=TINTA)
        ax.text(5, 5.35, modelos, ha="center", va="top", fontsize=8, color=TINTA_2)
        ax.text(5, -1.15, forma, ha="center", va="center", fontsize=9, color=ACENTO)

    titulo(a, "Tabla", "regresión logística, RF, XGBoost", r"$N \times 37$ (o $N \times 444$)")
    cara(a, 2.8, 0.0, 4.4, 4.0, 0, 0, RELLENO, 7, 6)
    a.text(2.5, 2.0, "muestras", rotation=90, ha="center", va="center", fontsize=8, color=TINTA_2)
    a.text(5.0, -0.35, "variables", ha="center", va="center", fontsize=8, color=TINTA_2)

    titulo(b, "Serie temporal de un píxel", "LSTM", r"$3 \times 37$")
    for k, et in enumerate((r"$t-2$", r"$t-1$", r"$t$")):
        x = 2.2 + 2.3 * k
        cara(b, x, 0.4, 0.9, 3.6, 0, 0, RELLENO, 7, 1)
        b.text(x + 0.45, -0.05, et, ha="center", va="center", fontsize=8.5, color=TINTA_2)
        if k < 2:
            flecha(b, (x + 1.05, 2.2), (x + 2.15, 2.2), color=MUTED, ancho=0.9)

    titulo(c, "Imagen multicanal", "CNN", r"$37 \times 64 \times 64$")
    mapa(c, 3.0, 0.0, 3.6, 5)
    c.text(7.4, 4.2, "canales", ha="left", va="center", fontsize=8, color=TINTA_2)
    c.text(4.8, -0.35, "espacio", ha="center", va="center", fontsize=8, color=TINTA_2)

    titulo(d, "Secuencia de imágenes", "ConvLSTM", r"$3 \times 37 \times 64 \times 64$")
    for k, et in enumerate((r"$t-2$", r"$t-1$", r"$t$")):
        x = 1.0 + 2.9 * k
        mapa(d, x, 0.6, 2.0, 4)
        d.text(x + 1.2, -0.05, et, ha="center", va="center", fontsize=8.5, color=TINTA_2)
        if k < 2:
            flecha(d, (x + 2.65, 1.6), (x + 2.85, 1.6), color=MUTED, ancho=0.9, cabeza=7)

    fig.subplots_adjust(wspace=0.08, hspace=0.12)
    guardar(fig, "d8_estructura_datos", PROCEDENCIA)


def main() -> None:
    aplicar_estilo()
    neurona_biologica()
    neurona_artificial()
    convolucion()
    estructura_datos()


if __name__ == "__main__":
    main()
