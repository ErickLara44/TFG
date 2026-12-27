#!/usr/bin/env python3
"""C1 -- Diagrama de flujo PRISMA 2020 de la revision del Estado del arte.

Matplotlib y no TikZ por dos razones: el main.tex vive en Overleaf y no sabemos
que paquetes carga, y asi la figura entra en el mismo flujo que las nueve
anteriores (mismo estilo, misma funcion guardar, misma procedencia impresa).

TODOS los recuentos se leen de outputs/prisma_revision.json. Ninguno se teclea
aqui: si la busqueda cambia, la figura cambia sola. Y si la aritmetica del
flujo no cuadra, ABORTA en vez de dibujar un diagrama que miente, que es el
unico error que un revisor comprueba con los dedos.

Dos columnas de identificacion, como manda PRISMA 2020: las bases
bibliograficas a la izquierda y "otros metodos" -- busqueda de citas y fuentes
institucionales -- a la derecha. Esa segunda columna es la que permite declarar
sin disimulo de donde vienen las 36 referencias que el capitulo ya tenia.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from _estilo import ACENTO, MUTED, OUTPUTS, TINTA, TINTA_2, aplicar_estilo, guardar, leer
import matplotlib.pyplot as plt

FUENTE = OUTPUTS / "prisma_revision.json"


RELLENO = 0.010   # lo que la caja redondeada sobresale de su rectangulo


def miles(n: int) -> str:
    """2 456, con espacio fino, como en el resto de la memoria."""
    return f"{n:,}".replace(",", "\u2009")


def caja(ax, x, y, w, h, texto, *, destacada=False, tenue=False):
    color = "#f2efe9" if tenue else ("#eaf1f6" if destacada else "white")
    borde = ACENTO if destacada else MUTED
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad={RELLENO},rounding_size=0.012",
        linewidth=1.1 if destacada else 0.8, edgecolor=borde,
        facecolor=color, zorder=3))
    ax.text(x + w / 2, y + h / 2, texto, ha="center", va="center",
            fontsize=7.4, color=TINTA if destacada else TINTA_2,
            zorder=4, linespacing=1.45,
            fontweight="bold" if destacada else "normal")


MOTIVOS = {
    "revision": "revisión", "deteccion_visual": "detección visual",
    "sin_escala_o_metrica": "sin escala o métrica", "fuera_de_ambito": "fuera de ámbito",
    "retractado": "retractado",
}


def flecha(ax, p0, p1):
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=9, linewidth=0.9,
        color=MUTED, zorder=2, shrinkA=0, shrinkB=0))


def main() -> None:
    aplicar_estilo()
    f = leer(FUENTE, "flujo")
    anyo, mes, dia = leer(FUENTE, "consultado").split("-")
    fecha = f"{int(dia)}/{int(mes)}/{anyo}"

    # La figura no se dibuja si los numeros no cuadran.
    et = f["excluidos_texto"]
    if f["excluidos_titulo"] + f["texto_completo"] != f["cribados"]:
        raise SystemExit("el flujo no cuadra en el cribado")
    if f["incluidos"] + sum(et.values()) + f["texto_completo_pendiente"] != f["texto_completo"]:
        raise SystemExit("el flujo no cuadra en el texto completo")

    fig, ax = plt.subplots(figsize=(6.6, 6.9))
    ax.set_xlim(0, 1); ax.set_ylim(0.06, 1); ax.axis("off")

    IZQ, DER, W = 0.055, 0.565, 0.38
    ax.text(IZQ + W / 2, 0.982, "Bases bibliográficas", ha="center",
            fontsize=8, color=TINTA, fontweight="bold")
    ax.text(DER + W / 2, 0.982, "Otros métodos", ha="center",
            fontsize=8, color=TINTA, fontweight="bold")

    d = f["bases_detalle"]
    caja(ax, IZQ, 0.855, W, 0.105,
         f"Registros declarados por las API\n"
         f"n = {miles(d['declarado_por_api_s2_y_arxiv'])}\n"
         f"recuperados n = {miles(d['descargados_con_duplicados'])}")
    caja(ax, DER, 0.855, W, 0.105,
         f"Búsqueda de citas y fuentes\ninstitucionales (EFFIS, MITECO,\n"
         f"Copernicus, JRC)\nn = {f['otros_metodos']}")
    ax.text(DER + W / 2, 0.835, "Se citan en el capítulo, pero no entran\n"
            "en el recuento del cribado.", ha="center", va="top",
            fontsize=6.8, color=TINTA_2, linespacing=1.5)

    caja(ax, IZQ, 0.720, W, 0.070,
         f"Duplicados retirados\nn = {f['duplicados']}", tenue=True)
    caja(ax, IZQ, 0.585, W, 0.070,
         f"Cribados por título y resumen\nn = {miles(f['cribados'])}")
    # Las exclusiones se ramifican SIEMPRE a la derecha: es la lectura que PRISMA espera.
    caja(ax, DER, 0.585, W, 0.070,
         f"Excluidos por título/resumen\nn = {miles(f['excluidos_titulo'])}", tenue=True)
    caja(ax, IZQ, 0.450, W, 0.070,
         f"Evaluados a texto completo\nn = {f['texto_completo']}")

    motivos = "\n".join(
        f"· {MOTIVOS[k]}: {v}" for k, v in sorted(et.items(), key=lambda x: -x[1]))
    caja(ax, DER, 0.340, W, 0.200,
         f"Excluidos a texto completo\nn = {sum(et.values())}\n{motivos}", tenue=True)

    caja(ax, IZQ, 0.300, W, 0.075,
         f"Pendientes de texto completo\nn = {f['texto_completo_pendiente']}", tenue=True)
    caja(ax, IZQ, 0.155, W, 0.085,
         f"Estudios incluidos\nn = {f['incluidos']}", destacada=True)

    cx = IZQ + W / 2
    dx = DER + W / 2
    for y0, y1 in ((0.855, 0.790), (0.720, 0.655), (0.585, 0.520),
                   (0.450, 0.375), (0.300, 0.240)):
        flecha(ax, (cx, y0 - RELLENO), (cx, y1 + RELLENO))
    # Sin flecha desde "otros metodos": esas referencias no pasaron por el cribado
    # (1953 = 1888 + 65 cuadra sin ellas) y una flecha diria lo contrario.
    flecha(ax, (cx, 0.620), (DER - RELLENO, 0.620))   # cribados -> excluidos por titulo
    flecha(ax, (cx, 0.485), (DER - RELLENO, 0.485))   # texto completo -> excluidos

    # La limitacion no es una caja del flujo: es una nota, y se dice como tal.
    ax.text(dx, 0.240,
            "Scopus y Web of Science no se\nconsultaron: requieren acceso\n"
            "institucional.",
            ha="center", va="top", fontsize=6.8, color=TINTA_2, linespacing=1.5)

    ax.text(0.5, 0.085,
            f"Búsqueda del {fecha}. Un solo revisor.",
            ha="center", fontsize=6.6, color=MUTED)

    guardar(fig, "c1_prisma_flujo", FUENTE.name)


if __name__ == "__main__":
    main()
