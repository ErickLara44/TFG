#!/usr/bin/env python3
"""Esquema general del pipeline metodologico de PIRA.

Es la unica figura de la memoria que NO lleva cifras. Es deliberado: la regla
3 de `_estilo.py` --ninguna cifra se escribe a mano-- se cumple aqui no
leyendo JSON sino no escribiendo ningun numero. Un esquema con cifras dentro
se queda obsoleto en cuanto se reentrena algo, y las cifras ya viven en las
tablas del capitulo de Resultados, que si salen del dato medido.

Las seis etapas son, literalmente, la enumeracion de `desarrollo.tex`. Si esa
lista cambia, esta figura tiene que cambiar con ella: ENTRADAS, TRONCO, RAMAS
y CIERRE son los unicos sitios que hay que tocar.

La estructura --tronco comun, bifurcacion en las dos tareas, reunion en la
validacion-- no es decorativa: es la razon por la que este trabajo puede
comparar las dos tareas entre si. Comparten datacubo, armonizacion y protocolo
de muestreo, asi que lo que difiere en los resultados es la tarea.
"""
from __future__ import annotations

import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import _estilo as E

# --- Contenido: la enumeracion de desarrollo.tex, sin adornos --------------

ENTRADAS = [
    ("Datacubo IberFire", "NetCDF · 1 km · paso diario"),
    ("Perímetros EFFIS", "huella de incendio por evento"),
]

TRONCO = [
    ("1", "Selección y armonización de variables",
     "del datacubo de partida a los conjuntos de cada tarea"),
    ("2", "Definición de las dos tareas y sus etiquetas",
     "ignición sobre celda-día · propagación sobre celdas nuevas"),
    ("3", "Generación de instancias y muestreo",
     "parches espaciotemporales y estrategia de negativos"),
]

RAMAS = [
    ("4", "Modelado\npredictivo\nde ignición", "ConvLSTM sobre celda-día"),
    ("5", "Modelado\nespaciotemporal\nde propagación", "ConvLSTM sobre el frente"),
]

CIERRE = ("6", "Validación frente a líneas base y mapas de riesgo",
          "ninguna métrica es un resultado hasta contrastarla")

# --- Geometria (coordenadas de 0 a 100 en los dos ejes) --------------------

ALTO = 6.9           # pulgadas; mas alto que ALTO_SIMPLE porque el flujo es vertical
MARGEN = 4.0
ANCHO_CAJA = 100 - 2 * MARGEN
ALTO_CAJA = 11.0
ALTO_ENTRADA = 8.5
ALTO_RAMA = 15.0

# Los dos ejes van de 0 a 100 sobre una figura que no es cuadrada, asi que un
# Circle saldria ovalado. La elipse corrige la relacion de aspecto.
RADIO_Y = 2.6
RADIO_X = RADIO_Y * ALTO / E.ANCHO


def _caja(ax, x, y, ancho, alto, titulo, pie, *, insignia=None, discontinua=False):
    """Una caja redondeada con titulo, pie opcional e insignia de etapa.

    El borde discontinuo distingue las dos ramas SIN depender del color: la
    memoria puede imprimirse en blanco y negro (regla 1 de `_estilo.py`).
    """
    ax.add_patch(FancyBboxPatch(
        (x, y), ancho, alto,
        boxstyle="round,pad=0,rounding_size=1.6",
        linewidth=1.0, edgecolor=E.BASE_EJE, facecolor=E.SUPERFICIE,
        linestyle="--" if discontinua else "-", zorder=2,
    ))

    # La insignia ocupa un canal propio a la izquierda y el texto empieza
    # DESPUES de el. Centrar el texto en el ancho completo lo hacia chocar con
    # la insignia en las cajas estrechas de la bifurcacion.
    if insignia is not None:
        cx, cy = x + 4.8, y + alto / 2
        ax.add_patch(mpatches.Ellipse(
            (cx, cy), 2 * RADIO_X, 2 * RADIO_Y,
            linewidth=0, facecolor=E.ACENTO, zorder=3))
        ax.text(cx, cy, insignia, ha="center", va="center",
                color=E.SUPERFICIE, fontsize=8.0, fontweight="bold", zorder=4)
        x_texto, alineacion = x + 9.8, "left"
    else:
        x_texto, alineacion = x + ancho / 2, "center"

    # Desplazamientos proporcionales al alto: asi una caja de dos lineas y otra
    # de una reparten su texto igual de bien sin tocarse con el pie.
    ax.text(x_texto, y + alto / 2 + alto * 0.15, titulo,
            ha=alineacion, va="center", color=E.TINTA,
            fontsize=9.0, fontweight="bold", linespacing=1.25, zorder=4)
    if pie:
        ax.text(x_texto, y + alto / 2 - alto * 0.22, pie,
                ha=alineacion, va="center", color=E.TINTA_2,
                fontsize=7.6, zorder=4)


def _flecha(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>", mutation_scale=11,
        linewidth=1.0, color=E.MUTED,
        shrinkA=0, shrinkB=0, zorder=1,
    ))


def main() -> None:
    E.aplicar_estilo()
    fig, ax = E.figura_simple(alto=ALTO)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 101.5)
    ax.axis("off")

    y = 100 - ALTO_ENTRADA

    # --- Entradas: dos fuentes, en paralelo --------------------------------
    ancho_entrada = (ANCHO_CAJA - 4.0) / 2
    centros_entrada = []
    for i, (titulo, pie) in enumerate(ENTRADAS):
        x = MARGEN + i * (ancho_entrada + 4.0)
        _caja(ax, x, y, ancho_entrada, ALTO_ENTRADA, titulo, pie)
        centros_entrada.append(x + ancho_entrada / 2)

    # --- Tronco comun: etapas 1 a 3 ----------------------------------------
    y_previo = y
    for insignia, titulo, pie in TRONCO:
        y -= ALTO_CAJA + 5.5
        if insignia == "1":
            for cx in centros_entrada:            # las dos fuentes confluyen
                _flecha(ax, cx, y_previo, 50, y + ALTO_CAJA)
        else:
            _flecha(ax, 50, y_previo, 50, y + ALTO_CAJA)
        _caja(ax, MARGEN, y, ANCHO_CAJA, ALTO_CAJA, titulo, pie, insignia=insignia)
        y_previo = y

    # --- Bifurcacion: las dos tareas ---------------------------------------
    y -= ALTO_RAMA + 6.0
    ancho_rama = (ANCHO_CAJA - 5.0) / 2
    centros_rama = []
    for i, (insignia, titulo, pie) in enumerate(RAMAS):
        x = MARGEN + i * (ancho_rama + 5.0)
        cx = x + ancho_rama / 2
        _flecha(ax, 50, y_previo, cx, y + ALTO_RAMA)
        _caja(ax, x, y, ancho_rama, ALTO_RAMA, titulo, pie,
              insignia=insignia, discontinua=(i == 1))
        centros_rama.append(cx)

    # --- Cierre: las dos ramas se reunen en la validacion -------------------
    y_previo = y
    y -= ALTO_CAJA + 6.0
    for cx in centros_rama:
        _flecha(ax, cx, y_previo, 50, y + ALTO_CAJA)
    insignia, titulo, pie = CIERRE
    _caja(ax, MARGEN, y, ANCHO_CAJA, ALTO_CAJA, titulo, pie, insignia=insignia)

    E.guardar(fig, "pipeline_pira", "docs/memoria/desarrollo.tex (las seis etapas)")


if __name__ == "__main__":
    main()
