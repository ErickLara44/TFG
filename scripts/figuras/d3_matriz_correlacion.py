#!/usr/bin/env python3
"""D3 -- Matriz de correlacion de los 37 canales de ignicion.

Sustituye a la matriz del borrador, que se hizo sobre la lista de variables de
octubre de 2025 y no sobre la que usa el modelo. Lee outputs/correlacion_ignicion.json,
que escribe scripts/correlacion_ignicion.py; ninguna cifra esta escrita a mano.

Decisiones de diseno:

  - Triangulo inferior: la matriz es simetrica y la mitad superior repetiria lo
    mismo. La diagonal (siempre 1) tampoco informa.
  - La correlacion con la etiqueta va en una franja aparte, debajo. Responde a
    otra pregunta (relacion con el fuego, no redundancia entre entradas) y en
    este conjunto esta condicionada por el muestreo de negativos.
  - Divergente azul <-> rojo con gris neutro en 0. Los dos brazos tienen la
    misma luminosidad OKLab paso a paso (0,95 -> 0,81 -> 0,58 -> 0,39), asi que
    ningun signo pesa mas que el otro. Los pasos azules son los de la paleta de
    referencia de dataviz; los rojos se derivaron con su luminosidad y su croma
    sobre el tono del rojo de esa paleta.
  - En blanco y negro el signo se pierde: por eso las celdas con |r| >= umbral
    llevan el valor escrito, y el numero lleva el signo. Las demas no, para no
    poner una cifra en cada celda.
  - Los canales se agrupan como en la Seccion de seleccion de variables, con un
    hueco entre grupos.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from _estilo import (MUTED, OUTPUTS, SUPERFICIE, TINTA, TINTA_2, aplicar_estilo,
                     coma, guardar, leer)

FUENTE = OUTPUTS / "correlacion_ignicion.json"

DIVERGENTE = LinearSegmentedColormap.from_list("azul_gris_rojo", [
    "#104281", "#2a78d6", "#9ec5f4", "#f0efec", "#f1aea8", "#c74845", "#762221",
])

ETIQUETAS = {
    "elevation_mean": "Elevación", "slope_mean": "Pendiente",
    "CLC_2018_forest_proportion": "Bosque", "CLC_2018_scrub_proportion": "Matorral",
    "CLC_2018_agricultural_proportion": "Agrícola",
    "CLC_2018_urban_fabric_proportion": "Tejido urbano",
    "CLC_2018_artificial_proportion": "Artificial",
    "CLC_2018_industrial_proportion": "Industrial", "CLC_2018_mine_proportion": "Minería",
    "dist_to_roads_mean": "Dist. carreteras", "dist_to_railways_mean": "Dist. ferrocarril",
    "dist_to_waterways_mean": "Dist. cauces", "popdens_2020": "Densidad pobl.",
    "is_natura2000": "Natura 2000",
    "t2m_mean": "T media", "t2m_max": "T máxima", "t2m_range": "T rango",
    "RH_min": "HR mínima", "RH_max": "HR máxima",
    "wind_speed_mean": "Viento medio", "wind_speed_max": "Viento máximo",
    "wind_direction_mean_sin": "Dir. viento (sen)",
    "wind_direction_mean_cos": "Dir. viento (cos)",
    "wind_direction_at_max_speed_sin": "Dir. racha (sen)",
    "wind_direction_at_max_speed_cos": "Dir. racha (cos)",
    "surface_pressure_mean": "Presión", "total_precipitation_mean": "Precipitación",
    "NDVI": "NDVI", "LAI": "LAI", "SWI_001": "SWI 001", "SWI_020": "SWI 020",
    "FWI": "FWI", "LST": "LST",
    "is_holiday": "Festivo", "is_weekend": "Fin de semana",
    "day_of_year_sin": "Día del año (sen)", "day_of_year_cos": "Día del año (cos)",
}

# (nombre, primer canal del grupo). El orden es el de IGNITION_FEATURES.
GRUPOS = [
    ("Topografía", "elevation_mean"), ("Cobertura", "CLC_2018_forest_proportion"),
    ("Antrópicas", "dist_to_roads_mean"), ("Meteorología", "t2m_mean"),
    ("Vegetación e índices", "NDVI"), ("Calendario", "is_holiday"),
]


def _rejilla_de_celdas(ax, n_filas, n_cols):
    """Hueco del color de la superficie entre celdas: sustituye a los bordes."""
    for k in range(n_cols + 1):
        ax.axvline(k - 0.5, color=SUPERFICIE, linewidth=0.6, zorder=2)
    for k in range(n_filas + 1):
        ax.axhline(k - 0.5, color=SUPERFICIE, linewidth=0.6, zorder=2)


def _cortes_de_grupo(ax, cortes, eje):
    for c in cortes:
        (ax.axvline if eje == "x" else ax.axhline)(c - 0.5, color=SUPERFICIE,
                                                   linewidth=2.6, zorder=3)


def _rotular(ax, matriz, umbral, filas, cols):
    for i in filas:
        for j in cols:
            r = matriz[i, j]
            if np.isfinite(r) and abs(r) >= umbral:
                ax.text(j, i, coma(r, 2).replace("0,", ",", 1).replace("-,", "−,"),
                        ha="center", va="center", fontsize=4.1, color=SUPERFICIE,
                        zorder=4)


def dibujar(fuente: Path = FUENTE):
    canales = leer(fuente, "canales")
    r = np.array(leer(fuente, "pearson"), dtype=float)
    etiqueta = np.array([leer(fuente, "con_etiqueta", c, "pearson") for c in canales])
    umbral = leer(fuente, "umbral_fuerte")
    n = len(canales)
    nombres = [ETIQUETAS[c] for c in canales]
    cortes = [canales.index(primero) for _, primero in GRUPOS][1:]

    # Filas 1..n-1 y columnas 0..n-1: el triangulo estrictamente inferior.
    triangulo = np.where(np.tril(np.ones((n, n), bool), k=-1), r, np.nan)[1:]

    aplicar_estilo()
    fig, (ax, ax_e) = plt.subplots(
        2, 1, figsize=(6.0, 6.9), sharex=True,
        gridspec_kw={"height_ratios": [n - 1, 1], "hspace": 0.035},
    )
    kw = dict(cmap=DIVERGENTE, vmin=-1, vmax=1, interpolation="nearest", aspect="auto")
    im = ax.imshow(np.ma.masked_invalid(triangulo), **kw)
    ax_e.imshow(etiqueta[None, :], **kw)

    for a, filas in ((ax, n - 1), (ax_e, 1)):
        _rejilla_de_celdas(a, filas, n)
        _cortes_de_grupo(a, cortes, "x")
        for lado in a.spines.values():
            lado.set_visible(False)
        a.tick_params(length=0, pad=1.5)
    _cortes_de_grupo(ax, [c - 1 for c in cortes], "y")

    _rotular(ax, triangulo, umbral, range(n - 1), range(n))
    _rotular(ax_e, etiqueta[None, :], umbral, range(1), range(n))

    ax.set_yticks(range(n - 1))
    ax.set_yticklabels(nombres[1:], fontsize=5.6, color=TINTA_2)
    ax_e.set_yticks([0])
    ax_e.set_yticklabels(["Etiqueta: fuego"], fontsize=5.6, color=TINTA)
    ax_e.set_xticks(range(n))
    ax_e.set_xticklabels(nombres, fontsize=5.6, color=TINTA_2, rotation=90)

    # Nombre de cada grupo sobre su bloque diagonal, en la mitad vacia.
    inicios = [0] + cortes
    for (nombre, _), ini in zip(GRUPOS, inicios):
        ax.text(ini - 0.3, ini - 1.25, nombre, fontsize=6, color=MUTED,
                ha="left", va="bottom", style="italic")

    barra = ax.inset_axes([0.60, 0.80, 0.36, 0.022])
    cb = fig.colorbar(im, cax=barra, orientation="horizontal", ticks=[-1, -0.5, 0, 0.5, 1])
    cb.ax.set_xticklabels([coma(t, 1) if t not in (-1, 0, 1) else str(t)
                           for t in (-1, -0.5, 0, 0.5, 1)], fontsize=6.5)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, pad=2, colors=MUTED)
    cb.ax.set_title("Correlación de Pearson", fontsize=7, color=TINTA_2, pad=3)
    barra.text(1.0, -2.6, f"cifra escrita si |r| ≥ {coma(umbral, 1)}", fontsize=6,
               color=MUTED, ha="right", va="top", transform=barra.transAxes)
    return fig


def main(fuente: Path = FUENTE) -> None:
    fig = dibujar(fuente)
    n = leer(fuente, "n")
    guardar(fig, "d3_matriz_correlacion",
            f"{fuente.name} ({n} parches de entrenamiento)")


if __name__ == "__main__":
    main()
