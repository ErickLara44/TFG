#!/usr/bin/env python3
"""D4 -- Redundancia entre las variables candidatas del datacubo.

Es la figura que justifica la seleccion de variables: las descartadas estan en
ella, junto a las que se quedaron. Lee outputs/correlacion_candidatas.json, que
escribe scripts/correlacion_candidatas.py.

Decisiones de diseno:

  - Se dibuja |r|, no r. La pregunta es "estas dos variables dicen lo mismo?",
    y r = -0,95 es tan redundante como +0,95. Con |r| basta una sola gama de
    claro a oscuro, que se lee igual impresa en blanco y negro; una divergente
    azul-rojo con brazos de igual luminosidad perderia el signo al imprimirse
    y, con 77 variables, no hay sitio para escribir la cifra en cada celda. El
    signo se conserva en el JSON y en la tabla del texto.
  - Gama azul de la paleta de referencia de dataviz, del paso 100 al 700, con
    el gris neutro en 0: el paso mas claro puede fundirse con el fondo porque
    significa "casi nada".
  - Dos columnas de marcas entre los nombres y la matriz dicen que variables
    entran en cada modelo (I = ignicion, P = propagacion). Lo que no lleva marca
    es candidata descartada. Las marcas son negras: sobreviven a la impresion.
  - Familias separadas por un hueco y nombradas sobre su bloque diagonal.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from _estilo import (MUTED, OUTPUTS, SUPERFICIE, TINTA, TINTA_2, aplicar_estilo,
                     coma, guardar, leer)
from d3_matriz_correlacion import ETIQUETAS as ETIQUETAS_37

FUENTE = OUTPUTS / "correlacion_candidatas.json"

SECUENCIAL = LinearSegmentedColormap.from_list("abs_r", [
    "#f0efec", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b",
])

ETIQUETAS = {
    **ETIQUETAS_37,
    "t2m_min": "T mínima", "RH_mean": "HR media", "RH_range": "HR rango",
    "surface_pressure_max": "Presión máx.", "surface_pressure_min": "Presión mín.",
    "surface_pressure_range": "Presión rango", "surface_pressure_mean": "Presión media",
    "FAPAR": "FAPAR", "SWI_005": "SWI 005", "SWI_010": "SWI 010",
    "elevation_stdev": "Elevación (desv.)", "slope_stdev": "Pendiente (desv.)",
    "roughness_mean": "Rugosidad", "roughness_stdev": "Rugosidad (desv.)",
    **{f"aspect_{k}": f"Orientación {k}" for k in range(1, 9)},
    "aspect_NODATA": "Sin orientación",
    "CLC_2018_artificial_vegetation_proportion": "Vegetación artificial",
    "CLC_2018_arable_land_proportion": "Tierra arable",
    "CLC_2018_permanent_crops_proportion": "Cultivos permanentes",
    "CLC_2018_heterogeneous_agriculture_proportion": "Agrícola heterogénea",
    "CLC_2018_open_space_proportion": "Espacios abiertos",
    "CLC_2018_forest_and_semi_natural_proportion": "Forestal y seminatural",
    "CLC_2018_inland_wetlands_proportion": "Humedal interior",
    "CLC_2018_maritime_wetlands_proportion": "Humedal marítimo",
    "CLC_2018_wetlands_proportion": "Humedales",
    "CLC_2018_inland_waters_proportion": "Aguas interiores",
    "CLC_2018_marine_waters_proportion": "Aguas marinas",
    "CLC_2018_waterbody_proportion": "Masas de agua (CLC)",
    "CLC_2006_forest_proportion": "Bosque (CLC 2006)",
    "dist_to_roads_stdev": "Dist. carreteras (desv.)",
    "dist_to_railways_stdev": "Dist. ferrocarril (desv.)",
    "dist_to_waterways_stdev": "Dist. cauces (desv.)",
    "popdens_2008": "Densidad pobl. 2008", "is_waterbody": "Masa de agua",
}

# Familias, en el orden en que se dibujan. Cada variable del JSON tiene que caer
# en exactamente una: si aparece una nueva, la figura falla en vez de esconderla.
FAMILIAS = [
    ("Temperatura", ["t2m_mean", "t2m_max", "t2m_min", "t2m_range", "LST"]),
    ("Humedad del aire", ["RH_mean", "RH_max", "RH_min", "RH_range"]),
    ("Presión", ["surface_pressure_mean", "surface_pressure_max",
                 "surface_pressure_min", "surface_pressure_range"]),
    ("Viento y lluvia", ["wind_speed_mean", "wind_speed_max",
                         "wind_direction_mean_sin", "wind_direction_mean_cos",
                         "wind_direction_at_max_speed_sin", "wind_direction_at_max_speed_cos",
                         "total_precipitation_mean"]),
    ("Vegetación", ["NDVI", "LAI", "FAPAR"]),
    ("Suelo y FWI", ["SWI_001", "SWI_005", "SWI_010", "SWI_020", "FWI"]),
    ("Topografía", ["elevation_mean", "elevation_stdev", "slope_mean", "slope_stdev",
                    "roughness_mean", "roughness_stdev",
                    *[f"aspect_{k}" for k in range(1, 9)], "aspect_NODATA"]),
    ("Cobertura (CLC 2018)", [
        "CLC_2018_forest_proportion", "CLC_2006_forest_proportion",
        "CLC_2018_scrub_proportion", "CLC_2018_open_space_proportion",
        "CLC_2018_forest_and_semi_natural_proportion",
        "CLC_2018_arable_land_proportion", "CLC_2018_permanent_crops_proportion",
        "CLC_2018_heterogeneous_agriculture_proportion", "CLC_2018_agricultural_proportion",
        "CLC_2018_urban_fabric_proportion", "CLC_2018_industrial_proportion",
        "CLC_2018_mine_proportion", "CLC_2018_artificial_vegetation_proportion",
        "CLC_2018_artificial_proportion",
        "CLC_2018_inland_wetlands_proportion", "CLC_2018_maritime_wetlands_proportion",
        "CLC_2018_wetlands_proportion", "CLC_2018_inland_waters_proportion",
        "CLC_2018_marine_waters_proportion", "CLC_2018_waterbody_proportion"]),
    ("Antrópicas", ["dist_to_roads_mean", "dist_to_roads_stdev",
                    "dist_to_railways_mean", "dist_to_railways_stdev",
                    "dist_to_waterways_mean", "dist_to_waterways_stdev",
                    "popdens_2020", "popdens_2008", "is_natura2000", "is_waterbody"]),
    ("Calendario", ["is_holiday", "is_weekend", "day_of_year_sin", "day_of_year_cos"]),
]

FUENTE_ETIQ = 4.4


def dibujar(fuente: Path = FUENTE):
    variables = leer(fuente, "variables")
    r = np.abs(np.array(leer(fuente, "pearson"), dtype=float))
    en_ign = set(leer(fuente, "en_ignicion"))
    en_spr = set(leer(fuente, "en_propagacion"))

    orden = [v for _, vs in FAMILIAS for v in vs]
    sobran, faltan = set(variables) - set(orden), set(orden) - set(variables)
    if sobran or faltan:
        raise KeyError(f"familias desalineadas con el JSON: sin familia {sorted(sobran)}, "
                       f"sin dato {sorted(faltan)}")
    idx = [variables.index(v) for v in orden]
    r = r[np.ix_(idx, idx)]
    n = len(orden)
    tri = np.where(np.tril(np.ones((n, n), bool), k=-1), r, np.nan)

    aplicar_estilo()
    fig = plt.figure(figsize=(6.0, 7.2))
    # [marcas | matriz]; la barra de color va en la mitad superior vacia.
    gs = fig.add_gridspec(1, 2, width_ratios=[2.2, n], wspace=0.0)
    ax_m, ax = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    im = ax.imshow(np.ma.masked_invalid(tri), cmap=SECUENCIAL, vmin=0, vmax=1,
                   interpolation="nearest", aspect="auto")

    inicios, acc = [], 0
    for _, vs in FAMILIAS:
        inicios.append(acc)
        acc += len(vs)
    for k in range(n + 1):
        ax.axvline(k - 0.5, color=SUPERFICIE, linewidth=0.35, zorder=2)
        ax.axhline(k - 0.5, color=SUPERFICIE, linewidth=0.35, zorder=2)
    for c in inicios[1:]:
        ax.axvline(c - 0.5, color=SUPERFICIE, linewidth=2.0, zorder=3)
        ax.axhline(c - 0.5, color=SUPERFICIE, linewidth=2.0, zorder=3)
        ax_m.axhline(c - 0.5, color=SUPERFICIE, linewidth=2.0, zorder=3)
    for (nombre, _), ini in zip(FAMILIAS, inicios):
        ax.text(ini - 0.2, ini - 0.9, nombre, fontsize=5.6, color=MUTED,
                ha="left", va="bottom", style="italic", zorder=5)

    nombres = [ETIQUETAS[v] for v in orden]
    elegida = [v in en_ign or v in en_spr for v in orden]
    ax.set_yticks(range(n))
    ax.set_yticklabels([])
    ax.set_xticks(range(n))
    ax.set_xticklabels(nombres, rotation=90, fontsize=FUENTE_ETIQ)
    for t, ok in zip(ax.get_xticklabels(), elegida):
        t.set_color(TINTA if ok else MUTED)
    for lado in ax.spines.values():
        lado.set_visible(False)
    ax.tick_params(length=0, pad=1.2)

    # Columna de marcas, con los nombres a su izquierda.
    ax_m.set_xlim(-0.5, 1.5)
    ax_m.set_ylim(n - 0.5, -0.5)
    for i, v in enumerate(orden):
        for j, dentro in enumerate((v in en_ign, v in en_spr)):
            if dentro:
                ax_m.add_patch(plt.Rectangle((j - 0.32, i - 0.32), 0.64, 0.64,
                                             facecolor=TINTA, edgecolor="none"))
    ax_m.set_yticks(range(n))
    ax_m.set_yticklabels(nombres, fontsize=FUENTE_ETIQ)
    for t, ok in zip(ax_m.get_yticklabels(), elegida):
        t.set_color(TINTA if ok else MUTED)
    ax_m.set_xticks([0, 1])
    ax_m.set_xticklabels(["I", "P"], fontsize=5.5, color=TINTA_2)
    ax_m.xaxis.tick_top()
    for lado in ax_m.spines.values():
        lado.set_visible(False)
    ax_m.tick_params(length=0, pad=1.2)

    barra = ax.inset_axes([0.56, 0.86, 0.40, 0.016])
    ticks = [0, 0.25, 0.5, 0.75, 1]
    cb = fig.colorbar(im, cax=barra, orientation="horizontal", ticks=ticks)
    cb.ax.set_xticklabels([coma(t, 2) if 0 < t < 1 else str(t) for t in ticks], fontsize=6)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, pad=2, colors=MUTED)
    cb.ax.set_title("|r| de Pearson", fontsize=6.8, color=TINTA_2, pad=3)
    barra.text(0.0, -3.4,
               "I, P: entra en el modelo de ignición o de propagación.\n"
               "Nombre en gris: candidata descartada.",
               fontsize=5.6, color=MUTED, ha="left", va="top", transform=barra.transAxes)
    return fig


def main(fuente: Path = FUENTE) -> None:
    fig = dibujar(fuente)
    n = leer(fuente, "n")
    guardar(fig, "d4_correlacion_candidatas", f"{fuente.name} ({n} celdas-día)")


if __name__ == "__main__":
    main()
