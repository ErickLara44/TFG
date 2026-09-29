#!/usr/bin/env python3
"""A4 — Historial de la corrida de entrenamiento de ignicion.

Dos paneles apilados porque las perdidas (~0,5-0,9) y el AUPRC (~0,69-0,73) son
magnitudes distintas. Un eje doble alinearia las dos escalas de forma arbitraria
e inventaria una correlacion.

La figura existe para hacer visible una cosa: la perdida de entrenamiento baja
mientras la de validacion sube. Es sobreajuste desde la segunda epoca, y en
texto cuesta de ver.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from _estilo import (ACENTO, ALTO_DOBLE, ESTILOS_LINEA, MARCADORES, MUTED,
                     OUTPUTS, SERIE, TINTA_2, aplicar_estilo, coma,
                     eje_con_coma, etiqueta_directa, guardar, leer,
                     paneles_apilados, rejilla)

FUENTE = OUTPUTS / "ignition_metrics_v2.json"


def main() -> None:
    aplicar_estilo()

    train = leer(FUENTE, "historial", "train_loss")
    val = leer(FUENTE, "historial", "val_loss")
    auprc = leer(FUENTE, "historial", "auprc")
    elegida = leer(FUENTE, "epoca_elegida")          # indice 0-based
    completadas = leer(FUENTE, "epocas_completadas")
    previstas = leer(FUENTE, "epocas_previstas")

    if not (len(train) == len(val) == len(auprc) == completadas):
        raise ValueError(
            f"El historial no cuadra: train={len(train)}, val={len(val)}, "
            f"auprc={len(auprc)}, epocas_completadas={completadas}"
        )

    ep = np.arange(1, completadas + 1)
    fig, (ax1, ax2) = paneles_apilados(alto=ALTO_DOBLE, ratios=(3, 2))

    # --- Panel superior: las dos perdidas -------------------------------
    rejilla(ax1, "y")
    ax1.plot(ep, train, color=SERIE[0], linestyle=ESTILOS_LINEA[0],
             marker=MARCADORES[0], label="Entrenamiento", zorder=4)
    ax1.plot(ep, val, color=SERIE[1], linestyle=ESTILOS_LINEA[1],
             marker=MARCADORES[1], label="Validación", zorder=4)

    etiqueta_directa(ax1, ep[-1], train[-1], "  train", SERIE[0], dx=0.12)
    etiqueta_directa(ax1, ep[-1], val[-1], "  val", SERIE[1], dx=0.12)

    ax1.set_ylabel("Pérdida")
    ax1.set_title("Las dos pérdidas divergen desde la segunda época", loc="left", pad=8)

    # --- Panel inferior: AUPRC de validacion ----------------------------
    rejilla(ax2, "y")
    ax2.plot(ep, auprc, color=SERIE[2], linestyle=ESTILOS_LINEA[0],
             marker=MARCADORES[2], zorder=4)

    x_el, y_el = ep[elegida], auprc[elegida]
    ax2.plot([x_el], [y_el], marker="o", markersize=11, markerfacecolor="none",
             markeredgecolor=ACENTO, markeredgewidth=1.8, zorder=5)
    etiqueta_directa(ax2, x_el, y_el, f"  época elegida · {coma(y_el, 4)}",
                     ACENTO, dx=0.12)

    # Hueco arriba: sin el, la etiqueta se sale del panel.
    lo, hi = min(auprc), max(auprc)
    margen = (hi - lo) * 0.22
    ax2.set_ylim(lo - margen * 0.6, hi + margen)
    eje_con_coma(ax2, "y", 3)
    eje_con_coma(ax1, "y", 2)

    ax2.set_ylabel("AUPRC (validación)")
    ax2.set_xlabel("Época")
    ax2.set_xticks(range(1, previstas + 1))

    # --- Zona no ejecutada, en los dos paneles --------------------------
    for ax in (ax1, ax2):
        ax.axvspan(completadas + 0.5, previstas + 0.5,
                   color=MUTED, alpha=0.10, zorder=1, linewidth=0)
        ax.set_xlim(0.6, previstas + 0.5)

    medio = (completadas + previstas) / 2 + 0.5
    ax1.annotate(f"épocas {completadas + 1}–{previstas}\nno ejecutadas",
                 xy=(medio, np.mean(ax1.get_ylim())),
                 ha="center", va="center", fontsize=8.5, color=TINTA_2,
                 linespacing=1.4, zorder=3)

    guardar(fig, "a4_historial_corrida", FUENTE.name)


if __name__ == "__main__":
    main()
