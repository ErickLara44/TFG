#!/usr/bin/env python3
"""A3 — AUPRC de propagacion frente a sus CINCO lineas base.

Escala logaritmica: hay tres ordenes de magnitud entre el azar y el modelo.
Val y test se distinguen por TEXTURA, no por color, para que la figura
sobreviva a una impresion en blanco y negro.

La anotacion sobre "quemar lo detectado" es el punto de la figura: su AUPRC
coincide EXACTAMENTE con la prevalencia del conjunto, que es la comprobacion de
que la etiqueta quedo bien definida.

Las dos filas de XGBoost se anyadieron el 25/09/2026. En ignicion, ese mismo
experimento puso a la ConvLSTM por debajo de cuatro modelos tabulares; aqui la
deja 3,43x por encima del mejor de ellos. Esa asimetria es el resultado del
capitulo, y esta figura es la mitad que hay que leer junto a la A2.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from _estilo import (ACENTO, MUTED, OUTPUTS, TINTA, TINTA_2, aplicar_estilo,
                     coma, figura_simple, guardar, leer, rejilla)

LB = OUTPUTS / "baselines_spread.json"
MODELO = OUTPUTS / "resultados_spread_v2.json"
HIST = OUTPUTS / "historial_spread.json"


def main() -> None:
    aplicar_estilo()

    hist = leer(HIST)
    val_modelo = max(e["auprc_val"] for e in hist)

    filas = [
        ("Quemar lo detectado", leer(LB, "quemar_lo_detectado", "val"),
         leer(LB, "quemar_lo_detectado", "test"), False),
        ("Dilatación calibrada", leer(LB, "dilatacion_calibrada", "val"),
         leer(LB, "dilatacion_calibrada", "test"), False),
        ("XGBoost por píxel · 10", leer(LB, "xgboost_10_rasgos", "val", "auprc"),
         leer(LB, "xgboost_10_rasgos", "test", "auprc"), False),
        ("Logística por píxel · 10", leer(LB, "logistica_por_pixel", "val"),
         leer(LB, "logistica_por_pixel", "test"), False),
        ("XGBoost, vista rica · 100", leer(LB, "xgboost_rico", "val", "auprc"),
         leer(LB, "xgboost_rico", "test", "auprc"), False),
        ("ConvLSTM", val_modelo, leer(MODELO, "auprc"), True),
    ]
    orden = [f[2] for f in filas]
    if orden != sorted(orden):
        raise SystemExit(
            f"las filas ya no van por AUPRC de prueba creciente: {orden}")
    prev_test = leer(MODELO, "prevalencia")

    fig, ax = figura_simple(alto=4.3)
    rejilla(ax, "x")

    y = np.arange(len(filas))
    h = 0.34
    for i, (_, v_val, v_test, destacada) in enumerate(filas):
        color = ACENTO if destacada else MUTED
        ax.barh(i - h / 2, v_val, height=h, color=color, zorder=3,
                linewidth=0, alpha=0.55, hatch="///", edgecolor="white")
        ax.barh(i + h / 2, v_test, height=h, color=color, zorder=3, linewidth=0)
        for v, off in ((v_val, -h / 2), (v_test, h / 2)):
            ax.annotate(coma(v, 4), xy=(v, i + off), xytext=(5, 0),
                        textcoords="offset points", va="center", ha="left",
                        fontsize=8, fontweight="bold" if destacada else "normal",
                        color=TINTA if destacada else TINTA_2)

    # Leyenda de textura, no de color: es lo que sobrevive al blanco y negro
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor=MUTED, alpha=0.55, hatch="///", edgecolor="white", label="Validación"),
        Patch(facecolor=MUTED, label="Prueba"),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)

    ax.axvline(prev_test, color=TINTA_2, linewidth=1.1, zorder=4)
    ax.annotate(f"prevalencia del conjunto ({coma(prev_test, 4)})",
                xy=(prev_test, -0.95), xytext=(4, 0), textcoords="offset points",
                fontsize=8, color=TINTA_2, ha="left", va="center",
                annotation_clip=False)
    # Apunta a la barra de prueba de "quemar lo detectado", desde la derecha.
    ax.annotate("su AUPRC coincide\nexactamente con la prevalencia:\ncopiar equivale al azar",
                xy=(filas[0][2], 0 + h / 2), xytext=(104, 6),
                textcoords="offset points", fontsize=8, color=TINTA_2,
                ha="left", va="center", linespacing=1.5,
                arrowprops=dict(arrowstyle="->", color=MUTED, linewidth=0.9,
                                connectionstyle="arc3,rad=-0.2"))

    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([f[0] for f in filas])
    ax.set_xlabel("AUPRC (escala logarítmica)")
    ax.set_ylim(len(filas) - 0.4, -1.05)
    ax.set_xlim(prev_test * 0.55, None)
    ax.tick_params(axis="y", length=0)
    ax.set_title("En propagación el modelo bate a su mejor rival por 3,43×",
                 loc="left", pad=8)

    guardar(fig, "a3_auprc_propagacion", f"{LB.name} + {MODELO.name} + {HIST.name}")


if __name__ == "__main__":
    main()
