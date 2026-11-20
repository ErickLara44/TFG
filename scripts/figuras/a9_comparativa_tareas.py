#!/usr/bin/env python3
"""A9 — El resultado del capitulo: las dos tareas frente a la misma familia de rivales.

Es la figura que resume por que hay dos capitulos de resultados y no uno. La
ConvLSTM pierde en ignicion contra un modelo de arboles y gana en propagacion
contra el mismo tipo de rival, con el mismo protocolo en ambas.

Por que el eje es un COCIENTE y no el AUPRC. Las prevalencias de las dos tareas
difieren 160x por construccion (el conjunto de ignicion se equilibro a 1:2 con
negativos duros; el de propagacion conserva la natural), asi que ni el AUPRC ni
el multiplo sobre el azar son comparables entre tareas. El cociente contra el
MEJOR RIVAL si lo es: mide lo mismo en las dos, "cuanto mejor que lo mejor que
se consigue sin aprendizaje profundo".

Escala logaritmica porque el dato es un cociente: en log, 0,5x y 2x quedan a la
misma distancia de 1, que es lo que un cociente significa. En lineal, perder a
la mitad pareceria un error pequenyo y ganar el doble uno enorme.

El panel inferior existe para desactivar una lectura equivocada del superior:
que propagacion sea "la tarea facil". Con la etiqueta vieja (borde de
rasterizacion de EFFIS) las dos quedaban empatadas en AUPRC normalizado. Con el
estado en t0 de FIRMS (20-11-2026) la propagacion es claramente MAS dificil
(0,29 frente a 0,62), y aun asi es la tarea en la que gana la red.

Fuentes desde el 20-11-2026: lineas base de ignicion con el train completo, y
propagacion FIRMS con la media de cuatro semillas de la ConvLSTM.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from _estilo import (ANCHO, MUTED, OUTPUTS, SERIE, SUPERFICIE, TINTA, TINTA_2,
                     aplicar_estilo, coma, guardar, leer, rejilla)
import matplotlib.pyplot as plt

IG_LB = OUTPUTS / "baselines_ignicion_completo.json"
IG_MOD = OUTPUTS / "test_results_v2.json"
SP_LB = OUTPUTS / "baselines_spread_firms.json"
SP_MOD = OUTPUTS / "ablaciones_propagacion_firms.json"


def mejor_rival_ignicion():
    d = leer(IG_LB)
    cand = {k: v["auprc"] for k, v in d.items() if isinstance(v, dict) and "auprc" in v}
    k = max(cand, key=cand.get)
    return k, cand[k]


def mejor_rival_propagacion():
    d = leer(SP_LB)
    cand = {}
    for k, v in d.items():
        if k in ("prevalencia", "dilatacion_tabla"):
            continue
        if isinstance(v, dict) and "test" in v:
            t = v["test"]
            cand[k] = t["auprc"] if isinstance(t, dict) else t
    k = max(cand, key=cand.get)
    return k, cand[k]


NOMBRES = {
    "xgboost_parche": "XGBoost sobre estadísticos del parche (444 var.)",
    "xgboost_rico": "XGBoost por píxel, vista rica (100 var.)",
}


def main() -> None:
    aplicar_estilo()

    k_ig, riv_ig = mejor_rival_ignicion()
    k_sp, riv_sp = mejor_rival_propagacion()
    conv_ig = leer(IG_MOD, "auprc")
    conv_sp = leer(SP_MOD, "convlstm", "auprc", "media")
    prev_ig = leer(IG_MOD, "prevalencia_del_conjunto")
    prev_sp = leer(SP_LB, "prevalencia", "test")

    norm = lambda a, p: (a - p) / (1 - p)
    tareas = [
        ("Ignición", conv_ig, riv_ig, prev_ig, k_ig, SERIE[1]),
        ("Propagación", conv_sp, riv_sp, prev_sp, k_sp, SERIE[0]),
    ]

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(ANCHO, 4.5),
        gridspec_kw={"height_ratios": [2.1, 1], "hspace": 0.95})

    # ---------- panel superior: cociente sobre el mejor rival ----------
    for i, (nom, conv, riv, _, clave, color) in enumerate(tareas):
        r = conv / riv
        izq, der = min(1.0, r), max(1.0, r)
        ax.barh(i, der - izq, left=izq, height=0.5, color=color, zorder=3,
                linewidth=0)
        gana = r > 1
        ax.annotate(f"{coma(r, 2)}×", xy=(r, i),
                    xytext=(7 if gana else -7, 0), textcoords="offset points",
                    va="center", ha="left" if gana else "right",
                    fontsize=11, fontweight="bold", color=TINTA)
        ax.annotate(
            f"{coma(conv, 4)} frente a {coma(riv, 4)} · {NOMBRES.get(clave, clave)}",
            xy=(1.0, i), xytext=(0, -20), textcoords="offset points",
            va="center", ha="center", fontsize=7.2, color=MUTED)

    ax.axvline(1.0, color=TINTA, linewidth=1.3, zorder=5)
    # Con fondo: la linea de empate atraviesa el texto si se deja transparente.
    ax.annotate("empata con su mejor rival", xy=(1.0, -0.72), xytext=(0, 0),
                textcoords="offset points", fontsize=7.4, color=TINTA_2,
                ha="center", va="center", annotation_clip=False, zorder=6,
                bbox=dict(boxstyle="round,pad=0.25", facecolor=SUPERFICIE,
                          edgecolor="none"))
    ax.annotate("← aquí el modelo profundo pierde", xy=(0.96, 1.92), fontsize=7.4,
                color=MUTED, ha="right", va="center", annotation_clip=False)
    ax.annotate("aquí gana →", xy=(1.05, 1.92), fontsize=7.4,
                color=MUTED, ha="left", va="center", annotation_clip=False)

    ax.set_xscale("log")
    ax.set_xlim(0.55, 2.6)
    ax.set_ylim(2.05, -0.95)
    ax.set_yticks(range(2))
    ax.set_yticklabels([t[0] for t in tareas], fontsize=10)
    from matplotlib.ticker import NullFormatter, NullLocator
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([0.6, 0.8, 1, 1.5, 2])
    ax.set_xticklabels(["0,6×", "0,8×", "1×", "1,5×", "2×"], fontsize=8)
    ax.tick_params(axis="y", length=0)
    rejilla(ax, "x")
    ax.set_xlabel("AUPRC de la ConvLSTM ÷ AUPRC del mejor rival no profundo "
                  "(escala logarítmica)", fontsize=8)

    # ---------- panel inferior: dificultad comparable ----------
    for i, (nom, conv, _, prev, _, color) in enumerate(tareas):
        v = norm(conv, prev)
        ax2.barh(i, v, height=0.5, color=color, zorder=3, linewidth=0)
        ax2.annotate(coma(v, 3), xy=(v, i), xytext=(6, 0),
                     textcoords="offset points", va="center", ha="left",
                     fontsize=9, color=TINTA_2)
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(1.75, -0.75)
    ax2.set_yticks(range(2))
    ax2.set_yticklabels([t[0] for t in tareas], fontsize=10)
    ax2.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax2.set_xticklabels(["0", "0,25", "0,5", "0,75", "1"], fontsize=8)
    ax2.tick_params(axis="y", length=0)
    rejilla(ax2, "x")
    ax2.set_xlabel("AUPRC normalizado, $(\\mathrm{AUPRC}-\\pi)/(1-\\pi)$: "
                   "la propagación es la tarea más difícil", fontsize=8)

    fig.suptitle("El modelo profundo pierde donde el problema no es espacial\n"
                 "y gana donde sí lo es",
                 x=0.012, y=1.10, ha="left", fontsize=10.5, color=TINTA,
                 linespacing=1.4)
    fig.text(0.012, 1.005,
             "Mismo conjunto de prueba, mismo entrenamiento y mismo protocolo "
             "de umbral dentro de cada tarea. Propagación: media de 4 semillas.",
             fontsize=7.6, color=MUTED, ha="left", va="top")

    guardar(fig, "a9_comparativa_tareas",
            f"{IG_LB.name} + {IG_MOD.name} + {SP_LB.name} + {SP_MOD.name}")


if __name__ == "__main__":
    main()
