#!/usr/bin/env python3
"""A10 — Propagacion con el estado en t0 de FIRMS: tres arquitecturas, cuatro
semillas cada una, frente a las lineas base.

Sustituye a la A3 como figura de propagacion. La A3 media la etiqueta vieja,
que resulto ser el borde de rasterizacion de EFFIS (A1, 15-11-2026); sus
cifras quedan como evidencia de la auditoria, no como resultado.

Las redes se dibujan con un punto por semilla y un trazo en la media. Se ven
las semillas y no solo la media porque la CNN tiene una semilla (s2) que no
aprendio: su media (0,22) junta tres corridas de ~0,29 con una al azar, y la
barra de la media sola contaria una historia que ninguna corrida cuenta.

Las filas van por la mediana de prueba creciente, que es robusta a esa semilla.
El orden se comprueba al dibujar, como en la A2.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from _estilo import (ACENTO, MUTED, OUTPUTS, SERIE, TINTA, TINTA_2,
                     aplicar_estilo, coma, eje_con_coma, figura_simple,
                     guardar, leer, rejilla)

LB = OUTPUTS / "baselines_spread_firms.json"
ABL = OUTPUTS / "ablaciones_propagacion_firms.json"

# (etiqueta, clave en baselines_spread_firms.json, camino hasta el AUPRC de test)
TABULARES = [
    ("Dilatación calibrada",     ("dilatacion_calibrada", "test")),
    ("XGBoost por píxel · 10",   ("xgboost_10_rasgos", "test", "auprc")),
    ("Random Forest · 100",      ("random_forest_rico", "test", "auprc")),
    ("Logística por píxel · 10", ("logistica_por_pixel", "test")),
]
REDES = [
    ("LSTM por píxel", "lstm"),
    ("CNN", "cnn"),
    ("ConvLSTM", "convlstm"),
]
# La LSTM queda por debajo del mejor tabular: va entre la logistica y XGBoost
# rico. Se dice en el orden de las filas, no en un comentario de la memoria.
ORDEN = ["Dilatación calibrada", "XGBoost por píxel · 10", "Random Forest · 100",
         "Logística por píxel · 10", "LSTM por píxel", "XGBoost, vista rica · 100",
         "CNN", "ConvLSTM"]


def main() -> None:
    aplicar_estilo()

    todas = {}  # etiqueta -> (valores por semilla, es_red)
    for nombre, camino in TABULARES + [("XGBoost, vista rica · 100",
                                        ("xgboost_rico", "test", "auprc"))]:
        todas[nombre] = ([leer(LB, *camino)], False)
    for nombre, clave in REDES:
        todas[nombre] = (leer(ABL, clave, "auprc", "valores"), True)
    filas = [(n, *todas[n]) for n in ORDEN]

    medianas = [float(np.median(v)) for _, v, _ in filas]
    if medianas != sorted(medianas):
        raise SystemExit(
            "las filas ya no van por mediana de prueba creciente: "
            f"{[round(m, 4) for m in medianas]}. Reordena ORDEN.")

    semillas = leer(ABL, "convlstm", "semillas")
    prev = leer(LB, "prevalencia", "test")

    fig, ax = figura_simple(alto=3.9)
    rejilla(ax, "x")
    rng = np.random.default_rng(0)  # solo para separar puntos que se solapan

    for i, (nombre, valores, es_red) in enumerate(filas):
        color = ACENTO if es_red else MUTED
        if not es_red:
            ax.barh(i, valores[0], height=0.5, color=MUTED, alpha=0.45,
                    linewidth=0, zorder=3)
            ax.annotate(coma(valores[0], 3), xy=(valores[0], i), xytext=(5, 0),
                        textcoords="offset points", va="center", fontsize=7.8,
                        color=TINTA_2)
            continue
        v = np.asarray(valores)
        media = v.mean()
        sigma = v.std(ddof=1)
        jit = rng.uniform(-0.12, 0.12, size=len(v))
        ax.scatter(v, i + jit, s=22, color=color, zorder=5, linewidth=0)
        ax.plot([media, media], [i - 0.28, i + 0.28], color=TINTA,
                linewidth=1.6, zorder=6)
        ax.annotate(f"media {coma(media, 3)} ± {coma(sigma, 3)}",
                    xy=(v.max(), i), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=7.8, color=TINTA, fontweight="bold")

    # La semilla de la CNN que no aprendio: se senyala, no se esconde.
    v_cnn = leer(ABL, "cnn", "auprc", "valores")
    i_cnn = [n for n, _, _ in filas].index("CNN")
    j = int(np.argmin(v_cnn))
    ax.annotate(f"s{semillas[j]}: no aprendió\n(al nivel del azar)",
                xy=(v_cnn[j], i_cnn), xytext=(28, -16),
                textcoords="offset points", fontsize=7.2, color=TINTA_2,
                ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color=MUTED, linewidth=0.8))

    ax.axvline(prev, color=TINTA_2, linewidth=0.9, zorder=4)
    ax.annotate(f"azar ({coma(prev, 4)})", xy=(prev, -0.75), xytext=(3, 0),
                textcoords="offset points", fontsize=7.2, color=TINTA_2,
                ha="left", va="center", annotation_clip=False)

    ax.set_yticks(range(len(filas)))
    ax.set_yticklabels([n for n, _, _ in filas])
    for t, (_, _, es_red) in zip(ax.get_yticklabels(), filas):
        if es_red:
            t.set_color(ACENTO)
    ax.set_ylim(len(filas) - 0.5, -1.0)
    ax.set_xlim(0, 0.46)
    eje_con_coma(ax, "x", 1)
    ax.set_xlabel("AUPRC agrupado sobre celdas, conjunto de prueba")
    ax.tick_params(axis="y", length=0)
    ax.set_title("En propagación, ver el entorno cuenta más que la recurrencia",
                 loc="left", pad=8)
    fig.text(0.012, -0.02,
             f"Estado en t0 desde FIRMS. Redes: un punto por semilla "
             f"({', '.join(str(s) for s in semillas)}); el trazo negro es la media. "
             "Filas por mediana creciente.",
             fontsize=7.2, color=MUTED, ha="left", va="top")

    guardar(fig, "a10_ablaciones_propagacion_firms", f"{LB.name} + {ABL.name}")


if __name__ == "__main__":
    main()
