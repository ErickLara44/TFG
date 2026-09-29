#!/usr/bin/env python3
"""A2 — Ignicion: los SIETE modelos en seis metricas.

Historia de esta figura, que es la del capitulo. La primera version mostraba una
barra por modelo (solo el AUPRC) con tres modelos. La segunda paso a small
multiples de seis metricas, porque una barra ocultaba que la ConvLSTM perdia en
sensibilidad. Esta tercera anyade los cuatro modelos tabulares, y con ellos la
conclusion cambia de signo: la ConvLSTM ya no gana en cinco de seis metricas,
pierde en todas menos una frente a XGBoost sobre el parche.

Las filas van ordenadas por AUPRC creciente, no con el modelo propuesto arriba.
Ordenar por merito es la unica forma de que la figura no discuta con su tabla.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import matplotlib.pyplot as plt
from _estilo import (ACENTO, ANCHO, MUTED, OUTPUTS, TINTA, TINTA_2,
                     aplicar_estilo, coma, guardar, leer)

LB = OUTPUTS / "baselines_ignicion.json"
MODELO = OUTPUTS / "test_results_v2.json"

METRICAS = [
    ("auprc",     "AUPRC",         True,  "área bajo precisión-sensibilidad"),
    ("auroc",     "AUROC",         True,  "área bajo ROC"),
    ("precision", "Precisión",     True,  "de lo marcado, cuánto arde"),
    # `mayor_mejor` decide que valor se marca en negrita. La sensibilidad estaba
    # en False -- "menor es mejor" -- y la figura ponia en negrita el PEOR recall
    # como si fuera el mejor. Daba la casualidad de que era el de la ConvLSTM.
    ("recall",    "Sensibilidad",  True,  "de lo que arde, cuánto se marca"),
    ("f1",        "F1",            True,  "media armónica"),
    ("fpr",       "Tasa de falsos positivos", False, "menor es mejor"),
]

# (etiqueta, clave en baselines_ignicion.json o None para el modelo propuesto)
# Orden: AUPRC creciente. Se fija a mano y se COMPRUEBA al dibujar, para que un
# cambio en los numeros no deje la figura ordenada por un criterio caducado.
MODELOS = [
    ("Umbral sobre FWI",      "fwi_solo"),
    ("Logística · 37 var.",   "logistica_pixel_central"),
    ("ConvLSTM",              None),
    ("Random Forest · 37",    "random_forest_central"),
    ("XGBoost · 111",         "xgboost_temporal"),
    ("XGBoost · 37",          "xgboost_central"),
    ("XGBoost · 444",         "xgboost_parche"),
]
N = len(MODELOS)


def valor(clave_modelo, metrica):
    return leer(MODELO, metrica) if clave_modelo is None else leer(LB, clave_modelo, metrica)


def main() -> None:
    aplicar_estilo()

    auprc = [valor(c, "auprc") for _, c in MODELOS]
    if auprc != sorted(auprc):
        raise SystemExit(
            "MODELOS ya no esta ordenado por AUPRC creciente: "
            f"{[round(v, 4) for v in auprc]}. Reordena la lista antes de publicar "
            "la figura; el pie de la tabla del capitulo afirma ese orden."
        )

    prevalencia = leer(MODELO, "prevalencia_del_conjunto")
    idx_modelo = [c for _, c in MODELOS].index(None)

    fig, axes = plt.subplots(2, 3, figsize=(ANCHO, 6.1))
    fig.subplots_adjust(hspace=0.30, wspace=0.10, left=0.215, right=0.99,
                        top=0.855, bottom=0.05)

    for idx, (ax, (clave, titulo, mayor_mejor, glosa)) in enumerate(
            zip(axes.ravel(), METRICAS)):
        valores = [valor(c, clave) for _, c in MODELOS]
        mejor = (max(range(N), key=lambda i: valores[i]) if mayor_mejor
                 else min(range(N), key=lambda i: valores[i]))

        colores = [ACENTO if i == idx_modelo else MUTED for i in range(N)]
        barras = ax.barh(range(N), valores, height=0.66, color=colores,
                         zorder=3, linewidth=0)

        for i, (b, v) in enumerate(zip(barras, valores)):
            ax.annotate(coma(v, 3), xy=(v, b.get_y() + b.get_height() / 2),
                        xytext=(4, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=7.2,
                        fontweight="bold" if i == mejor else "normal",
                        color=TINTA if i == mejor else TINTA_2)
        if clave == "auprc":
            ax.axvline(prevalencia, color=TINTA_2, linewidth=0.9, zorder=4)
            ax.annotate("azar", xy=(prevalencia, -0.52), xytext=(2, 0),
                        textcoords="offset points", fontsize=6.5,
                        color=TINTA_2, ha="left", va="center",
                        annotation_clip=False)

        ax.set_title(titulo, loc="left", fontsize=9, pad=13)
        ax.annotate(glosa, xy=(0, 1.02), xycoords="axes fraction",
                    fontsize=6.8, color=MUTED, ha="left", va="bottom")
        ax.set_xlim(0, 1.22)
        ax.set_ylim(N - 0.4, -0.75)
        ax.set_yticks(range(N))
        ax.set_yticklabels([n for n, _ in MODELOS] if idx % 3 == 0 else [],
                           fontsize=7.6)
        for i, t in enumerate(ax.get_yticklabels()):
            if i == idx_modelo:
                t.set_color(ACENTO)
                t.set_fontweight("bold")
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0,5", "1"], fontsize=7)
        ax.tick_params(axis="y", length=0)
        ax.grid(True, axis="x", zorder=0)
        ax.set_axisbelow(True)

    fig.suptitle("Cuatro modelos tabulares superan a la ConvLSTM en ignición",
                 x=0.012, y=0.995, ha="left", fontsize=10.5, color=TINTA)
    fig.text(0.012, 0.955,
             "Conjunto de prueba de ignición, n = "
             f"{leer(MODELO, 'n'):,}".replace(",", ".") +
             f" · prevalencia {coma(prevalencia, 4)}. Mismos parches, mismos "
             "negativos y mismo protocolo de umbral en todas las filas.",
             fontsize=7.4, color=MUTED, ha="left", va="top")
    fig.text(0.012, 0.923,
             "En negrita, el mejor de cada métrica; en azul, el modelo propuesto. "
             "Filas ordenadas por AUPRC creciente; «37/111/444» es el número de variables.",
             fontsize=7.4, color=MUTED, ha="left", va="top")

    guardar(fig, "a2_auprc_ignicion", f"{LB.name} + {MODELO.name}")


if __name__ == "__main__":
    main()
