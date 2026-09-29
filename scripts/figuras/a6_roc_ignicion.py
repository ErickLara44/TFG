#!/usr/bin/env python3
"""A6 — Curva ROC de ignicion. OPCIONAL, y con dos advertencias.

Advertencia 1 (metodologica): el AUROC es optimista bajo prevalencia baja,
porque su denominador esta dominado por los verdaderos negativos. El Marco
Teorico lo argumenta. Esta figura va DESPUES de A1 y A2, nunca antes, y nunca
como resultado principal.

Advertencia 2 (de dato): el barrido de umbrales medido cubre 0,231-0,996, de
modo que la curva NO alcanza la esquina (1,1). Se dibuja el tramo medido y se
declara el rango en lugar de extrapolar. De las dos lineas base solo se dispone
del punto de operacion, asi que van como PUNTOS, no como curvas.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from _estilo import (BASE_EJE, MUTED, OUTPUTS, SERIE, TINTA_2, aplicar_estilo,
                     coma, eje_con_coma, figura_simple, guardar, leer, rejilla)

LB = OUTPUTS / "baselines_ignicion.json"
MODELO = OUTPUTS / "test_results_v2.json"


def main() -> None:
    aplicar_estilo()

    curva = leer(MODELO, "curva_operativa")
    fpr = [0.0] + [p["fpr"] for p in curva][::-1]
    tpr = [0.0] + [p["tpr"] for p in curva][::-1]
    umbrales = [p["umbral"] for p in curva]

    fig, ax = figura_simple(alto=3.8)
    rejilla(ax, "both")

    ax.plot([0, 1], [0, 1], color=BASE_EJE, linewidth=1.0,
            linestyle=(0, (4, 4)), zorder=2)
    ax.annotate("azar", xy=(0.52, 0.52), xytext=(6, -8),
                textcoords="offset points", fontsize=8, color=MUTED,
                rotation=38, rotation_mode="anchor")

    ax.plot(fpr, tpr, color=SERIE[0], linewidth=2.0, zorder=5,
            solid_capstyle="round")
    ax.annotate(f"ConvLSTM\nAUROC {coma(leer(MODELO, 'auroc'), 4)}",
                xy=(fpr[-1], tpr[-1]), xytext=(-8, 16),
                textcoords="offset points", fontsize=8.5, color=SERIE[0],
                fontweight="bold", ha="right", va="bottom", linespacing=1.5)

    puntos = [
        ("Logística de píxel central", "logistica_pixel_central", SERIE[2], "s",
         (12, -22), "left", "top"),
        ("Umbral sobre FWI", "fwi_solo", SERIE[1], "^",
         (-12, -18), "right", "top"),
    ]
    for nombre, clave, color, marca, desp, ha, va in puntos:
        x, y = leer(LB, clave, "fpr"), leer(LB, clave, "tpr")
        auroc = leer(LB, clave, "auroc")
        ax.plot([x], [y], marker=marca, markersize=9, color=color,
                markeredgecolor="white", markeredgewidth=1.4, zorder=6,
                linestyle="none")
        ax.annotate(f"{nombre}\nAUROC {coma(auroc, 4)}",
                    xy=(x, y), xytext=desp, textcoords="offset points",
                    fontsize=8.5, color=color, ha=ha, va=va,
                    linespacing=1.5,
                    arrowprops=dict(arrowstyle="-", color=MUTED,
                                    linewidth=0.8, shrinkA=0, shrinkB=5))

    ax.set_xlabel("Tasa de falsos positivos")
    ax.set_ylabel("Sensibilidad")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal", adjustable="box")
    eje_con_coma(ax, "x", 1)
    eje_con_coma(ax, "y", 1)

    ax.annotate(
        f"Umbrales medidos: {coma(min(umbrales), 3)}–{coma(max(umbrales), 3)}\n"
        "Líneas base: sólo punto de operación",
        xy=(0.50, 0.035), xycoords="axes fraction", fontsize=7.5,
        color=TINTA_2, ha="center", va="bottom", linespacing=1.5)

    guardar(fig, "a6_roc_ignicion", f"{MODELO.name} + {LB.name}")


if __name__ == "__main__":
    main()
