#!/usr/bin/env python3
"""B2 — Donde mira cada modelo: concentracion espacial de la atribucion.

Es la figura que explica el resultado del capitulo en vez de solo enunciarlo.

El eje Y es un COCIENTE, no una fraccion: atribucion dentro del radio dividida
entre celdas dentro del radio. Hace falta asi porque hay muchisimas mas celdas
lejos que cerca, de modo que una fraccion a secas bajaria cerca del centro
aunque el modelo no estuviera concentrando nada. Con el cociente, 1,0 significa
exactamente "reparte como si todas las celdas pesaran igual" y es la linea de
referencia; por encima, concentra.

Escala logaritmica en Y porque las dos tareas viven en ordenes distintos (42x
frente a 1,2x) y en lineal la de propagacion quedaria pegada al eje.

El radio es distancia de Chebyshev, la que corresponde al crecimiento del campo
receptivo de una convolucion 3x3. En ignicion se mide al pixel etiquetado; en
propagacion, al fuego de hoy. Son dos preguntas distintas porque el centro del
parche no significa nada en propagacion, y se declara en el pie.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import matplotlib.pyplot as plt
from _estilo import (ANCHO, ESTILOS_LINEA, MARCADORES, MUTED, OUTPUTS, SERIE,
                     SUPERFICIE, TINTA, TINTA_2, aplicar_estilo, coma, guardar,
                     leer, rejilla)

# El ultimo campo es como se nombra el radio 0 en cada tarea: en propagacion el
# centro del parche no significa nada, asi que llamarlo "el centro" en las dos
# seria describir mal una de ellas.
TAREAS = [
    ("Ignición", OUTPUTS / "shap_ignicion.json", "por_distancia_al_centro",
     SERIE[1], "sobre el píxel etiquetado"),
    ("Propagación", OUTPUTS / "shap_propagacion.json", "por_distancia_al_fuego",
     SERIE[0], "sobre las celdas que ya arden"),
]


def main() -> None:
    aplicar_estilo()
    fig, ax = plt.subplots(figsize=(ANCHO, 4.2))
    rejilla(ax, "y")

    disponibles = []
    for i, (nombre, ruta, clave, color, donde) in enumerate(TAREAS):
        if not ruta.exists():
            print(f"  ⚠ falta {ruta.name}: se omite «{nombre}»")
            continue
        c = leer(ruta, "convlstm", clave, "concentracion_hasta_radio")
        rs = sorted(int(r) for r in c)
        ys = [c[str(r)] if str(r) in c else c[r] for r in rs]
        ax.plot(rs, ys, color=color, linewidth=2.0,
                linestyle=ESTILOS_LINEA[i], marker=MARCADORES[i],
                markersize=5, markerfacecolor=SUPERFICIE,
                markeredgewidth=1.6, zorder=3)
        # Etiqueta directa: es lo que sustituye al color en blanco y negro.
        ax.annotate(f"{nombre}\n{coma(ys[0], 1)}× {donde}",
                    xy=(rs[0], ys[0]), xytext=(9, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=8.5, color=color,
                    fontweight="bold", linespacing=1.4)
        disponibles.append(nombre)

    if not disponibles:
        raise SystemExit("no hay ningun JSON de SHAP: genera primero las "
                         "explicaciones con scripts/explicar_*_shap.py")

    ax.axhline(1.0, color=TINTA, linewidth=1.2, zorder=4)
    # Bajo la linea, en la franja que ambas curvas dejan libre por construccion:
    # una concentracion nunca baja de 1 si el modelo atiende mas a donde importa.
    ax.annotate("reparto plano: como si todas las celdas del parche pesaran igual",
                xy=(-0.3, 1.0), xytext=(0, -7), textcoords="offset points",
                fontsize=7.4, color=TINTA_2, ha="left", va="top")

    ax.set_yscale("log")
    ax.set_xlabel("Radio en celdas (distancia de Chebyshev)")
    ax.set_ylabel("Atribución ÷ celdas dentro del radio")
    ax.set_yticks([1, 2, 5, 10, 20, 50])
    ax.set_yticklabels(["1×", "2×", "5×", "10×", "20×", "50×"])
    from matplotlib.ticker import NullFormatter, NullLocator
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(-0.4, 12.6)
    ax.set_ylim(0.66, 70)
    fig.suptitle("La misma arquitectura mira sitios distintos según la tarea",
                 x=0.012, y=1.14, ha="left", fontsize=10.5, color=TINTA)
    fig.text(0.012, 1.075,
             "Ignición: concentra la atribución en el píxel etiquetado, que es "
             "por lo que un modelo tabular que solo\nve ese píxel la iguala. "
             "Propagación: la reparte por el parche, y ahí el tabular no llega.",
             fontsize=7.6, color=MUTED, ha="left", va="top", linespacing=1.5)

    guardar(fig, "b2_concentracion_shap",
            " + ".join(r.name for _, r, _, _, _ in TAREAS if r.exists()))


if __name__ == "__main__":
    main()
