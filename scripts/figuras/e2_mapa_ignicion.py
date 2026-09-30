#!/usr/bin/env python3
"""Las predicciones de ignicion de los dos modelos, sobre el mismo mapa.

Responde a la pregunta que la tabla de resultados no puede responder: el
XGBoost gana a la ConvLSTM por +0,107 de AUPRC, pero *donde* lo gana. Si su
ventaja viniera de acertar mejor en las comarcas que mas ejemplos aportan
--Galicia y Asturias concentran el 29% de las detecciones-- seria una ventaja
de muestreo. Si se reparte por el territorio, es una ventaja de modelo.

Las dos capas de puntos son LOS MISMOS 13.059 parches de test, en el mismo
orden. El script lo comprueba antes de pintar y aborta si no cuadra: dos mapas
de conjuntos distintos puestos uno al lado del otro invitan a una comparacion
que no se sostiene, y no lo dice nadie.

Ninguna cifra esta escrita a mano: todas salen de los dos JSON exportados.

    .venv/bin/python3 scripts/export_test_predictions.py
    .venv/bin/python3 scripts/export_predicciones_xgboost.py
    .venv/bin/python3 scripts/figuras/e2_mapa_ignicion.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _estilo as E

CONVLSTM = E.RAIZ / "reports" / "test_predictions.json"
XGBOOST = E.RAIZ / "reports" / "test_predictions_xgboost.json"

# Peninsula y Baleares, que es lo que cubre el datacubo. Canarias queda fuera.
EXTENSION = [-9.9, 4.6, 35.7, 44.0]

# Cada desenlace lleva color Y forma: la memoria puede imprimirse en blanco y
# negro (regla 1 de _estilo.py), y ahi el color no distingue nada.
DESENLACES = [
    # clave,  etiqueta,                        color,       marcador, tam, alfa, z
    ("vn", "VN · acierto sin incendio",        E.REJILLA,   ".",  1.5, 0.55, 1),
    ("fp", "FP · falsa alarma",                E.SERIE[0],  "x",  5.0, 0.55, 2),
    ("vp", "VP · incendio detectado",          E.SERIE[2],  "o",  3.0, 0.70, 3),
    ("fn", "FN · incendio NO detectado",       E.SERIE[1],  "v",  5.0, 0.85, 4),
]


# Bandas de latitud, no comunidades autonomas: el objetivo es separar el
# noroeste --donde se concentran los ejemplos-- del resto, con un criterio que
# no dependa de un contorno administrativo que habria que descargar.
ZONAS = {
    "Noroeste (Galicia y Asturias)": lambda lat, lon: (lat > 42) & (lon < -6),
    "Resto del norte (lat > 41)":    lambda lat, lon: (lat > 41) & ~((lat > 42) & (lon < -6)),
    "Centro (38,5 a 41)":            lambda lat, lon: (lat >= 38.5) & (lat <= 41),
    "Sur (lat < 38,5)":              lambda lat, lon: lat < 38.5,
}


def resumen_por_zona(xgboost: dict, convlstm: dict) -> None:
    """Imprime si la ventaja del tabular se reparte o se concentra.

    Es la pregunta que la figura plantea y que mirarla no contesta: si el
    XGBoost ganara solo donde hay mas ejemplos, su ventaja seria de muestreo.
    """
    p = convlstm["puntos"]
    lat, lon = np.array(p["lat"]), np.array(p["lon"])
    real = np.array(p["real"], dtype=bool)
    marcados = {
        "XGB": np.array(xgboost["puntos"]["prob"]) >= xgboost["umbral"],
        "CNN": np.array(convlstm["puntos"]["prob"]) >= convlstm["umbral"],
    }

    def exh_prec(sel, marcado):
        vp = (real & marcado & sel).sum()
        fn = (real & ~marcado & sel).sum()
        fp = (~real & marcado & sel).sum()
        return vp / max(vp + fn, 1), vp / max(vp + fp, 1)

    print(f"\n{'zona':32s} {'pos.':>6s} {'%':>6s} | "
          f"{'exh XGB':>8s} {'exh CNN':>8s} | {'pre XGB':>8s} {'pre CNN':>8s}")
    total = real.sum()
    for nombre, criterio in ZONAS.items():
        sel = criterio(lat, lon)
        n = (real & sel).sum()
        rx, px = exh_prec(sel, marcados["XGB"])
        rc, pc = exh_prec(sel, marcados["CNN"])
        print(f"{nombre:32s} {n:6d} {100 * n / total:5.1f}% | "
              f"{rx:8.3f} {rc:8.3f} | {px:8.3f} {pc:8.3f}")
    print(f"\nfalsas alarmas    XGBoost {(~real & marcados['XGB']).sum():5d}   "
          f"ConvLSTM {(~real & marcados['CNN']).sum():5d}")
    print(f"incendios perdidos XGBoost {(real & ~marcados['XGB']).sum():5d}   "
          f"ConvLSTM {(real & ~marcados['CNN']).sum():5d}")


def cargar(ruta: Path) -> dict:
    if not ruta.exists():
        raise SystemExit(
            f"\n  Falta {ruta.relative_to(E.RAIZ)}.\n"
            f"  Generalo con los dos exportadores que documenta este script.\n")
    return json.loads(ruta.read_text())


def comprobar_que_son_los_mismos_puntos(a: dict, b: dict) -> None:
    """La comparacion solo vale si las dos capas son el mismo conjunto.

    Los dos exportadores recorren `indices_existentes` por separado, y el disco
    externo descarta parches ilegibles de forma no determinista. Que las dos
    corridas hayan visto lo mismo es una hipotesis, no un hecho: aqui se mide.
    """
    pa, pb = a["puntos"], b["puntos"]
    if a["n"] != b["n"]:
        raise SystemExit(f"Distinto numero de parches: {a['n']} y {b['n']}. "
                         f"Vuelve a exportar los dos.")
    for clave, iguales in (("lat", np.allclose(pa["lat"], pb["lat"])),
                           ("lon", np.allclose(pa["lon"], pb["lon"])),
                           ("real", pa["real"] == pb["real"])):
        if not iguales:
            raise SystemExit(
                f"Los dos ficheros no describen los mismos parches: '{clave}' "
                f"difiere. Comparar sus mapas seria comparar dos conjuntos.")


def clasificar(p: dict, umbral: float) -> dict:
    """Los cuatro desenlaces al umbral que el modelo trae elegido de validacion."""
    real = np.array(p["real"], dtype=bool)
    marcado = np.array(p["prob"]) >= umbral
    return {"vp": real & marcado, "fn": real & ~marcado,
            "fp": ~real & marcado, "vn": ~real & ~marcado}


def panel(ax, datos: dict, titulo: str, ccrs, cf) -> None:
    p = datos["puntos"]
    lon, lat = np.array(p["lon"]), np.array(p["lat"])
    grupos = clasificar(p, datos["umbral"])

    ax.set_extent(EXTENSION, crs=ccrs.PlateCarree())
    ax.add_feature(cf.LAND.with_scale("50m"), facecolor=E.SUPERFICIE, zorder=0)
    ax.add_feature(cf.OCEAN.with_scale("50m"), facecolor="#eef1f3", zorder=0)
    ax.add_feature(cf.COASTLINE.with_scale("50m"), edgecolor=E.BASE_EJE,
                   linewidth=0.5, zorder=5)
    ax.add_feature(cf.BORDERS.with_scale("50m"), edgecolor=E.BASE_EJE,
                   linewidth=0.5, zorder=5)
    ax.spines["geo"].set_edgecolor(E.BASE_EJE)
    ax.spines["geo"].set_linewidth(0.8)

    for clave, _, color, marcador, tam, alfa, z in DESENLACES:
        m = grupos[clave]
        ax.scatter(lon[m], lat[m], s=tam, c=color, marker=marcador,
                   alpha=alfa, linewidths=0.6 if marcador == "x" else 0.0,
                   transform=ccrs.PlateCarree(), zorder=z, rasterized=True)

    recall = grupos["vp"].sum() / max(grupos["vp"].sum() + grupos["fn"].sum(), 1)
    precision = grupos["vp"].sum() / max(grupos["vp"].sum() + grupos["fp"].sum(), 1)
    ax.set_title(titulo, fontsize=9.0, fontweight="bold", color=E.TINTA, pad=4)
    ax.text(0.5, -0.03,
            f"AUPRC {E.coma(datos['average_precision'], 3)}  ·  "
            f"exh. {E.coma(recall, 3)}  ·  prec. {E.coma(precision, 3)}",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=7.6, color=E.TINTA_2)


def main() -> None:
    import cartopy.crs as ccrs
    import cartopy.feature as cf
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    E.aplicar_estilo()
    convlstm, xgboost = cargar(CONVLSTM), cargar(XGBOOST)
    comprobar_que_son_los_mismos_puntos(convlstm, xgboost)

    # PlateCarree conserva la relacion grado a grado, asi que el alto util de
    # cada mapa lo fija su extension. Calcularlo evita las bandas vacias que
    # cartopy deja al encajar un aspecto fijo en un lienzo mas alto.
    ancho_grados = EXTENSION[1] - EXTENSION[0]
    alto_grados = EXTENSION[3] - EXTENSION[2]
    ancho_mapa = (E.ANCHO - 0.1) / 2
    alto_mapa = ancho_mapa * alto_grados / ancho_grados
    ARRIBA, ABAJO = 0.30, 0.48          # pulgadas: cabecera+titulo / pie+leyenda
    alto_figura = alto_mapa + ARRIBA + ABAJO

    fig, axes = plt.subplots(
        1, 2, figsize=(E.ANCHO, alto_figura),
        subplot_kw={"projection": ccrs.PlateCarree()},
        gridspec_kw={"wspace": 0.05},
    )
    # Reservar EXACTAMENTE el alto del mapa: si sobra, cartopy lo reparte en
    # bandas vacias arriba y abajo para conservar el aspecto grado a grado.
    fig.subplots_adjust(top=1 - ARRIBA / alto_figura,
                        bottom=ABAJO / alto_figura, left=0.005, right=0.995)
    # El XGBoost primero porque es el que gana: la figura se lee de izquierda a
    # derecha y el orden no debe sugerir lo contrario de lo que se midio.
    panel(axes[0], xgboost,
          f"XGBoost por parche ({xgboost['n_variables']} vars.)", ccrs, cf)
    panel(axes[1], convlstm, "ConvLSTM espaciotemporal", ccrs, cf)

    marcas = [Line2D([0], [0], color=c, marker=m, markersize=4.2, linestyle="",
                     markeredgewidth=0.9, label=etq)
              for _, etq, c, m, _, _, _ in reversed(DESENLACES)]
    fig.legend(handles=marcas, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.015), handletextpad=0.3, columnspacing=1.1,
               fontsize=7.6)

    n = convlstm["n"]
    positivos = int(np.array(convlstm["puntos"]["real"]).sum())
    miles = lambda v: f"{v:,}".replace(",", ".")   # separador espanyol
    fig.text(0.5, 0.995,
             f"Los mismos {miles(n)} parches de test, {miles(positivos)} con "
             f"incendio. Umbral de cada modelo, elegido en validación.",
             ha="center", va="top", fontsize=7.6, color=E.MUTED)

    E.guardar(fig, "mapa_ignicion",
              "reports/test_predictions{,_xgboost}.json")
    resumen_por_zona(xgboost, convlstm)


if __name__ == "__main__":
    main()
