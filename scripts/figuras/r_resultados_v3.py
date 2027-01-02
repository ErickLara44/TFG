#!/usr/bin/env python3
"""R1-R5 — Figuras del capitulo de Resultados con los datos v3 (ignicion) y A3 (propagacion).

    R1  AUPRC de prueba de ignicion con su IC 95 % (remuestreo por dias)
    R2  AUPRC de prueba de propagacion, con un punto por semilla (remuestreo por incendios)
    R3  Curva de captura de ignicion a la proporcion real
    R4  Lo que pierde la ignicion si falta cada grupo de variables
    R5  Igniciones detectadas por comunidad y por historial de igniciones

El color dice siempre lo mismo: azul, redes; naranja, arboles; negro, su combinacion;
gris, lineas base. La forma del marcador lo repite, para que se lea en blanco y negro.
Todas las cifras salen de outputs/*.json mediante _estilo.leer().

Uso (R5 necesita data/datacube_static.nc para los limites de las comunidades):
    .venv/bin/python scripts/figuras/r_resultados_v3.py [r1 r2 ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

import _estilo as E
from _estilo import ACENTO, MUTED, OUTPUTS, SERIE, TINTA, TINTA_2, coma, eje_con_coma, guardar, leer

RP = OUTPUTS / "remuestreo_pareado.json"
PR = OUTPUTS / "prevalencia_real_ignicion.json"
BS = OUTPUTS / "baselines_spread_firms_a3.json"
FALLOS = OUTPUTS / "fallos_ignicion.json"
SIN = "ignicion_sin_variables_{}.json"

# familia -> (color, marcador, nombre en la leyenda)
FAMILIA = {
    "red": (ACENTO, "o", "Redes neuronales"),
    "arbol": (SERIE[1], "s", "Árboles de decisión"),
    "ensamble": (TINTA, "D", "Combinación de modelos"),
    "base": (MUTED, "^", "Líneas base"),
}


def leyenda(ax, familias, **kw) -> None:
    ax.legend(handles=[Line2D([], [], color=FAMILIA[f][0], marker=FAMILIA[f][1], lw=1.8, ms=6,
                              label=FAMILIA[f][2]) for f in familias], **kw)


def bosque(filas, prev, xlim, paso, nombre, procedencia, rotulo, semillas=False, alto=4.0) -> None:
    """Diagrama de bosque: punto, intervalo y, a la derecha, la cifra con su intervalo.

    filas: (nombre, familia, valor, ic o None, semillas o None), de menor a mayor valor.
    """
    filas = sorted(filas, key=lambda f: f[2])
    fig, ax = E.plt.subplots(figsize=(E.ANCHO * 1.08, alto))
    for i, (n, fam, val, ic, sem) in enumerate(filas):
        color, marca, _ = FAMILIA[fam]
        if i % 2:
            ax.axhspan(i - 0.5, i + 0.5, color="#f5f4f0", lw=0, zorder=0)
        if ic:
            ax.plot(ic, [i, i], color=color, lw=2.2, solid_capstyle="round", zorder=3)
        if sem:
            ax.plot(sem, [i - 0.27] * len(sem), "o", color=color, ms=3.6, mfc="white", mew=1, zorder=4)
        ax.plot(val, i, marca, color=color, ms=8, mec="white", mew=1.2, zorder=5)
        destaca = i == len(filas) - 1
        ax.annotate(coma(val, 3), xy=(1.02, i), xycoords=ax.get_yaxis_transform(), va="center",
                    fontsize=9.5, color=TINTA, fontweight="bold" if destaca else "normal")
        ax.annotate(f"[{coma(ic[0], 3)}; {coma(ic[1], 3)}]" if ic else "sin intervalo", xy=(1.115, i),
                    xycoords=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=TINTA_2)
    arriba = len(filas) - 0.35
    ax.annotate("AUPRC", xy=(1.02, arriba), xycoords=ax.get_yaxis_transform(), fontsize=8.5,
                color=TINTA_2, va="bottom")
    ax.annotate("IC 95 %", xy=(1.115, arriba), xycoords=ax.get_yaxis_transform(), fontsize=8.5,
                color=TINTA_2, va="bottom")
    ax.axvline(prev, color=TINTA_2, lw=1.2, ls=(0, (5, 3)), zorder=2)
    ax.annotate(rotulo, xy=(prev, arriba), xytext=(0, 0), textcoords="offset points", fontsize=8.5,
                color=TINTA_2, ha="left" if prev < xlim[0] + 0.15 * (xlim[1] - xlim[0]) else "center", va="bottom",
                annotation_clip=False)
    ax.set_yticks(range(len(filas)), [f[0] for f in filas])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.5, len(filas) - 0.5)
    ax.xaxis.set_major_locator(MultipleLocator(paso))
    eje_con_coma(ax, "x", 1)
    ax.grid(True, axis="x", zorder=0)
    ax.set_xlabel("AUPRC en prueba (2023–2024)")
    fams = [f for f in FAMILIA if any(x[1] == f for x in filas)]
    handles = [Line2D([], [], color=FAMILIA[f][0], marker=FAMILIA[f][1], lw=2.2, ms=7, mec="white",
                      label=FAMILIA[f][2]) for f in fams]
    if semillas:
        handles.append(Line2D([], [], color=ACENTO, marker="o", ls="", ms=4, mfc="white", label="Cada semilla"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles),
               columnspacing=1.6, handletextpad=0.5)
    guardar(fig, nombre, procedencia)


def r1() -> None:
    modelos = [
        ("Umbral sobre el FWI", "base", "fwi_solo"),
        ("Logística, píxel central", "base", "logistica"),
        ("XGBoost, píxel central", "arbol", "xgboost_central"),
        ("Random Forest, píxel central", "arbol", "random_forest"),
        ("XGBoost, tres instantes", "arbol", "xgboost_temporal"),
        ("LSTM (3 semillas)", "red", "lstm"),
        ("CNN (1 semilla)", "red", "cnn"),
        ("ConvLSTM (2 semillas)", "red", "convlstm"),
        ("XGBoost, parche", "arbol", "xgboost_parche_ajustado"),
        ("Combinación elegida", "ensamble", "ensamble_elegido"),
    ]
    filas = []
    for n, fam, k in modelos:
        v = leer(RP, "ignicion", "dia", "modelos", k, "auprc")
        filas.append((n, fam, v["valor"], v["ic95"], None))
    bosque(filas, 1 / 3, (0.3, 0.82), 0.1, "r1_auprc_ignicion", "remuestreo_pareado.json:ignicion/dia/modelos",
           "azar (1/3)")


def r2() -> None:
    filas = []
    for n, fam, clave in (("Dilatación calibrada", "base", "dilatacion_calibrada"),
                          ("Logística por píxel", "base", "logistica_por_pixel"),
                          ("XGBoost, vista rica", "arbol", "xgboost_rico")):
        v = leer(RP, "propagacion", "incendio", "modelos", clave, "auprc")
        filas.append((n, fam, v["valor"], v["ic95"], None))
    for n, clave in (("XGBoost, 10 rasgos", "xgboost_10_rasgos"), ("Random Forest, vista rica", "random_forest_rico")):
        filas.append((n, "arbol", leer(BS, clave, "test", "auprc"), None, None))
    for n, k in (("LSTM", "lstm"), ("CNN", "cnn"), ("ConvLSTM", "convlstm")):
        v = leer(RP, "propagacion", "incendio", "modelos", k, "auprc")
        sem = [leer(OUTPUTS / f"resultados_spread_firms_a3_{k}_s{s}.json", "auprc") for s in (42, 1, 2, 3)]
        filas.append((n, "red", v["valor"], v["ic95"], sem))
    bosque(filas, leer(BS, "prevalencia", "test"), (0, 0.4), 0.1, "r2_auprc_propagacion",
           "remuestreo_pareado.json:propagacion, resultados_spread_firms_a3_*.json, baselines_spread_firms_a3.json",
           "azar (0,005)", semillas=True, alto=3.6)


def r3() -> None:
    modelos = [
        ("XGBoost, parche", "xgboost_parche_ajustado", SERIE[1], "--", "s"),
        ("Combinación elegida", "ensamble_elegido", TINTA, "-", "D"),
        ("ConvLSTM", "convlstm", ACENTO, "-", "o"),
        ("Logística", "logistica", MUTED, "-", "^"),
        ("Umbral sobre el FWI", "fwi_solo", MUTED, "--", "v"),
    ]
    xs = [0, 1, 5, 10, 20]
    claves = ["top_1pct", "top_5pct", "top_10pct", "top_20pct"]
    fig, ax = E.plt.subplots(figsize=(E.ANCHO * 1.05, 3.8))
    ax.plot([0, 20], [0, 20], color=MUTED, lw=1.2, ls=":", zorder=1)
    finales = [(20.0, "Al azar", MUTED, "")]
    for nombre, k, color, ls, mk in modelos:
        cap = leer(PR, "modelos_test", k, "captura_real")
        ys = [0] + [100 * cap[c] for c in claves]
        ax.plot(xs, ys, ls=ls, color=color, lw=2, zorder=3)
        ax.plot(xs[1:], ys[1:], mk, color=color, ms=7, mec="white", mew=1, zorder=4)
        finales.append((ys[-1], nombre, color, mk))
    # Las curvas que acaban juntas llevan el rotulo separado y unido por una linea guia.
    techo = None
    for y, nombre, color, mk in sorted(finales, reverse=True):
        yt = y if techo is None or y <= techo - 4.6 else techo - 4.6
        techo = yt
        ax.annotate(f"{nombre}  ", xy=(20, y), xytext=(21.4, yt), textcoords="data", va="center", fontsize=9,
                    color=TINTA, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=color, lw=1, shrinkA=1, shrinkB=4))
    uno = 100 * leer(PR, "modelos_test", "ensamble_elegido", "captura_real", "top_1pct")
    ax.annotate(f"Con el 1 % de mayor riesgo,\nel {coma(uno, 0)} % de las igniciones", xy=(1, uno), xytext=(1.25, 63),
                fontsize=9, color=TINTA, va="center",
                arrowprops=dict(arrowstyle="-", color=TINTA_2, lw=1, shrinkB=5, relpos=(0, 0)))
    ax.set_xlabel("Celdas y días de mayor riesgo que se vigilan (%)")
    ax.set_ylabel("Igniciones que caen dentro (%)")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 75)
    ax.set_xticks(xs)
    E.rejilla(ax, "both")
    guardar(fig, "r3_captura_ignicion", "prevalencia_real_ignicion.json:modelos_test/*/captura_real")


def r4() -> None:
    grupos = [("Relieve e hidrografía", "relieve_e_hidrografia"), ("Cobertura del suelo", "cobertura_y_combustible"),
              ("Meteorología", "meteorologia"), ("Presencia humana", "presencia_humana"), ("Calendario", "calendario"),
              ("Vegetación", "vegetacion"), ("Humedad del suelo", "humedad_del_suelo")]
    paneles = [("ConvLSTM, ya entrenada", ("convlstm_s42", "convlstm_s1"), ACENTO, ("o", "D")),
               ("XGBoost, ya entrenado", ("entrenado",), SERIE[1], ("s",)),
               ("XGBoost, reentrenado sin el grupo", ("reentrenado",), SERIE[1], ("s",))]
    fig, ejes = E.plt.subplots(1, 3, figsize=(E.ANCHO * 1.12, 3.2), sharey=True, constrained_layout=True)
    for ax, (titulo, ficheros, color, marcas) in zip(ejes, paneles):
        for i, (_, g) in enumerate(reversed(grupos)):
            if i % 2:
                ax.axhspan(i - 0.5, i + 0.5, color="#f5f4f0", lw=0, zorder=0)
            for f, mk, dy in zip(ficheros, marcas, (0.16, -0.16) if len(ficheros) == 2 else (0,)):
                v = leer(OUTPUTS / SIN.format(f), "por_familia", g)
                hueco = mk == "D"
                ax.plot([100 * x for x in v["ic95"]], [i + dy] * 2, color=color, lw=1.8, solid_capstyle="round", zorder=3)
                ax.plot(100 * v["diferencia"], i + dy, mk, color=color, ms=6 if not hueco else 5,
                        mfc="white" if hueco else color, mec=color if hueco else "white", mew=1, zorder=4)
        ax.axvline(0, color=TINTA_2, lw=1.2, zorder=2)
        ax.set_title(titulo, fontsize=9.5, loc="left")
        ax.set_xlim(-12, 1.6)
        ax.set_ylim(-0.5, len(grupos) - 0.5)
        ax.set_xticks([-10, -5, 0], ["−0,10", "−0,05", "0"])
        ax.grid(True, axis="x", zorder=0)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    ejes[0].set_yticks(range(len(grupos)), [n for n, _ in reversed(grupos)])
    ejes[0].legend(handles=[Line2D([], [], color=ACENTO, marker="o", ls="", ms=6, label="la de la aplicación"),
                            Line2D([], [], color=ACENTO, marker="D", ls="", ms=5, mfc="white", label="segunda semilla")],
                   loc="lower left", fontsize=8, handletextpad=0.2, borderpad=0.1)
    fig.supxlabel("Cambio del AUPRC al faltar el grupo, con IC 95 %", fontsize=9, color=TINTA_2)
    guardar(fig, "r4_sin_variables", "ignicion_sin_variables_*.json:por_familia")


def r5() -> None:
    import xarray as xr

    from m_mapas_datos import contornos

    # nombre en fallos_ignicion.json -> nombre en el cubo
    alias = {"Asturias": "Principado de Asturias", "Illes Balears": "Islas Baleares",
             "Castilla-La Mancha": "Castilla - La Mancha", "Comunitat Valenciana": "Comunidad Valenciana",
             "Madrid": "Comunidad de Madrid", "Murcia": "Región de Murcia", "Navarra": "Comunidad Foral de Navarra"}
    datos = {alias.get(k, k): v for k, v in leer(FALLOS, "comunidades").items()}
    minimo = leer(FALLOS, "spearman_densidad_deteccion", "min_igniciones")
    with xr.open_dataset(E.RAIZ / "data" / "datacube_static.nc") as ds:
        ccaa = contornos(ds[["AutonomousCommunities"]].load())
    ccaa = ccaa[ccaa.nombre.isin(datos)].copy()
    assert len(ccaa) == len(datos), set(datos) - set(ccaa.nombre)
    ccaa["geometry"] = ccaa.geometry.simplify_coverage(4000)
    mapa = E.matplotlib.colors.LinearSegmentedColormap.from_list("azul", ["#e3edf9", "#9cc0ec", "#2a78d6", "#123f78"])

    fig, (ax, bx) = E.plt.subplots(1, 2, figsize=(E.ANCHO * 1.14, 3.1), gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.16})
    ajuste = {"Comunidad de Madrid": (0, 0), "Castilla - La Mancha": (25e3, -10e3), "Aragón": (0, 10e3),
              "Comunidad Valenciana": (-8e3, 0), "Galicia": (0, 5e3), "Cantabria": (5e3, 52e3)}
    for _, c in ccaa.iterrows():
        v = datos[c.nombre]
        suficiente = v["igniciones"] >= minimo
        det = v["deteccion"]["valor"] if suficiente else None
        color = mapa(det) if suficiente else "#ecebe6"
        ccaa[ccaa.nombre == c.nombre].plot(ax=ax, color=color, edgecolor="white", linewidth=0.9, zorder=2)
        if suficiente:
            p = c.geometry.representative_point()
            dx, dy = ajuste.get(c.nombre, (0, 0))
            ax.text(p.x + dx, p.y + dy, coma(100 * det, 0), ha="center", va="center", fontweight="bold",
                    fontsize=7 if c.geometry.area < 1.1e10 else 9, color="white" if det > 0.52 and c.nombre != "Cantabria" else TINTA, zorder=5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Igniciones detectadas, por comunidad (%)", fontsize=9.5, loc="left")
    ax.text(0.0, -0.07, f"En gris, comunidades con menos de {minimo} igniciones de prueba", transform=ax.transAxes,
            fontsize=8, color=TINTA_2)

    tramos = leer(FALLOS, "por_igniciones_cercanas")
    nombres = ["Ninguna" if t["hasta"] == 0 else f"Más de {t['desde'] - 1}" if t["hasta"] is None
               else f"{t['desde']} a {t['hasta']}" for t in tramos]
    for i, t in enumerate(tramos):
        y = len(tramos) - 1 - i
        d = t["deteccion"]
        bx.barh(y, 100 * d["valor"], height=0.62, color=mapa(d["valor"]), zorder=3)
        bx.plot([100 * x for x in d["ic95"]], [y, y], color=TINTA_2, lw=1.2, zorder=4)
        bx.annotate(f"{coma(100 * d['valor'], 0)} %", xy=(100 * d["ic95"][1], y), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TINTA, fontweight="bold")
    bx.set_yticks(range(len(tramos)), nombres[::-1])
    bx.tick_params(axis="y", length=0)
    bx.set_xlim(0, 100)
    bx.set_xticks([0, 50, 100])
    bx.spines["left"].set_visible(False)
    bx.grid(True, axis="x", zorder=0)
    bx.set_title(f"Según las igniciones de 2012–2020\na {leer(FALLOS, 'radio_km')} km o menos", fontsize=9.5, loc="left")
    bx.set_xlabel("Detectadas (%), con IC 95 %")
    guardar(fig, "r5_deteccion_territorio", "fallos_ignicion.json")


if __name__ == "__main__":
    E.aplicar_estilo()
    todas = {"r1": r1, "r2": r2, "r3": r3, "r4": r4, "r5": r5}
    for nombre in sys.argv[1:] or todas:
        todas[nombre]()
