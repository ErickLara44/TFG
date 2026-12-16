#!/usr/bin/env python3
"""R1-R3 — Figuras del capitulo de Resultados con los datos v3 (ignicion) y A3
(propagacion). Sustituyen a A2, A6, A9, A10 y a la curva operativa, que eran de
los datos con fugas.

    R1  AUPRC de prueba de ignicion con su IC 95 % (remuestreo por dias)
    R2  AUPRC de prueba de propagacion: un punto por semilla, el promedio de
        semillas con su IC 95 % (remuestreo por incendios) y las lineas base
    R3  Curva de captura de ignicion a la proporcion real

Todas las cifras salen de outputs/*.json mediante _estilo.leer().

Uso:
    .venv/bin/python scripts/figuras/r_resultados_v3.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from matplotlib.ticker import MultipleLocator

from _estilo import (ACENTO, MUTED, OUTPUTS, SERIE, TINTA, TINTA_2, MARCADORES,
                     ESTILOS_LINEA, aplicar_estilo, coma, eje_con_coma,
                     etiqueta_directa, figura_simple, guardar, leer, rejilla)

RP = OUTPUTS / "remuestreo_pareado.json"
PR = OUTPUTS / "prevalencia_real_ignicion.json"
BS = OUTPUTS / "baselines_spread_firms_a3.json"

REDES_IGN = {"lstm", "cnn", "convlstm"}


def rotulo_prevalencia(ax, prev: float) -> None:
    """Rotulo sobre el borde superior del eje, donde no lo recorta el eje Y."""
    ax.annotate("prevalencia", xy=(prev, 1.0), xycoords=ax.get_xaxis_transform(),
                xytext=(0, 2), textcoords="offset points", fontsize=8, color=MUTED,
                ha="center", va="bottom", annotation_clip=False)


def separar(rotulos, hueco: float):
    """Reparte en vertical los rotulos de final de curva con una separacion
    minima, de arriba abajo, sin moverlos mas de lo necesario."""
    orden = sorted(rotulos, key=lambda r: -r[0])
    salida, techo = [], None
    for y, texto, color in orden:
        if techo is not None and y > techo - hueco:
            y = techo - hueco
        salida.append((y, texto, color))
        techo = y
    return salida


def r1() -> None:
    filas = [
        ("Umbral sobre FWI", "fwi_solo"),
        ("Logística, píxel central", "logistica"),
        ("XGBoost, píxel central", "xgboost_central"),
        ("Random Forest, píxel central", "random_forest"),
        ("XGBoost, tres instantes", "xgboost_temporal"),
        ("LSTM (3 semillas)", "lstm"),
        ("CNN (1 semilla)", "cnn"),
        ("ConvLSTM (2 semillas)", "convlstm"),
        ("XGBoost, parche", "xgboost_parche_ajustado"),
        ("Ensamble elegido en validación", "ensamble_elegido"),
    ]
    datos = [(n, leer(RP, "ignicion", "dia", "modelos", k, "auprc")) for n, k in filas]
    # Orden por AUPRC creciente, comprobado al dibujar.
    datos_ordenados = sorted(datos, key=lambda d: d[1]["valor"])
    fig, ax = figura_simple(alto=3.9)
    for i, (n, v) in enumerate(datos_ordenados):
        clave = dict(filas)[n]
        es_red = clave in REDES_IGN
        es_ens = clave == "ensamble_elegido"
        color = ACENTO if es_red else (TINTA if es_ens else MUTED)
        marcador = "o" if es_red else ("D" if es_ens else "s")
        lo, hi = v["ic95"]
        ax.plot([lo, hi], [i, i], color=color, lw=1.6, solid_capstyle="butt", zorder=3)
        ax.plot(v["valor"], i, marcador, color=color, ms=6 if es_ens else 5, zorder=4)
        ax.annotate(coma(v["valor"], 3), xy=(hi, i), xytext=(4, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=8, color=TINTA_2)
    ax.set_yticks(range(len(datos_ordenados)))
    ax.set_yticklabels([n for n, _ in datos_ordenados])
    for lab, (n, _) in zip(ax.get_yticklabels(), datos_ordenados):
        if dict(filas)[n] in REDES_IGN:
            lab.set_color(ACENTO)
        if dict(filas)[n] == "ensamble_elegido":
            lab.set_fontweight("bold")
            lab.set_color(TINTA)
    prev = 1 / 3
    ax.axvline(prev, color=MUTED, lw=1, ls="--", zorder=1)
    rotulo_prevalencia(ax, prev)
    ax.set_xlabel("AUPRC en prueba (2023–2024) con IC 95 %")
    ax.set_xlim(0.3, 0.84)
    eje_con_coma(ax, "x", 1)
    rejilla(ax, "x")
    guardar(fig, "r1_auprc_ignicion", "remuestreo_pareado.json:ignicion/dia/modelos")


def r2() -> None:
    redes = [("LSTM", "lstm", (42, 1, 2, 3)), ("CNN", "cnn", (42, 1, 2, 3)), ("ConvLSTM", "convlstm", (42, 1, 2, 3))]
    base = [
        ("Dilatación calibrada", ("dilatacion_calibrada",), "dilatacion_calibrada"),
        ("XGBoost, 10 rasgos", ("xgboost_10_rasgos", "test", "auprc"), None),
        ("Logística por píxel", ("logistica_por_pixel",), "logistica_por_pixel"),
        ("Random Forest, vista rica", ("random_forest_rico", "test", "auprc"), None),
        ("XGBoost, vista rica", ("xgboost_rico",), "xgboost_rico"),
    ]
    filas = []
    for n, camino, clave_rp in base:
        if clave_rp:
            v = leer(RP, "propagacion", "incendio", "modelos", clave_rp, "auprc")
            filas.append((n, v["valor"], v["ic95"], None))
        else:
            filas.append((n, leer(BS, *camino), None, None))
    for n, k, ss in redes:
        v = leer(RP, "propagacion", "incendio", "modelos", k, "auprc")
        sem = [leer(OUTPUTS / f"resultados_spread_firms_a3_{k}_s{s}.json", "auprc") for s in ss]
        filas.append((n, v["valor"], v["ic95"], sem))
    filas.sort(key=lambda f: f[1])
    fig, ax = figura_simple(alto=3.4)
    for i, (n, val, ic, sem) in enumerate(filas):
        es_red = sem is not None
        color = ACENTO if es_red else MUTED
        if ic:
            ax.plot(ic, [i, i], color=color, lw=1.6, solid_capstyle="butt", zorder=3)
        if sem:
            ax.plot(sem, [i - 0.22] * len(sem), "o", color=MUTED, ms=3.5, mfc="none", zorder=4)
        ax.plot(val, i, "D" if es_red else "s", color=color, ms=6 if es_red else 5, zorder=5)
        derecha = max([val] + (list(ic) if ic else []))
        ax.annotate(coma(val, 3), xy=(derecha, i), xytext=(4 if ic else 7, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=8, color=TINTA_2)
    ax.set_yticks(range(len(filas)))
    ax.set_yticklabels([f[0] for f in filas])
    for lab, f in zip(ax.get_yticklabels(), filas):
        if f[3] is not None:
            lab.set_color(ACENTO)
    prev = leer(BS, "prevalencia", "test")
    ax.axvline(prev, color=MUTED, lw=1, ls="--", zorder=1)
    rotulo_prevalencia(ax, prev)
    ax.set_xlabel("AUPRC en prueba (327 incendios, 2023–2024)")
    ax.set_xlim(0, 0.43)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    eje_con_coma(ax, "x", 1)
    rejilla(ax, "x")
    guardar(fig, "r2_auprc_propagacion",
            "remuestreo_pareado.json:propagacion, resultados_spread_firms_a3_*.json, baselines_spread_firms_a3.json")


def r3() -> None:
    modelos = [
        ("Ensamble", "ensamble_elegido", TINTA, "-", "D"),
        ("XGBoost, parche", "xgboost_parche_ajustado", SERIE[1], "--", "s"),
        ("ConvLSTM", "convlstm", ACENTO, ":", "o"),
        ("Logística", "logistica", MUTED, "-.", "^"),
        ("FWI", "fwi_solo", MUTED, "--", "v"),
    ]
    xs = [0, 1, 5, 10, 20]
    claves = ["top_1pct", "top_5pct", "top_10pct", "top_20pct"]
    fig, ax = figura_simple(alto=3.6)
    ax.plot([0, 20], [0, 20], color=MUTED, lw=1, ls="-", zorder=1)
    rotulos = [(20.0, "azar", MUTED)]
    for nombre, k, color, ls, mk in modelos:
        cap = leer(PR, "modelos_test", k, "captura_real")
        ys = [0] + [100 * cap[c] for c in claves]
        ax.plot(xs, ys, ls=ls, marker=mk, color=color, lw=1.6, ms=4.5, zorder=3)
        rotulos.append((ys[-1], nombre, color))
    # Tres curvas acaban a menos de 4 puntos entre si: se separan los rotulos
    # (no los datos) para que no se pisen.
    for y, nombre, color in separar(rotulos, hueco=3.6):
        etiqueta_directa(ax, 20, y, nombre, color, dx=0.4)
    ax.set_xlabel("Celdas-día de mayor riesgo (%)")
    ax.set_ylabel("Igniciones capturadas (%)")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 75)
    ax.set_xticks(xs)
    rejilla(ax, "both")
    guardar(fig, "r3_captura_ignicion", "prevalencia_real_ignicion.json:modelos_test/*/captura_real")


if __name__ == "__main__":
    aplicar_estilo()
    r1()
    r2()
    r3()
