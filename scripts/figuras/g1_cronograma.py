#!/usr/bin/env python3
"""Cronograma real del proyecto, de agosto de 2026 a enero de 2027.

Las fechas son las del primer y el ultimo cambio de cada fase en el historial de
Git, y las del registro de docs/plan_entrega_20_diciembre.md. Las fases son las
de la enumeracion de docs/memoria/gestion.tex: si cambia una, cambia la otra.
El prototipo (noviembre de 2025 - abril de 2026) no se dibuja: ocuparia dos
tercios del eje con dos dias de actividad registrada.
"""
from __future__ import annotations

import datetime as dt

import _estilo as E

D = lambda mes, dia: dt.date(2026, mes, dia)  # noqa: E731

ENTREGA = dt.date(2027, 1, 4)

# (fase, inicio, fin). Cada barra es un tramo.
FASES = [
    ("Revisión del código y de los datos", D(8, 26), D(9, 1)),
    ("Ignición: protocolo y líneas base", D(8, 28), D(9, 23)),
    ("Propagación: nueva formulación", D(9, 24), D(10, 21)),
    ("Comparación de arquitecturas", D(10, 21), D(11, 20)),
    ("Auditoría de los datos", D(11, 15), D(12, 3)),
    ("Repetición de los experimentos", D(12, 3), D(12, 15)),
    ("Aplicación web", D(9, 21), D(12, 27)),
    ("Redacción de la memoria", D(9, 30), ENTREGA),
]
PARALELAS = {"Aplicación web", "Redacción de la memoria"}
HITOS = [(D(11, 20), "Negativos\nrepetidos"), (ENTREGA, "Entrega")]
MESES = [(D(9, 1), "sep."), (D(10, 1), "oct."), (D(11, 1), "nov."), (D(12, 1), "dic."),
         (dt.date(2027, 1, 1), "ene.")]


def main() -> None:
    E.aplicar_estilo()
    fig, ax = E.plt.subplots(figsize=(E.ANCHO, 3.3))
    n = len(FASES)
    for i, (fase, a, b) in enumerate(FASES):
        y = n - 1 - i
        paralela = fase in PARALELAS
        # La trama distingue las fases paralelas tambien en blanco y negro.
        ax.barh(y, (b - a).days, left=a.toordinal(), height=0.56, zorder=3,
                color=E.SUPERFICIE if paralela else E.ACENTO,
                edgecolor=E.ACENTO, linewidth=1.0, hatch="////" if paralela else None)
    for fecha, texto in HITOS:
        ax.axvline(fecha.toordinal(), color=E.TINTA_2, linewidth=1.0, linestyle="--", zorder=2)
        ax.text(fecha.toordinal(), n - 0.35, texto, ha="center", va="bottom",
                fontsize=8, color=E.TINTA)
    ax.set_yticks(range(n), [f for f, *_ in reversed(FASES)])
    ax.tick_params(axis="y", length=0, labelcolor=E.TINTA)
    ax.set_xticks([d.toordinal() for d, _ in MESES], [t for _, t in MESES], ha="left")
    ax.set_xlim(D(8, 24).toordinal(), dt.date(2027, 1, 12).toordinal())
    ax.set_ylim(-0.6, n - 0.4)
    ax.grid(True, axis="x", zorder=0)
    ax.set_axisbelow(True)
    E.DESTINO.mkdir(parents=True, exist_ok=True)
    fig.savefig(E.DESTINO / "g1_cronograma.pdf")
    print(E.DESTINO / "g1_cronograma.pdf")


if __name__ == "__main__":
    main()
