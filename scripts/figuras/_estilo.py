"""Estilo compartido de las figuras del capitulo de Resultados.

Tres decisiones de diseno estan codificadas aqui y no deben relajarse en los
scripts individuales:

1. LA MEMORIA SE IMPRIME, Y PUEDE IMPRIMIRSE EN BLANCO Y NEGRO.
   Por eso `ESTILOS_LINEA` y `MARCADORES` existen: toda serie se distingue por
   estilo de trazo Y forma de marcador, ademas del color. El color es refuerzo,
   nunca el portador unico de identidad. Cada figura anade etiquetas directas.

2. NINGUN EJE DOBLE.
   Dos magnitudes de escala distinta van en paneles apilados, no en dos ejes.
   `paneles_apilados()` existe para eso.

3. NINGUNA CIFRA SE ESCRIBE A MANO.
   `leer()` obliga a extraer cada numero del JSON medido. Si una clave no
   existe, aborta con el camino completo en lugar de devolver None. Esto sigue
   la misma regla que el resto del proyecto: un fallo silencioso que produce
   algo plausible es peor que una excepcion.

Paleta: instancia de referencia de la skill `dataviz`, validada con
`scripts/validate_palette.js --mode light --pairs all`:
    [PASS] banda de luminosidad · [PASS] suelo de croma
    [PASS] separacion CVD (peor par dE 9,2) · [PASS] suelo vision normal (dE 24,0)
    [WARN] contraste del aqua (2,74) -> obliga etiquetas visibles, que se anaden.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError as exc:  # pragma: no cover
    import sys
    _venv = Path(__file__).resolve().parents[2] / ".venv" / "bin" / "python3"
    raise SystemExit(
        f"\n  ✗ Falta '{exc.name}' en el intérprete que estás usando:\n"
        f"      {sys.executable}\n\n"
        f"  Las dependencias del proyecto viven en el entorno virtual.\n"
        f"  Usa uno de estos dos:\n\n"
        f"      ./scripts/figuras/generar.sh\n"
        f"      {_venv} scripts/figuras/generar_todas.py\n"
    ) from None

# --- Rutas ---------------------------------------------------------------

RAIZ = Path(__file__).resolve().parents[2]
OUTPUTS = RAIZ / "outputs"
DESTINO = RAIZ / "docs" / "memoria" / "figuras"

# --- Tokens de color (instancia de referencia de dataviz) ----------------

SUPERFICIE = "#ffffff"      # el blanco del papel: otro tono se ve como un recuadro
TINTA = "#0b0b0b"
TINTA_2 = "#52514e"
MUTED = "#898781"        # ejes y etiquetas; tambien el gris de de-enfasis
REJILLA = "#e1e0d9"      # hairline
BASE_EJE = "#c3c2b7"

# Slots categoricos 1-3: los unicos que validan en --pairs all
SERIE = ["#2a78d6", "#eb6834", "#1baf7a"]
ACENTO = SERIE[0]

# --- Codificacion secundaria (la que sobrevive al blanco y negro) -------

ESTILOS_LINEA = ["-", "--", ":", "-."]
MARCADORES = ["o", "s", "^", "D"]

ANCHO_TRAZO = 2.0
TAM_MARCADOR = 5.0

# --- Tamanos pensados para el ancho de texto de la memoria --------------

ANCHO = 6.0          # pulgadas, ~15 cm
ALTO_SIMPLE = 3.4
ALTO_DOBLE = 5.2


def aplicar_estilo() -> None:
    """Rejilla fina y recesiva, sin marcos superfluos, sin rejilla discontinua."""
    plt.rcParams.update({
        # Arial esta en macOS y Windows; sin ella, matplotlib usa la siguiente.
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],

        "figure.facecolor": SUPERFICIE,
        "axes.facecolor": SUPERFICIE,
        "savefig.facecolor": SUPERFICIE,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,

        "axes.edgecolor": BASE_EJE,
        "axes.linewidth": 0.8,
        "axes.labelcolor": TINTA_2,
        "axes.titlecolor": TINTA,
        "axes.titlesize": 10,
        "axes.titleweight": "normal",
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,

        "xtick.color": BASE_EJE,
        "ytick.color": BASE_EJE,
        "xtick.labelcolor": TINTA_2,
        "ytick.labelcolor": TINTA,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.direction": "out",
        "ytick.direction": "out",

        # Rejilla solida y tenue. Discontinua seria ruido visual.
        "grid.color": REJILLA,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",

        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "legend.labelcolor": TINTA_2,

        "lines.linewidth": ANCHO_TRAZO,
        "lines.markersize": TAM_MARCADOR,

        "font.size": 9,
        "pdf.fonttype": 42,   # texto seleccionable, no trazado
        "ps.fonttype": 42,
    })


def leer(fichero: Path, *claves: Any) -> Any:
    """Extrae un valor de un JSON abortando si la clave no existe.

    No devuelve None ni un valor por defecto: si el camino no existe, la figura
    no puede dibujarse con datos reales y debe fallar en vez de inventar.
    """
    if not fichero.exists():
        raise FileNotFoundError(
            f"No existe {fichero}. Las figuras se generan desde los JSON "
            f"medidos; no hay cifras escritas a mano que las sustituyan."
        )
    nodo = json.loads(fichero.read_text())
    recorrido = []
    for clave in claves:
        recorrido.append(str(clave))
        try:
            nodo = nodo[clave]
        except (KeyError, IndexError, TypeError) as exc:
            raise KeyError(
                f"{fichero.name}: no se encuentra "
                f"'{' -> '.join(recorrido)}'. Claves disponibles en ese nivel: "
                f"{list(nodo.keys()) if isinstance(nodo, dict) else type(nodo).__name__}"
            ) from exc
    return nodo


def coma(valor: float, decimales: int = 2) -> str:
    """Separador decimal espanol. La memoria esta en castellano y los ejes
    tambien deben estarlo."""
    return f"{valor:.{decimales}f}".replace(".", ",")


def cientifica(valor: float, decimales: int = 2) -> str:
    """Notacion cientifica en castellano: 8,57x10^-5 en vez de 8.57e-05."""
    if valor == 0:
        return "0"
    from math import floor, log10
    exp = floor(log10(abs(valor)))
    mant = valor / (10 ** exp)
    sup = str(exp).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{coma(mant, decimales)}×10{sup}"


def eje_con_coma(ax, eje: str = "x", decimales: int = 1) -> None:
    """Aplica el separador decimal espanol a las marcas de un eje."""
    from matplotlib.ticker import FuncFormatter
    fmt = FuncFormatter(lambda v, _pos: coma(v, decimales))
    (ax.xaxis if eje == "x" else ax.yaxis).set_major_formatter(fmt)


def rejilla(ax, eje: str = "both") -> None:
    """Rejilla por debajo de los datos."""
    ax.grid(True, axis=eje, zorder=0)
    ax.set_axisbelow(True)


def etiqueta_directa(ax, x, y, texto, color, *, dx=0.0, dy=0.0, ha="left", va="center"):
    """Etiqueta junto al trazo. Obligatoria: es lo que sustituye al color
    cuando la figura se imprime en blanco y negro."""
    return ax.annotate(
        texto, xy=(x, y), xytext=(x + dx, y + dy),
        color=color, fontsize=8.5, fontweight="bold",
        ha=ha, va=va, zorder=6,
        annotation_clip=False,
    )


def paneles_apilados(alto: float = ALTO_DOBLE, ratios=(2, 1)):
    """Dos paneles compartiendo el eje X. La alternativa -- dos escalas en un
    mismo eje -- inventa una correlacion que no esta en el dato."""
    fig, axes = plt.subplots(
        2, 1, figsize=(ANCHO, alto), sharex=True,
        gridspec_kw={"height_ratios": list(ratios), "hspace": 0.12},
    )
    return fig, axes


def figura_simple(alto: float = ALTO_SIMPLE):
    return plt.subplots(figsize=(ANCHO, alto))


def guardar(fig, nombre: str, procedencia: str) -> Path:
    """Escribe PDF vectorial con la procedencia del dato en los metadatos."""
    DESTINO.mkdir(parents=True, exist_ok=True)
    ruta = DESTINO / f"{nombre}.pdf"
    fig.savefig(ruta, format="pdf", metadata={
        "Title": nombre,
        "Subject": f"Generada desde {procedencia}",
        "Creator": "scripts/figuras/ — memoria TFG",
    })
    plt.close(fig)
    print(f"  ✓ {ruta.relative_to(RAIZ)}   <- {procedencia}")
    return ruta
