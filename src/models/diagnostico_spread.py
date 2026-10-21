"""Diagnostico de la propagacion: donde se equivoca la ConvLSTM y con que margen.

Funciones puras (numpy/scipy/sklearn, sin E/S ni torch). El AUPRC de un solo
numero no dice si 0,60 vs 0,58 es ruido, ni de donde sale el acierto. Esto da:
intervalos por bootstrap POR INCENDIO (la unidad independiente es el incendio,
no la celda: las celdas de un mismo incendio estan correlacionadas), AUPRC por
estratos y la alineacion con el viento.

Convenciones (todas por split, alineadas por muestra, ventana 32x32):
  Y, M, fuego_t0  bool (N,32,32). M = celdas evaluables.
  P               float (N,32,32), probabilidad ya con sigmoide.
  sel             bool (N,32,32) opcional: celdas seleccionadas. Se elige la
                  forma por celda porque es la unica que sirve igual para
                  estratos de muestra y de celda; se combina como `M & sel`.
  Raster EPSG:3035: la fila 0 es el NORTE, las filas crecen hacia el sur y las
  columnas hacia el este. Viento (u, v): apunta A FAVOR del viento, u hacia el
  este, v hacia el norte.
"""
import numpy as np
from scipy import ndimage

from src.models.spread_baselines import distancia_al_fuego

ESTRATOS_DISTANCIA = ("1", "diag", ">=2", "sin_fuego")


def ap_ponderado(y, p, w) -> float:
    """Precision media con pesos por celda; igual que sklearn, empates incluidos.

    sklearn agrupa los umbrales iguales: un punto de la curva por valor distinto
    de `p`, no por celda. Sin eso, un modelo con muchas probabilidades iguales
    saldria distinto segun el orden. nan si el peso de positivas es cero.
    """
    return _Preparado(y, p).ap(np.asarray(w, dtype=np.float64))


class _Preparado:
    """Una celda ordenada una sola vez por probabilidad descendente.

    El bootstrap repite el calculo miles de veces con otros pesos; ordenar en
    cada replica seria el coste dominante y el orden no cambia.
    """

    def __init__(self, y, p):
        y = np.asarray(y, dtype=bool)
        p = np.asarray(p, dtype=np.float64)
        self.orden = np.argsort(-p, kind="stable")
        ps = p[self.orden]
        self.ys = y[self.orden]
        # ultimo elemento de cada grupo de probabilidades iguales
        self.finales = np.flatnonzero(np.r_[ps[1:] != ps[:-1], True])

    def ap(self, w) -> float:
        ws = w[self.orden]
        tp = np.cumsum(ws * self.ys)[self.finales]
        total = np.cumsum(ws)[self.finales]
        if tp.size == 0 or tp[-1] <= 0:
            return float("nan")
        recall = tp / tp[-1]
        paso = np.diff(recall, prepend=0.0)
        activo = paso > 0  # ahi total > 0 seguro
        return float(np.sum(paso[activo] * tp[activo] / total[activo]))


def _seleccion(M, sel):
    M = np.asarray(M, dtype=bool)
    return M if sel is None else (M & np.asarray(sel, dtype=bool))


def auprc_celdas(Y, P, M, sel=None) -> dict:
    """AUPRC agrupado sobre las celdas `M & sel`: una sola curva para todas.

    Un estrato sin positivas devuelve nan en vez de lanzar: es un dato del
    diagnostico, y lanzar tumbaria el informe entero por un estrato vacio.
    """
    m = _seleccion(M, sel)
    y = np.asarray(Y, dtype=bool)[m]
    p = np.asarray(P, dtype=np.float64)[m]
    positivas = int(y.sum())
    if positivas == 0:
        auprc = float("nan")
    else:
        auprc = ap_ponderado(y, p, np.ones(y.size))
    return {"auprc": auprc, "positivas": positivas, "celdas": int(m.sum())}


def bootstrap_por_incendio(Y, Ps, M, n=1000, semilla=0, alfa=0.05) -> dict:
    """IC por percentiles remuestreando incendios (N de N, con reemplazo).

    Cada replica sortea indices con `rng.integers(0, N, N)` y el MISMO sorteo
    sirve a todos los modelos: la diferencia entre modelos conserva su
    correlacion y los intervalos son comparables. Una muestra repetida k veces
    pesa k, que equivale a concatenarla k veces; asi se evita reconstruir los
    arrays y se reutiliza el orden de cada modelo. Replicas sin positivas se
    descartan y se cuentan.
    """
    Y = np.asarray(Y, dtype=bool)
    M = np.asarray(M, dtype=bool)
    N = Y.shape[0]
    idx_muestra = np.broadcast_to(np.arange(N)[:, None, None], Y.shape)[M]
    y = Y[M]
    prep = {k: _Preparado(y, np.asarray(P, dtype=np.float64)[M]) for k, P in Ps.items()}
    puntos = {k: pr.ap(np.ones(y.size)) for k, pr in prep.items()}

    rng = np.random.default_rng(semilla)
    replicas = {k: [] for k in prep}
    medias = []
    descartadas = 0
    for _ in range(n):
        k = np.bincount(rng.integers(0, N, N), minlength=N)
        w = k[idx_muestra].astype(np.float64)
        aps = {nombre: pr.ap(w) for nombre, pr in prep.items()}
        if any(np.isnan(a) for a in aps.values()):
            descartadas += 1
            continue
        for nombre, a in aps.items():
            replicas[nombre].append(a)
        medias.append(float(np.mean(list(aps.values()))))

    def resumen(punto, valores):
        v = np.asarray(valores)
        if v.size == 0:
            return {"auprc": punto, "ic95": [float("nan")] * 2, "sd": float("nan")}
        lo, hi = np.quantile(v, [alfa / 2, 1 - alfa / 2])
        return {"auprc": float(punto), "ic95": [float(lo), float(hi)], "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0}

    salida = {k: resumen(puntos[k], replicas[k]) for k in prep}
    salida["media"] = resumen(np.mean(list(puntos.values())), medias)
    salida.update({"n": n, "semilla": semilla, "replicas_descartadas": descartadas})
    return salida


def estrato_distancia(fuego_t0) -> np.ndarray:
    """Estrato de cada celda por distancia euclidea al fuego de t0 (strings).

    "0" arde en t0; "1" distancia 1; "diag" sqrt(2) (tolerancia 1e-6); ">=2";
    "sin_fuego" para todas las celdas de una muestra sin fuego en t0.
    """
    fuego_t0 = np.asarray(fuego_t0, dtype=bool)
    out = np.empty(fuego_t0.shape, dtype="<U9")
    for i, f in enumerate(fuego_t0):
        if not f.any():
            out[i] = "sin_fuego"
            continue
        d = distancia_al_fuego(f).astype(np.float64)
        e = np.full(f.shape, ">=2", dtype="<U9")
        e[np.abs(d - np.sqrt(2)) < 1e-6] = "diag"
        e[np.abs(d - 1.0) < 1e-6] = "1"
        e[f] = "0"
        out[i] = e
    return out


def alcanzables(Y, M, fuego_t0) -> dict:
    """Que parte de la etiqueta cae donde un modelo local puede verla.

    Por estrato de distancia: positivas, celdas evaluables, fraccion del total
    de positivas y p(arder). Si casi todo lo positivo esta a distancia >=2 o
    sin fuego, ningun modelo basado en el frente puede acertarlo.
    """
    est = estrato_distancia(fuego_t0)
    Y = np.asarray(Y, dtype=bool)
    M = np.asarray(M, dtype=bool)
    total = int((Y & M).sum())
    salida = {}
    for e in ESTRATOS_DISTANCIA:
        m = M & (est == e)
        pos = int((Y & m).sum())
        celdas = int(m.sum())
        salida[e] = {
            "positivas": pos,
            "celdas": celdas,
            "fraccion_positivas": pos / total if total else float("nan"),
            "p_arder": pos / celdas if celdas else float("nan"),
        }
    return salida


def _categorias(valores):
    # orden estable: alfabetico (np.unique)
    return [str(c) for c in np.unique(valores)]


def auprc_por_estrato_muestra(Y, P, M, etiquetas) -> dict:
    """AUPRC agrupado por categoria de INCENDIO; categorias en orden alfabetico.

    Devuelve por categoria auprc, positivas, celdas e incendios (cuantos hay).
    """
    etiquetas = np.asarray(etiquetas)
    salida = {}
    for c in _categorias(etiquetas):
        sel = np.broadcast_to((etiquetas == c)[:, None, None], np.shape(Y))
        r = auprc_celdas(Y, P, M, sel=sel)
        r["incendios"] = int((etiquetas == c).sum())
        salida[c] = r
    return salida


def auprc_por_estrato_celda(Y, P, M, estratos) -> dict:
    """AUPRC agrupado por categoria de CELDA; categorias en orden alfabetico.

    `incendios` = muestras que aportan alguna celda evaluable al estrato.
    """
    estratos = np.asarray(estratos)
    M = np.asarray(M, dtype=bool)
    salida = {}
    for c in _categorias(estratos):
        sel = estratos == c
        r = auprc_celdas(Y, P, M, sel=sel)
        r["incendios"] = int((sel & M).reshape(len(M), -1).any(axis=1).sum())
        salida[c] = r
    return salida


def terciles(valores):
    """Etiquetas T1/T2/T3 por los cuantiles 1/3 y 2/3 de los valores finitos.

    Los NaN no entran en los cortes y quedan como "nan": un incendio sin dato
    no es ni bajo ni alto.
    """
    v = np.asarray(valores, dtype=np.float64)
    fin = np.isfinite(v)
    cortes = np.quantile(v[fin], [1 / 3, 2 / 3])
    et = np.where(v <= cortes[0], "T1", np.where(v <= cortes[1], "T2", "T3"))
    et = np.where(fin, et, "nan")
    return et, (float(cortes[0]), float(cortes[1]))


def estrato_casillas_nuevas(Y, M) -> np.ndarray:
    """Por incendio: "0", "1", "2-3" o ">=4" segun las positivas evaluables."""
    n = (np.asarray(Y, dtype=bool) & np.asarray(M, dtype=bool)).reshape(len(Y), -1).sum(axis=1)
    return np.where(n == 0, "0", np.where(n == 1, "1", np.where(n <= 3, "2-3", ">=4")))


def errores_por_incendio(Y, P, M, umbral) -> dict:
    """tp, fp y fn por incendio sobre celdas M, con prediccion `P >= umbral`."""
    Y = np.asarray(Y, dtype=bool)
    M = np.asarray(M, dtype=bool)
    pred = np.asarray(P) >= umbral

    def cuenta(mascara):
        return (mascara & M).reshape(len(Y), -1).sum(axis=1).astype(int)

    return {"tp": cuenta(pred & Y), "fp": cuenta(pred & ~Y), "fn": cuenta(~pred & Y)}


def alineacion_viento(fuego_t0, u, v) -> np.ndarray:
    """Coseno entre el viento de la celda y el vector fuego mas cercano -> celda.

    +1: la celda esta a sotavento (el viento sopla del fuego hacia ella); -1:
    a barlovento. Con la fila 0 al norte, desplazamiento este = col - col_fuego
    y norte = -(fila - fila_fuego). NaN si la celda arde, si la muestra no tiene
    fuego o si el viento es nulo. Independiente de `rasgos_por_pixel`, que usa
    otra convencion de signo para el eje vertical.
    """
    fuego_t0 = np.asarray(fuego_t0, dtype=bool)
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    out = np.full(fuego_t0.shape, np.nan)
    filas, cols = np.indices(fuego_t0.shape[1:])
    for i, f in enumerate(fuego_t0):
        if not f.any():
            continue
        _, (fi, ci) = ndimage.distance_transform_edt(~f, return_indices=True)
        de = cols - ci
        dn = -(filas - fi)
        norma = np.hypot(u[i], v[i]) * np.hypot(de, dn)
        with np.errstate(invalid="ignore", divide="ignore"):
            c = (u[i] * de + v[i] * dn) / norma
        c[(norma == 0) | f] = np.nan
        out[i] = c
    return out


def fraccion_en_borde(sel, ancho=2) -> float:
    """Fraccion de celdas seleccionadas a menos de `ancho` celdas del borde.

    Un recorte 32x32 corta los incendios: si las positivas se acumulan en el
    borde, parte de la etiqueta es un artefacto del recorte.
    """
    sel = np.asarray(sel, dtype=bool)
    h, w = sel.shape[1:]
    filas, cols = np.indices((h, w))
    borde = (filas < ancho) | (filas >= h - ancho) | (cols < ancho) | (cols >= w - ancho)
    total = sel.sum()
    return float((sel & borde).sum() / total) if total else float("nan")
