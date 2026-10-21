"""Lineas base de propagacion: con que hay que comparar antes de creerse nada.

La auditoria del 23/09/2026 encontro que el modelo servido perdia contra copiar
el mapa de fuego del dia anterior (IoU 0,2695 contra 0,5523) y que nadie lo
sabia, porque no habia con que compararlo. Estas tres lineas base se miden ANTES
de entrenar nada.

  1. Quemar lo detectado  el suelo. Sobre la etiqueta de casillas nuevas predice
                          cero por construccion: las celdas que ya arden estan
                          fuera de la mascara de evaluacion.
  2. Dilatacion calibrada el rival de verdad. "El fuego se extiende a lo que
                          toca", sin saber nada de meteorologia.
  3. Logistica por pixel  el equivalente de la logistica de pixel central de
                          ignicion: las mismas variables sin estructura espacial.
"""
import numpy as np
from scipy import ndimage
from sklearn.metrics import average_precision_score


def distancia_al_fuego(fuego_hoy: np.ndarray) -> np.ndarray:
    """Distancia euclidea de cada celda al fuego mas cercano, en celdas."""
    if not fuego_hoy.any():
        return np.full(fuego_hoy.shape, np.inf, dtype=np.float32)
    return ndimage.distance_transform_edt(~fuego_hoy).astype(np.float32)


def calibrar_dilatacion(distancias: np.ndarray, etiquetas: np.ndarray) -> dict:
    """Probabilidad observada de arder para cada anillo de distancia.

    Contar, no elegir: de las celdas a distancia d, que fraccion ardio. El 0,5
    del entrenador viejo no lo justificaba nadie.
    """
    d = np.round(np.asarray(distancias, dtype=np.float64), 3)
    y = np.asarray(etiquetas, dtype=bool)
    return {float(v): float(y[d == v].mean()) for v in np.unique(d) if np.isfinite(v)}


def probabilidad_por_distancia(distancias: np.ndarray, tabla: dict) -> np.ndarray:
    """Aplica la tabla calibrada. Fuera de rango usa el anillo mas lejano medido.

    No se extrapola una curva: mas alla de lo observado no hay medida, y
    inventarse una es un valor por defecto plausible.
    """
    if not tabla:
        raise ValueError("la tabla de calibracion esta vacia: no hay nada que aplicar")
    claves = np.array(sorted(tabla))
    valores = np.array([tabla[k] for k in claves])
    d = np.asarray(distancias, dtype=np.float64)
    idx = np.searchsorted(claves, np.round(d, 3), side="left")
    idx = np.clip(idx, 0, len(claves) - 1)
    p = valores[idx]
    return np.where(np.isfinite(d), p, 0.0)


def auprc_agrupado(etiquetas: list, probabilidades: list, mascaras: list) -> float:
    """AUPRC sobre TODAS las celdas evaluables juntas, no promediado por muestra.

    Promediar por muestra es lo que dejo entrar el IoU de 1,0 en parches vacios e
    inflo la metrica vieja 5,5 veces. Agrupando, cada celda pesa lo mismo.
    """
    y, p = [], []
    for yi, pi, mi in zip(etiquetas, probabilidades, mascaras):
        m = np.asarray(mi, dtype=bool)
        y.append(np.asarray(yi, dtype=bool)[m].ravel())
        p.append(np.asarray(pi, dtype=np.float64)[m].ravel())
    y = np.concatenate(y)
    p = np.concatenate(p)
    if not y.any():
        raise ValueError("ninguna celda evaluable es positiva: el AUPRC no significa nada")
    return float(average_precision_score(y, p))


# Nombres de las cinco primeras columnas de `rasgos_por_pixel`: la geometria del
# frente. No son claves de REGISTRY (no son canales del cubo), por eso viven aqui.
RASGOS_FRENTE = ("distancia", "alineacion_viento",
                 "vecinos_3x3", "vecinos_5x5", "vecinos_7x7")


def rasgos_por_pixel(x: np.ndarray, fuego: np.ndarray,
                     canales: list[str]) -> np.ndarray:
    """Distancia, geometria local del frente, viento y variables del pixel.

    Devuelve (H, W, 10) float32: las 5 de RASGOS_FRENTE y luego slope, FWI,
    bosque + matorral, NDVI y racha maxima de viento de hoy.

    Los canales se buscan POR NOMBRE en `canales`. Antes iban por indices fijos
    que solo valian para la lista de 23 variables del modelo entregado; con las
    29 actuales `WIND_U = 15` leia dist_to_waterways_mean sin avisar. Falta un
    canal -> ValueError que lo nombra.

    Los tres rasgos de vecindad (cuantas celdas arden en 3x3, 5x5 y 7x7) se
    anyadieron despues de ver a la ConvLSTM sacarle 5x a una version que solo
    tenia distancia: sin ellos la logistica no ve la forma del frente, y ganarle
    a un rival ciego no demuestra nada.

    El signo de la alineacion no se afirma: la logistica ajusta su coeficiente y
    el que salga es el que dicen los datos.

    Sin fuego en t0 lanza ValueError: `distance_transform_edt` con
    `return_indices` devolveria distancias finitas sin sentido. Medido el
    2026-10-21 sobre los datos reales: 0 de 3.496 muestras de propagacion no
    tienen fuego en t0, asi que esto no cambia ninguna cifra publicada.
    """
    if not fuego.any():
        raise ValueError("la muestra no tiene fuego en t0: la distancia al "
                         "frente no esta definida")
    idx = {}
    for nombre in ("slope_mean", "CLC_current_forest_proportion",
                   "CLC_current_scrub_proportion", "wind_speed_max",
                   "wind_u", "wind_v", "FWI", "NDVI"):
        if nombre not in canales:
            raise ValueError(f"falta el canal {nombre} en la lista de canales")
        idx[nombre] = canales.index(nombre)

    dist, (iy, ix) = ndimage.distance_transform_edt(~fuego, return_indices=True)
    h, w = fuego.shape
    yy, xx = np.mgrid[0:h, 0:w]
    dy, dx = yy - iy, xx - ix
    norma = np.hypot(dy, dx)
    norma[norma == 0] = 1.0
    hoy = x[-1]
    alin = (hoy[idx["wind_u"]] * (dx / norma) + hoy[idx["wind_v"]] * (dy / norma))
    f = fuego.astype(np.float32)
    v3 = ndimage.uniform_filter(f, size=3, mode="constant") * 9.0
    v5 = ndimage.uniform_filter(f, size=5, mode="constant") * 25.0
    v7 = ndimage.uniform_filter(f, size=7, mode="constant") * 49.0
    return np.stack([
        dist.astype(np.float32), alin.astype(np.float32),
        v3.astype(np.float32), v5.astype(np.float32), v7.astype(np.float32),
        hoy[idx["slope_mean"]], hoy[idx["FWI"]],
        hoy[idx["CLC_current_forest_proportion"]]
        + hoy[idx["CLC_current_scrub_proportion"]],
        hoy[idx["NDVI"]], hoy[idx["wind_speed_max"]],
    ], axis=-1)
