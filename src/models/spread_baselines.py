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
