"""Metricas que corrigen por prevalencia.

El conjunto de test esta construido 2:1 neg/pos, que es una proporcion de
banco de pruebas, no la del mundo: FIRMS marca 55.913 celdas-dia de
2.003.093.540 en el periodo, es decir una prevalencia de ~2,8e-5. Una precision
medida sobre el test equilibrado NO es la que veria un usuario.

Reponderar es exacto y gratis porque TPR y FPR son condicionales a la clase
verdadera y por tanto invariantes a la proporcion de clases. Generar un
conjunto con la prevalencia real habria costado ~773 GB.
"""
from __future__ import annotations

# Prevalencia medida de arranque por celda-dia sobre el dominio y el periodo de
# estudio: 55.913 celdas-dia marcadas de 2.003.093.540. Ver el ledger SDD, R53.
PREVALENCIA_MEDIDA = 55_913 / 2_003_093_540


def precision_a_prevalencia(tpr: float, fpr: float, pi: float) -> float:
    """Precision que tendria el modelo si la prevalencia fuese `pi`.

        Precision = TP / (TP + FP) = TPR*pi / (TPR*pi + FPR*(1-pi))

    Lanza ValueError cuando el modelo no marca nada (denominador nulo):
    el modelo no predice positivos a ningun threshold, asi que la precision
    es indefinida, no cero.
    """
    if not 0.0 <= pi <= 1.0:
        raise ValueError(f"la prevalencia debe estar en [0, 1], no {pi}")
    if not 0.0 <= tpr <= 1.0:
        raise ValueError(f"TPR fuera de [0, 1]: {tpr}")
    if not 0.0 <= fpr <= 1.0:
        raise ValueError(f"FPR fuera de [0, 1]: {fpr}")

    positivos_predichos = tpr * pi + fpr * (1.0 - pi)
    if positivos_predichos == 0.0:
        raise ValueError(
            f"el modelo no predice positivos a ningún threshold "
            f"(tpr={tpr}, fpr={fpr}, pi={pi}): precision es indefinida"
        )
    return (tpr * pi) / positivos_predichos


def curva_de_precision(tpr: float, fpr: float, pis) -> list[tuple[float, float]]:
    """[(prevalencia, precision)] para declarar el supuesto en vez de esconderlo."""
    return [(float(p), precision_a_prevalencia(tpr, fpr, float(p))) for p in pis]
