"""Metricas que corrigen por prevalencia.

El conjunto de test esta construido 2:1 neg/pos, que es una proporcion de
banco de pruebas, no la del mundo: FIRMS marca 55.913 celdas-dia de
2.003.093.540 en el periodo, es decir una prevalencia de ~2,8e-5. Una precision
medida sobre el test equilibrado NO es la que veria un usuario.

Reponderar es gratis porque TPR y FPR son condicionales a la clase verdadera y
por tanto invariantes a la PROPORCION de clases. Generar un conjunto con la
prevalencia real habria costado ~773 GB.

Pero invariante a la proporcion no es invariante a DE DONDE salen los negativos,
y los de este conjunto no son una muestra aleatoria del dominio: pasan
PHYSICS_RULES (FWI >= 1,0; SWI_001 <= 80; RH_min <= 90), se muestrean en el
mismo mes que los positivos y se rechazan si hay fuego en el pixel central. Son
negativos DIFICILES y de temporada. El denominador del dominio, en cambio,
incluye enero sobre suelo encharcado, laminas de agua y todo lo que ese filtro
quita.

Por tanto el FPR medido es P(pred=1 | y=0, pasa el filtro de fisica, junto a un
fuego), no P(pred=1 | y=0) sobre el dominio. Es una COTA SUPERIOR del FPR de
despliegue, y las precisiones que salen de aqui son una COTA INFERIOR. La
reponderacion es exacta bajo el supuesto de que los negativos de test
representan a los del dominio, y ese supuesto no se cumple: se declara en vez
de esconderse.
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


def resumen_semillas(valores: list[float]) -> dict:
    """Media y desviacion muestral (ddof=1) de una metrica entre semillas.

    Con un solo valor no hay dispersion que medir: sigma es None, no 0.
    """
    if len(valores) == 0:
        raise ValueError("no hay valores que resumir")
    v = [float(x) for x in valores]
    n = len(v)
    media = sum(v) / n
    sigma = None if n == 1 else (sum((x - media) ** 2 for x in v) / (n - 1)) ** 0.5
    return {"media": media, "sigma": sigma, "n": n, "valores": v}
