"""El umbral no se elige en test. Se lee.

Defecto que fija este test: scripts/evaluate_ignition.py llamaba a
`precision_recall_curve(all_targets, all_probs)` sobre el conjunto de TEST y
tomaba el umbral que maximizaba el F1 ahi. El conjunto de test existe para
estimar el rendimiento sobre datos no vistos; ajustarle un hiperparametro lo
convierte en un segundo conjunto de validacion, y el numero reportado deja de
ser insesgado.

El test inspecciona el fuente porque el contrato es sobre el CAMINO, no sobre
un valor de retorno: cualquier reintroduccion de la busqueda de umbral en este
script vuelve a romperlo, se llame como se llame la variable.
"""
from pathlib import Path

FUENTE = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_ignition.py"


def test_no_busca_umbral_en_test():
    texto = FUENTE.read_text()
    assert "precision_recall_curve" not in texto, (
        "evaluate_ignition.py vuelve a barrer umbrales sobre test. El umbral "
        "sale de validacion y viaja en el checkpoint (clave 'umbral')."
    )


def test_lee_el_umbral_del_checkpoint():
    texto = FUENTE.read_text()
    assert '"umbral"' in texto or "'umbral'" in texto, (
        "el script debe leer la clave 'umbral' del checkpoint"
    )
