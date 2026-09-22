"""Las salidas que el modelo de ignicion anuncia deben ser las que entrena.

Es el mismo contrato que tests/test_spread_outputs.py fija para `fire_intensity`
en propagacion, que estaba escrito desde hace tiempo y nunca se cruzo a
ignicion:

  - `confidence` se entrenaba con MSE contra torch.ones_like(...), es decir,
    contra una constante. Aprende a devolver 1,0 pase lo que pase.
  - `risk_distribution` salia de `risk_head`, que no recibe gradiente de
    ninguna perdida en ningun script del repositorio. Es el ruido de su
    inicializacion.

Devolverlas en el dict invita a servirlas, y la API las tenia a mano.
"""
import torch

from src.features import N_IGNITION_CHANNELS
from src.models.ignition import RobustFireIgnitionModel

CANALES = 6
T = 2


def _salidas(**kw):
    m = RobustFireIgnitionModel(num_input_channels=CANALES, temporal_context=T)
    m.eval()
    with torch.no_grad():
        return m(torch.randn(2, T, CANALES, 32, 32), **kw)


def test_no_expone_la_confianza_entrenada_contra_una_constante():
    assert "confidence" not in _salidas(), (
        "confidence se entrenaba contra torch.ones_like: devolverla es servir "
        "una constante disfrazada de medida de incertidumbre."
    )


def test_no_expone_la_distribucion_de_riesgo_sin_entrenar():
    assert "risk_distribution" not in _salidas(), (
        "risk_head no tiene perdida en ningun script: es ruido de inicializacion."
    )


def test_sigue_exponiendo_la_salida_que_si_se_entrena():
    out = _salidas()
    assert "ignition" in out
    assert out["ignition"].shape == (2,)


def test_la_atencion_sigue_disponible_bajo_peticion():
    """Se usa para interpretabilidad; no es una cabeza sin entrenar."""
    out = _salidas(return_attention=True)
    assert out["temporal_attention"].shape == (2, T, 1)
