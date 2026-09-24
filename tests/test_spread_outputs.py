"""Las salidas que el modelo de propagacion anuncia deben ser las que entrena.

Contexto de los dos fallos que estos tests fijan:

  1. `fire_intensity` aparecia en el dict de salida de RobustFireSpreadModel y
     no se entrena en ningun sitio del repositorio: ningun script de
     entrenamiento le calcula perdida y ningun consumidor la lee. Una cabeza
     sin gradiente devuelve el ruido de su inicializacion. Anunciarla invita a
     servirla.

  2. `src/api/inference.py` acumulaba sobre el eje temporal `if logits.dim() == 5`
     y etiquetaba el resultado como "3-Day Cumulative". RobustFireSpreadModel
     devuelve (B, 1, H, W) -- cuatro dimensiones -- asi que esa rama nunca corria.
     El T=3 es contexto de ENTRADA, no tres dias de salida. La prediccion es a
     un dia y la API la etiquetaba como area acumulada a tres.

El tercer test es la red de seguridad: quitar una salida del dict no puede
romper la carga del checkpoint que esta en produccion.
"""
from pathlib import Path

import pytest
import torch

from src.models.prop import RobustFireSpreadModel

# El checkpoint heredado que sirve la API: 12 canales (11 variables + fire_state).
LEGACY_CHECKPOINT = Path(__file__).resolve().parents[1] / "models" / "best_convlstm_v4_spread.pth"
LEGACY_CHANNELS = 12
LEGACY_HIDDEN = [64, 128]


@pytest.fixture
def model():
    return RobustFireSpreadModel(input_channels=LEGACY_CHANNELS, hidden_dims=LEGACY_HIDDEN)


@pytest.fixture
def outputs(model):
    model.eval()
    with torch.no_grad():
        # (B, T, C, H, W) con T=3 dias de contexto de entrada.
        return model(torch.randn(1, 3, LEGACY_CHANNELS, 32, 32))


def test_no_expone_la_cabeza_de_intensidad_sin_entrenar(outputs):
    """fire_intensity no tiene perdida en ningun script: no debe anunciarse."""
    assert "fire_intensity" not in outputs, (
        "fire_intensity no se entrena en ningun sitio del repositorio. "
        "Devolverla en el dict invita a servir el ruido de su inicializacion."
    )


def test_sigue_exponiendo_las_salidas_que_si_se_entrenan(outputs):
    """spread_probability se entrena. propagation_direction YA NO.

    Su unica perdida, DirectionalConsistencyLoss, se borro junto con
    train_spread_v3.py y train_robust_spread_model. Medido sobre los cinco
    checkpoints, direction_head.0.bias vale exactamente 0,0 en todos menos
    en best_convlstm_v3_spread.pth: nunca recibio gradiente, y el que sirve
    la API tampoco. Este test fija la FORMA del dict, no que esa salida
    signifique algo -- decidir si se retira es una decision de diseno
    pendiente, igual que lo fue la de intensity_head.
    """
    assert "spread_probability" in outputs
    assert "propagation_direction" in outputs


def test_la_prediccion_es_a_un_dia_no_una_serie_temporal(outputs):
    """(B, 1, H, W): cuatro dimensiones, sin eje temporal de salida.

    Es lo que hacia muerta la rama de acumulacion de inference.py y falsa su
    etiqueta de "3-Day Cumulative".
    """
    pred = outputs["spread_probability"]
    assert pred.dim() == 4, (
        f"Se esperaban 4 dimensiones (B, 1, H, W) y llegaron {pred.dim()}. "
        "Si el modelo pasa a emitir un eje temporal, la API debe volver a "
        "acumular sobre el y su horizonte deja de ser de un dia."
    )
    assert pred.shape[1] == 1


@pytest.mark.skipif(not LEGACY_CHECKPOINT.exists(), reason="checkpoint heredado no disponible")
def test_el_checkpoint_en_produccion_sigue_cargando(model):
    """Quitar una salida del dict no puede romper lo que ya esta desplegado.

    intensity_head se conserva como modulo justamente para esto: sus pesos
    estan en el .pt y una carga estricta fallaria si el modulo desapareciera.
    """
    checkpoint = torch.load(LEGACY_CHECKPOINT, map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state)  # strict=True por defecto: si sobra o falta una clave, falla


def test_la_cabeza_devuelve_logits_no_probabilidades(model):
    """Permite BCEWithLogits, que es estable y admite pos_weight.

    El sexto entrenador aplicaba `nn.BCELoss` sobre una salida que ya habia
    pasado por Sigmoid, sin ninguna ponderacion de clase. Con una prevalencia
    medida del 0,227 %, una BCE sin pesos colapsa a predecir cero.

    Sigmoid no tiene parametros, asi que los checkpoints heredados siguen
    cargando; lo que ya no se puede es umbralizar su salida a 0,5 sin pasarla
    antes por la sigmoide.
    """
    model.eval()
    with torch.no_grad():
        salida = model(torch.randn(4, 3, LEGACY_CHANNELS, 32, 32) * 20)
    p = salida["spread_probability"]
    assert p.min() < 0.0 or p.max() > 1.0, (
        "la salida sigue acotada en [0, 1]: la cabeza conserva su Sigmoid"
    )
