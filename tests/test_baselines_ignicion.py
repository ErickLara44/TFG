"""Las lineas base deben jugar con las mismas reglas que la ConvLSTM.

Si la linea base eligiera su umbral en test y la ConvLSTM en validacion, la
comparacion favoreceria a la linea base y el TFG concluiria lo contrario de lo
que los datos dicen. El contrato es: mismo conjunto, mismo protocolo.

`puntuacion_fwi` se prueba aparte porque es la parte que puede equivocarse en
silencio: coger el canal equivocado del tensor da una linea base artificialmente
mala, y eso hace que la ConvLSTM parezca mejor de lo que es.
"""
import numpy as np
import torch

from scripts.baselines_ignicion import puntuacion_fwi
from src.features import IGNITION_CHANNELS


def test_la_puntuacion_fwi_lee_el_canal_y_el_pixel_correctos():
    c = IGNITION_CHANNELS.index("FWI")
    x = torch.zeros(3, len(IGNITION_CHANNELS), 64, 64)
    x[-1, c, 32, 32] = 4.2          # ultimo dia, canal FWI, pixel central
    x[0, c, 32, 32] = -99.0         # dia anterior: no debe leerse
    x[-1, c, 0, 0] = 99.0           # esquina: no debe leerse

    assert puntuacion_fwi(x) == np.float32(4.2)


def test_la_puntuacion_fwi_no_depende_del_resto_de_canales():
    c = IGNITION_CHANNELS.index("FWI")
    x = torch.randn(3, len(IGNITION_CHANNELS), 64, 64)
    x[-1, c, 32, 32] = 7.0
    assert puntuacion_fwi(x) == np.float32(7.0)
