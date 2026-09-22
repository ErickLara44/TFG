"""Las lineas base deben jugar con las mismas reglas que la ConvLSTM.

Si la linea base eligiera su umbral en test y la ConvLSTM en validacion, la
comparacion favoreceria a la linea base y el TFG concluiria lo contrario de lo
que los datos dicen. El contrato es: mismo conjunto, mismo protocolo.

`puntuacion_fwi` se prueba aparte porque es la parte que puede equivocarse en
silencio: coger el canal equivocado del tensor da una linea base artificialmente
mala, y eso hace que la ConvLSTM parezca mejor de lo que es.
"""
import numpy as np
import pytest
import torch

from scripts.baselines_ignicion import _cargar, puntuacion_fwi
from src.data.data_ignition_improved import SoporteDegradado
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


def _crear_split(tmp_path, nombre, n_validos, indices_corruptos=()):
    """Crea un directorio de split falso con parches validos e ilegibles."""
    split_dir = tmp_path / nombre
    split_dir.mkdir()
    for n in range(n_validos + len(indices_corruptos)):
        path = split_dir / f"patch_{n}.pt"
        if n in indices_corruptos:
            # Fichero presente (indices_existentes lo cuenta) pero no es un
            # pickle de torch valido: torch.load debe fallar sobre el, igual
            # que sobre un bloque perdido del disco externo.
            path.write_bytes(b"esto no es un fichero de torch valido")
        else:
            torch.save({"x": torch.tensor(float(n)), "y": torch.tensor(0.0)}, path)
    return split_dir


def test_cargar_cuenta_y_reporta_los_parches_ilegibles(tmp_path, capsys):
    """`_cargar` descartaba parches ilegibles en silencio (`continue` sin contar).

    Una evaluacion podia terminar corriendo sobre un subconjunto de tamanyo
    desconocido del split -- por ejemplo el test de la ConvLSTM sobre 13.059
    parches y la linea base sobre 12.700 sin que nada lo dijera -- lo que
    invalida la comparacion que da sentido a este script (contrato C10).
    Este test fija que el descarte se cuenta, se imprime y queda accesible
    al llamante en vez de perderse dentro del `except`.
    """
    split_dir = _crear_split(tmp_path, "val", n_validos=4, indices_corruptos=(2,))

    X, y, info = _cargar(split_dir, lambda x: x.item())

    assert info == {"intentados": 5, "ilegibles": 1, "usados": 4}
    assert len(X) == 4
    assert len(y) == 4
    salida = capsys.readouterr().out
    assert "1 de 5" in salida


def test_cargar_aborta_si_mas_del_1_porciento_es_ilegible(tmp_path):
    """Sin este tope, una linea base seguiria evaluando aunque el disco se
    hubiera degradado tanto que el resultado ya no fuera representativo del
    split -- el mismo riesgo que `precompute_patches` corrige con su propio
    1%, y que aqui no tenia ninguna guardia.
    """
    # 10 parches intentados, tope = max(1, int(0.01*10)) = 1; con 2
    # ilegibles se supera el tope y debe abortar.
    split_dir = _crear_split(tmp_path, "test", n_validos=8, indices_corruptos=(3, 7))
    with pytest.raises(SoporteDegradado):
        _cargar(split_dir, lambda x: x.item())
