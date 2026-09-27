"""is_holiday, reproducido tal cual lo construyo el autor del cubo.

Su notebook 3.1-Datacube-creation.ipynb hace dos cosas, en este orden:
  1. sabados y domingos a 1 en TODA la rejilla;
  2. los festivos de cada comunidad, con holidays.Spain(subdiv=...), a 1 solo
     en las celdas de esa comunidad.

Ojo con la 1: significa que is_holiday YA INCLUYE los fines de semana, asi que
solapa con is_weekend. Es asi en el cubo y se replica, no se "arregla".
"""
import numpy as np
import pandas as pd

from src.ingesta.calendario import CODIGO_A_SUBDIV, construir_is_holiday


def _comunidades():
    """Rejilla 2x2: fila 0 es Galicia (12), fila 1 es Madrid (13)."""
    return np.array([[12, 12], [13, 13]], dtype=np.int16)


def test_el_sabado_es_festivo_en_toda_la_rejilla():
    dias = pd.to_datetime(["2025-07-05"])  # sabado
    salida = construir_is_holiday(dias, _comunidades())
    assert salida.shape == (1, 2, 2)
    assert salida.min() == 1


def test_un_miercoles_normal_no_es_festivo_en_ningun_sitio():
    dias = pd.to_datetime(["2025-07-09"])  # miercoles
    salida = construir_is_holiday(dias, _comunidades())
    assert salida.max() == 0


def test_un_festivo_nacional_marca_las_dos_comunidades():
    dias = pd.to_datetime(["2025-08-15"])  # Asuncion, nacional, viernes
    salida = construir_is_holiday(dias, _comunidades())
    assert salida[0].min() == 1


def test_un_festivo_autonomico_solo_marca_su_comunidad():
    """Un festivo que solo existe en Galicia marca Galicia y NO marca Madrid.

    La fecha NO se escribe a mano: se le pregunta al propio paquete `holidays`
    cual es, porque una fecha cableada de memoria caduca o es simplemente falsa,
    y un test que se apoya en ella comprueba la memoria de quien lo escribio en
    vez del codigo.

    Este test sustituye a uno anterior que terminaba en
    `galicia.shape == madrid.shape`, que es cierto siempre y por tanto no
    comprobaba nada. Detectado en el escaneo previo a la ejecucion.
    """
    import holidays

    solo_galicia = (set(holidays.Spain(years=[2026], subdiv="GA").keys())
                    - set(holidays.Spain(years=[2026], subdiv="MD").keys()))
    entre_semana = sorted(f for f in solo_galicia if f.weekday() < 5)
    assert entre_semana, "no hay ningun festivo gallego entre semana que no sea de Madrid"

    dias = pd.to_datetime([entre_semana[0]])
    salida = construir_is_holiday(dias, _comunidades())

    assert salida[0, 0, :].min() == 1, "Galicia deberia estar marcada"
    assert salida[0, 1, :].max() == 0, "Madrid no deberia estar marcada"


def test_la_salida_es_uint8_como_en_el_cubo():
    dias = pd.to_datetime(["2025-07-09"])
    assert construir_is_holiday(dias, _comunidades()).dtype == np.uint8


def test_el_mapa_de_codigos_cubre_las_19_entidades():
    assert len(CODIGO_A_SUBDIV) == 19
    assert CODIGO_A_SUBDIV[12] == "GA"
    assert CODIGO_A_SUBDIV[13] == "MD"
