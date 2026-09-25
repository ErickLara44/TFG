"""La descarga de ERA5-Land: reanudable, y ruidosa cuando se le pide lo imposible.

Defecto que fija: `download_firms.py` ya aprendio que truncar en silencio es la
peor forma de fallar (un fichero corto que parece completo). Aqui se exige lo
mismo: pedir un mes que la fuente no cubre lanza excepcion con el rango real.
"""
import datetime
from pathlib import Path

import pytest

from src.ingesta.era5 import (
    COLECCION_DIARIA, RECUADRO_IBERIA, cobertura_disponible, descargar_mes,
    peticion_diaria, peticion_horaria,
)


ULTIMO_DIA = datetime.date(2026, 9, 19)  # verificado contra el catalogo el 2026-09-25


class ClienteFalso:
    """cdsapi.Client de mentira: registra lo que se le pide y escribe un fichero.

    Expone SOLO lo que expone un cdsapi.Client real, que es `retrieve`. La
    cobertura de la fuente se pasa aparte, porque un doble de test no puede
    obligar al codigo de produccion a leer un atributo que el cliente real no
    tiene.
    """

    def __init__(self):
        self.peticiones = []

    def retrieve(self, coleccion, peticion, destino):
        self.peticiones.append((coleccion, peticion, destino))
        Path(destino).write_bytes(b"netcdf-de-mentira")


def test_la_peticion_diaria_pide_el_recuadro_de_iberia():
    p = peticion_diaria(2025, 7)
    assert p["area"] == RECUADRO_IBERIA


def test_la_peticion_diaria_cubre_el_mes_entero():
    p = peticion_diaria(2025, 2)
    assert p["year"] == "2025"
    assert p["month"] == "02"
    assert "28" in p["day"]
    assert "31" not in p["day"]


def test_la_peticion_horaria_pide_las_componentes_de_viento_y_el_rocio():
    """Sin u/v no hay direccion, y sin d2m no hay humedad relativa."""
    variables = peticion_horaria(2025, 7)["variable"]
    assert "10m_u_component_of_wind" in variables
    assert "10m_v_component_of_wind" in variables
    assert "2m_dewpoint_temperature" in variables


def test_pedir_un_mes_fuera_de_cobertura_lanza_excepcion_con_el_rango_real():
    with pytest.raises(ValueError, match="2026-09-19"):
        descargar_mes(2026, 10, Path("/tmp/no-se-usa"), ClienteFalso(), ULTIMO_DIA)


def test_descargar_un_mes_ya_existente_no_vuelve_a_pedirlo(tmp_path):
    """La reanudacion es el requisito, no un extra: el disco externo se desmonta."""
    cliente = ClienteFalso()
    destino = tmp_path / "era5"
    primero = descargar_mes(2025, 7, destino, cliente, ULTIMO_DIA)
    peticiones_tras_el_primero = len(cliente.peticiones)

    segundo = descargar_mes(2025, 7, destino, cliente, ULTIMO_DIA)

    assert primero == segundo
    assert len(cliente.peticiones) == peticiones_tras_el_primero


def test_cobertura_disponible_sale_del_catalogo_no_de_una_constante():
    """Se pregunta al catalogo. Cablear la fecha caduca en cuanto avanza la fuente."""
    def consultar_falso(coleccion):
        assert coleccion  # se consulta la coleccion que se le pide
        return ["1950-01-01T00:00:00+00:00", "2026-09-19T00:00:00+00:00"]

    inicio, fin = cobertura_disponible(COLECCION_DIARIA, consultar=consultar_falso)

    assert inicio == datetime.date(1950, 1, 1)
    assert fin == datetime.date(2026, 9, 19)
