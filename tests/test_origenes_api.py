"""Desde que direcciones acepta la API a la web.

El puerto 3000 no siempre esta libre (otro proyecto de Next lo ocupa), y con
la web en otro puerto el navegador bloqueaba las respuestas: la web decia «la
API no responde» con la API viva. Los origenes se pueden dar por entorno.
"""
from src.api.main import ORIGENES_POR_DEFECTO, origenes_permitidos


def test_sin_variable_son_los_dos_nombres_del_puerto_3000():
    assert origenes_permitidos(None) == ORIGENES_POR_DEFECTO
    assert ORIGENES_POR_DEFECTO == ["http://localhost:3000", "http://127.0.0.1:3000"]


def test_una_variable_vacia_no_deja_la_api_sin_origenes():
    assert origenes_permitidos("") == ORIGENES_POR_DEFECTO
    assert origenes_permitidos(" , ") == ORIGENES_POR_DEFECTO


def test_la_variable_lista_origenes_separados_por_comas():
    assert origenes_permitidos("http://localhost:3100, http://127.0.0.1:3100") == [
        "http://localhost:3100", "http://127.0.0.1:3100"]


def test_una_barra_final_no_cuenta():
    # El navegador manda el origen sin barra; con ella no casaria nunca.
    assert origenes_permitidos("http://localhost:3100/") == ["http://localhost:3100"]
