"""El lector que usa la ruta en vivo: el ultimo item, con los huecos de pasada tapados.

Un SWI_001 diario cubre entre el 46 y el 73 % de las celdas de España (medido
en la ingesta). Lo que no cubre llega como NaN, y un NaN de SWI se rellena al
construir el tensor con 0 en unidades crudas: suelo completamente seco.
"""
import datetime

import numpy as np
import pytest

from src.ingesta import recorte as R

Y = 2_079_000.0 - np.arange(4, dtype=np.float64) * 1000.0
X = 3_000_000.0 + np.arange(5, dtype=np.float64) * 1000.0


def _item(raiz, variable, fecha, valor, huecos=(), fuente="CLMS"):
    campo = np.full((len(Y), len(X)), valor, dtype=np.float32)
    for fil, col in huecos:
        campo[fil, col] = np.nan
    R.escribir_item(raiz, variable, fecha, campo, Y, X, fuente)


def test_un_hueco_de_pasada_se_tapa_con_el_dato_valido_mas_reciente(tmp_path):
    _item(tmp_path, "SWI_001", "2025-06-07", 10.0)
    _item(tmp_path, "SWI_001", "2025-06-09", 20.0, huecos=[(1, 1)])
    _item(tmp_path, "SWI_001", "2025-06-10", 30.0, huecos=[(1, 1), (2, 2)])

    valores, fecha, fuente = R.leer_con_relleno(tmp_path, "SWI_001", "2025-06-10")

    assert fecha == datetime.date(2025, 6, 10) and fuente == "CLMS"
    assert valores[0, 0] == pytest.approx(30.0)      # lo que el dia trae, manda
    assert valores[2, 2] == pytest.approx(20.0)      # tapado con la vispera
    assert valores[1, 1] == pytest.approx(10.0)      # tapado con el de tres dias antes
    assert not np.isnan(valores).any()


def test_no_se_cruzan_mas_de_diez_dias(tmp_path):
    """Un hueco mas largo no es una pasada perdida: es que ahi no hay producto."""
    _item(tmp_path, "LST", "2025-06-01", 290.0)
    _item(tmp_path, "LST", "2025-06-12", 300.0, huecos=[(0, 0)])

    valores, _, _ = R.leer_con_relleno(tmp_path, "LST", "2025-06-12")

    assert np.isnan(valores[0, 0]), "el 1 de junio queda a 11 dias"
    _item(tmp_path, "LST", "2025-06-02", 291.0)
    valores, _, _ = R.leer_con_relleno(tmp_path, "LST", "2025-06-12")
    assert valores[0, 0] == pytest.approx(291.0, abs=0.06), "el 2 de junio queda a 10: entra"


def test_el_relleno_tampoco_usa_nada_posterior(tmp_path):
    _item(tmp_path, "SWI_020", "2025-06-10", 30.0, huecos=[(1, 1)])
    _item(tmp_path, "SWI_020", "2025-06-11", 99.0)

    valores, fecha, _ = R.leer_con_relleno(tmp_path, "SWI_020", "2025-06-10")

    assert fecha == datetime.date(2025, 6, 10)
    assert np.isnan(valores[1, 1])
    assert np.nanmax(valores) == pytest.approx(30.0)


def test_ndvi_y_lai_no_se_rellenan(tmp_path):
    """El cubo tampoco lo hace: a LAI le falta el 15 % dentro de España, y por
    eso su hueco se rellena con la media del canal y no con un dato viejo."""
    for variable in ("NDVI", "LAI"):
        _item(tmp_path, variable, "2025-06-01", 0.5)
        _item(tmp_path, variable, "2025-06-11", 0.6, huecos=[(1, 1)])

        valores, _, _ = R.leer_con_relleno(tmp_path, variable, "2025-06-15")

        assert np.isnan(valores[1, 1])


def test_deja_de_leer_en_cuanto_no_quedan_huecos(tmp_path, monkeypatch):
    for dia in range(1, 11):
        _item(tmp_path, "SWI_001", f"2025-06-{dia:02d}", float(dia))
    leidos = []
    original = R.leer_item

    def espia(raiz, variable, fecha, *args):
        leidos.append(str(fecha))
        return original(raiz, variable, fecha, *args)

    monkeypatch.setattr(R, "leer_item", espia)
    R.leer_con_relleno(tmp_path, "SWI_001", "2025-06-10")

    assert leidos == ["2025-06-10"], "sin huecos no se abre ningun fichero mas"


def test_la_ventana_se_respeta_al_rellenar(tmp_path):
    _item(tmp_path, "SWI_001", "2025-06-09", 20.0)
    _item(tmp_path, "SWI_001", "2025-06-10", 30.0, huecos=[(1, 1)])

    valores, _, _ = R.leer_con_relleno(tmp_path, "SWI_001", "2025-06-10", 1, 3, 1, 4)

    assert valores.shape == (2, 3)
    assert valores[0, 0] == pytest.approx(20.0)


def test_sin_ningun_item_anterior_devuelve_none(tmp_path):
    _item(tmp_path, "SWI_001", "2025-06-10", 30.0)
    assert R.leer_con_relleno(tmp_path, "SWI_001", "2025-06-09") is None
