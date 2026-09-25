"""NDVI, LAI, SWI y LST: lo decadal se vuelve diario, y lo horario se promedia.

El metodo de relleno NO se dedujo del notebook del autor sino MEDIDO contra el
cubo: la serie de NDVI en un pixel interior durante junio de 2023 es escalonada,
con saltos el 06-07, 06-17, 06-27 y 07-07 -- exactamente los puntos medios entre
las decadas del 06-01, 06-11, 06-21 y 07-01. Es vecino mas proximo, no lineal.
Si alguien lo "mejora" a lineal, este test se cae.
"""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.features import REGISTRY
from src.ingesta.clms import (
    decadal_a_diario, escribir_tal_cual, media_diaria_desde_horaria,
)


def _decadal():
    fechas = pd.to_datetime(["2023-06-01", "2023-06-11", "2023-06-21", "2023-07-01"])
    return xr.DataArray([0.42125, 0.43526, 0.37072, 0.43878],
                        coords={"time": fechas}, dims="time")


def test_lo_decadal_se_vuelve_diario_con_escalon_no_con_rampa():
    dias = pd.date_range("2023-06-01", "2023-06-30", freq="D")
    diario = decadal_a_diario(_decadal(), dias)

    # Antes del punto medio se conserva el valor de la decada anterior.
    assert float(diario.sel(time="2023-06-06")) == pytest.approx(0.42125)
    # Y a partir del punto medio salta al de la siguiente.
    assert float(diario.sel(time="2023-06-07")) == pytest.approx(0.43526)


def test_el_salto_cae_donde_lo_hace_el_cubo_real():
    dias = pd.date_range("2023-06-01", "2023-07-10", freq="D")
    diario = decadal_a_diario(_decadal(), dias)
    for dia, esperado in [("2023-06-16", 0.43526), ("2023-06-17", 0.37072),
                          ("2023-06-26", 0.37072), ("2023-06-27", 0.43878)]:
        assert float(diario.sel(time=dia)) == pytest.approx(esperado), dia


def test_no_quedan_huecos_tras_la_expansion():
    dias = pd.date_range("2023-06-01", "2023-07-10", freq="D")
    diario = decadal_a_diario(_decadal(), dias)
    assert not np.isnan(diario.values).any()


def test_la_media_diaria_promedia_las_24_horas():
    horas = pd.date_range("2025-07-01", periods=48, freq="h")
    valores = np.concatenate([np.full(24, 300.0), np.full(24, 310.0)])
    da = xr.DataArray(valores, coords={"time": horas}, dims="time")

    diaria = media_diaria_desde_horaria(da)

    assert len(diaria.time) == 2
    assert float(diaria.isel(time=0)) == pytest.approx(300.0)
    assert float(diaria.isel(time=1)) == pytest.approx(310.0)


def test_la_ingesta_escribe_lst_cruda_sin_recortar_el_relleno():
    """El recorte de clip_fill NO es cosa de la ingesta.

    `src/features.py:217` ya recorta dentro de apply_transform, es decir AL LEER.
    Eso significa que el cubo original CONTIENE los valores de relleno fuera de
    rango. Si la ingesta los recortara al escribir, el fichero nuevo dejaria de
    parecerse al viejo justo en las celdas con hueco de sensor, y la puerta
    marcaria una diferencia que no existe en la fuente.

    Ademas seria una segunda implementacion de la misma decision, que es
    exactamente lo que src/features.py y src/grid.py existen para evitar.
    """
    f = REGISTRY["LST"]
    crudo = np.array([f.vmin - 500.0, 290.0, f.vmax + 500.0])
    assert np.array_equal(escribir_tal_cual(crudo), crudo)


def test_apply_transform_es_quien_recorta_al_leer():
    """La otra mitad del contrato: el recorte ocurre, pero aguas abajo."""
    from src.features import apply_transform
    f = REGISTRY["LST"]
    leido = apply_transform("LST", np.array([f.vmin - 500.0, 290.0, f.vmax + 500.0]))
    assert leido[0] == pytest.approx(f.vmin)
    assert leido[2] == pytest.approx(f.vmax)
