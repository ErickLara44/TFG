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
    dias = pd.date_range("2023-06-01", "2023-07-01", freq="D")
    diario = decadal_a_diario(_decadal(), dias)
    for dia, esperado in [("2023-06-16", 0.43526), ("2023-06-17", 0.37072),
                          ("2023-06-26", 0.37072), ("2023-06-27", 0.43878)]:
        assert float(diario.sel(time=dia)) == pytest.approx(esperado), dia


def test_no_quedan_huecos_tras_la_expansion():
    """La serie decadal abarca (bracket) el mes pedido: un dekad antes (el
    05-21) y uno despues (el 07-01), tal como los proveera la futura
    proveer_mes. Sin ese margen no deberia poder llamarse a la funcion."""
    fechas = pd.to_datetime([
        "2023-05-21", "2023-06-01", "2023-06-11", "2023-06-21", "2023-07-01",
    ])
    decadal = xr.DataArray(
        [0.40000, 0.42125, 0.43526, 0.37072, 0.43878],
        coords={"time": fechas}, dims="time",
    )
    dias = pd.date_range("2023-06-01", "2023-06-30", freq="D")
    diario = decadal_a_diario(decadal, dias)
    assert not np.isnan(diario.values).any()


def test_decadal_a_diario_no_extrapola_por_delante():
    """Defecto Importante: el relleno unilateral dejaba dias antes de la
    primera decada en NaN sin que ningun test lo notara. El nuevo contrato no
    extrapola: si el rango pedido empieza antes de la primera decada, debe
    fallar en vez de inventar un valor."""
    dias = pd.date_range("2023-05-25", "2023-06-15", freq="D")
    with pytest.raises(ValueError, match="antes"):
        decadal_a_diario(_decadal(), dias)


def test_decadal_a_diario_no_extrapola_por_detras():
    """La otra mitad del mismo contrato: si el rango pedido termina despues
    de la ultima decada, tambien debe fallar en vez de arrastrar el ultimo
    valor conocido hacia adelante."""
    dias = pd.date_range("2023-06-20", "2023-07-10", freq="D")
    with pytest.raises(ValueError, match="despues"):
        decadal_a_diario(_decadal(), dias)


def test_decadal_a_diario_funciona_sobre_toda_la_rejilla_no_solo_un_pixel():
    """Defecto Critico: `.to_pandas()` revienta con ValueError en cuanto la
    entrada tiene dimensiones espaciales ("Cannot convert arrays with 3
    dimensions into pandas objects"). NDVI y LAI se expanden sobre la rejilla
    920x1188 entera, no pixel a pixel, asi que este es el caso real, no un
    caso limite."""
    fechas = pd.to_datetime([
        "2023-05-21", "2023-06-01", "2023-06-11", "2023-06-21", "2023-07-01",
    ])
    y = np.arange(3)
    x = np.arange(4)
    rng = np.random.default_rng(0)
    valores = rng.random((len(fechas), len(y), len(x)))
    decadal = xr.DataArray(
        valores, coords={"time": fechas, "y": y, "x": x}, dims=("time", "y", "x"),
    )
    dias = pd.date_range("2023-06-01", "2023-06-30", freq="D")

    diario = decadal_a_diario(decadal, dias)

    assert diario.dims == ("time", "y", "x")
    assert diario.shape == (len(dias), len(y), len(x))
    assert not np.isnan(diario.values).any()


def test_la_media_diaria_promedia_las_24_horas():
    """Defecto Importante: con dos bloques de 24 horas completos y sin NaN,
    el test original pasaba igual con skipna=True o skipna=False, sin fijar
    el contrato que dice pinnear ("una hora ausente no anula el dia"). Aqui
    el segundo dia tiene 3 horas en NaN: solo con skipna=True la media del
    segundo dia sigue siendo 310.0."""
    horas = pd.date_range("2025-07-01", periods=48, freq="h")
    valores_dia2 = np.full(24, 310.0)
    valores_dia2[:3] = np.nan
    valores = np.concatenate([np.full(24, 300.0), valores_dia2])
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


def test_un_dia_con_dos_horas_validas_no_finge_una_media_diaria():
    """Minor M10: una "media diaria" de un solo paso es indistinguible de una
    de 24.

    `skipna=True` es el comportamiento que hace falta -- una pasada de satelite
    perdida no puede anular el dia entero -- pero sin un minimo de horas
    validas produce un numero con la misma pinta que los demas y una varianza
    completamente distinta. El dia con 2 horas de 24 sale NaN, que aguas abajo
    es un hueco declarado, no un valor inventado.
    """
    horas = pd.date_range("2025-07-01", periods=48, freq="h")
    dia1 = np.full(24, 300.0)
    dia2 = np.full(24, np.nan)
    dia2[:2] = 310.0                      # 2 de 24 = 0,083 < 0,25
    da = xr.DataArray(np.concatenate([dia1, dia2]),
                      coords={"time": horas}, dims="time")

    diaria = media_diaria_desde_horaria(da)

    assert float(diaria.isel(time=0)) == pytest.approx(300.0)
    assert np.isnan(float(diaria.isel(time=1)))


def test_un_dia_al_que_le_faltan_los_pasos_enteros_tampoco_cuela():
    """El otro modo del mismo defecto: las horas no llegan en NaN, no llegan.

    Por eso el denominador son las 24 horas del dia y no los pasos presentes
    en el fichero: contando solo los presentes, un dia con dos pasos y los dos
    validos daria fraccion 1,0 y pasaria.
    """
    horas = pd.to_datetime(["2025-07-01T03:00", "2025-07-01T04:00",
                            "2025-07-02T00:00"])
    da = xr.DataArray([300.0, 302.0, 280.0], coords={"time": horas}, dims="time")

    diaria = media_diaria_desde_horaria(da)

    assert np.isnan(float(diaria.isel(time=0)))
    assert np.isnan(float(diaria.isel(time=1)))


def test_la_media_diaria_sigue_aceptando_un_dia_casi_completo():
    """El umbral no puede cargarse el caso que motiva skipna=True."""
    horas = pd.date_range("2025-07-01", periods=24, freq="h")
    valores = np.full(24, 305.0)
    valores[:8] = np.nan                  # 16 de 24 = 0,67
    da = xr.DataArray(valores, coords={"time": horas}, dims="time")

    diaria = media_diaria_desde_horaria(da)

    assert float(diaria.isel(time=0)) == pytest.approx(305.0)
