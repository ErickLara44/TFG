"""NDVI y LAI se leen con RETARDO_VEGETACION dias de retraso (03-12).

El cubo asigna cada compuesto decenal de Copernicus a dias anteriores a las
imagenes que contiene: en los grandes incendios, a la vispera ya aparece un
tercio de la caida que deja el fuego (outputs/fuga_composites_vegetacion.json).
El resto de dinamicas siguen terminando en t0.
"""
import numpy as np
import pytest

from src.data.data_ignition_improved import IgnitionDataset
from src.features import RETARDO_VEGETACION, channel_names, retardo_dias


def test_solo_la_vegetacion_va_retrasada():
    assert retardo_dias("NDVI") == retardo_dias("LAI") == RETARDO_VEGETACION > 0
    assert retardo_dias("LST") == retardo_dias("FWI") == retardo_dias("t2m_mean") == 0
    assert retardo_dias("NDVI", 0) == 0


def _con_dia(ds):
    """NDVI = LAI = t2m_mean = indice del dia en todo el mapa."""
    dia = np.arange(ds.sizes["time"], dtype=np.float32)[:, None, None]
    plano = np.broadcast_to(dia, (ds.sizes["time"], ds.sizes["y"], ds.sizes["x"])).copy()
    for v in ("NDVI", "LAI", "t2m_mean"):
        ds[v] = (("time", "y", "x"), plano / 100.0)    # dentro del rango de NDVI
    return ds


def _dias_leidos(ds, t0, **kw):
    d = IgnitionDataset(ds, [{"time_index": i, "split": "train"} for i in range(30, 33)],
                        spatial_mask=ds["is_spain"].values > 0.5, samples_per_epoch=0, **kw)
    d.samples = [{"time_index": t0, "y": 40, "x": 40, "label": 0.0}]
    x, _ = d[0]
    c = channel_names(d.feature_vars)
    return {v: [round(float(x[k, c.index(v), 32, 32]) * 100) for k in range(3)]
            for v in ("NDVI", "LAI", "t2m_mean")}


def test_ignicion_lee_la_vegetacion_de_hace_retardo_dias(synthetic_datacube):
    leidos = _dias_leidos(_con_dia(synthetic_datacube), t0=32)
    r = RETARDO_VEGETACION
    assert leidos["t2m_mean"] == [30, 31, 32]
    assert leidos["NDVI"] == leidos["LAI"] == [30 - r, 31 - r, 32 - r]


def test_antes_del_principio_del_cubo_se_repite_el_primer_dia(synthetic_datacube):
    leidos = _dias_leidos(_con_dia(synthetic_datacube), t0=RETARDO_VEGETACION + 1)
    assert leidos["NDVI"] == [0, 0, 1]


def test_el_margen_de_precompute_cubre_el_retardo():
    """precompute_data.py trocea por meses, y el dia 0 de un trozo no es el
    principio del cubo: con 5 dias de margen, los primeros dias de cada mes
    habrian leido NDVI de hace 5 dias en vez de 20, sin avisar."""
    from scripts.precompute_data import BUFFER_DIAS
    assert BUFFER_DIAS >= 3 - 1 + RETARDO_VEGETACION


def test_sin_retardo_es_lo_de_antes(synthetic_datacube):
    leidos = _dias_leidos(_con_dia(synthetic_datacube), t0=32, retardo_vegetacion=0)
    assert leidos["NDVI"] == leidos["t2m_mean"] == [30, 31, 32]


def test_propagacion_lee_la_vegetacion_con_el_mismo_retardo(synthetic_datacube):
    from src.data.spread_effis import leer_ventana
    ds = _con_dia(synthetic_datacube)
    r = RETARDO_VEGETACION
    ndvi = leer_ventana(ds, "NDVI", t0=32, contexto=3, y1=0, y2=2, x1=0, x2=2)
    t2m = leer_ventana(ds, "t2m_mean", t0=32, contexto=3, y1=0, y2=2, x1=0, x2=2)
    assert np.round(ndvi[:, 0, 0] * 100).tolist() == [30 - r, 31 - r, 32 - r]
    assert np.round(t2m[:, 0, 0] * 100).tolist() == [30, 31, 32]
    with pytest.raises(ValueError, match="no cabe"):
        leer_ventana(ds, "NDVI", t0=r, contexto=3, y1=0, y2=2, x1=0, x2=2)


def test_propagacion_usa_la_regla_de_clc_de_ignicion(synthetic_datacube):
    import pandas as pd
    from src.data.spread_effis import _clc_del_anyo
    ds = synthetic_datacube
    for inicio, esperado in (("2013-06-01", "CLC_2006"), ("2016-06-01", "CLC_2012"),
                             ("2019-06-01", "CLC_2018")):
        ds = ds.assign_coords(time=pd.date_range(inicio, periods=ds.sizes["time"], freq="D"))
        assert _clc_del_anyo(ds, 5, "CLC_current_forest_proportion") == \
            f"{esperado}_forest_proportion"
