"""Los huecos de la meteorologia y la vegetacion se rellenan con la media del canal.

El cubo trae NaN en las variables dinamicas fuera de Espanya (~74 % de las celdas
fuera) y tambien dentro (1,1 % el 01-08-2019, disperso). El relleno generico era
0,0 crudo: 0 hPa de presion (~ -30 sigma), 0 K de LST, 0 % de humedad, 0 grados
C en agosto. Medido en la cache de lineas base: el 21-25 % de los parches lleva
celdas a 0 hPa, y mas en positivos (30-41 %) que en negativos (16-17 %), asi que
el modelo podia usar el relleno como pista. Propagacion ya rellena con la media
(spread_effis.relleno_por_canal).

Donde el 0 SI significa algo (proporciones de CORINE, booleanos, calendario) se
mantiene: 0 de bosque en el mar es la verdad. Las estaticas no tienen NaN.
"""
import pytest

from src.features import (IGNITION_CHANNELS, IGNITION_FEATURES, REGISTRY, Kind,
                          channel_names, nan_fill_values)

CONTINUAS_DINAMICAS = [
    "t2m_mean", "t2m_max", "t2m_range", "RH_min", "RH_max",
    "wind_speed_mean", "wind_speed_max",
    "wind_direction_mean_sin", "wind_direction_mean_cos",
    "wind_direction_at_max_speed_sin", "wind_direction_at_max_speed_cos",
    "surface_pressure_mean", "total_precipitation_mean",
    "NDVI", "LAI", "SWI_001", "SWI_020", "FWI", "LST",
]
CERO_CON_SENTIDO = [c for c in IGNITION_CHANNELS
                    if c.startswith("CLC_") or c in ("is_natura2000", "is_holiday",
                                                     "is_weekend")]


def _stats():
    return {c: {"mean": 100.0 + i, "std": 1.0} for i, c in enumerate(IGNITION_CHANNELS)}


def test_las_dinamicas_continuas_se_rellenan_con_su_media():
    st = _stats()
    fill = dict(zip(IGNITION_CHANNELS, nan_fill_values(IGNITION_CHANNELS, st)))
    for c in CONTINUAS_DINAMICAS:
        assert c in IGNITION_CHANNELS, c
        assert fill[c] == st[c]["mean"], f"{c} se rellena con {fill[c]}, no con su media"


def test_donde_el_cero_significa_algo_se_mantiene():
    fill = dict(zip(IGNITION_CHANNELS, nan_fill_values(IGNITION_CHANNELS, _stats())))
    assert CERO_CON_SENTIDO
    for c in CERO_CON_SENTIDO:
        assert fill[c] == 0.0, c


def test_ningun_canal_dinamico_continuo_queda_a_cero():
    """Guarda para variables nuevas: una dinamica continua sin nan_neutral
    volveria a meter 0 crudo en los huecos."""
    for v in IGNITION_FEATURES:
        f = REGISTRY[v]
        if f.kind is Kind.DYNAMIC and f.units != "bool":
            assert f.nan_neutral, f"{v} es dinamica continua y no es nan_neutral"
