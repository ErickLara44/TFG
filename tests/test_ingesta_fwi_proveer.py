"""`proveer_mes` del FWI: un fichero, una variable, a la rejilla del cubo."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

LAT = np.array([43.75, 43.5, 43.25])
LON = np.array([-10.75, -10.5, -10.25])


@pytest.fixture
def estaticas():
    return xr.Dataset(coords={
        "y": np.array([2_492_195.9911, 2_491_195.9911]),
        "x": np.array([2_674_734.3466, 2_675_734.3466, 2_676_734.3466])})


def _fichero_fwi(tmp_path, dias, nombre_tiempo="valid_time", nombre_var="fwinx"):
    forma = (len(dias), len(LAT), len(LON))
    ds = xr.Dataset(
        {nombre_var: ((nombre_tiempo, "latitude", "longitude"),
                      np.linspace(0, 50, int(np.prod(forma))).reshape(forma))},
        coords={nombre_tiempo: dias, "latitude": LAT, "longitude": LON})
    tmp_path.mkdir(parents=True, exist_ok=True)
    ruta = tmp_path / "fwi_202402.nc"
    ds.to_netcdf(ruta)
    return ruta


def test_proveer_mes_del_fwi_da_un_dia_por_dia_del_mes(tmp_path, estaticas):
    """Lo unico que puede salir mal en silencio aqui es el eje temporal: el
    NetCDF del EWDS lo llama `valid_time` en unas versiones y `time` en otras,
    y seleccionar por el nombre equivocado devuelve un mes corto -- que
    `ensamblar_mes` detecta, pero nombrando al FWI como fuente corta sin poder
    decir por que.
    """
    from src.ingesta.fwi_ewds import proveer_mes

    dias = pd.date_range("2024-02-01", periods=29, freq="D")
    salida = proveer_mes(2024, 2, estaticas, _fichero=_fichero_fwi(tmp_path, dias),
                         _dias=dias)

    assert set(salida) == {"FWI"}
    assert salida["FWI"].dims == ("time", "y", "x")
    assert len(salida["FWI"].time) == 29, "2024 es bisiesto"
    assert salida["FWI"].shape == (29, 2, 3)


def test_el_eje_temporal_se_busca_por_los_dos_nombres(tmp_path, estaticas):
    """`time` y `valid_time` son las dos formas que usa el EWDS."""
    from src.ingesta.fwi_ewds import proveer_mes

    dias = pd.date_range("2024-02-01", periods=3, freq="D")
    for nombre in ("valid_time", "time"):
        ruta = _fichero_fwi(tmp_path / nombre, dias, nombre_tiempo=nombre)
        salida = proveer_mes(2024, 2, estaticas, _fichero=ruta, _dias=dias)
        assert len(salida["FWI"].time) == 3, nombre


def test_si_no_hay_eje_temporal_reconocible_se_dice_cuales_hay(tmp_path, estaticas):
    """Adivinar el eje temporal en silencio devolveria un mes con otra forma."""
    from src.ingesta.fwi_ewds import proveer_mes

    dias = pd.date_range("2024-02-01", periods=3, freq="D")
    ruta = _fichero_fwi(tmp_path, dias, nombre_tiempo="fecha_rara")

    with pytest.raises(KeyError) as excinfo:
        proveer_mes(2024, 2, estaticas, _fichero=ruta, _dias=dias)

    assert "fecha_rara" in str(excinfo.value), "tiene que enumerar lo que si hay"
