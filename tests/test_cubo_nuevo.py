"""Etiqueta de dias nuevos, montaje del cubo y copia de los meses."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import construir_cubo as C
import ensamblar_cubo_nuevo as M
import etiqueta_firms_nueva as E
from src.firms import quitar_sitios_fijos, sitios_fijos
from src.ingesta.cubo import VARIABLES_DINAMICAS

NY, NX = 30, 40


def _estaticas():
    return xr.Dataset({"is_spain": (("y", "x"), np.ones((NY, NX), np.float32)),
                       "elevation_mean": (("y", "x"), np.ones((NY, NX), np.float32))},
                      coords={"y": 2100000.0 - 1000.0 * np.arange(NY),
                              "x": 3200000.0 + 1000.0 * np.arange(NX)})


def _detecciones(celdas):
    """[(fecha, fil, col)] -> tabla con el centro de cada celda en lat/lon."""
    from pyproj import Transformer
    est = _estaticas()
    f = np.array([c[1] for c in celdas]); k = np.array([c[2] for c in celdas])
    lon, lat = Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True).transform(
        est.x.values[k] + 500, est.y.values[f] - 500)
    return pd.DataFrame({"latitude": lat, "longitude": lon,
                         "acq_date": pd.to_datetime([c[0] for c in celdas])})


def test_un_fuego_que_empieza_la_vispera_conserva_su_vecino():
    df = _detecciones([("2025-07-31", 5, 5), ("2025-08-01", 5, 6),      # grupo que cruza el borde
                       ("2025-08-02", 20, 20)])                          # deteccion suelta
    lab = E.etiquetar(df, _estaticas(), "2025-08-01", "2025-08-03", fijos=set())
    assert lab.shape == (3, NY, NX)
    assert np.argwhere(lab.values).tolist() == [[0, 5, 6]]


def test_los_sitios_fijos_salen_de_su_periodo_y_se_aplican_a_otro():
    viejo = pd.DataFrame({"acq_date": pd.to_datetime([f"{a}-05-01" for a in range(2012, 2020)] + ["2012-05-01"]),
                          "fil": [3] * 8 + [9], "col": [4] * 8 + [9]})
    fijos = sitios_fijos(viejo)
    assert fijos == {300004}
    nuevo = pd.DataFrame({"acq_date": pd.to_datetime(["2025-08-01"] * 2), "fil": [3, 9], "col": [4, 9]})
    assert len(quitar_sitios_fijos(nuevo, verbose=False)) == 2            # con un anyo no se detecta
    assert quitar_sitios_fijos(nuevo, verbose=False, fijos=fijos)["fil"].tolist() == [9]


def test_acuerdo():
    a = np.array([1, 1, 0, 0]); b = np.array([1, 0, 1, 0])
    assert E.acuerdo(a, b) == (1 / 3, 2, 2)
    assert E.acuerdo(b * 0, b * 0)[0] == 1.0


def _mes(directorio, nombre, dias, x0=0.0):
    est = _estaticas()
    dias = pd.DatetimeIndex(dias)
    valores = np.broadcast_to(np.arange(len(dias), dtype=np.float32)[:, None, None], (len(dias), NY, NX))
    xr.Dataset({v: (("time", "y", "x"), valores.astype("uint8" if v == "is_holiday" else "float32"))
                for v in VARIABLES_DINAMICAS},
               coords={"time": dias, "y": est.y.values, "x": est.x.values + x0}
               ).to_netcdf(directorio / nombre)


def test_montar_dos_meses_con_el_ultimo_a_medias(tmp_path):
    _mes(tmp_path, "cubo_202507.nc", pd.date_range("2025-07-01", "2025-07-31"))
    _mes(tmp_path, "cubo_202508_hasta10.nc", pd.date_range("2025-08-01", "2025-08-10"))
    _estaticas().to_netcdf(tmp_path / "est.nc")
    rutas = M.ficheros_de(tmp_path, "2025-07", "2025-08")
    dias = M.ensamblar(rutas, tmp_path / "est.nc", tmp_path / "cubo.nc")
    assert len(dias) == 41
    with xr.open_dataset(tmp_path / "cubo.nc") as ds:
        assert set(VARIABLES_DINAMICAS) | {"is_spain", "elevation_mean"} == set(ds.data_vars)
        assert ds["FWI"].dtype == np.float32 and ds["is_holiday"].dtype == np.uint8
        assert ds["FWI"].sel(time="2025-08-03").values.mean() == 2.0
        assert ds["is_spain"].dims == ("y", "x")


def test_un_mes_que_falta_o_desplazado_no_se_monta(tmp_path):
    _mes(tmp_path, "cubo_202507_hasta10.nc", pd.date_range("2025-07-01", "2025-07-10"))
    _mes(tmp_path, "cubo_202508.nc", pd.date_range("2025-08-01", "2025-08-31"), x0=1000.0)
    _estaticas().to_netcdf(tmp_path / "est.nc")
    with pytest.raises(SystemExit, match="2025-07"):       # a medias y no es el ultimo
        M.ficheros_de(tmp_path, "2025-07", "2025-08")
    with pytest.raises(SystemExit, match="eje x"):
        M.ensamblar(M.ficheros_de(tmp_path, "2025-08", "2025-08"), tmp_path / "est.nc", tmp_path / "c.nc")
    assert not (tmp_path / "c.nc").exists()


def test_la_copia_no_deja_parciales(tmp_path):
    (tmp_path / "a.nc").write_bytes(b"123")
    r = C.copiar_atomico(tmp_path / "a.nc", tmp_path / "drive")
    assert r.read_bytes() == b"123" and [p.name for p in r.parent.iterdir()] == ["a.nc"]
