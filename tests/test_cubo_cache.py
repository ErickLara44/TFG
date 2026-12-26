"""El cubo por ventanas devuelve lo mismo que leer el .nc, descomprimiendo menos."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.cubo_cache import CuboPorVentanas
from src.firms import abrir_con_etiqueta

DIAS, ALTO, ANCHO, TROZO = 100, 12, 10, 25


@pytest.fixture
def rutas(tmp_path):
    rng = np.random.default_rng(0)
    t = pd.date_range("2012-01-01", periods=DIAS)
    meteo = rng.normal(size=(DIAS, ALTO, ANCHO)).astype(np.float32)
    meteo[3, 2, 2] = np.nan
    ds = xr.Dataset(
        {"t2m_mean": (("time", "y", "x"), meteo),
         "is_holiday": (("time", "y", "x"),
                        rng.integers(0, 2, (DIAS, ALTO, ANCHO)).astype(np.uint8)),
         "elevation_mean": (("y", "x"), rng.normal(size=(ALTO, ANCHO)).astype(np.float32))},
        coords={"time": t, "y": np.arange(ALTO), "x": np.arange(ANCHO)})
    cubo, etiqueta = tmp_path / "cubo.nc", tmp_path / "firms.nc"
    ds.to_netcdf(cubo, encoding={
        "t2m_mean": {"zlib": True, "chunksizes": (TROZO, 5, 4)},
        "is_holiday": {"zlib": True, "chunksizes": (40, 6, 5)}})
    xr.Dataset({"is_fire_firms": (("time", "y", "x"),
                                  rng.integers(0, 2, (DIAS - 10, ALTO, ANCHO)).astype(np.uint8))},
               coords={"time": t[10:], "y": np.arange(ALTO), "x": np.arange(ANCHO)}
               ).to_netcdf(etiqueta)
    return cubo, etiqueta


VARS = ["t2m_mean", "is_holiday", "elevation_mean", "is_fire_firms"]


def _directo(rutas, a, b):
    with abrir_con_etiqueta(*rutas) as ds:
        return ds[VARS].sel(time=slice(a, b)).load()


@pytest.mark.parametrize("trabajadores", [1, 2])
def test_trozos_seguidos_iguales_que_leer_el_nc(rutas, tmp_path, trabajadores):
    cubo = CuboPorVentanas(*rutas, tmp_path / "cache", trabajadores=trabajadores)
    # Seguidos y solapados, cruzando los limites de trozo de las dos variables,
    # y el ultimo se sale del final del cubo.
    for a, b in (("2012-01-11", "2012-01-31"), ("2012-01-20", "2012-02-29"),
                 ("2012-02-20", "2012-03-31"), ("2012-03-25", "2012-04-30")):
        xr.testing.assert_identical(cubo.trozo(VARS, a, b), _directo(rutas, a, b))


def test_un_salto_sin_solape_tambien_es_igual(rutas, tmp_path):
    cubo = CuboPorVentanas(*rutas, tmp_path / "cache")
    for a, b in (("2012-01-11", "2012-01-15"), ("2012-03-20", "2012-03-30"),
                 ("2012-01-12", "2012-01-20")):
        xr.testing.assert_identical(cubo.trozo(VARS, a, b), _directo(rutas, a, b))


def test_no_vuelve_a_descomprimir_lo_que_ya_tiene(rutas, tmp_path):
    cubo = CuboPorVentanas(*rutas, tmp_path / "cache")
    cubo.trozo(VARS, "2012-01-11", "2012-01-15")
    cubo.trozo(VARS, "2012-01-12", "2012-01-20")
    cubo.trozo(VARS, "2012-01-20", "2012-02-05")
    dias = [(ini, fin) for var, ini, fin in cubo.descomprimido if var == "t2m_mean"]
    assert dias == [(10, 25), (25, 50)]


def test_el_disco_solo_guarda_la_ventana_en_uso(rutas, tmp_path):
    cache = tmp_path / "cache"
    cubo = CuboPorVentanas(*rutas, cache)
    cubo.trozo(["t2m_mean"], "2012-01-11", "2012-01-15")
    cubo.trozo(["t2m_mean"], "2012-01-20", "2012-02-05")
    ficheros = list(cache.glob("t2m_mean*"))
    assert len(ficheros) == 1
    assert np.load(ficheros[0], mmap_mode="r").shape[0] == 50 - 19


def test_vacia_la_cache_de_una_corrida_anterior(rutas, tmp_path):
    cache = tmp_path / "cache"
    CuboPorVentanas(*rutas, cache).trozo(["t2m_mean"], "2012-01-11", "2012-01-15")
    CuboPorVentanas(*rutas, cache)
    assert not list(cache.glob("*.npy"))


def test_no_borra_ficheros_ajenos_de_la_carpeta(rutas, tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "mis_datos.npy").write_bytes(b"no es de la cache")
    CuboPorVentanas(*rutas, cache)
    assert (cache / "mis_datos.npy").exists()


def test_avisa_antes_de_llenar_el_disco(rutas, tmp_path, monkeypatch):
    import collections
    Uso = collections.namedtuple("Uso", "total used free")
    monkeypatch.setattr("src.cubo_cache.shutil.disk_usage", lambda _: Uso(1000, 990, 10))
    cubo = CuboPorVentanas(*rutas, tmp_path / "cache")
    with pytest.raises(RuntimeError, match="GB libres"):
        cubo.trozo(["t2m_mean"], "2012-01-11", "2012-01-15")
    assert not list((tmp_path / "cache").glob("*.npy"))


def test_las_estaticas_se_comparten_entre_meses_y_no_se_pueden_pisar(rutas, tmp_path):
    cubo = CuboPorVentanas(*rutas, tmp_path / "cache")
    a, b = (cubo.trozo(VARS, *f)["elevation_mean"].values
            for f in (("2012-01-11", "2012-01-15"), ("2012-01-12", "2012-01-20")))
    assert np.shares_memory(a, b)
    with pytest.raises(ValueError, match="read-only"):
        a[0, 0] = 1.0
