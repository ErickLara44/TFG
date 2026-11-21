import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _sin_disco_externo():
    """Sin el disco externo, la bateria se importa y salta lo que necesita datos.

    `.env` apunta IBERFIRE_PROCESSED_DIR y DATACUBE_PATH al disco externo, que se
    desmonta a menudo. src.paths resuelve el directorio al importar src.train y
    los datasets, asi que con el disco fuera 15 modulos ni se importaban. Si el
    volumen no esta, se apuntan a una carpeta temporal vacia y a un cubo que no
    existe: los tests de datos reales se saltan solos (miran si existe). Con el
    disco montado no se toca nada. Va antes de cualquier import de src.
    """
    import tempfile
    try:
        from dotenv import dotenv_values, find_dotenv
        # Como lo busca src.config (`load_dotenv()` sin ruta): subiendo desde
        # aqui. En un worktree de .claude/worktrees/ no hay `.env` propio y el
        # que se carga es el de la raiz del repo, varios niveles mas arriba;
        # mirando solo PROJECT_ROOT no se veia y la bateria seguia sin importarse.
        env = {**dotenv_values(find_dotenv() or PROJECT_ROOT / ".env"), **os.environ}
    except ImportError:
        env = dict(os.environ)
    procesado = env.get("IBERFIRE_PROCESSED_DIR")
    if procesado and not Path(procesado).parent.exists():
        os.environ["IBERFIRE_PROCESSED_DIR"] = tempfile.mkdtemp(prefix="iberfire_sin_disco_")
    cubo = env.get("DATACUBE_PATH")
    if cubo and not Path(cubo).exists():
        os.environ["DATACUBE_PATH"] = str(Path(tempfile.gettempdir()) / "iberfire_sin_disco.nc")


_sin_disco_externo()

N_TIME, N_Y, N_X = 40, 80, 80

STATIC_VARS = [
    "elevation_mean", "slope_mean",
    "CLC_2018_forest_proportion", "CLC_2018_scrub_proportion",
    "CLC_2018_agricultural_proportion", "CLC_2018_urban_fabric_proportion",
    "CLC_2018_artificial_proportion", "CLC_2018_industrial_proportion",
    "CLC_2018_mine_proportion",
    "CLC_2006_forest_proportion", "CLC_2006_scrub_proportion",
    "CLC_2006_agricultural_proportion", "CLC_2006_urban_fabric_proportion",
    "CLC_2006_waterbody_proportion",
    "CLC_2012_forest_proportion", "CLC_2012_scrub_proportion",
    "CLC_2012_agricultural_proportion", "CLC_2012_urban_fabric_proportion",
    "CLC_2012_waterbody_proportion",
    "CLC_2018_waterbody_proportion",
    "dist_to_roads_mean", "dist_to_railways_mean", "dist_to_waterways_mean",
    "popdens_2018", "popdens_2020", "is_waterbody", "is_natura2000",
    "is_spain", "is_sea", "AutonomousCommunities",
    # Los NUEVE del datacubo real. Tenia solo 4/5/6, los que usaba
    # SPREAD_FEATURES: al entrar los ocho sectores y NODATA, el cubo
    # sintetico se quedaba corto y fallaban validate_datacube y
    # SpreadDataset, que comprueban que la lista de rasgos existe.
    "aspect_1", "aspect_2", "aspect_3", "aspect_4", "aspect_5",
    "aspect_6", "aspect_7", "aspect_8", "aspect_NODATA",
]

DYNAMIC_VARS = [
    "t2m_mean", "t2m_max", "t2m_range",
    "RH_min", "RH_max", "RH_range",
    "wind_speed_mean", "wind_speed_max",
    "wind_direction_mean", "wind_direction_at_max_speed",
    "surface_pressure_mean", "surface_pressure_range",
    "total_precipitation_mean",
    "NDVI", "FAPAR", "LAI",
    "SWI_001", "SWI_005", "SWI_010", "SWI_020",
    "FWI", "LST", "is_holiday", "is_fire_firms", "is_near_fire",
]

# Rangos plausibles para que el datacubo sintético pase validate_datacube.
_RANGES = {
    "elevation_mean": (0.0, 3000.0), "slope_mean": (0.0, 44.0),
    "dist_to_roads_mean": (0.01, 50.0), "dist_to_railways_mean": (0.0, 50.0),
    "dist_to_waterways_mean": (0.01, 50.0),
    "popdens_2018": (0.0, 5000.0), "popdens_2020": (0.0, 5000.0),
    "t2m_mean": (-5.0, 40.0), "t2m_max": (0.0, 48.0), # t2m_range llega del datacubo desplazada -273.15 (ver src/features.py). [R12]
    "t2m_range": (-272.5, -252.0),
    "RH_min": (5.0, 100.0), "RH_max": (20.0, 100.0), "RH_range": (0.0, 80.0),
    "wind_speed_mean": (0.0, 20.0), "wind_speed_max": (0.0, 35.0),
    "wind_direction_mean": (0.0, 360.0), "wind_direction_at_max_speed": (0.0, 360.0),
    # El datacubo real trae la presion en hPa (mediana 947,4), no en Pa. [R11]
    "surface_pressure_mean": (950.0, 1040.0), "surface_pressure_range": (0.0, 30.0),
    "total_precipitation_mean": (0.0, 60.0),
    "NDVI": (-0.2, 1.0), "FAPAR": (0.0, 1.0), "LAI": (0.0, 7.0),
    "SWI_001": (0.0, 100.0), "SWI_005": (0.0, 100.0),
    "SWI_010": (0.0, 100.0), "SWI_020": (0.0, 100.0),
    "FWI": (0.0, 100.0), "LST": (250.0, 330.0),
}


def _fill(rng, name, shape):
    if name.endswith("_proportion"):
        return rng.uniform(0.0, 1.0, shape).astype(np.float32)
    if name in ("is_waterbody", "is_natura2000", "is_holiday", "is_fire_firms",
                "is_near_fire", "is_spain", "is_sea"):
        return (rng.random(shape) < 0.1).astype(np.float32)
    if name == "AutonomousCommunities":
        return rng.integers(1, 20, shape).astype(np.float32)
    if name.startswith("aspect_"):
        return rng.uniform(0.0, 0.4, shape).astype(np.float32)
    lo, hi = _RANGES.get(name, (0.0, 1.0))
    return rng.uniform(lo, hi, shape).astype(np.float32)


@pytest.fixture
def synthetic_datacube():
    """Datacubo pequeño y coherente. 40 días, 80x80, todas las variables del proyecto."""
    rng = np.random.default_rng(42)
    times = pd.date_range("2020-06-01", periods=N_TIME, freq="D")

    data = {}
    for name in STATIC_VARS:
        data[name] = (("y", "x"), _fill(rng, name, (N_Y, N_X)))
    for name in DYNAMIC_VARS:
        data[name] = (("time", "y", "x"), _fill(rng, name, (N_TIME, N_Y, N_X)))

    ds = xr.Dataset(
        data,
        coords={
            "time": times,
            # El eje y DECRECE, igual que en el datacubo real (ver src/grid.py):
            # y[0] es el borde norte. Con y creciente, src.grid.celdas_desde_xy
            # (convencion de BORDE, floor((y[0]-y)/res)) solo alcanza fil=0 para
            # cualquier punto del dominio, porque y[0] pasa a ser el minimo en
            # vez del maximo. La Task 8 lo expuso: el argmin que usaba antes
            # data_fetcher.py no dependia del sentido del eje y lo escondia.
            "y": (2_000_000.0 + (N_Y - 1) * 1000.0) - np.arange(N_Y, dtype=np.float64) * 1000.0,
            "x": np.arange(N_X, dtype=np.float64) * 1000.0 + 3_000_000.0,
        },
    )

    # Coherencia mínima que los tests asumen.
    ds["is_sea"] = ds["is_sea"] * (1 - ds["is_spain"])
    # RH_min y RH_max se sortean por celda: generados de forma independiente,
    # RH_max - RH_min salia negativo en el 42% de las celdas. Una humedad de
    # rango negativo es fisicamente imposible y volveria vacua cualquier
    # assertion sobre ese canal.
    rh_lo = np.minimum(ds["RH_min"], ds["RH_max"])
    rh_hi = np.maximum(ds["RH_min"], ds["RH_max"])
    ds["RH_min"] = rh_lo
    ds["RH_max"] = rh_hi
    ds["RH_range"] = rh_hi - rh_lo
    ds["is_fire_firms"] = ds["is_fire_firms"] * ds["is_spain"]
    return ds


@pytest.fixture
def synthetic_datacube_path(synthetic_datacube, tmp_path):
    path = tmp_path / "synthetic.nc"
    synthetic_datacube.to_netcdf(path)
    return path


@pytest.fixture
def real_datacube_path():
    """Path al IberFire.nc real. Salta el test si no está disponible."""
    raw = os.getenv("DATACUBE_PATH")
    if not raw or not Path(raw).exists():
        pytest.skip("DATACUBE_PATH no definido o inexistente")
    return Path(raw)
