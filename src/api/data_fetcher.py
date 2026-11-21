import xarray as xr
import pyproj
import numpy as np
import datetime
import json
from pathlib import Path
import os
import sys
import pickle
import httpx

# Add project root to path if needed
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.config import DATACUBE_PATH
from src.api.fwi import compute_fwi
from src.api.legacy_spread_config import SPREAD_CHANNELS, SPREAD_STATS
from src.paths import processed_dir
from src.features import (
    IGNITION_FEATURES, IGNITION_CHANNELS, N_IGNITION_CHANNELS,
    REGISTRY, RELLENO_ACTUAL, Kind, Transform, apply_transform, nan_fill_values,
)

# Globals
__datacube = None
__transformer_to_3035 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
__transformer_to_4326 = pyproj.Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
__scaler = None


def _bordes_celda(ds, x_3035: float, y_3035: float) -> list[list[float]]:
    """Esquinas [lat, lon] de la celda del datacubo que contiene al punto.

    Es la celda que evalua el modelo, no un cuadrado alrededor del punto
    pedido. El que se devolvia antes iba centrado en x_3035/y_3035, o sea
    donde el usuario hizo click: hasta 500 m de desfase en cada eje entre lo
    que se dibuja y lo que se predice.

    La celda sale de `src.grid.celda_desde_xy`, la misma llamada con la que
    `get_ignition_tensor` elige el parche. Convencion de BORDE: ds.x[col] es el
    borde oeste y ds.y[fil] el borde norte, y la celda ocupa
    [x, x + res] x [y - res, y]. Una version anterior de esta funcion buscaba
    la coordenada mas cercana y centraba el cuadrado en ella: media celda de
    desfase con el tensor, el defecto que src/grid.py existe para evitar.

    Anillo cerrado de 5 puntos, en el mismo orden que src/web/lib/laea.ts.
    """
    from src.grid import celda_desde_xy, resolucion

    fil, col = celda_desde_xy(ds, x_3035, y_3035)
    res = resolucion(ds)
    oeste = float(ds.x.values[col])
    norte = float(ds.y.values[fil])

    esquinas = [
        (oeste, norte - res),
        (oeste, norte),
        (oeste + res, norte),
        (oeste + res, norte - res),
    ]
    bordes = []
    for x, y in esquinas:
        lon, lat = __transformer_to_4326.transform(x, y)
        bordes.append([lat, lon])
    bordes.append(bordes[0])
    return bordes


SCALER_PATH = processed_dir() / "scaler.pkl"

# Estadísticas de normalización de ignición: el mismo archivo que usa el
# entrenamiento (scripts/compute_ignition_stats.py), no una copia local.
# `processed_dir()` respeta IBERFIRE_PROCESSED_DIR (.env), que en este
# proyecto apunta a un disco externo -- una ruta relativa al repo aquí
# resolvería al sitio equivocado. [F-07]
IGNITION_STATS_PATH = processed_dir() / "ignition_stats.json"

# `SPREAD_CHANNELS` y `SPREAD_STATS` (arriba) son del modelo de propagación
# heredado, no del registro: ver src/api/legacy_spread_config.py.

__ignition_stats_cache = None


def get_scaler():
    global __scaler
    if __scaler is None:
        if SCALER_PATH.exists():
            with open(SCALER_PATH, "rb") as f:
                __scaler = pickle.load(f)
        else:
            print(f"⚠️ Scaler not found at {SCALER_PATH}")
    return __scaler

def get_datacube():
    global __datacube
    if __datacube is None:
        try:
            __datacube = xr.open_dataset(DATACUBE_PATH)
        except Exception as e:
            print(f"Error loading Datacube: {e}")
    return __datacube

# --- CLIMATE FETCHING ---


def _coalesce(value, default):
    """Devuelve `default` solo si `value` es None. Un 0.0 real se conserva.

    `value or default` trataba 0.0 grados como falso y lo sustituía por 20. [V-D]
    """
    return default if value is None else value


def _paired_hourly(speeds, dirs):
    """Empareja velocidad y dirección hora a hora; descarta la hora entera
    si a cualquiera de las dos le falta el dato.

    Filtrarlas por separado (`[v for v in speeds if v is not None]` y lo
    mismo para `dirs`) las desalinea si una hora tiene velocidad nula pero
    dirección presente, o al revés: el índice N de la lista de velocidades
    filtrada deja de corresponder al índice N de la de direcciones
    filtrada, y `dirs[argmax(spd)]` apunta a la dirección de una hora
    distinta a la de la velocidad máxima real. [R36]
    """
    pairs = [(s, d) for s, d in zip(speeds, dirs) if s is not None and d is not None]
    return [s for s, _ in pairs], [d for _, d in pairs]


def _circular_mean_deg(angles_deg):
    """Media de ángulos vía componentes. La aritmética de 350 y 10 daba 180. [V-06]"""
    if not angles_deg:
        return None
    rad = np.deg2rad(np.asarray(angles_deg, dtype=np.float64))
    mean = np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean()))
    # Un solo `% 360.0` no basta: para ángulos casi opuestos que promedian a
    # ~0 (p.ej. 350 y 10), `mean` puede salir como -1.6e-15 por redondeo de
    # punto flotante, y -1.6e-15 % 360.0 da exactamente 360.0 (360.0 no
    # tiene precisión suficiente para representar 360 - 1.6e-15 como algo
    # distinto de sí mismo). Un segundo mod pliega ese 360.0 sobrante a 0.0.
    return float((mean % 360.0) % 360.0)


async def fetch_climate_window(lat: float, lon: float, end_date: str, n_days: int = 7) -> list[dict]:
    target = datetime.date.fromisoformat(end_date)
    start = target - datetime.timedelta(days=n_days - 1)
    today = datetime.date.today()
    url = "https://archive-api.open-meteo.com/v1/archive" if target <= today else "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat, "longitude": lon, "start_date": start.isoformat(), "end_date": target.isoformat(),
        "daily": [
            "temperature_2m_mean", "temperature_2m_max", "temperature_2m_min",
            "relative_humidity_2m_min", "relative_humidity_2m_max",
            "precipitation_sum", "surface_pressure_mean",
        ],
        "hourly": ["wind_speed_10m", "wind_direction_10m"], "wind_speed_unit": "ms", "timezone": "Europe/Madrid"
    }
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()

    daily = data.get("daily", {})
    hourly = data.get("hourly", {})
    dates = daily.get("time", [])
    t_mean = daily.get("temperature_2m_mean", [])
    t_max = daily.get("temperature_2m_max", [])
    t_min = daily.get("temperature_2m_min", [])
    rh_min = daily.get("relative_humidity_2m_min", [])
    rh_max = daily.get("relative_humidity_2m_max", [])
    precip = daily.get("precipitation_sum", [])
    press = daily.get("surface_pressure_mean", [])
    h_spd = hourly.get("wind_speed_10m", [])
    h_dir = hourly.get("wind_direction_10m", [])

    records = []
    for i, d in enumerate(dates):
        spd, dirs = _paired_hourly(
            h_spd[i * 24:(i + 1) * 24], h_dir[i * 24:(i + 1) * 24]
        )
        tmax = _coalesce(t_max[i], 25.0)
        tmin = _coalesce(t_min[i], 15.0)
        records.append({
            "date": d,
            "t2m_mean": _coalesce(t_mean[i], 20.0),
            "t2m_max": tmax,
            "t2m_range": tmax - tmin,
            "RH_min": _coalesce(rh_min[i], 40.0),
            "RH_max": _coalesce(rh_max[i], 80.0),
            "wind_speed_mean": float(np.mean(spd)) if spd else 5.0,
            "wind_speed_max": float(np.max(spd)) if spd else 8.0,
            "wind_direction_mean": _coalesce(_circular_mean_deg(dirs), 0.0),
            "wind_direction_at_max_speed": (
                float(dirs[int(np.argmax(spd))]) if spd else 0.0
            ),
            # Open-Meteo devuelve hPa. El datacubo también: ver
            # surface_pressure_mean en src/features.py (mediana medida
            # 947.4 hPa). Ya coinciden en unidades -- NO multiplicar por
            # 100 aquí, eso convertiría hPa en Pa y desalinearía el canal
            # respecto a lo que el entrenamiento vio. [F-07, Amendment 2]
            "surface_pressure_mean": _coalesce(press[i] if press else None, 1013.25),
            "total_precipitation_mean": _coalesce(precip[i], 0.0),
        })
    return records

def compute_fwi_window(climate_window: list[dict]) -> float:
    p_ffmc, p_dmc, p_dc = 85.0, 6.0, 15.0
    fwi_val = 0.0
    for day in climate_window:
        d = datetime.date.fromisoformat(day["date"])
        res = compute_fwi(temp=day["t2m_mean"], rh=day["RH_min"], wind_kmh=day["wind_speed_mean"]*3.6, rain=day["total_precipitation_mean"],
                            month=d.month, prev_ffmc=p_ffmc, prev_dmc=p_dmc, prev_dc=p_dc)
        p_ffmc, p_dmc, p_dc = res["FFMC"], res["DMC"], res["DC"]
        fwi_val = res["FWI"]
    return fwi_val

# --- TENSOR BUILDING: IGNITION (sobre el registro, src.features) ---

# Variables de IGNITION_FEATURES que llegan de la climatología en tiempo
# real (Open-Meteo / fetch_climate_window), no del datacubo. El resto de
# variables DYNAMIC sí viven en el datacubo (NDVI, SWI, FWI, LST,
# is_holiday) y se leen de ahí, igual que en entrenamiento.
_CLIMATE_DYNAMIC_VARS = frozenset({
    "t2m_mean", "t2m_max", "t2m_range",
    "RH_min", "RH_max",
    "wind_speed_mean", "wind_speed_max",
    "wind_direction_mean", "wind_direction_at_max_speed",
    "surface_pressure_mean", "total_precipitation_mean",
})


def _calendar_block(var: str, date, n_frames: int) -> np.ndarray:
    """Serie `(n_frames,)`: un valor de calendario por día, uno por frame.

    El frame `n_frames - 1` es `date`; el frame 0 es `date - (n_frames-1)`
    días; los de en medio son los días intermedios. El entrenamiento calcula
    el calendario día a día dentro de la ventana temporal
    (`data_ignition_improved.py`, `_precompute_virtual_vars` +
    `__getitem__`), no solo desde el día objetivo -- calcular un único valor
    desde `date` y replicarlo en los tres frames aplana `is_weekend` a
    `[0, 0, 0]` para cualquier ventana que cruce un fin de semana, aunque
    entrenamiento viera `[1, 1, 0]`. Es la misma clase de divergencia que
    F-07 documenta, reintroducida por el propio arreglo de F-07. [R35]
    """
    d0 = datetime.date.fromisoformat(date) if isinstance(date, str) else date
    two_pi = 2.0 * np.pi
    values = np.empty(n_frames, dtype=np.float32)
    for t in range(n_frames):
        d = d0 - datetime.timedelta(days=(n_frames - 1 - t))
        if var == "is_weekend":
            values[t] = 1.0 if d.weekday() >= 5 else 0.0
        elif var == "day_of_year_sin":
            values[t] = np.sin(two_pi * d.timetuple().tm_yday / 365.25)
        elif var == "day_of_year_cos":
            values[t] = np.cos(two_pi * d.timetuple().tm_yday / 365.25)
        else:
            raise KeyError(f"variable de calendario desconocida: {var}")
    return values


def _read_feature_block(ds, var, feat, t_idx, y_s, y_e, x_s, x_e, last_3, date, T):
    """Bloque `(T, H, W)` en unidades CRUDAS (antes de `apply_transform`).

    La fuente depende de `feat.kind`:
      - STATIC: constante en el datacubo, se replica en T.
      - DYNAMIC: si `var` viene de Open-Meteo (`_CLIMATE_DYNAMIC_VARS`), de
        `last_3` (los 3 últimos días de climatología real); si no, del
        datacubo, en la ventana de T días que termina en `t_idx` (con
        relleno por repetición del primer frame si esa ventana empieza
        antes del principio del datacubo) -- igual que hace el
        entrenamiento en data_ignition_improved.py.
      - CALENDAR: un valor por frame vía `_calendar_block`, no uno solo
        replicado (ver su docstring).
    """
    H, W = y_e - y_s, x_e - x_s

    if feat.kind is Kind.STATIC:
        if var not in ds.data_vars:
            raise KeyError(f"{var} (STATIC) no está en el datacubo")
        spatial = ds[var].isel(y=slice(y_s, y_e), x=slice(x_s, x_e)).values
        return np.broadcast_to(spatial, (T, H, W)).astype(np.float32).copy()

    if feat.kind is Kind.CALENDAR:
        values = _calendar_block(var, date, T)
        return np.broadcast_to(values[:, None, None], (T, H, W)).astype(np.float32).copy()

    # DYNAMIC
    if var in _CLIMATE_DYNAMIC_VARS:
        block = np.empty((T, H, W), dtype=np.float32)
        for t in range(T):
            value = last_3[t][var]
            if var == "t2m_range":
                # El registro declara t2m_range con Transform.OFFSET_K
                # porque el valor CRUDO del datacubo llega desplazado
                # -273.15 (una resta K-C mal hecha, ver src/features.py).
                # apply_transform espera ese mismo desplazamiento sin
                # importar la fuente, así que replicamos aquí el
                # desplazamiento aunque el valor de Open-Meteo
                # (t2m_max - t2m_min) ya sea físicamente correcto -- si no,
                # apply_transform le sumaría 273.15 de más.
                value = value - 273.15
            block[t] = value
        return block

    if var not in ds.data_vars:
        raise KeyError(f"{var} (DYNAMIC) no está en el datacubo")
    if "time" not in ds[var].dims:
        spatial = ds[var].isel(y=slice(y_s, y_e), x=slice(x_s, x_e)).values
        return np.broadcast_to(spatial, (T, H, W)).astype(np.float32).copy()

    t_start = max(0, t_idx - (T - 1))
    pad_left = (T - 1) - (t_idx - t_start)
    slice_dc = ds[var].isel(
        time=slice(t_start, t_idx + 1), y=slice(y_s, y_e), x=slice(x_s, x_e)
    ).values.astype(np.float32)
    if pad_left > 0:
        first = slice_dc[0:1]
        slice_dc = np.concatenate([np.repeat(first, pad_left, axis=0), slice_dc], axis=0)
    return slice_dc


def _load_ignition_stats() -> dict:
    """Las mismas estadísticas que usó el entrenamiento. Si faltan, es un error."""
    global __ignition_stats_cache
    if __ignition_stats_cache is not None:
        return __ignition_stats_cache
    if not IGNITION_STATS_PATH.exists():
        raise RuntimeError(
            f"No están las estadísticas de normalización en {IGNITION_STATS_PATH}. "
            "Sin ellas el modelo recibe valores crudos (elevación ~1000, presión "
            "~1013) y satura a p≈0,99 para cualquier punto. [F-07] "
            "Genera con: python scripts/compute_ignition_stats.py --end-year 2020"
        )
    with open(IGNITION_STATS_PATH) as fh:
        __ignition_stats_cache = json.load(fh)
    return __ignition_stats_cache


async def get_ignition_tensor(lat: float, lon: float, date: str,
                              relleno: str = RELLENO_ACTUAL) -> tuple[np.ndarray, dict]:
    from src.grid import celda_desde_xy

    ds = get_datacube(); x_3035, y_3035 = __transformer_to_3035.transform(lon, lat)
    cy, cx = celda_desde_xy(ds, x_3035, y_3035)
    # celda_desde_xy no recorta al dominio, y la caja lat/lon que acepta la API es
    # mas ancha que el cubo: sin esto, un punto fuera daba un parche inventado. [G6]
    if not (0 <= cy < ds.sizes['y'] and 0 <= cx < ds.sizes['x']):
        raise ValueError(f"({lat}, {lon}) cae fuera del datacubo (celda {cy}, {cx}).")

    half = 32; y_s = max(0, cy-half); y_e = min(ds.sizes['y'], cy+half); x_s = max(0, cx-half); x_e = min(ds.sizes['x'], cx+half)

    target_dt = np.datetime64(date)
    if target_dt > ds.time.values[-1]:
        raise ValueError(
            f"La fecha {date} está fuera del datacubo (último día: "
            f"{str(ds.time.values[-1])[:10]}). Antes se remapeaba en silencio al "
            "mismo día de 2021, lo que servía predicciones con topografía y NDVI "
            "de otro año sin avisar. [F-07]"
        )
    t_idx = int(np.abs(ds.time.values - target_dt).argmin())

    climate_window = await fetch_climate_window(lat, lon, date, 7)
    today = climate_window[-1]
    fwi_val = compute_fwi_window(climate_window)

    T = 3
    n_ch = N_IGNITION_CHANNELS
    H, W = y_e - y_s, x_e - x_s
    # Ventana centrada en el pixel pedido, como en el entrenamiento
    # (IgnitionDataset.__getitem__): lo que cae fuera del cubo es NaN y lo
    # rellena nan_fill_values; el calendario se difunde al parche entero.
    # Antes el recorte se centraba en el parche ("dy = (64-H)//2") y se rellenaba
    # con 0 crudo: en el borde, el pixel pedido no quedaba en (32,32). [A1]
    oy, ox = y_s - (cy - half), x_s - (cx - half)
    raw = np.full((T, n_ch, 64, 64), np.nan, dtype=np.float32)
    last_3 = climate_window[-3:]

    c = 0
    for var in IGNITION_FEATURES:
        feat = REGISTRY[var]
        block = _read_feature_block(ds, var, feat, t_idx, y_s, y_e, x_s, x_e, last_3, date, T)
        transformed = apply_transform(var, block)
        planos = transformed if feat.transform is Transform.CIRCULAR_DEG else (transformed,)
        for plano in planos:
            if feat.kind is Kind.CALENDAR:
                raw[:, c] = plano[:, :1, :1]
            else:
                raw[:, c, oy:oy + H, ox:ox + W] = plano
            c += 1

    assert c == n_ch, f"se escribieron {c} canales, se esperaban {n_ch}"

    # Limpiar NaNs en unidades crudas, ANTES de normalizar -- igual que hace el
    # entrenamiento (`IgnitionDataset.__getitem__`, "Limpiar NaNs en la entrada").
    # Variables con huecos de sensor reales (NDVI bajo nubes, por ejemplo) traen
    # NaN de verdad, no solo valores de relleno fuera de rango (eso ya lo cubre
    # `clip_fill`). Limpiar DESPUÉS de normalizar --como hacía antes esta
    # función-- convierte ese hueco en 0.0 en unidades NORMALIZADAS (z-score),
    # mientras que el entrenamiento lo deja en 0.0 en unidades CRUDAS (que tras
    # normalizar es (0-media)/std, un valor distinto de cero). Detectado por el
    # test de paridad entrenamiento/producción: en el parche de prueba, NDVI
    # trae 123 NaN de 12288 valores y esa diferencia de orden bastaba para que
    # la media del canal difiriera en 2.5 sigma en el peor pixel. [F-07]
    # Relleno POR CANAL, no un 0.0 uniforme: los canales marcados nan_neutral
    # (LAI) reciben su media, que tras normalizar vale exactamente 0. El
    # entrenamiento usa el mismo vector desde el mismo registro. [R56]
    _fill = np.array(nan_fill_values(IGNITION_CHANNELS, _load_ignition_stats(), relleno),
                     dtype=np.float32).reshape(1, -1, 1, 1)
    raw = np.where(np.isnan(raw), _fill, raw)

    # Normalización con las mismas estadísticas que usó el entrenamiento.
    stats = _load_ignition_stats()
    means = np.array([stats[n]["mean"] for n in IGNITION_CHANNELS], dtype=np.float32)
    stds = np.array([stats[n]["std"] for n in IGNITION_CHANNELS], dtype=np.float32)
    raw = (raw - means.reshape(1, -1, 1, 1)) / stds.reshape(1, -1, 1, 1)

    # --- METADATA FOR FRONTEND ---
    # Extract real values from the center pixel for UI display
    ext_feat = {
        "FWI": fwi_val,
        "humidity": today["RH_min"],
        "temperature": today["t2m_mean"],
        "wind_speed": today["wind_speed_mean"],
        "wind_direction": today["wind_direction_mean"],
        "precipitation": today["total_precipitation_mean"],
        "elevation": float(ds['elevation_mean'].sel(x=x_3035, y=y_3035, method="nearest").values),
        "slope": float(ds['slope_mean'].sel(x=x_3035, y=y_3035, method="nearest").values),
        "forest_prop": float(ds['CLC_2018_forest_proportion'].sel(x=x_3035, y=y_3035, method="nearest").values),
        "scrub_prop": float(ds['CLC_2018_scrub_proportion'].sel(x=x_3035, y=y_3035, method="nearest").values),
    }

    cell_bounds = _bordes_celda(ds, x_3035, y_3035)

    if np.isnan(raw).any():
        canales_con_nan = sorted({IGNITION_CHANNELS[c]
                                  for c in np.unique(np.where(np.isnan(raw))[1])})
        raise ValueError(
            f"Quedan NaN tras el relleno por canal en: {canales_con_nan}. "
            f"Antes esto se tapaba forzando a 0.0 el tensor ya normalizado, "
            f"lo que convierte el hueco en la media del canal sin avisar. "
            f"Revisa nan_fill_values y las estadisticas."
        )

    return raw[np.newaxis, ...], {
        "features": ext_feat,
        "x_3035": float(x_3035),
        "y_3035": float(y_3035),
        "cell_bounds": cell_bounds
    }

# --- TENSOR BUILDING: SPREAD (legado, sin migrar -- ver legacy_spread_config.py) ---

async def get_spread_tensor(lat: float, lon: float, date: str) -> tuple[np.ndarray, dict]:
    from src.grid import celda_desde_xy

    ds = get_datacube(); x_3035, y_3035 = __transformer_to_3035.transform(lon, lat)
    # R21: unico convenio de rejilla (src.grid) tambien aqui -- antes este
    # camino usaba su propio argmin (CENTRO), la misma clase de defecto que
    # el commit de esta tarea cerro en get_ignition_tensor. La ventana de
    # 64x64 servida por este camino legado puede desplazarse hasta 1 celda
    # (1 km) frente a lo que argmin habria servido; ver el report de la
    # tarea para la magnitud medida. Este camino no tiene entrenamiento con
    # el que guardar paridad (ver cabecera de esta seccion) y Task 11 va a
    # medir su validez contra una baseline de persistencia, asi que ese
    # desplazamiento no es el riesgo que protege esta tarea.
    cy, cx = celda_desde_xy(ds, x_3035, y_3035)
    half = 32; y_s = max(0, cy-half); y_e = min(ds.sizes['y'], cy+half); x_s = max(0, cx-half); x_e = min(ds.sizes['x'], cx+half)

    climate_window = await fetch_climate_window(lat, lon, date, 7)
    today = climate_window[-1]
    fwi_val = compute_fwi_window(climate_window)
    last_3_clim = climate_window[-3:]

    T, C, H, W = 3, 12, y_e - y_s, x_e - x_s
    raw = np.zeros((T, C, H, W), dtype=np.float32)

    # Pre-cargar LST para Hydric Stress
    target_dt = np.datetime64(date); t_idx = np.abs(ds.time.values - target_dt).argmin()
    lst_map = ds['LST'].isel(time=t_idx, y=slice(y_s, y_e), x=slice(x_s, x_e)).values if 'LST' in ds.data_vars else np.zeros((H,W))
    if np.nanmean(lst_map) < 270: lst_map = (today['t2m_mean'] + 273.15) + 5.0

    for c, var in enumerate(SPREAD_CHANNELS):
        if var in ['elevation_mean', 'slope_mean', 'dist_to_roads_mean']:
            if var in ds.data_vars: raw[:, c, :H, :W] = ds[var].isel(y=slice(y_s, y_e), x=slice(x_s, x_e)).values
        elif var == 'wind_u':
            for t in range(T):
                ws = last_3_clim[t]['wind_speed_mean']; wd = last_3_clim[t]['wind_direction_mean']
                raw[t, c, :, :] = ws * np.sin(np.deg2rad(wd))
        elif var == 'wind_v':
            for t in range(T):
                ws = last_3_clim[t]['wind_speed_mean']; wd = last_3_clim[t]['wind_direction_mean']
                raw[t, c, :, :] = ws * np.cos(np.deg2rad(wd))
        elif var == 'hydric_stress':
            for t in range(T): raw[t, c, :, :] = np.clip(lst_map - (last_3_clim[t]['t2m_mean'] + 273.15), -20, 20)
        elif var == 'solar_risk':
            for t in range(T): raw[t, c, :, :] = last_3_clim[t]['t2m_max'] * 0.3
        elif var == 'CLC_current_forest_proportion':
            raw[:, c, :H, :W] = ds['CLC_2018_forest_proportion'].isel(y=slice(y_s, y_e), x=slice(x_s, x_e)).values / 100.0
        elif var == 'CLC_current_scrub_proportion':
            raw[:, c, :H, :W] = ds['CLC_2018_scrub_proportion'].isel(y=slice(y_s, y_e), x=slice(x_s, x_e)).values / 100.0
        elif var == 'FWI':
            raw[:, c, :, :] = fwi_val
        elif var == 'NDVI':
            raw[:, c, :H, :W] = ds['NDVI'].isel(time=t_idx, y=slice(y_s, y_e), x=slice(x_s, x_e)).values if 'time' in ds['NDVI'].dims else ds['NDVI'].isel(y=slice(y_s, y_e), x=slice(x_s, x_e)).values
        elif var == 'fire_state':
            # 5x5 center fire signal
            cy_c, cx_c = H // 2, W // 2
            raw[:, c, max(0, cy_c-2):min(H, cy_c+3), max(0, cx_c-2):min(W, cx_c+3)] = 1.0

    # Padding a 64x64
    if H < 64 or W < 64:
        padded = np.zeros((3, 12, 64, 64), dtype=np.float32)
        dy, dx = (64 - H) // 2, (64 - W) // 2
        padded[:, :, dy:dy+H, dx:dx+W] = raw
        raw = padded

    # Normalización Específica Spread (Hardcoded Stats from training)
    m_v = np.zeros(12, dtype=np.float32); s_v = np.ones(12, dtype=np.float32)
    for c, var in enumerate(SPREAD_CHANNELS):
        if var in SPREAD_STATS: m_v[c] = SPREAD_STATS[var]['mean']; s_v[c] = SPREAD_STATS[var]['std']
    raw = (raw - m_v.reshape(1, 12, 1, 1)) / (s_v.reshape(1, 12, 1, 1) + 1e-8)

    # --- METADATA FOR FRONTEND ---
    ext_feat = {
        "FWI": fwi_val,
        "t2m": today["t2m_mean"],
        "wind_speed": today["wind_speed_mean"],
        "wind_direction": today["wind_direction_mean"],
        "elevation": float(ds['elevation_mean'].sel(x=x_3035, y=y_3035, method="nearest").values),
        "slope": float(ds['slope_mean'].sel(x=x_3035, y=y_3035, method="nearest").values),
        "forest_prop": float(ds['CLC_2018_forest_proportion'].sel(x=x_3035, y=y_3035, method="nearest").values),
        "scrub_prop": float(ds['CLC_2018_scrub_proportion'].sel(x=x_3035, y=y_3035, method="nearest").values),
    }

    # OJO: aqui NO va `_bordes_celda`. Este `cell_bounds` no es la casilla
    # resaltada -- es el marco de georreferenciacion de todo el parche 64x64
    # que devuelve el modelo. `inference.py:205-221` divide este marco entre
    # 64 para sacar el tamano de un pixel (`lat_step`/`lon_step`), asumiendo
    # que el marco cubre el parche entero (64 km) y no una sola celda (1 km).
    # Usar `_bordes_celda` aqui encoge el marco a 1 km: cada paso pasaria de
    # 1 km a 15.6 m y el perimetro de incendio dibujado saldria 64 veces mas
    # pequeno en cada eje (4096 veces menos area) que el real -- mientras que
    # `area_hectares` (inference.py:233-235) se calcula aparte a partir de
    # `pixels_burned` y seguiria dando la cifra correcta. Un numero correcto
    # junto a un poligono 4096 veces mas pequeno, sin que nada avise: el tipo
    # de discrepancia silenciosa que este proyecto esta quitando, no anadiendo.
    #
    # Calculate cell bounds (64km patch para mapear 64x64 a 1km/pixel)
    res = 32000
    p1 = __transformer_to_4326.transform(x_3035 - res, y_3035 - res)
    p2 = __transformer_to_4326.transform(x_3035 - res, y_3035 + res)
    p3 = __transformer_to_4326.transform(x_3035 + res, y_3035 + res)
    p4 = __transformer_to_4326.transform(x_3035 + res, y_3035 - res)
    cell_bounds = [[p1[1], p1[0]], [p2[1], p2[0]], [p3[1], p3[0]], [p4[1], p4[0]], [p1[1], p1[0]]]

    # Camino de propagacion (legado, sin migrar al registro -- ver cabecera de
    # esta seccion). No comparte el contrato de relleno-antes-de-normalizar de
    # get_ignition_tensor porque no hay entrenamiento con el que guardar
    # paridad; se conserva el mismo relleno a 0.0 que ya habia, sin el nombre
    # de la funcion que Task 8 prohibio en el camino de ignicion. [F-07, ambito]
    raw = np.where(np.isnan(raw), 0.0, raw)

    return raw[np.newaxis, ...], {
        "features": ext_feat,
        "x_3035": float(x_3035),
        "y_3035": float(y_3035),
        "cell_bounds": cell_bounds
    }

# Main exports remain but point to specialized engines
async def get_features_for_point(lat: float, lon: float, date: str) -> dict:
    """
    Utility function used by main.py to fetch raw/normalized features
    independent of the tensor building logic.
    """
    _, features = await get_ignition_tensor(lat, lon, date)
    return features

async def get_tensor_for_point(lat: float, lon: float, date: str) -> tuple[np.ndarray, dict]:
    # El tensor que va al modelo se rellena con la politica con la que el modelo
    # se entreno (la declara su checkpoint), no con la de hoy por defecto.
    from src.api.inference import relleno_del_modelo
    return await get_ignition_tensor(lat, lon, date, relleno=relleno_del_modelo())

async def get_spread_tensor_for_point(lat: float, lon: float, date: str) -> tuple[np.ndarray, dict]:
    return await get_spread_tensor(lat, lon, date)
