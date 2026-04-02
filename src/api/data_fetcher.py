import xarray as xr
import pyproj
import numpy as np
import datetime
from pathlib import Path
import os
import sys
import pickle
import httpx

# Add project root to path if needed to import config
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.config import DATACUBE_PATH
from src.api.fwi import compute_fwi

# Globals
__datacube = None
__transformer_to_3035 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
__transformer_to_4326 = pyproj.Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
__scaler = None

SCALER_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "scaler.pkl"

# Variables the scaler was fitted on (same order as training)
SCALER_COLUMNS = [
    'elevation_mean', 'slope_mean', 'CLC_2018_forest_proportion',
    'CLC_2018_scrub_proportion', 'CLC_2018_agricultural_proportion',
    'CLC_2018_artificial_proportion', 'dist_to_roads_mean', 'popdens_2018',
    't2m_mean', 'RH_min', 'wind_speed_mean', 'wind_direction_mean',
    'total_precipitation_mean', 'NDVI', 'SWI_010', 'FWI', 'LST'
]


def get_scaler():
    global __scaler
    if __scaler is None:
        if SCALER_PATH.exists():
            with open(SCALER_PATH, "rb") as f:
                __scaler = pickle.load(f)
            print(f"✅ Scaler loaded from {SCALER_PATH}")
        else:
            print(f"⚠️  Scaler not found at {SCALER_PATH}. Features will NOT be normalized.")
    return __scaler


def get_datacube():
    global __datacube
    if __datacube is None:
        try:
            print(f"Loading Datacube lazily from {DATACUBE_PATH}")
            __datacube = xr.open_dataset(DATACUBE_PATH)
        except Exception as e:
            print(f"Error loading Datacube: {e}")
    return __datacube


async def fetch_climate_window(
    lat: float, lon: float, end_date: str, n_days: int = 7
) -> list[dict]:
    """
    Fetches an N-day window of daily climate data from Open-Meteo.
    Returns a list of dicts (one per day, oldest first) with:
      t2m_mean, RH_min, wind_speed_mean (daily mean m/s),
      wind_direction_mean, total_precipitation_mean.
    Uses archive API for past dates.
    """
    target = datetime.date.fromisoformat(end_date)
    start = target - datetime.timedelta(days=n_days - 1)
    today = datetime.date.today()

    url = (
        "https://archive-api.open-meteo.com/v1/archive"
        if target <= today
        else "https://api.open-meteo.com/v1/forecast"
    )

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start.isoformat(),
        "end_date": target.isoformat(),
        "daily": [
            "temperature_2m_mean",
            "temperature_2m_max",
            "relative_humidity_2m_mean",
            "precipitation_sum",
        ],
        "hourly": ["wind_speed_10m", "wind_direction_10m"],
        "wind_speed_unit": "ms",
        "timezone": "Europe/Madrid",
    }

    fallback = [
        {"t2m_mean": 20.0, "RH_min": 50.0, "wind_speed_mean": 10.0,
         "wind_direction_mean": 0.0, "total_precipitation_mean": 0.0}
        for _ in range(n_days)
    ]

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()

        daily  = data.get("daily", {})
        hourly = data.get("hourly", {})

        # Build per-day records ------------------------------------------------
        dates  = daily.get("time", [])
        temps  = daily.get("temperature_2m_mean", [])
        t_max  = daily.get("temperature_2m_max", [])
        rhs    = daily.get("relative_humidity_2m_mean", [])
        precip = daily.get("precipitation_sum", [])
        h_spd  = hourly.get("wind_speed_10m", [])
        h_dir  = hourly.get("wind_direction_10m", [])

        records = []
        for i, d in enumerate(dates):
            # Slice 24 hourly values belonging to this day
            spd_slice = h_spd[i * 24:(i + 1) * 24]
            dir_slice = h_dir[i * 24:(i + 1) * 24]

            def safe(lst, idx, default=0.0):
                v = lst[idx] if idx < len(lst) else default
                return float(v) if v is not None else default

            def hmean(lst):
                valid = [float(v) for v in lst if v is not None]
                return float(np.mean(valid)) if valid else 0.0

            records.append({
                "date": d,
                "t2m_mean": safe(temps, i, 20.0),
                "t2m_max": safe(t_max, i, 25.0),
                "RH_min": safe(rhs, i, 50.0),
                "wind_speed_mean": hmean(spd_slice) if spd_slice else 10.0,
                "wind_direction_mean": hmean(dir_slice) if dir_slice else 0.0,
                "total_precipitation_mean": safe(precip, i, 0.0),
            })

        return records if records else fallback

    except Exception as e:
        print(f"⚠️  Open-Meteo API error: {e}. Using fallback defaults.")
        return fallback


def compute_fwi_window(climate_window: list[dict]) -> float:
    """
    Chains the Canadian FWI computation over an ordered list of daily climate records
    (oldest first). Returns the FWI on the final day.
    Wind units from Open-Meteo are m/s; FWI formulas require km/h.
    """
    # Standard startup values (CFS recommendation)
    prev_ffmc, prev_dmc, prev_dc = 85.0, 6.0, 15.0

    fwi_val = 0.0
    for day in climate_window:
        d = datetime.date.fromisoformat(day["date"]) if "date" in day else datetime.date.today()
        # FWI uses “noon” observations, expressed in km/h for wind
        wind_kmh = day["wind_speed_mean"] * 3.6  # m/s → km/h
        result = compute_fwi(
            temp=day["t2m_mean"],
            rh=day["RH_min"],
            wind_kmh=wind_kmh,
            rain=day["total_precipitation_mean"],
            month=d.month,
            prev_ffmc=prev_ffmc,
            prev_dmc=prev_dmc,
            prev_dc=prev_dc,
        )
        prev_ffmc = result["FFMC"]
        prev_dmc  = result["DMC"]
        prev_dc   = result["DC"]
        fwi_val   = result["FWI"]

    return fwi_val


def normalize_features(raw_features: dict) -> dict:
    """
    Applies the StandardScaler (fitted on training data) to a dict of raw features.
    Missing variables expected by the scaler are filled with 0.
    Returns a dict of normalized values keyed by SCALER_COLUMNS.
    """
    scaler = get_scaler()
    if scaler is None:
        return {col: raw_features.get(col, 0.0) for col in SCALER_COLUMNS}

    row = [raw_features.get(col, 0.0) for col in SCALER_COLUMNS]
    row_arr = np.array(row, dtype=np.float32).reshape(1, -1)

    try:
        normalized = scaler.transform(row_arr)[0]
        return {col: float(normalized[i]) for i, col in enumerate(SCALER_COLUMNS)}
    except Exception as e:
        print(f"⚠️  Normalization error: {e}")
        return {col: raw_features.get(col, 0.0) for col in SCALER_COLUMNS}


async def get_features_for_point(lat: float, lon: float, date: str) -> dict:
    """
    Main function to fetch all features for a given (lat, lon, date) point.
    - Static features: read from local Datacube (NetCDF)
    - Dynamic climate features: fetched from Open-Meteo API in real-time
    - All features normalized using the fitted StandardScaler
    """
    ds = get_datacube()
    if ds is None:
        return {"error": "Datacube not available", "lat": lat, "lon": lon}

    # 1. Coordinate Transform (EPSG:4326 -> EPSG:3035)
    x_3035, y_3035 = __transformer_to_3035.transform(lon, lat)

    # 2. Date parse
    try:
        target_date = np.datetime64(date)
    except ValueError:
        return {"error": "Invalid date format. Use YYYY-MM-DD", "lat": lat, "lon": lon}

    # 3. Fetch static data from Datacube (Nearest Neighbor)
    try:
        point_data = ds.sel(x=x_3035, y=y_3035, time=target_date, method="nearest")

        actual_x = float(point_data.x.values)
        actual_y = float(point_data.y.values)

        # Compute 1km cell bounding box
        half_res = 500
        corners_3035 = [
            (actual_x - half_res, actual_y - half_res),
            (actual_x - half_res, actual_y + half_res),
            (actual_x + half_res, actual_y + half_res),
            (actual_x + half_res, actual_y - half_res),
        ]
        corners_4326 = []
        for cx, cy in corners_3035:
            clon, clat = __transformer_to_4326.transform(cx, cy)
            corners_4326.append([clat, clon])
        corners_4326.append(corners_4326[0])  # Close polygon

        def get_val(var_name, default=0.0):
            if var_name not in ds.data_vars:
                return default
            val = float(point_data[var_name].values)
            return default if np.isnan(val) else val

        # Static features from Datacube
        static = {
            "elevation_mean": get_val("elevation_mean"),
            "slope_mean": get_val("slope_mean"),
            "CLC_2018_forest_proportion": get_val("CLC_2018_forest_proportion"),
            "CLC_2018_scrub_proportion": get_val("CLC_2018_scrub_proportion"),
            "CLC_2018_agricultural_proportion": get_val("CLC_2018_agricultural_proportion"),
            "CLC_2018_artificial_proportion": get_val("CLC_2018_artificial_proportion"),
            "dist_to_roads_mean": get_val("dist_to_roads_mean"),
            "popdens_2018": get_val("popdens_2018"),
            "is_waterbody": get_val("is_waterbody"),
            "is_holiday": get_val("is_holiday"),
            # Index-like vars from datacube (historical approximation)
            "NDVI": get_val("NDVI"),
            "SWI_010": get_val("SWI_010"),
            "LST": get_val("LST"),
        }

    except Exception as e:
        return {"error": str(e)}

    # 4. Fetch 7-day climate window from Open-Meteo (matching model's temporal_context)
    climate_window = await fetch_climate_window(lat, lon, end_date=date, n_days=7)

    # Today's climate = last day in the window
    today_climate = climate_window[-1]

    # 5. Calculate FWI by chaining over the 7-day window (cumulative, not instantaneous)
    fwi_value = compute_fwi_window(climate_window)

    # 6. Merge all raw features
    raw_features = {
        **static,
        "t2m_mean": today_climate["t2m_mean"],
        "RH_min": today_climate["RH_min"],
        "wind_speed_mean": today_climate["wind_speed_mean"],
        "wind_direction_mean": today_climate["wind_direction_mean"],
        "total_precipitation_mean": today_climate["total_precipitation_mean"],
        "FWI": fwi_value,
    }

    # 7. Normalize using the scaler (same pipeline as training)
    normalized = normalize_features(raw_features)

    return {
        "lat": lat,
        "lon": lon,
        "x_3035": actual_x,
        "y_3035": actual_y,
        "date": date,
        "is_spain": bool(point_data.get("is_spain", 0)),
        "cell_bounds": corners_4326,
        "climate_source": "open-meteo-7d",
        # Raw: used for display/editing in UI
        "features": {
            "elevation": static["elevation_mean"],
            "slope": static["slope_mean"],
            "forest_prop": static["CLC_2018_forest_proportion"],
            "temperature": today_climate["t2m_mean"],
            "humidity": today_climate["RH_min"],
            "wind_speed": today_climate["wind_speed_mean"],
            "wind_direction": today_climate["wind_direction_mean"],
            "precipitation": today_climate["total_precipitation_mean"],
            "FWI": fwi_value,
            "NDVI": static["NDVI"],
            "SWI_010": static["SWI_010"],
            "LST": static["LST"],
        },
        # Normalized: used for model inference
        "normalized_features": normalized,
        "raw": raw_features,
        "climate_window": climate_window
    }

async def get_tensor_for_point(lat: float, lon: float, date: str) -> tuple[np.ndarray, dict]:
    """
    Builds the (1, 3, 18, 64, 64) tensor required by ConvLSTM.
    Returns (tensor_np, features_dict)
    """
    
    features = await get_features_for_point(lat, lon, date)
    if "error" in features:
        return None, features
        
    ds = get_datacube()
    x_3035, y_3035 = __transformer_to_3035.transform(lon, lat)
    
    # Get 64x64 patch boundaries
    cx = np.abs(ds.x.values - x_3035).argmin()
    cy = np.abs(ds.y.values - y_3035).argmin()
    
    half_size = 32
    y_start = max(0, cy - half_size)
    y_end = min(ds.sizes['y'], cy + half_size)
    x_start = max(0, cx - half_size)
    x_end = min(ds.sizes['x'], cx + half_size)
    
    # Build 3 days (T=3) tensor
    T = 3
    C = 18
    H, W = y_end - y_start, x_end - x_start
    
    raw_tensor = np.zeros((T, C, H, W), dtype=np.float32)
    
    vars_order = [
         'elevation_mean', 'slope_mean', 'CLC_2018_forest_proportion', 
         'CLC_2018_scrub_proportion', 'CLC_2018_agricultural_proportion', 
         'dist_to_roads_mean', 'popdens_2018', 'is_waterbody', 
         't2m_mean', 'RH_min', 'wind_speed_mean', 'total_precipitation_mean', 
         'NDVI', 'SWI_010', 'FWI', 'LST', 'is_holiday', 'wind_direction_mean'
    ]
    
    climate_window = features["climate_window"]  # 7 days
    # We need the last 3 days of climate window for T=3
    last_3_days = climate_window[-3:]

    # Extract time-dependent map variables ahead of time
    ndvi_map = np.zeros((H, W), dtype=np.float32)
    lst_map = np.zeros((H, W), dtype=np.float32)
    swi_map = np.zeros((H, W), dtype=np.float32)
    
    target_date = np.datetime64(date)
    for var, tgt_map in zip(['NDVI', 'LST', 'SWI_010'], [ndvi_map, lst_map, swi_map]):
        if var in ds.data_vars:
            if 'time' in ds[var].dims:
                tgt_map[:] = ds[var].sel(time=target_date, method="nearest").isel(y=slice(y_start, y_end), x=slice(x_start, x_end)).values
            else:
                tgt_map[:] = ds[var].isel(y=slice(y_start, y_end), x=slice(x_start, x_end)).values

    for c, var in enumerate(vars_order):
        # 1. Static Topo/LandCover maps
        if var in ['elevation_mean', 'slope_mean', 'CLC_2018_forest_proportion', 'CLC_2018_scrub_proportion', 'CLC_2018_agricultural_proportion', 'dist_to_roads_mean', 'popdens_2018', 'is_waterbody']:
            if var in ds.data_vars and 'time' not in ds[var].dims:
                spatial_map = ds[var].isel(y=slice(y_start, y_end), x=slice(x_start, x_end)).values
                for t in range(T):
                    raw_tensor[t, c, :, :] = spatial_map
            elif "CLC_2018" in var:
                mapped_var = var.replace("2018_", "current_")  # Quick fallback if older datacube is used
                if mapped_var in ds.data_vars:
                    spatial_map = ds[mapped_var].isel(y=slice(y_start, y_end), x=slice(x_start, x_end)).values
                    for t in range(T):
                        raw_tensor[t, c, :, :] = spatial_map
        
        # 2. Time-dependent maps from Datacube
        elif var == 'NDVI':
            for t in range(T): raw_tensor[t, c, :, :] = ndvi_map
        elif var == 'LST':
            for t in range(T): raw_tensor[t, c, :, :] = lst_map
        elif var == 'SWI_010':
            for t in range(T): raw_tensor[t, c, :, :] = swi_map
            
        # 3. Dynamic meteo inputs injected from Open-Meteo per Day
        elif var in ['t2m_mean', 'RH_min', 'wind_speed_mean', 'total_precipitation_mean', 'wind_direction_mean']:
            for t in range(T):
                val = last_3_days[t].get(var, 0.0)
                raw_tensor[t, c, :, :] = val

        # 4. Computed FWI
        elif var == 'FWI':
            val = features["features"].get("FWI", 0.0)
            for t in range(T):
                raw_tensor[t, c, :, :] = val
                
        # 5. Is Holiday
        elif var == 'is_holiday':
            val = features["raw"].get("is_holiday", 0.0)
            for t in range(T):
                raw_tensor[t, c, :, :] = val

    # Pad if edge of map
    if H < 64 or W < 64:
        padded_tensor = np.zeros((T, C, 64, 64), dtype=np.float32)
        # Center the small patch inside the 64x64
        y_offset = (64 - H) // 2
        x_offset = (64 - W) // 2
        padded_tensor[:, :, y_offset:y_offset+H, x_offset:x_offset+W] = raw_tensor
        raw_tensor = padded_tensor
        H, W = 64, 64

    # Normalize (shape: T, C, H, W -> T*H*W, C)
    scaler = get_scaler()
    if scaler is not None:
        flat = raw_tensor.transpose(0, 2, 3, 1).reshape(-1, C)
        
        # We must align exactly with the scaler columns!
        # The scaler was trained on SCALER_COLUMNS (17 cols), not 18 cols.
        # Wait, SCALER_COLUMNS = [17 vars], and DEFAULT_FEATURE_VARS = [18 vars].
        # What is the difference? The 18th is usually is_holiday or is_waterbody?
        pass

    # Actually, the PyTorch PrecomputedIgnitionDataset applied the scaler differently.
    # It loaded stats['mean'] and stats['std'] directly.
    # Let's check `src/config.py` STATS_PATH
    import pickle
    stats_path = Path(__file__).resolve().parents[2] / "data" / "processed" / "iberfire_normalization_stats.pkl"
    if stats_path.exists():
        with open(stats_path, "rb") as f:
            stats = pickle.load(f)
        mean_arr = np.array(stats['mean'], dtype=np.float32).reshape(1, C, 1, 1)
        std_arr = np.array(stats['std'], dtype=np.float32).reshape(1, C, 1, 1)
        normalized_tensor = (raw_tensor - mean_arr) / std_arr
    else:
        print("WARNING: stats not found, skipping normalization.")
        normalized_tensor = raw_tensor

    # Replace NaNs
    normalized_tensor = np.nan_to_num(normalized_tensor, nan=0.0)
    
    # Return shape (1, T, C, H, W)
    return normalized_tensor[np.newaxis, ...], features

