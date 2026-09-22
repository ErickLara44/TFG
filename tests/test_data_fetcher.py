import asyncio
import datetime
import json

import numpy as np
import pytest

from src import features as F
from src.api import data_fetcher as df
from src.api.data_fetcher import _coalesce, _circular_mean_deg, _paired_hourly, _calendar_block


def test_coalesce_keeps_a_real_zero():
    """`x or default` convierte 0.0 grados en 20 grados. [V-D]"""
    assert _coalesce(0.0, 20.0) == 0.0
    assert _coalesce(None, 20.0) == 20.0
    assert _coalesce(13.5, 20.0) == 13.5


def test_circular_mean_of_350_and_10_is_zero_not_180():
    """La media aritmética de ángulos da el sentido opuesto. [V-06]"""
    assert _circular_mean_deg([350.0, 10.0]) == pytest.approx(0.0, abs=0.01)


def test_circular_mean_of_north_and_east_is_northeast():
    assert _circular_mean_deg([0.0, 90.0]) == pytest.approx(45.0, abs=0.01)


def test_circular_mean_empty_returns_none():
    assert _circular_mean_deg([]) is None


def test_ignition_channel_count_matches_registry():
    assert df.IGNITION_CHANNELS is F.IGNITION_CHANNELS


# --- Fix 1: el calendario varía dentro de la ventana temporal, no se
# replica desde un único día objetivo. [R35, F-07 reintroducido] ---

def test_calendar_features_vary_across_the_temporal_window():
    """Entrenamiento calcula el calendario dia a dia dentro de la ventana. Si produccion
    replica el de la fecha objetivo, una ventana que cruce un fin de semana diverge. [R35]"""
    lunes = datetime.date(2024, 8, 12)  # sabado 10, domingo 11, lunes 12
    bloque = _calendar_block("is_weekend", lunes, n_frames=3)
    assert list(bloque) == [1.0, 1.0, 0.0]


def test_calendar_block_accepts_iso_date_string_too():
    bloque = _calendar_block("is_weekend", "2024-08-12", n_frames=3)
    assert list(bloque) == [1.0, 1.0, 0.0]


def test_calendar_block_day_of_year_sin_cos_are_not_flat_across_the_window():
    """Un solo valor replicado en las 3 posiciones significaria que el `sin`
    del dia 1 y el del dia 3 del anio serian identicos, lo que solo pasa por
    casualidad. Para una ventana cualquiera deben poder distinguirse."""
    bloque = _calendar_block("day_of_year_sin", datetime.date(2024, 3, 15), n_frames=3)
    assert bloque[0] != bloque[2]


def test_calendar_block_unknown_variable_raises():
    with pytest.raises(KeyError):
        _calendar_block("not_a_calendar_var", datetime.date(2024, 1, 1), n_frames=3)


# --- Fix 2: velocidad y dirección horarias se emparejan, no se filtran por
# separado -- si no, `dirs[argmax(spd)]` puede apuntar a la hora
# equivocada. [R36] ---

def test_paired_hourly_drops_holes_and_keeps_alignment():
    speeds = [5.0, None, 20.0, 8.0]
    dirs = [10.0, 30.0, None, 200.0]

    spd, dirs_out = _paired_hourly(speeds, dirs)

    # Las horas 1 (velocidad ausente) y 2 (direccion ausente) se descartan
    # enteras, no solo el valor que falta.
    assert spd == [5.0, 8.0]
    assert dirs_out == [10.0, 200.0]

    # La hora genuinamente mas rapida entre las PAREADAS es la de
    # velocidad 8.0 (indice original 3, direccion 200.0) -- no la de
    # velocidad 20.0 (indice original 2), que quedo huerfana por no tener
    # direccion y no debe poder "ganar" el argmax.
    max_speed_direction = dirs_out[int(np.argmax(spd))]
    assert max_speed_direction == 200.0


def test_paired_hourly_with_no_holes_keeps_everything():
    speeds = [1.0, 2.0, 3.0]
    dirs = [10.0, 20.0, 30.0]
    spd, dirs_out = _paired_hourly(speeds, dirs)
    assert spd == speeds
    assert dirs_out == dirs


# --- Fix 5: cobertura para _load_ignition_stats y la forma/orden del
# tensor de ignición. ---

def test_load_ignition_stats_raises_when_missing(monkeypatch, tmp_path):
    """Sin estadisticas de normalizacion el modelo recibiria valores crudos
    sin avisar -- debe fallar alto. [F-07]"""
    monkeypatch.setattr(df, "IGNITION_STATS_PATH", tmp_path / "no_existe.json")
    monkeypatch.setattr(df, "__ignition_stats_cache", None)

    with pytest.raises(RuntimeError, match="normalización"):
        df._load_ignition_stats()


def test_load_ignition_stats_reads_the_file_once_stats_exist(monkeypatch, tmp_path):
    stats = {name: {"mean": 1.0, "std": 2.0} for name in F.IGNITION_CHANNELS}
    path = tmp_path / "ignition_stats.json"
    path.write_text(json.dumps(stats))
    monkeypatch.setattr(df, "IGNITION_STATS_PATH", path)
    monkeypatch.setattr(df, "__ignition_stats_cache", None)

    loaded = df._load_ignition_stats()
    assert loaded["elevation_mean"] == {"mean": 1.0, "std": 2.0}
    assert len(loaded) == len(F.IGNITION_CHANNELS)


def _fake_climate_records(end_date_str: str, n: int = 7) -> list[dict]:
    end = datetime.date.fromisoformat(end_date_str)
    records = []
    for i in range(n):
        d = end - datetime.timedelta(days=n - 1 - i)
        records.append({
            "date": d.isoformat(),
            "t2m_mean": 18.0, "t2m_max": 24.0, "t2m_range": 9.0,
            "RH_min": 35.0, "RH_max": 70.0,
            "wind_speed_mean": 4.0, "wind_speed_max": 9.0,
            "wind_direction_mean": 45.0, "wind_direction_at_max_speed": 90.0,
            "surface_pressure_mean": 950.0, "total_precipitation_mean": 0.0,
        })
    return records


def test_get_ignition_tensor_shape_and_channel_order(monkeypatch, tmp_path, synthetic_datacube):
    """La reivindicacion central de la Task 10: el tensor que construye la API
    tiene N_IGNITION_CHANNELS canales, en el mismo orden que IGNITION_CHANNELS.
    No depende del datacubo real: usa el datacubo sintetico de conftest.py y
    climatologia falsa, así que corre siempre (sin @pytest.mark.datacube)."""
    ds = synthetic_datacube

    # Normalizar con mean=0/std=1 hace que el valor normalizado sea el
    # crudo, así que se puede comparar directamente contra lo que
    # `_read_feature_block`/`apply_transform` deberían haber escrito.
    stats = {name: {"mean": 0.0, "std": 1.0} for name in F.IGNITION_CHANNELS}
    stats_path = tmp_path / "ignition_stats.json"
    stats_path.write_text(json.dumps(stats))
    monkeypatch.setattr(df, "IGNITION_STATS_PATH", stats_path)
    monkeypatch.setattr(df, "__ignition_stats_cache", None)
    monkeypatch.setattr(df, "get_datacube", lambda: ds)

    async def fake_fetch(lat, lon, end_date, n_days=7):
        return _fake_climate_records(end_date, n_days)

    monkeypatch.setattr(df, "fetch_climate_window", fake_fetch)

    # lat/lon que caen dentro de la celda central de la rejilla sintetica
    # (x=3_040_500, y=2_038_500 en EPSG:3035 -> celda (fil, col) = (40, 40) con
    # la convencion de BORDE de src.grid, la misma que construyo is_fire_firms),
    # así que half=32 no necesita padding: y_s=8, y_e=72, x_s=8, x_e=72.
    # Task 8: alineado data_fetcher con src.grid (antes usaba argmin, convencion
    # de CENTRO); el eje y de esta rejilla sintetica tambien se corrigio para
    # decrecer, como el datacubo real (ver tests/conftest.py).
    lat, lon = 40.2900811502625, -5.096254826536383
    date_str = "2020-06-15"  # dentro de los 40 dias del datacubo sintetico

    tensor, meta = asyncio.run(df.get_ignition_tensor(lat, lon, date_str))

    assert tensor.shape == (1, 3, F.N_IGNITION_CHANNELS, 64, 64)
    assert F.N_IGNITION_CHANNELS == 37

    py, px = 32, 32  # (cy, cx) = (40, 40) dentro del parche 64x64 sin padding
    t = 2  # último frame == día objetivo; para features estáticas da igual

    # Canal estático: orden y valor coinciden con el registro (sin /100,
    # sin desplazamiento).
    elev_idx = F.IGNITION_CHANNELS.index("elevation_mean")
    raw_elev = float(ds["elevation_mean"].isel(y=slice(8, 72), x=slice(8, 72)).values[py, px])
    assert tensor[0, t, elev_idx, py, px] == pytest.approx(raw_elev, rel=1e-4)

    # Canal de cobertura del suelo: sigue siendo una fracción [0,1], no se
    # divide por 100 otra vez.
    forest_idx = F.IGNITION_CHANNELS.index("CLC_2018_forest_proportion")
    raw_forest = float(
        ds["CLC_2018_forest_proportion"].isel(y=slice(8, 72), x=slice(8, 72)).values[py, px]
    )
    assert tensor[0, t, forest_idx, py, px] == pytest.approx(raw_forest, rel=1e-4)

    # Canal circular: wind_direction_mean expande a dos canales sin/cos,
    # exactamente en las posiciones que predice channel_names().
    sin_idx = F.IGNITION_CHANNELS.index("wind_direction_mean_sin")
    cos_idx = F.IGNITION_CHANNELS.index("wind_direction_mean_cos")
    assert tensor[0, t, sin_idx, py, px] == pytest.approx(np.sin(np.deg2rad(45.0)), abs=1e-4)
    assert tensor[0, t, cos_idx, py, px] == pytest.approx(np.cos(np.deg2rad(45.0)), abs=1e-4)


def test_get_ignition_tensor_raises_on_out_of_range_date(monkeypatch, tmp_path, synthetic_datacube):
    """Una fecha posterior al último día del datacubo debe rechazarse, no
    remaparse en silencio al mismo día de 2021. [F-07]"""
    ds = synthetic_datacube

    stats = {name: {"mean": 0.0, "std": 1.0} for name in F.IGNITION_CHANNELS}
    stats_path = tmp_path / "ignition_stats.json"
    stats_path.write_text(json.dumps(stats))
    monkeypatch.setattr(df, "IGNITION_STATS_PATH", stats_path)
    monkeypatch.setattr(df, "__ignition_stats_cache", None)
    monkeypatch.setattr(df, "get_datacube", lambda: ds)

    async def fake_fetch(lat, lon, end_date, n_days=7):
        return _fake_climate_records(end_date, n_days)

    monkeypatch.setattr(df, "fetch_climate_window", fake_fetch)

    last_day = str(ds.time.values[-1])[:10]
    future = (datetime.date.fromisoformat(last_day) + datetime.timedelta(days=5)).isoformat()

    with pytest.raises(ValueError, match="fuera del datacubo"):
        asyncio.run(df.get_ignition_tensor(40.30245750624371, -5.105215995054989, future))
