"""Junto al borde del cubo el parche sigue centrado en el pixel etiquetado.

La ventana se desplazaba para medir 64x64 y la etiqueta quedaba lejos de
(32,32), que es donde lee la cabeza y lo que conserva el aumento centrado (A2 de
la auditoria del 21-11). Ahora lo que cae fuera del cubo se completa con NaN y
se rellena como cualquier hueco.
"""
import numpy as np
import pytest

from src.data.data_ignition_improved import IgnitionDataset
from src.features import IGNITION_CHANNELS, channel_names


def _con_stats(d):
    # Las estadisticas reales viven en el disco; para el relleno basta con medias.
    d._IgnitionDataset__stats_cache = {c: {"mean": 0.5, "std": 1.0}
                                       for c in channel_names(d.feature_vars)}
    return d


@pytest.mark.parametrize("cy,cx", [(3, 40), (40, 2), (78, 77), (0, 0), (40, 40)])
def test_el_pixel_etiquetado_queda_en_el_centro(synthetic_datacube, cy, cx):
    ds = synthetic_datacube
    mask = ds["is_spain"].values > 0.5
    d = IgnitionDataset(ds, [{"time_index": i, "split": "train"} for i in range(3, 6)],
                        spatial_mask=mask, samples_per_epoch=0)
    _con_stats(d)
    t = 4
    d.samples = [{"time_index": t, "y": cy, "x": cx, "label": 0.0}]
    x, _ = d[0]
    assert tuple(x.shape[-2:]) == (64, 64)

    canales = channel_names(d.feature_vars)
    for var in ("elevation_mean", "t2m_mean"):
        c = canales.index(var)
        real = ds[var].values[cy, cx] if "time" not in ds[var].dims else ds[var].values[t, cy, cx]
        assert float(x[-1, c, 32, 32]) == pytest.approx(float(real), rel=1e-5), var
    assert not np.isnan(x.numpy()).any()


def test_fuera_del_cubo_va_el_relleno(synthetic_datacube):
    ds = synthetic_datacube
    mask = ds["is_spain"].values > 0.5
    d = IgnitionDataset(ds, [{"time_index": i, "split": "train"} for i in range(3, 6)],
                        spatial_mask=mask, samples_per_epoch=0)
    _con_stats(d)
    d.samples = [{"time_index": 4, "y": 3, "x": 40, "label": 0.0}]
    x, _ = d[0]
    c = channel_names(d.feature_vars).index("CLC_2018_forest_proportion")
    # Filas 0..28 del parche caen por encima del cubo (cy - 32 = -29).
    assert float(x[-1, c, :29].abs().max()) == 0.0
    p = channel_names(d.feature_vars).index("surface_pressure_mean")
    assert float(x[-1, p, :29].min()) == 0.5, "las dinamicas, con su media"


def test_la_api_centra_el_borde_igual_que_el_entrenamiento(monkeypatch, tmp_path,
                                                           synthetic_datacube):
    """A1: la API centraba el RECORTE en el parche ("dy = (64-H)//2") y rellenaba
    con 0 crudo, asi que en el borde el pixel pedido no caia en (32,32)."""
    import asyncio
    import json

    import pyproj

    import src.api.data_fetcher as df
    from tests.test_higiene_fetcher import _fake_climate_records

    ds = synthetic_datacube
    fil, col = 3, 40
    lon, lat = pyproj.Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True) \
        .transform(float(ds.x.values[col]) + 500.0, float(ds.y.values[fil]) - 500.0)  # centro de la celda

    stats = {c: {"mean": 0.0, "std": 1.0} for c in IGNITION_CHANNELS}
    ruta = tmp_path / "ignition_stats.json"
    ruta.write_text(json.dumps(stats))
    monkeypatch.setattr(df, "IGNITION_STATS_PATH", ruta)
    monkeypatch.setattr(df, "__ignition_stats_cache", None)
    monkeypatch.setattr(df, "get_datacube", lambda: ds)

    async def fake_fetch(lat, lon, end_date, n_days=7):
        return _fake_climate_records(end_date, n_days)
    monkeypatch.setattr(df, "fetch_climate_window", fake_fetch)

    api, _ = asyncio.run(df.get_ignition_tensor(lat, lon, "2020-06-15"))
    c = IGNITION_CHANNELS.index("elevation_mean")
    assert float(api[0, -1, c, 32, 32]) == pytest.approx(float(ds["elevation_mean"].values[fil, col]))

    mask = ds["is_spain"].values > 0.5
    d = _con_stats(IgnitionDataset(ds, [{"time_index": i, "split": "train"} for i in range(3, 6)],
                                   spatial_mask=mask, samples_per_epoch=0))
    d._IgnitionDataset__stats_cache = stats
    t = int(np.abs(ds.time.values - np.datetime64("2020-06-15")).argmin())
    d.samples = [{"time_index": t, "y": fil, "x": col, "label": 0.0}]
    x, _ = d[0]
    np.testing.assert_allclose(api[0, -1, c], x[-1, c].numpy(), rtol=1e-6)


def test_un_punto_fuera_del_cubo_falla(monkeypatch, synthetic_datacube):
    """G6: celda_desde_xy no recorta y la API no lo comprobaba."""
    import asyncio
    import src.api.data_fetcher as df
    monkeypatch.setattr(df, "get_datacube", lambda: synthetic_datacube)
    with pytest.raises(ValueError, match="fuera de la rejilla del datacubo"):
        asyncio.run(df.get_ignition_tensor(60.0, 20.0, "2020-06-15"))
