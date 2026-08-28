"""
El mismo punto y la misma fecha por los dos caminos deben dar el mismo tensor.

Los siete desfases documentados en F-07 (RH media en vez de mínima, proporciones
divididas por 100, popdens de 2018 vs 2020, solar_risk constante, LST parcheada,
FWI escalar, estadísticas distintas) habrían saltado aquí el primer día. También
habría saltado el desfase reintroducido por el propio arreglo de F-07 (calendario
replicado en vez de calculado por frame, ver R35) y el de R36 (listas de viento
filtradas por separado y luego cruzadas por índice).

Este test corre contra el datacubo real (`@pytest.mark.datacube`, se salta sin
DATACUBE_PATH) y compara canal a canal. No compara predicciones ni toca ningún
checkpoint: `get_ignition_tensor` no importa el modelo, así que esto puede -- y
debe -- pasar ya, no esperar a que se reentrene nada.
"""
import asyncio
import json

import numpy as np
import pytest
import xarray as xr

from src import features as F
from src.paths import processed_dir

# Punto y fecha con datos reales: Uña de Quintana, 10 de agosto de 2024 (incendio
# real, dentro de España, dentro del rango del datacubo).
LAT, LON, DATE = 42.0874, -6.1428, "2024-08-10"

# Canales que legítimamente difieren: la API los toma de Open-Meteo en vivo y el
# entrenamiento del reanálisis del datacubo. Se comprueban por separado, con
# tolerancia en desviaciones típicas (ambos tensores llegan ya normalizados con
# las mismas stats, así que una diferencia de "sigma" es directamente el valor
# normalizado).
#
# `t2m_range` vive aquí a propósito: Open-Meteo entrega el rango físico correcto
# pero el registro declara Transform.OFFSET_K porque el datacubo lo trae
# desplazado -273.15 (ver src/features.py). La API compensa ese desplazamiento
# restando 273.15 antes de aplicar la transformación (ver
# `_read_feature_block` en src/api/data_fetcher.py) -- una compensación que
# cancela otra compensación. Es correcto, pero es exactamente la clase de cosa
# que causó F-07, así que se cubre con un test dedicado además de en este grupo.
LIVE_WEATHER_CHANNELS = {
    "t2m_mean", "t2m_max", "t2m_range", "RH_min", "RH_max",
    "wind_speed_mean", "wind_speed_max",
    "wind_direction_mean_sin", "wind_direction_mean_cos",
    "wind_direction_at_max_speed_sin", "wind_direction_at_max_speed_cos",
    "surface_pressure_mean", "total_precipitation_mean", "FWI",
}

# Umbral de plausibilidad para los canales meteorológicos en vivo, en sigma
# (los tensores ya están normalizados). Un error de unidades (factor 100) o un
# canal medio/mínimo intercambiado desplaza la media muchos ordenes de
# magnitud por encima de esto.
_SIGMA_TOLERANCE = 3.0

# Cache de proceso: construir los dos tensores implica abrir el datacubo real
# (28 GB) y llamar a la climatología en vivo de Open-Meteo. Repetirlo por cada
# función de test multiplicaría varios minutos de ejecución sin comparar nada
# nuevo, así que se construyen una sola vez y se comparten.
_TENSORS_CACHE: dict = {}


def _training_tensor(datacube_path):
    """Tensor (T=3, C=36, 64, 64) por el camino del entrenamiento, ya normalizado.

    Replica lo que hace `IgnitionDataset.__getitem__` para una muestra centrada
    en el mismo píxel y terminando en la misma fecha que resuelve la API, y
    normaliza con las mismas estadísticas (`ignition_stats.json` en
    `processed_dir()`, el mismo archivo que usa `src/api/data_fetcher.py` --
    no una copia local, que podría llevar otras cifras).
    """
    import pyproj
    from src.data.data_ignition_improved import IgnitionDataset, build_channel_stats_arrays

    ds = xr.open_dataset(datacube_path)
    to_3035 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    x3035, y3035 = to_3035.transform(LON, LAT)
    cx = int(np.abs(ds.x.values - x3035).argmin())
    cy = int(np.abs(ds.y.values - y3035).argmin())
    t_idx = int(np.abs(ds.time.values - np.datetime64(DATE)).argmin())

    mask = ds["is_spain"].values > 0.5
    dataset = IgnitionDataset(
        ds, [{"time_index": t_idx, "split": "test"}],
        spatial_mask=mask, patch_size=64, samples_per_epoch=0,
    )
    # La muestra real (t, y, x) es la que interesa comparar, no las que generó
    # el muestreo balanceado de positivos/negativos del `__init__`.
    dataset.samples = [{"time_index": t_idx, "y": cy, "x": cx, "label": 0.0}]

    x, _ = dataset[0]
    with open(processed_dir() / "ignition_stats.json") as fh:
        stats = build_channel_stats_arrays(F.IGNITION_FEATURES, json.load(fh))
    x = (x - stats["mean"].view(1, -1, 1, 1)) / stats["std"].view(1, -1, 1, 1)
    return x.numpy(), (x3035, y3035)


def _get_tensors(real_datacube_path):
    """Construye (o devuelve de cache) `(api_tensor, train_tensor, api_meta)`."""
    if "tensors" not in _TENSORS_CACHE:
        from src.api.data_fetcher import get_ignition_tensor

        api_tensor, api_meta = asyncio.run(get_ignition_tensor(LAT, LON, DATE))
        train_tensor, train_xy = _training_tensor(real_datacube_path)

        assert api_tensor.shape == (1, 3, F.N_IGNITION_CHANNELS, 64, 64), api_tensor.shape
        assert train_tensor.shape == (3, F.N_IGNITION_CHANNELS, 64, 64), train_tensor.shape

        # Mismo punto: la API resuelve x_3035/y_3035 con el mismo transformer
        # EPSG:4326->EPSG:3035 que usa `_training_tensor`. Si alguna vez
        # difirieran (un off-by-one en la búsqueda de índice, o un datacubo
        # distinto), todo lo demás compararía canales en píxeles distintos y
        # cualquier "mismatch" posterior estaría mal diagnosticado.
        assert api_meta["x_3035"] == pytest.approx(train_xy[0], abs=1e-6), (
            "La API y el entrenamiento resolvieron coordenadas x_3035 distintas "
            f"para el mismo (lat, lon): API={api_meta['x_3035']!r} "
            f"vs entrenamiento={train_xy[0]!r}. El resto de comparaciones de "
            "este módulo no son válidas si esto falla."
        )
        assert api_meta["y_3035"] == pytest.approx(train_xy[1], abs=1e-6), (
            "La API y el entrenamiento resolvieron coordenadas y_3035 distintas "
            f"para el mismo (lat, lon): API={api_meta['y_3035']!r} "
            f"vs entrenamiento={train_xy[1]!r}. El resto de comparaciones de "
            "este módulo no son válidas si esto falla."
        )

        _TENSORS_CACHE["tensors"] = (api_tensor, train_tensor, api_meta)
    return _TENSORS_CACHE["tensors"]


@pytest.mark.datacube
def test_static_channels_are_identical(real_datacube_path, monkeypatch):
    """Topografía, cobertura del suelo, distancias, población y calendario:
    todo sale del mismo datacubo en los dos caminos, así que debe coincidir
    con precisión numérica, no solo "en el mismo orden de magnitud"."""
    monkeypatch.setenv("DATACUBE_PATH", str(real_datacube_path))
    api_tensor, train_tensor, _ = _get_tensors(real_datacube_path)

    mismatches = []
    for i, name in enumerate(F.IGNITION_CHANNELS):
        if name in LIVE_WEATHER_CHANNELS:
            continue
        a = api_tensor[0, :, i]
        b = train_tensor[:, i]
        if not np.allclose(a, b, atol=1e-3, equal_nan=True):
            diff = np.abs(a - b)
            mismatches.append(
                f"{name}: API media={a.mean():.4f} vs train media={b.mean():.4f} "
                f"(diff maxima={diff.max():.4f}, diff media={diff.mean():.4f})"
            )

    assert not mismatches, (
        "Canales estaticos/de calendario que difieren entre API y entrenamiento "
        "(deberian coincidir con precision numerica, ambos leen del mismo "
        "datacubo):\n  " + "\n  ".join(mismatches)
    )


@pytest.mark.datacube
def test_t2m_range_offset_compensation_is_correct(real_datacube_path, monkeypatch):
    """Cobertura explícita del Amendment 2.

    `t2m_range` es folclore deliberado: llega del datacubo desplazada -273.15
    (una resta K-C mal hecha en su origen) y el registro la corrige con
    `Transform.OFFSET_K`. Open-Meteo entrega el rango ya correcto, así que
    `_read_feature_block` le resta 273.15 ANTES de `apply_transform` para que
    esta vuelva a sumarlos y el resultado sea el mismo número físico -- una
    compensación que cancela una compensación, a propósito, sin refactorizar
    el núcleo del registro.

    Este test aísla ese canal en vez de dejarlo entre los demás canales
    meteorológicos "en vivo": si algún día se retira una de las dos mitades de
    la compensación sin la otra, el canal se desplaza en ~273 grados -- decenas
    de sigma, no un error sutil -- y este test debe decirlo por su nombre, no
    como una línea perdida en una lista genérica de "algunos canales difieren".
    """
    monkeypatch.setenv("DATACUBE_PATH", str(real_datacube_path))
    api_tensor, train_tensor, _ = _get_tensors(real_datacube_path)

    i = F.IGNITION_CHANNELS.index("t2m_range")
    assert F.IGNITION_CHANNELS[i] == "t2m_range"

    a = api_tensor[0, :, i]
    b = train_tensor[:, i]
    a_mean, b_mean = float(a.mean()), float(b.mean())
    diff_sigma = abs(a_mean - b_mean)

    assert diff_sigma < _SIGMA_TOLERANCE, (
        f"t2m_range difiere en {diff_sigma:.2f} sigma entre API (media normalizada "
        f"{a_mean:.4f}) y entrenamiento (media normalizada {b_mean:.4f}), por encima "
        f"del limite de {_SIGMA_TOLERANCE}. Sospecha primero del par de "
        "compensaciones -273.15/+273.15 entre `_read_feature_block` (en "
        "src/api/data_fetcher.py) y `Transform.OFFSET_K` (en src/features.py): "
        "si una de las dos mitades se retira o se duplica sin la otra, este canal "
        "se desplaza ~273 grados crudos, muchas decenas de sigma tras normalizar, "
        "no un desajuste sutil."
    )


@pytest.mark.datacube
def test_live_weather_channels_are_plausible(real_datacube_path, monkeypatch):
    """No tienen por qué coincidir (fuentes distintas: reanálisis vs. Open-Meteo
    en vivo), pero sí estar en el mismo orden de magnitud. Un factor 100 en
    unidades o un canal medio/mínimo intercambiado se sale de sobra de esta
    tolerancia."""
    monkeypatch.setenv("DATACUBE_PATH", str(real_datacube_path))
    api_tensor, train_tensor, _ = _get_tensors(real_datacube_path)

    mismatches = []
    for name in sorted(LIVE_WEATHER_CHANNELS):
        i = F.IGNITION_CHANNELS.index(name)
        a = float(api_tensor[0, :, i].mean())
        b = float(train_tensor[:, i].mean())
        diff = abs(a - b)
        if diff >= _SIGMA_TOLERANCE:
            mismatches.append(
                f"{name}: API media normalizada={a:.4f} vs train media normalizada="
                f"{b:.4f}, difiere en {diff:.2f} sigma (limite {_SIGMA_TOLERANCE})"
            )

    assert not mismatches, (
        "Canales meteorologicos en vivo fuera de rango plausible frente al "
        "entrenamiento:\n  " + "\n  ".join(mismatches)
    )
