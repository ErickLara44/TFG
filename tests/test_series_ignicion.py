"""La cache de series centrales y su dataset.

La garantia que importa: el dataset de series da, para el pixel central, lo mismo
que el de parches. Si no, la LSTM entrenada desde la cache no es comparable.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.data_ignition_improved import (PrecomputedIgnitionDataset,
                                             augment_patch,
                                             build_channel_stats_arrays)
from src.data.series_ignicion import SeriesCentrales
from src.features import IGNITION_CHANNELS, IGNITION_FEATURES
from src.train import validar_series

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import extraer_series_ignicion as ext  # noqa: E402

C = len(IGNITION_CHANNELS)
T = 3
N = 10


@pytest.fixture
def stats():
    js = {c: {"mean": 0.3 + 0.1 * i, "std": 1.0 + 0.05 * i}
          for i, c in enumerate(IGNITION_CHANNELS)}
    return build_channel_stats_arrays(IGNITION_FEATURES, js)


@pytest.fixture
def parches(tmp_path):
    """N parches sinteticos en tmp_path/val, con la clave y como en disco: (1,)."""
    g = torch.Generator().manual_seed(0)
    d = tmp_path / "val"
    d.mkdir()
    for n in range(N):
        torch.save({"x": torch.randn(T, C, 64, 64, generator=g),
                    "y": torch.tensor([float(n % 2)])}, d / f"patch_{n}.pt")
    return d


@pytest.fixture(autouse=True)
def sin_esperas(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)


def _npz(tmp_path, split_dir, stats, canales=None):
    r = ext.extraer_split(split_dir, stats["fill"])
    ruta = tmp_path / "series.npz"
    np.savez(ruta, val_x=r["x"], val_y=r["y"], val_parche=r["parche"],
             canales=np.array(canales if canales is not None else IGNITION_CHANNELS))
    return ruta


def test_la_serie_es_el_centro_del_parche_ya_rellenado(parches, stats):
    # un canal con relleno distinto de 0, para que el test discrimine
    c = int(torch.nonzero(stats["fill"]).flatten()[0])
    d = torch.load(parches / "patch_4.pt")
    d["x"][1, c, 32, 32] = float("nan")
    torch.save(d, parches / "patch_4.pt")

    r = ext.extraer_split(parches, stats["fill"])

    i = list(r["parche"]).index(4)
    assert r["x"].shape == (N, T, C) and r["x"].dtype == np.float32
    assert r["y"].shape == (N,) and r["parche"].dtype == np.int64
    assert r["x"][i, 1, c] == pytest.approx(float(stats["fill"][c]))
    assert float(stats["fill"][c]) != 0.0


def test_sin_augmentar_la_cache_da_lo_mismo_que_el_dataset_de_parches(
        parches, stats, tmp_path):
    ruta = _npz(tmp_path, parches, stats)
    series = SeriesCentrales(ruta, "val", stats, augment=False)
    ref = PrecomputedIgnitionDataset(parches, list(range(N)), stats=stats, augment=False)

    for i in range(N):
        xs, ys = series[i]
        xr, yr = ref[i]
        assert xs.shape == (T, C, 1, 1)
        assert torch.equal(xs[..., 0, 0], xr[..., 32, 32])
        assert ys.shape == yr.shape and ys.dtype == yr.dtype
        assert torch.equal(ys, yr)
    assert len(series) == N and series.etiquetas().shape == (N,)


def test_un_ilegible_no_se_sustituye_por_un_vecino(parches, stats, monkeypatch):
    original = torch.load

    def falla_el_3(ruta, *a, **k):
        if Path(ruta).name == "patch_3.pt":
            raise OSError("bloque ilegible")
        return original(ruta, *a, **k)

    monkeypatch.setattr(torch, "load", falla_el_3)
    r = ext.extraer_split(parches, stats["fill"], max_fraccion=0.5)

    assert 3 not in r["parche"]
    assert r["ilegibles"] == [3]
    assert len(r["parche"]) == N - 1


def test_mas_del_uno_por_ciento_de_ilegibles_aborta(parches, stats, monkeypatch):
    original = torch.load

    def fallan(ruta, *a, **k):
        if Path(ruta).name in ("patch_3.pt", "patch_5.pt"):
            raise OSError("bloque ilegible")
        return original(ruta, *a, **k)

    monkeypatch.setattr(torch, "load", fallan)
    with pytest.raises(RuntimeError, match="ilegibles"):
        ext.extraer_split(parches, stats["fill"])


def test_la_augmentacion_gira_el_viento_igual_que_en_el_parche(
        parches, stats, tmp_path):
    ruta = _npz(tmp_path, parches, stats)
    series = SeriesCentrales(ruta, "val", stats, augment=True)
    ref = PrecomputedIgnitionDataset(parches, list(range(N)), stats=stats, augment=True)
    series._rng = np.random.default_rng(3)
    ref._rng = np.random.default_rng(3)
    espejo = np.random.default_rng(3)   # los mismos sorteos, para localizar el pixel

    transformados = 0
    for i in range(N):
        fx, fy, k = (bool(espejo.random() > 0.5), bool(espejo.random() > 0.5),
                     int(espejo.integers(0, 4)))
        marca = torch.zeros(1, C, 64, 64)
        marca[0, 0, 32, 32] = 1.0
        r, c = [int(v[0]) for v in torch.where(
            augment_patch(marca, fx, fy, k)[0, 0] == 1.0)]
        transformados += (fx or fy or k > 0)

        xs, _ = series[i]
        xr, _ = ref[i]
        assert torch.allclose(xs[..., 0, 0], xr[..., r, c], atol=1e-6), i
    assert transformados > 0, "ninguna muestra se transformo: el test no discrimina"


def test_series_solo_con_la_lstm(parches, stats, tmp_path):
    ruta = _npz(tmp_path, parches, stats)
    with pytest.raises(SystemExit, match="lstm"):
        validar_series("cnn", str(ruta))
    validar_series("lstm", str(ruta))
    validar_series("cnn", None)


def test_una_cache_de_otro_registro_de_canales_se_rechaza(parches, stats, tmp_path):
    ruta = _npz(tmp_path, parches, stats, canales=IGNITION_CHANNELS[:-1])
    with pytest.raises(SystemExit, match="canales"):
        validar_series("lstm", str(ruta))
