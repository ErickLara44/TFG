import numpy as np
import pytest

from src.data.data_ignition_improved import IgnitionDataset


def _indices(ds, n=30):
    return [{"time_index": i, "split": "train"} for i in range(3, 3 + n)]


def test_spatial_mask_is_required(synthetic_datacube):
    """Sin máscara territorial, el 54 % de los negativos caían en el mar. [F-01]"""
    with pytest.raises(ValueError, match="spatial_mask"):
        IgnitionDataset(
            synthetic_datacube,
            _indices(synthetic_datacube),
            spatial_mask=None,
        )


def test_all_samples_fall_inside_the_mask(synthetic_datacube):
    ds = synthetic_datacube
    mask = ds["is_spain"].values > 0.5

    dataset = IgnitionDataset(
        ds, _indices(ds), spatial_mask=mask, samples_per_epoch=0
    )

    assert len(dataset.samples) > 0
    for s in dataset.samples:
        assert mask[s["y"], s["x"]], f"muestra en ({s['y']},{s['x']}) fuera de la máscara"


def test_physics_filter_applies_to_negatives_too(synthetic_datacube):
    """Filtrar solo los positivos deja al modelo aprender la frontera del filtro. [F-02]"""
    ds = synthetic_datacube.copy(deep=True)
    mask = ds["is_spain"].values > 0.5

    dataset = IgnitionDataset(
        ds, _indices(ds), spatial_mask=mask,
        samples_per_epoch=0, apply_physics_filter=True,
    )

    fwi = ds["FWI"].values
    swi = ds["SWI_001"].values
    rh = ds["RH_min"].values

    for s in dataset.samples:
        t_label = s["time_index"] + 1
        y, x = s["y"], s["x"]
        assert fwi[t_label, y, x] >= 1.0
        assert swi[t_label, y, x] <= 80.0
        assert rh[t_label, y, x] <= 90.0


def test_negatives_never_coincide_with_fire(synthetic_datacube):
    ds = synthetic_datacube
    mask = ds["is_spain"].values > 0.5
    fire = ds["is_fire"].values > 0

    dataset = IgnitionDataset(ds, _indices(ds), spatial_mask=mask, samples_per_epoch=0)

    for s in dataset.samples:
        if s["label"] == 0.0:
            assert not fire[s["time_index"] + 1, s["y"], s["x"]]


def test_sampling_is_reproducible(synthetic_datacube):
    """Regenerar el dataset con las mismas entradas debe dar las mismas muestras.
    Sin esto, un default_rng(42) reintroducido dentro de un bucle pasaria inadvertido."""
    ds = synthetic_datacube
    mask = ds["is_spain"].values > 0.5
    idx = _indices(ds)

    a = IgnitionDataset(ds, idx, spatial_mask=mask, samples_per_epoch=0)
    b = IgnitionDataset(ds, idx, spatial_mask=mask, samples_per_epoch=0)

    assert len(a.samples) == len(b.samples)
    assert a.samples == b.samples


def test_realized_ratio_is_exposed(synthetic_datacube):
    """El ratio conseguido es un dato consultable, no solo un print. [R22]"""
    ds = synthetic_datacube
    mask = ds["is_spain"].values > 0.5
    dataset = IgnitionDataset(ds, _indices(ds), spatial_mask=mask,
                              samples_per_epoch=0, balance_ratio=2.0)

    assert dataset.n_positive > 0
    assert dataset.realized_ratio == pytest.approx(
        dataset.n_negative / dataset.n_positive
    )
