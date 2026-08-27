import numpy as np
import pytest

from src import features as F
from src.data.data_ignition_improved import IgnitionDataset


def test_getitem_emits_one_channel_per_registry_channel(synthetic_datacube):
    """34 features pero 36 canales: las 2 direcciones de viento ocupan sin+cos. [V-04]"""
    ds = synthetic_datacube
    mask = ds["is_spain"].values > 0.5
    dataset = IgnitionDataset(
        ds,
        [{"time_index": i, "split": "train"} for i in range(3, 20)],
        patch_size=16,
        spatial_mask=mask,
    )
    dataset.samples = [{"time_index": 10, "y": 40, "x": 40, "label": 1.0}]

    x, y = dataset[0]

    assert x.shape[1] == F.n_channels(F.IGNITION_FEATURES) == 35
    assert x.shape[0] == dataset.temporal_context
