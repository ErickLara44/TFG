"""Las muestras de propagacion v2: 30 canales, con la orientacion completa."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from src.features import SPREAD_FEATURES

ESPERADOS = list(SPREAD_FEATURES) + ["fire_state"]


def _dir_v2():
    base = os.environ.get("IBERFIRE_PROCESSED_DIR")
    if not base:
        pytest.skip("IBERFIRE_PROCESSED_DIR no definido")
    d = Path(base) / "patches" / "spread_effis_v2"
    if not d.exists():
        pytest.skip(f"parches v2 no generados en {d}")
    return d


@pytest.mark.datacube
def test_las_muestras_v2_traen_los_treinta_canales():
    for split in ("train", "val", "test"):
        f = sorted((_dir_v2() / split).glob("fuego_*.pt"))
        assert f, f"no hay muestras en {split}"
        d = torch.load(f[0], weights_only=False)
        assert d["canales"] == ESPERADOS
        assert d["x"].shape == (3, len(ESPERADOS), 32, 32)


@pytest.mark.datacube
def test_la_orientacion_no_quedo_rellenada_a_cero_en_masa():
    """Modo de fallo 5 del plan: si los nueve canales de orientacion vienen a
    0,0 en una celda, esa celda miente diciendo 'ni orientada ni llana'."""
    i0 = ESPERADOS.index("aspect_1")
    ceros = total = 0
    for f in sorted((_dir_v2() / "train").glob("fuego_*.pt"))[:200]:
        a = torch.load(f, weights_only=False)["x"][-1, i0:i0 + 9].numpy()
        ceros += int((np.abs(a).sum(axis=0) < 1e-6).sum())
        total += a.shape[-1] * a.shape[-2]
    assert ceros / total < 0.05, (
        f"{ceros / total:.1%} de las celdas tienen los nueve canales de "
        f"orientacion a cero: ni orientadas ni llanas, que es imposible."
    )


def test_apuntar_a_los_parches_v1_falla_ruidosamente(tmp_path):
    """Modo de fallo 3 del plan: `spread_effis` y `spread_effis_v2` se parecen
    demasiado. Un --datos mal puesto entrenaria con los canales desalineados y
    sin un solo aviso, porque 24 canales entran en un modelo de 30 recortando."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_spread import MuestrasSpread

    viejo = ["elevation_mean", "slope_mean", "aspect_4", "fire_state"]
    torch.save({"x": torch.zeros(3, len(viejo), 32, 32),
                "y": torch.zeros(1, 32, 32),
                "mascara": torch.ones(1, 32, 32),
                "canales": viejo}, tmp_path / "fuego_1.pt")

    uno = torch.ones(1, len(ESPERADOS), 1, 1)
    with pytest.raises(RuntimeError, match="canales"):
        MuestrasSpread(tmp_path, uno, uno)
