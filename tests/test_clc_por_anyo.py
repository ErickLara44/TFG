"""Cada anyo lee el ultimo CORINE cuyas imagenes no ven sus fuegos (A3, 03-12).

Ignicion usaba CLC_2018 para todos los anyos, y sus imagenes (2017-18) ya traen
quemados los fuegos de train: en las celdas que arrancaron en 2015-2017 la
clase «zona quemada» de CLC 2018 es 13-40 veces la de fondo
(outputs/fuga_clc_postincendio_firms.json). Ahora 2012-13 leen CLC_2006,
2014-18 CLC_2012 y 2019 en adelante CLC_2018. El canal conserva el nombre.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.data_ignition_improved import (IgnitionDataset, contrato_actual,
                                             contrato_de_parches)
from src.features import CLC_ACTUAL, IGNITION_FEATURES, channel_names, inventario_clc, variable_clc

RAIZ = Path(__file__).resolve().parents[1]
CLC = [v[len("CLC_2018_"):] for v in IGNITION_FEATURES if v.startswith("CLC_2018_")]
VALOR = {"2006": 0.06, "2012": 0.12, "2018": 0.18}


@pytest.mark.parametrize("anyo,inventario", [
    (2012, "CLC_2006"), (2013, "CLC_2006"), (2014, "CLC_2012"),
    (2018, "CLC_2012"), (2019, "CLC_2018"), (2024, "CLC_2018")])
def test_el_inventario_es_anterior_a_los_fuegos(anyo, inventario):
    assert inventario_clc(anyo) == inventario


def test_solo_cambian_los_canales_clc():
    assert variable_clc("CLC_2018_mine_proportion", 2013) == "CLC_2006_mine_proportion"
    assert variable_clc("t2m_mean", 2013) == "t2m_mean"
    assert variable_clc("CLC_2018_mine_proportion", 2013, "2018") == "CLC_2018_mine_proportion"
    with pytest.raises(ValueError, match="clc"):
        variable_clc("CLC_2018_mine_proportion", 2013, "2012")


def _cubo(ds, inicio, quitar=()):
    ds = ds.assign_coords(time=pd.date_range(inicio, periods=ds.sizes["time"], freq="D"))
    forma = (ds.sizes["y"], ds.sizes["x"])
    for inv, v in VALOR.items():
        for c in CLC:
            if f"CLC_{inv}_{c}" not in quitar:
                ds[f"CLC_{inv}_{c}"] = (("y", "x"), np.full(forma, v, np.float32))
    return ds.drop_vars([q for q in quitar if q in ds])


def _muestra(ds, t, clc=CLC_ACTUAL):
    d = IgnitionDataset(ds, [{"time_index": i, "split": "train"} for i in range(1, 6)],
                        spatial_mask=ds["is_spain"].values > 0.5, samples_per_epoch=0, clc=clc)
    d.samples = [{"time_index": t, "y": 40, "x": 40, "label": 0.0}]
    x, _ = d[0]
    canales = channel_names(d.feature_vars)
    return {c: float(x[-1, canales.index(f"CLC_2018_{c}"), 32, 32]) for c in CLC}


@pytest.mark.parametrize("inicio,t,inventario", [
    ("2013-12-30", 1, "2006"),   # 2013-12-31
    ("2013-12-30", 2, "2012"),   # 2014-01-01
    ("2018-12-30", 1, "2012"),   # 2018-12-31
    ("2018-12-30", 2, "2018"),   # 2019-01-01
])
def test_cada_muestra_lee_el_inventario_de_su_anyo(synthetic_datacube, inicio, t, inventario):
    leidos = _muestra(_cubo(synthetic_datacube, inicio), t)
    assert leidos == pytest.approx({c: VALOR[inventario] for c in CLC})


def test_el_modo_2018_reproduce_el_de_antes(synthetic_datacube):
    leidos = _muestra(_cubo(synthetic_datacube, "2013-12-30"), 1, clc="2018")
    assert leidos == pytest.approx({c: VALOR["2018"] for c in CLC})


def test_falta_un_inventario_y_falla_al_construir(synthetic_datacube):
    ds = _cubo(synthetic_datacube, "2013-12-30", quitar=("CLC_2006_mine_proportion",))
    with pytest.raises(ValueError, match="CLC_2006_mine_proportion"):
        IgnitionDataset(ds, [{"time_index": i, "split": "train"} for i in range(1, 6)],
                        spatial_mask=ds["is_spain"].values > 0.5, samples_per_epoch=0)


def test_el_contrato_sale_del_estado_de_los_parches(tmp_path):
    assert contrato_de_parches(tmp_path) == contrato_actual() == {
        "relleno": "media", "clc": "por_anyo", "retardo_vegetacion": 20, "radio_fuego_activo": 2}
    (tmp_path / "estado.json").write_text(json.dumps({"meses_hechos": [], "indices": {}}))
    assert contrato_de_parches(tmp_path) == {"relleno": "cero", "clc": "2018",
                                             "retardo_vegetacion": 0,
                                             "radio_fuego_activo": 0}, "FULL, el v2"
    (tmp_path / "estado.json").write_text(json.dumps({"meses_hechos": [], "indices": {},
                                                      **contrato_actual()}))
    assert contrato_de_parches(tmp_path) == contrato_actual()


def test_el_checkpoint_declara_el_inventario(tmp_path):
    from src.features import N_IGNITION_CHANNELS
    from src.models.ignition import RobustFireIgnitionModel
    from src.train import guardar_checkpoint
    model = RobustFireIgnitionModel(num_input_channels=N_IGNITION_CHANNELS,
                                    temporal_context=3, hidden_dims=[64, 128])
    model.arquitectura = "convlstm"
    guardar_checkpoint(tmp_path / "a.pth", model, 0.1, 0.5, 1, {"q90": 0.3})
    assert torch.load(tmp_path / "a.pth", weights_only=False)["clc"] == "por_anyo"
    guardar_checkpoint(tmp_path / "b.pth", model, 0.1, 0.5, 1, {"q90": 0.3},
                       {"relleno": "cero", "clc": "2018", "retardo_vegetacion": 0})
    ck = torch.load(tmp_path / "b.pth", weights_only=False)
    assert (ck["relleno"], ck["clc"], ck["retardo_vegetacion"]) == ("cero", "2018", 0)


def test_precompute_no_reanuda_encima_de_otro_contrato(tmp_path):
    out = tmp_path / "v2"
    out.mkdir()
    (out / "estado.json").write_text(json.dumps({"meses_hechos": [[2012, 1]],
                                                 "indices": {"train": 10}}))
    r = subprocess.run([sys.executable, "scripts/precompute_data.py", "--split", "temporal_strict",
                        "--all_fires", "--out_dir", str(out), "--resume"],
                       cwd=RAIZ, capture_output=True, text=True, timeout=120)
    assert r.returncode != 0
    assert "no se reanuda" in (r.stdout + r.stderr)
