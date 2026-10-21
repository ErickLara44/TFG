"""La cache de predicciones de propagacion: mismo AUPRC que evaluate_spread y
metadatos que coinciden con un calculo a mano."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_spread as ev
import predicciones_spread as ps
import train_spread as ts

C = ts.CANALES_V1
IDS = [900, 905, 903, 907]          # fire_id distintos del orden alfabetico a proposito


def _dataset(raiz, lado=32):
    """Parches v1 sinteticos con fire_id; el incendio 907 no arde en t0."""
    g = torch.Generator().manual_seed(3)
    for split in ("train", "val", "test"):
        (raiz / split).mkdir(parents=True)
        for i, fid in enumerate(IDS):
            x = torch.randn(3, len(C), lado, lado, generator=g)
            fs = C.index("fire_state")
            x[:, fs] = 0.0
            if fid != 907:
                x[:, fs, 10:14, 10 + i:14 + i] = 1.0
                x[0, fs, 12:14, 10 + i:14 + i] = 0.0     # el dia 0 arde menos
            y = torch.zeros(1, lado, lado)
            y[0, 14:17, 10 + i:16 + i] = 1.0
            m = torch.ones(1, lado, lado)
            m[0, 10:14, 10 + i:14 + i] = 0.0
            torch.save({"x": x, "y": y, "mascara": m, "canales": C, "fire_id": fid,
                        "t_idx": 100 + i, "rellenadas": 7 * i}, raiz / split / f"fuego_{fid}.pt")


@pytest.fixture
def entorno(tmp_path, monkeypatch):
    from src import config
    from src.features import SPREAD_FEATURES_V1
    _dataset(tmp_path / "datos")
    proc, outs = tmp_path / "proc", tmp_path / "outs"
    proc.mkdir(); outs.mkdir()
    (proc / "spread_stats.json").write_text(json.dumps(
        {k: {"mean": 0.0, "std": 1.0} for k in SPREAD_FEATURES_V1}))
    (outs / "baselines_spread.json").write_text(json.dumps(
        {k: {"test": 0.1} for k in ("quemar_lo_detectado", "dilatacion_calibrada",
                                    "logistica_por_pixel")}))
    pd.DataFrame({"fire_id": [900, 900, 905, 903, 907, 907],
                  "year": [2018, 2018, 2019, 2020, 2021, 2021]}
                 ).to_parquet(proc / "effis_fire_events.parquet")
    monkeypatch.setattr(config, "PROCESSED_DIR", proc)
    monkeypatch.setattr(config, "OUTPUTS_DIR", outs)
    ck = tmp_path / "m.pth"
    monkeypatch.setattr(sys, "argv", [
        "train_spread.py", "--arquitectura", "cnn", "--rasgos", "v1",
        "--augmentacion", "espejo_v1", "--hidden", "8", "16", "--epocas", "1",
        "--paciencia", "1", "--datos", str(tmp_path / "datos"), "--salida", str(ck),
        "--historial", str(tmp_path / "h.json")])
    ts.main()
    return tmp_path, ck


def _cli(monkeypatch, tmp, ck, *extra, split="test"):
    monkeypatch.setattr(sys, "argv", [
        "predicciones_spread.py", "--modelo", f"cnn_s1={ck}", "--split", split,
        "--datos", str(tmp / "datos"), "--salida", str(tmp / "cache"), *extra])
    ps.main()


def test_el_auprc_coincide_con_evaluate_main(entorno, monkeypatch):
    tmp, ck = entorno
    r = tmp / "r.json"
    monkeypatch.setattr(sys, "argv", ["evaluate_spread.py", "--checkpoint", str(ck),
                                      "--datos", str(tmp / "datos"), "--split", "test",
                                      "--out", str(r)])
    ev.main()
    esperado = json.loads(r.read_text())["auprc"]
    _cli(monkeypatch, tmp, ck)
    z = np.load(tmp / "cache" / "preds_cnn_s1_test.npz")
    assert abs(float(z["auprc"]) - esperado) < 1e-6
    assert z["fire_id"].dtype == np.int64 and z["p"].dtype == np.float32
    assert z["p"].shape == (4, 32, 32)
    assert z["fire_id"].tolist() == sorted(IDS)
    assert np.isnan(float(z["auprc_val_checkpoint"])) or float(z["auprc_val_checkpoint"]) >= 0
    for k in ("checkpoint", "sha256", "umbral", "arquitectura"):
        assert k in z.files
    salida = json.loads((tmp / "outs" / "predicciones_spread_auprc.json").read_text())
    assert abs(salida["cnn_s1"]["test"]["auprc"] - esperado) < 1e-6


def test_meta_contra_calculo_a_mano(entorno):
    tmp, _ = entorno
    meta = ps.metadatos_de_split(tmp / "datos" / "test")
    assert meta["fire_id"].tolist() == sorted(IDS)          # 900, 903, 905, 907
    assert meta["fire_id"].dtype == np.int64
    assert meta["anyo"].tolist() == [2018, 2020, 2019, 2021]
    assert meta["t_idx"].tolist() == [100, 102, 101, 103]
    assert meta["rellenadas"].tolist() == [0, 14, 7, 21]
    d = torch.load(tmp / "datos" / "test" / "fuego_903.pt", weights_only=False)
    j = 1
    fs, iu, iv, iw = (C.index(n) for n in ("fire_state", "wind_u", "wind_v", "FWI"))
    assert meta["fuego"].shape == (4, 3, 32, 32) and meta["fuego"].dtype == bool
    assert (meta["fuego"][j] == (d["x"][:, fs] > 0).numpy()).all()
    assert meta["fuego"][j, 0].sum() < meta["fuego"][j, 2].sum()   # los tres dias se leen
    arde = (d["x"][2, fs] > 0).numpy()
    u, v = d["x"][2, iu].numpy(), d["x"][2, iv].numpy()
    assert meta["u_t0"].dtype == np.float32
    assert np.allclose(meta["u_t0"][j], u) and np.allclose(meta["v_t0"][j], v)
    assert meta["fwi_t0"][j] == pytest.approx(d["x"][2, iw].numpy()[arde].mean(), rel=1e-5)
    assert meta["viento_t0"][j] == pytest.approx(np.hypot(u, v)[arde].mean(), rel=1e-5)
    assert np.isnan(meta["fwi_t0"][3]) and np.isnan(meta["viento_t0"][3])   # 907 no arde
    assert meta["y"].dtype == bool and meta["m"].dtype == bool
    assert meta["y"].shape == (4, 32, 32)


def test_fire_id_ausente_del_parquet_da_error_que_lo_nombra(entorno):
    from src import config
    tmp, _ = entorno
    pd.DataFrame({"fire_id": [900], "year": [2018]}).to_parquet(
        config.PROCESSED_DIR / "effis_fire_events.parquet")
    with pytest.raises(ValueError, match="903"):
        ps.metadatos_de_split(tmp / "datos" / "test")


def test_reanudable_sin_sobrescribir(entorno, monkeypatch, capsys):
    tmp, ck = entorno
    _cli(monkeypatch, tmp, ck)
    f = tmp / "cache" / "preds_cnn_s1_test.npz"
    g = tmp / "cache" / "meta_test.npz"
    antes = (f.stat().st_mtime_ns, g.stat().st_mtime_ns)
    _cli(monkeypatch, tmp, ck)
    assert (f.stat().st_mtime_ns, g.stat().st_mtime_ns) == antes
    assert "salta" in capsys.readouterr().out.lower()
    _cli(monkeypatch, tmp, ck, "--sobrescribir")
    assert f.stat().st_mtime_ns > antes[0]


def test_un_checkpoint_con_tta_se_rechaza(entorno, monkeypatch):
    tmp, ck = entorno
    d = torch.load(ck, weights_only=False)
    d["tta"] = True
    malo = tmp / "tta.pth"
    torch.save(d, malo)
    with pytest.raises(RuntimeError, match="tta"):
        ps.predecir(malo, tmp / "datos" / "test")
