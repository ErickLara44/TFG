"""Cableado del diagnostico de propagacion con una cache sintetica pequenya.

Las metricas ya las prueba test_diagnostico_spread.py; aqui solo se comprueba que
el script las junta bien: secciones, techo, ensemble, error de fire_id, figuras.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import diagnostico_propagacion as dp  # noqa: E402

N = 8
FIRES = list(range(100, 100 + N))


def _meta(split, rng):
    fuego = np.zeros((N, 3, 32, 32), bool)
    y = np.zeros((N, 32, 32), bool)
    m = np.ones((N, 32, 32), bool)
    for i in range(N):
        fuego[i, :, 10, 10] = True
        fuego[i, 2, 10, 11] = (i % 2 == 0)
        y[i, 12, 12] = False
        y[i, 10, 9] = True            # distancia 1
        y[i, 9, 9] = i % 3 == 0       # diagonal
    m &= ~fuego[:, 2]
    u = np.full((N, 32, 32), 1.0, np.float32)
    v = np.full((N, 32, 32), 0.5, np.float32)
    return dict(fire_id=np.array(FIRES), t_idx=np.arange(N), rellenadas=np.zeros(N, int),
                y=y, m=m, fuego=fuego, u_t0=u, v_t0=v,
                fwi_t0=rng.uniform(5, 40, N).astype(np.float32),
                viento_t0=rng.uniform(1, 9, N).astype(np.float32),
                anyo=np.array([2018 + i % 3 for i in range(N)]))


@pytest.fixture
def cache(tmp_path):
    rng = np.random.default_rng(0)
    for split in ("val", "test"):
        meta = _meta(split, rng)
        np.savez(tmp_path / f"meta_{split}.npz", **meta)
        base = rng.random((N, 32, 32)).astype(np.float32)
        modelos = {"convlstm_s42": base, "convlstm_s1": base.copy(), "convlstm_s2": base.copy(),
                   "convlstm_s3": rng.random((N, 32, 32)).astype(np.float32)}
        if split == "val":
            modelos.update({"cnn_s42": rng.random((N, 32, 32)).astype(np.float32),
                            "cnn_s1": rng.random((N, 32, 32)).astype(np.float32)})
        for nombre, p in modelos.items():
            np.savez(tmp_path / f"preds_{nombre}_{split}.npz", fire_id=meta["fire_id"], p=p,
                     umbral=0.5, auprc=0.0)
    return tmp_path


@pytest.fixture
def dias():
    return {"por_incendio": {str(f): {"n_dias": 1 if i % 2 else 3} for i, f in enumerate(FIRES)}}


def test_json_tiene_secciones_y_claves(cache, dias):
    res, _, _ = dp.diagnostico(cache, dias, n_boot=20)
    assert set(res) >= {"paso0", "paso1", "errores", "viento", "h1_ensemble", "modelos_usados"}
    assert set(res["paso0"]) == {"test", "val"}
    p0 = res["paso0"]["test"]
    assert set(p0) >= {"ic_bootstrap", "alcanzables", "techo_una_celda", "por_horizonte"}
    assert {"convlstm_s42", "media"} <= set(p0["ic_bootstrap"])
    assert set(p0["por_horizonte"]) == {"1 dia", ">1 dia"}
    assert set(res["paso1"]) >= {"casillas_nuevas", "horizonte", "fuego_previo", "distancia",
                                 "fwi_terciles", "viento_terciles", "anyo"}
    assert "diferencia_convlstm_menos_cnn" in res["paso1"]["horizonte"]
    assert res["paso1"]["muestras_fuego_previo"] == {"si": N, "no": 0}
    assert set(res["errores"]) >= {"top20_fn", "top20_fp", "fn_lejos", "fp_borde", "fp_sotavento"}
    assert len(res["viento"]["bins"]) == 4
    assert "supera_0_03" in res["h1_ensemble"]
    json.dumps(dp._limpio(res))
    # los split de test no llevan paso1 ni h1 (solo val)
    assert res["modelos_usados"]["test"] == ["convlstm_s1", "convlstm_s2", "convlstm_s3", "convlstm_s42"]


def test_techo_una_celda_vale_uno_si_todo_esta_a_distancia_uno():
    fuego = np.zeros((2, 32, 32), bool)
    fuego[:, 10, 10] = True
    Y = np.zeros_like(fuego); Y[:, 10, 11] = True; Y[:, 11, 11] = True
    M = ~fuego
    assert dp.techo_una_celda(Y, M, fuego)["auprc"] == pytest.approx(1.0)


def test_techo_baja_si_hay_positivas_lejos():
    fuego = np.zeros((1, 32, 32), bool); fuego[0, 10, 10] = True
    Y = np.zeros_like(fuego); Y[0, 10, 11] = True; Y[0, 20, 20] = True
    assert dp.techo_una_celda(Y, ~fuego, fuego)["auprc"] < 1.0


def test_ensemble_de_dos_identicos_da_su_auprc(cache):
    meta = dp.cargar_meta(cache, "val")
    preds = dp.cargar_preds(cache, "val", meta)
    from src.models import diagnostico_spread as dg
    solo = dg.auprc_celdas(meta["y"], preds["convlstm_s1"]["p"], meta["m"])["auprc"]
    dos = dg.auprc_celdas(meta["y"], np.mean([preds["convlstm_s1"]["p"],
                                              preds["convlstm_s2"]["p"]], axis=0), meta["m"])["auprc"]
    assert dos == pytest.approx(solo)
    h1 = dp.h1_ensemble(meta, preds)
    assert len(h1["ensembles_de_3"]) == 4
    assert h1["individuales"]["convlstm_s1"] == pytest.approx(h1["individuales"]["convlstm_s2"])


def test_fire_id_sin_n_dias_falla_nombrandolo(cache, dias):
    del dias["por_incendio"]["103"]
    with pytest.raises(ValueError, match="103"):
        dp.diagnostico(cache, dias, n_boot=5)


def test_preds_con_otro_orden_fallan(cache):
    z = dict(np.load(cache / "preds_cnn_s1_val.npz"))
    z["fire_id"] = z["fire_id"][::-1]
    np.savez(cache / "preds_cnn_s1_val.npz", **z)
    meta = dp.cargar_meta(cache, "val")
    with pytest.raises(ValueError, match="cnn_s1"):
        dp.cargar_preds(cache, "val", meta)


def test_main_escribe_json_y_figuras(cache, dias, tmp_path, monkeypatch):
    dpath = tmp_path / "dias.json"; dpath.write_text(json.dumps(dias))
    salida = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["x", "--cache", str(cache), "--dias", str(dpath),
                                      "--json", str(salida / "d.json"),
                                      "--figuras", str(salida / "fig"), "--n-boot", "5"])
    dp.main()
    assert (salida / "d.json").stat().st_size > 0
    for f in ("fn_top20.png", "fp_top20.png"):
        assert (salida / "fig" / f).stat().st_size > 1000
