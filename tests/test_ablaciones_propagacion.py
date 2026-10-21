"""La CNN y la LSTM de propagacion, como recortes de la ConvLSTM.

La CNN es la ConvLSTM sin recurrencia (solo el ultimo dia); la LSTM es la
ConvLSTM con nucleo 1x1 (solo el pixel, mas los rasgos del frente). Lo que va
despues del codificador es identico en la CNN, para aislar lo que se quita.
"""
import pytest
import torch

from src.models.prop import (ARQUITECTURAS_PROPAGACION, RobustFireSpreadModel,
                             SpreadCNN, SpreadLSTM, construir_modelo_propagacion)

C = 24


@pytest.fixture(autouse=True)
def _semilla():
    torch.manual_seed(0)


def test_los_tres_dan_un_mapa_de_logits():
    x = torch.randn(2, 3, C, 32, 32)
    for arq in ARQUITECTURAS_PROPAGACION:
        m = construir_modelo_propagacion(arq, C, [8, 16]).eval()
        assert m.arquitectura == arq
        entrada = torch.cat([x, torch.randn(2, 3, 5, 32, 32)], 2) if arq == "lstm" else x
        assert m(entrada)["spread_probability"].shape == (2, 1, 32, 32)


def test_la_fabrica_de_la_convlstm_es_la_clase_original():
    assert type(construir_modelo_propagacion("convlstm", C, [8, 16])) is RobustFireSpreadModel
    assert isinstance(construir_modelo_propagacion("cnn", C, [8, 16]), SpreadCNN)
    assert isinstance(construir_modelo_propagacion("lstm", C, [8, 16]), SpreadLSTM)
    with pytest.raises(ValueError, match="gru"):
        construir_modelo_propagacion("gru", C, [8, 16])


def test_la_cnn_no_ve_los_dias_anteriores():
    m = construir_modelo_propagacion("cnn", C, [8, 16]).eval()
    x = torch.randn(2, 3, C, 32, 32)
    x2 = x.clone()
    x2[:, :-1] += torch.randn_like(x2[:, :-1])
    assert torch.equal(m(x)["spread_probability"], m(x2)["spread_probability"])
    x3 = x.clone()
    x3[:, -1] += 1.0
    assert not torch.allclose(m(x)["spread_probability"], m(x3)["spread_probability"])


def test_la_cnn_comparte_todo_salvo_el_codificador_con_la_convlstm():
    a = set(construir_modelo_propagacion("convlstm", C, [8, 16]).state_dict())
    b = set(construir_modelo_propagacion("cnn", C, [8, 16]).state_dict())
    assert ({k for k in a if not k.startswith("multiscale_lstm.")}
            == {k for k in b if not k.startswith("multiscale_lstm.")})
    assert a != b


def test_la_lstm_es_estrictamente_por_pixel():
    m = construir_modelo_propagacion("lstm", C, [8, 16]).eval()
    x = torch.randn(1, 3, 29, 32, 32)
    x2 = x.clone()
    x2[0, :, :C, 5, 7] += 1.0
    d = (m(x)["spread_probability"] - m(x2)["spread_probability"]).abs()[0, 0]
    assert d[5, 7] > 0 and d.sum() == d[5, 7]


def test_la_lstm_lee_los_rasgos_del_ultimo_instante():
    m = construir_modelo_propagacion("lstm", C, [8, 16]).eval()
    x = torch.randn(2, 3, C + 5, 16, 16)
    base = m(x)["spread_probability"]
    x2 = x.clone()
    x2[:, :-1, C:] += torch.randn_like(x2[:, :-1, C:])
    assert torch.equal(m(x2)["spread_probability"], base)
    x3 = x.clone()
    x3[:, -1, C:] += 1.0
    assert not torch.allclose(m(x3)["spread_probability"], base)


# ---------------------------------------------------------------- Task 7
import sys
from pathlib import Path

import numpy as np

from src.models.spread_baselines import RASGOS_FRENTE, rasgos_por_pixel
from src.models.spread_checkpoint import guardar_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_spread as ev  # noqa: E402
import train_spread as ts  # noqa: E402


def _parches(tmp_path, n=2, lado=32):
    """Parches v1 sinteticos, cada uno con un frente en un sitio distinto."""
    g = torch.Generator().manual_seed(1)
    c = ts.CANALES_V1
    for i in range(n):
        x = torch.randn(3, len(c), lado, lado, generator=g)
        x[:, c.index("fire_state")] = 0.0
        x[:, c.index("fire_state"), 4 + 3 * i:9 + 3 * i, 6:12] = 1.0
        torch.save({"x": x, "y": torch.zeros(1, lado, lado),
                    "mascara": torch.ones(1, lado, lado), "canales": c},
                   tmp_path / f"fuego_{i}.pt")
    return c


def _ceros_unos():
    return torch.zeros(5), torch.ones(5)


def test_los_rasgos_se_calculan_despues_del_espejo(tmp_path):
    c = _parches(tmp_path)
    media, desv = ts.tensores_de_normalizacion(
        {k: {"mean": 0.0, "std": 1.0} for k in c[:-1]}, rasgos=c[:-1])
    ds = ts.MuestrasSpread(tmp_path, media, desv, transformaciones=(0, ts.ESPEJO_V1),
                           canales=c, rasgos_frente=_ceros_unos())
    n = len(ds.items)
    x_crudo, y, m = ds.items[0]
    x_esp, _, _ = ts.espejo_v1(x_crudo, y, m, c)
    fuego = (x_esp[-1, c.index("fire_state")] > 0).numpy()
    esperado = rasgos_por_pixel(x_esp.numpy(), fuego, c)[..., :5]
    vista = ds[n][0]                      # indice n = primera muestra, espejo
    obtenido = vista[-1, -5:].permute(1, 2, 0).numpy()
    np.testing.assert_allclose(obtenido, esperado, rtol=1e-5, atol=1e-5)
    # y no es el rasgo de la vista sin espejar
    sin = rasgos_por_pixel(x_crudo.numpy(),
                           (x_crudo[-1, c.index("fire_state")] > 0).numpy(), c)[..., :5]
    assert not np.allclose(sin, esperado)


def test_la_muestra_con_rasgos_trae_29_canales(tmp_path):
    c = _parches(tmp_path)
    media, desv = ts.tensores_de_normalizacion(
        {k: {"mean": 0.0, "std": 1.0} for k in c[:-1]}, rasgos=c[:-1])
    ds = ts.MuestrasSpread(tmp_path, media, desv, canales=c, rasgos_frente=_ceros_unos())
    assert ds[0][0].shape == (3, 29, 32, 32)
    # repetidos en los T instantes
    assert torch.equal(ds[0][0][0, -5:], ds[0][0][-1, -5:])
    sin = ts.MuestrasSpread(tmp_path, media, desv, canales=c)
    assert sin[0][0].shape == (3, 24, 32, 32)


def test_estadisticas_rasgos_son_media_y_desv_de_todas_las_celdas(tmp_path):
    c = _parches(tmp_path)
    media, desv = ts.tensores_de_normalizacion(
        {k: {"mean": 0.0, "std": 1.0} for k in c[:-1]}, rasgos=c[:-1])
    ds = ts.MuestrasSpread(tmp_path, media, desv, canales=c)
    mu, sd = ts.estadisticas_rasgos(ds.items, c)
    assert mu.shape == sd.shape == (5,) and mu.dtype == sd.dtype == torch.float32
    todo = np.concatenate([
        rasgos_por_pixel(x.numpy(), (x[-1, c.index("fire_state")] > 0).numpy(), c)[..., :5]
        .reshape(-1, 5) for x, _, _ in ds.items])
    np.testing.assert_allclose(mu.numpy(), todo.mean(0), rtol=1e-4)
    np.testing.assert_allclose(sd.numpy(), todo.std(0), rtol=1e-4)
    assert len(RASGOS_FRENTE) == 5


def _ck(**cambios):
    d = dict(model_state_dict={"w": torch.zeros(1)}, canales=["a", "fire_state"],
             umbral=0.5, temporal_context=3, hidden_dims=[8, 16], radio=16,
             tta=False, arquitectura="convlstm")
    d.update(cambios)
    return d


def test_guardar_sin_arquitectura_falla(tmp_path):
    sin_arquitectura = _ck()
    del sin_arquitectura["arquitectura"]
    with pytest.raises(ValueError, match="arquitectura"):
        guardar_checkpoint(tmp_path / "c.pth", **sin_arquitectura)


def test_un_checkpoint_lstm_sin_estadisticas_de_rasgos_no_se_evalua():
    with pytest.raises(SystemExit, match="rasgos_media"):
        ev.comprobar_rasgos({"arquitectura": "lstm"})
    # los demas no los necesitan
    assert ev.comprobar_rasgos({"arquitectura": "cnn"}) is None
    assert ev.comprobar_rasgos({}) is None
    est = ev.comprobar_rasgos({"arquitectura": "lstm", "rasgos_media": [0.0] * 5,
                               "rasgos_desv": [1.0] * 5})
    assert est[0].shape == est[1].shape == (5,)


def test_el_entrenador_no_pisa_una_salida_existente(tmp_path, monkeypatch):
    salida = tmp_path / "c.pth"
    salida.write_bytes(b"x")
    # --datos y --historial apuntan a la nada: el guard tiene que saltar antes
    monkeypatch.setattr(sys, "argv", ["train_spread.py", "--salida", str(salida),
                                      "--datos", str(tmp_path / "no_existe")])
    with pytest.raises(SystemExit, match="--sobrescribir"):
        ts.main()
    assert salida.read_bytes() == b"x"


@pytest.mark.skipif(not Path("models/spread_effis_v1.pth").exists(),
                    reason="sin checkpoint local")
def test_el_checkpoint_entregado_sigue_construyendose():
    from src.models.prop import construir_modelo_propagacion
    from src.models.spread_checkpoint import cargar_checkpoint
    ck = cargar_checkpoint("models/spread_effis_v1.pth")
    m = construir_modelo_propagacion(ck.get("arquitectura", "convlstm"),
                                     input_channels=ck["n_channels"],
                                     hidden_dims=ck["hidden_dims"])
    m.load_state_dict(ck["model_state_dict"])      # strict
    assert ck["canales"] == ts.CANALES_V1


def test_tta_con_la_lstm_se_rechaza_al_entrenar():
    with pytest.raises(SystemExit, match="--tta"):
        ts.validar_combinacion("v1", "espejo_v1", tta=True, arquitectura="lstm")
    with pytest.raises(SystemExit, match="--tta"):
        ts.validar_combinacion("v2", "espejo", tta=True, arquitectura="lstm")
    ts.validar_combinacion("v2", "espejo", tta=True, arquitectura="cnn")
    ts.validar_combinacion("v2", "espejo", tta=False, arquitectura="lstm")


def test_tta_con_un_checkpoint_lstm_se_rechaza_al_evaluar():
    with pytest.raises(SystemExit, match="--tta"):
        ev.comprobar_tta_lstm({"arquitectura": "lstm"}, True)
    ev.comprobar_tta_lstm({"arquitectura": "lstm"}, False)
    ev.comprobar_tta_lstm({"arquitectura": "cnn"}, True)
    ev.comprobar_tta_lstm({}, True)


def _dataset_v1(raiz, lado=32):
    """Parches v1 sinteticos en train/val/test, con fuego en t0 y positivas."""
    g = torch.Generator().manual_seed(3)
    c = ts.CANALES_V1
    for split in ("train", "val", "test"):
        (raiz / split).mkdir(parents=True)
        for i in range(4):
            x = torch.randn(3, len(c), lado, lado, generator=g)
            x[:, c.index("fire_state")] = 0.0
            x[:, c.index("fire_state"), 10:14, 10 + i:14 + i] = 1.0
            y = torch.zeros(1, lado, lado)
            y[0, 14:17, 10 + i:16 + i] = 1.0
            m = torch.ones(1, lado, lado)
            m[0, 10:14, 10 + i:14 + i] = 0.0      # las que ya arden no puntuan
            torch.save({"x": x, "y": y, "mascara": m, "canales": c},
                       raiz / split / f"fuego_{i}.pt")


@pytest.mark.parametrize("arq", ["cnn", "lstm"])
def test_de_train_main_a_evaluate_main_pasando_por_el_checkpoint(tmp_path, monkeypatch, arq):
    import json
    from src import config
    from src.features import SPREAD_FEATURES_V1
    _dataset_v1(tmp_path / "datos")
    proc, outs = tmp_path / "proc", tmp_path / "outs"
    proc.mkdir(); outs.mkdir()
    (proc / "spread_stats.json").write_text(json.dumps(
        {k: {"mean": 0.0, "std": 1.0} for k in SPREAD_FEATURES_V1}))
    # lo unico que evaluate_spread lee de las lineas base
    (outs / "baselines_spread.json").write_text(json.dumps(
        {k: {"test": 0.1} for k in ("quemar_lo_detectado", "dilatacion_calibrada",
                                    "logistica_por_pixel")}))
    monkeypatch.setattr(config, "PROCESSED_DIR", proc)
    monkeypatch.setattr(config, "OUTPUTS_DIR", outs)

    m = tmp_path / "m.pth"
    monkeypatch.setattr(sys, "argv", [
        "train_spread.py", "--arquitectura", arq, "--rasgos", "v1",
        "--augmentacion", "espejo_v1", "--hidden", "8", "16", "--epocas", "1",
        "--paciencia", "1", "--datos", str(tmp_path / "datos"), "--salida", str(m),
        "--historial", str(tmp_path / "h.json")])
    ts.main()

    ck = torch.load(m, weights_only=False)
    assert ck["arquitectura"] == arq
    claves = ("rasgos_frente", "rasgos_media", "rasgos_desv")
    if arq == "lstm":
        assert ck["rasgos_frente"] == list(RASGOS_FRENTE)
        for k in ("rasgos_media", "rasgos_desv"):
            assert len(ck[k]) == 5 and all(np.isfinite(v) for v in ck[k])
            assert all(isinstance(v, float) for v in ck[k])
        assert ck["n_channels"] == 24
    else:
        assert not any(k in ck for k in claves)

    r = tmp_path / "r.json"
    monkeypatch.setattr(sys, "argv", [
        "evaluate_spread.py", "--checkpoint", str(m), "--datos", str(tmp_path / "datos"),
        "--split", "test", "--out", str(r)])
    ev.main()
    assert np.isfinite(json.loads(r.read_text())["auprc"])
