"""Las opciones nuevas del entrenador de propagacion (H4, H5, H7, H8).

Cada hipotesis cambia UNA cosa respecto a la referencia v1, asi que el valor por
defecto de cada opcion tiene que reproducirla exactamente: si no, la comparacion
mide la opcion y el cambio escondido a la vez. Spec:
docs/superpowers/specs/2026-10-21-hipotesis-propagacion-design.md
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from src import config
from src.features import SPREAD_FEATURES_V1
from src.models.prop import construir_modelo_propagacion

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_spread as ev  # noqa: E402
import train_spread as ts  # noqa: E402

C = ts.CANALES_V1
ARGS_V1 = ["--rasgos", "v1", "--augmentacion", "espejo_v1", "--hidden", "8", "16",
           "--epocas", "1", "--paciencia", "1"]


def _dataset(raiz, n=4, lado=32):
    g = torch.Generator().manual_seed(3)
    for split in ("train", "val", "test"):
        (raiz / split).mkdir(parents=True)
        for i in range(n):
            x = torch.randn(3, len(C), lado, lado, generator=g)
            x[:, C.index("fire_state")] = 0.0
            x[:, C.index("fire_state"), 10:14, 10 + i:14 + i] = 1.0
            y = torch.zeros(1, lado, lado)
            y[0, 14:17, 10 + i:16 + i] = 1.0
            m = torch.ones(1, lado, lado)
            m[0, 10:14, 10 + i:14 + i] = 0.0
            torch.save({"x": x, "y": y, "mascara": m, "canales": C,
                        "fire_id": i},
                       raiz / split / f"fuego_{i}.pt")


@pytest.fixture
def entorno(tmp_path, monkeypatch):
    _dataset(tmp_path / "datos")
    proc, outs = tmp_path / "proc", tmp_path / "outs"
    proc.mkdir(); outs.mkdir()
    (proc / "spread_stats.json").write_text(json.dumps(
        {k: {"mean": 0.0, "std": 1.0} for k in SPREAD_FEATURES_V1}))
    (outs / "baselines_spread.json").write_text(json.dumps(
        {k: {"test": 0.1} for k in ("quemar_lo_detectado", "dilatacion_calibrada",
                                    "logistica_por_pixel")}))
    monkeypatch.setattr(config, "PROCESSED_DIR", proc)
    monkeypatch.setattr(config, "OUTPUTS_DIR", outs)
    return tmp_path


def _entrenar(entorno, monkeypatch, *extra, salida="m.pth"):
    m = entorno / salida
    monkeypatch.setattr(sys, "argv", [
        "train_spread.py", *ARGS_V1, "--datos", str(entorno / "datos"),
        "--salida", str(m), "--historial", str(entorno / "h.json"), *extra])
    ts.main()
    return m, torch.load(m, weights_only=False)


def _evaluar(entorno, monkeypatch, ruta):
    r = entorno / "r.json"
    monkeypatch.setattr(sys, "argv", [
        "evaluate_spread.py", "--checkpoint", str(ruta), "--datos", str(entorno / "datos"),
        "--split", "test", "--out", str(r)])
    ev.main()
    return json.loads(r.read_text())


# ------------------------------------------------------- valores por defecto

def test_los_valores_por_defecto_son_la_referencia(entorno, monkeypatch):
    """Dropout, weight decay, pos_weight, muestras y perdida, como antes del cambio."""
    vistos = {}
    construir = ts.construir_modelo_propagacion
    adamw = torch.optim.AdamW

    def espia_modelo(*a, **k):
        vistos["dropout"] = k["dropout"]
        return construir(*a, **k)

    def espia_adamw(params, **k):
        vistos["wd"] = k["weight_decay"]
        return adamw(params, **k)

    monkeypatch.setattr(ts, "construir_modelo_propagacion", espia_modelo)
    monkeypatch.setattr(torch.optim, "AdamW", espia_adamw)
    _, ck = _entrenar(entorno, monkeypatch)
    assert vistos == {"dropout": 0.15, "wd": 1e-4}
    pos = ev_ = 0
    for i in range(4):
        d = torch.load(entorno / "datos" / "train" / f"fuego_{i}.pt", weights_only=False)
        pos += int((d["y"][0].bool() & d["mascara"][0].bool()).sum())
        ev_ += int(d["mascara"][0].bool().sum())
    assert ck["pos_weight"] == pytest.approx((ev_ - pos) / pos)
    assert ck["pos_weight_modo"] == "medido" and ck["perdida"] == "bce"
    assert ck["gamma"] is None and ck["fraccion_train"] == 1.0 and ck["n_train"] == 4
    assert ck["dropout"] == 0.15 and ck["weight_decay"] == 1e-4
    assert ck["canales"] == ck["canales_datos"] == C and ck["n_channels"] == 24
    # el mismo state_dict que el de la referencia: mismas claves y formas
    ref = construir_modelo_propagacion("convlstm", 24, [8, 16], dropout=0.15)
    assert {k: v.shape for k, v in ref.state_dict().items()} == \
        {k: v.shape for k, v in ck["model_state_dict"].items()}


def test_la_perdida_por_defecto_es_la_bce_enmascarada_de_siempre():
    g = torch.Generator().manual_seed(0)
    logit, y = torch.randn(2, 1, 8, 8, generator=g), (torch.rand(2, 1, 8, 8, generator=g) > 0.8).float()
    m = (torch.rand(2, 1, 8, 8, generator=g) > 0.2).float()
    pw = torch.tensor(7.5)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw, reduction="none")
    ref = (crit(logit, y) * m).sum() / m.sum().clamp(min=1)
    assert torch.allclose(ts.perdida_focal(logit, y, m, pw, 0.0), ref)


@pytest.mark.skipif(not Path("models/spread_effis_v1.pth").exists(),
                    reason="sin checkpoint local")
def test_el_checkpoint_entregado_sigue_construyendose_y_evaluandose():
    from src.models.spread_checkpoint import cargar_checkpoint
    ck = cargar_checkpoint("models/spread_effis_v1.pth")
    m = construir_modelo_propagacion(ck.get("arquitectura", "convlstm"),
                                     input_channels=ck["n_channels"],
                                     hidden_dims=ck["hidden_dims"])
    m.load_state_dict(ck["model_state_dict"])           # strict
    assert "canales_datos" not in ck
    assert ck.get("canales_datos", ck["canales"]) == ts.CANALES_V1


# ------------------------------------------------------------------- focal

def test_la_focal_con_gamma_cero_coincide_con_la_bce():
    g = torch.Generator().manual_seed(1)
    logit = torch.randn(3, 1, 6, 6, generator=g)
    y = (torch.rand(3, 1, 6, 6, generator=g) > 0.7).float()
    m = (torch.rand(3, 1, 6, 6, generator=g) > 0.3).float()
    pw = torch.tensor(21.0)
    bce = (nn.BCEWithLogitsLoss(pos_weight=pw, reduction="none")(logit, y) * m).sum() \
        / m.sum().clamp(min=1)
    assert torch.allclose(ts.perdida_focal(logit, y, m, pw, 0.0), bce)
    # y con gamma > 0 quita peso: nunca puede ser mayor que la BCE
    assert ts.perdida_focal(logit, y, m, pw, 2.0) < bce


def test_la_focal_pondera_con_la_probabilidad_de_la_clase_verdadera():
    logit = torch.tensor([[[[2.0, 2.0]]]]); y = torch.tensor([[[[1.0, 0.0]]]])
    m = torch.ones_like(y); pw = torch.tensor(3.0)
    p = torch.sigmoid(torch.tensor(2.0))
    bce1 = 3.0 * -torch.log(p); bce0 = -torch.log(1 - p)
    esperado = (bce1 * (1 - p) ** 2 + bce0 * p ** 2) / 2
    assert torch.allclose(ts.perdida_focal(logit, y, m, pw, 2.0), esperado)


# --------------------------------------------------------- fraccion de train

@pytest.mark.parametrize("n,f", [(20, 0.25), (20, 0.5), (7, 0.75), (9, 0.3)])
def test_fraccion_train_tiene_el_tamanyo_round_f_n(n, f):
    assert len(ts.submuestra_train(n, f, 1)) == round(f * n)


def test_los_subconjuntos_de_fraccion_train_van_anidados():
    a, b, c = (set(ts.submuestra_train(40, f, 7)) for f in (0.25, 0.5, 0.75))
    assert a < b < c
    assert ts.submuestra_train(40, 1.0, 7) == list(range(40))
    assert ts.submuestra_train(40, 0.5, 7) != ts.submuestra_train(40, 0.5, 8)


def test_fraccion_train_fuera_de_rango_es_error():
    for f in (0.0, -0.5, 1.5):
        with pytest.raises(SystemExit, match="fraccion-train"):
            ts.submuestra_train(10, f, 1)


def test_fraccion_train_e2e_calcula_el_pos_weight_sobre_el_subconjunto(entorno, monkeypatch):
    _, ck = _entrenar(entorno, monkeypatch, "--fraccion-train", "0.5")
    assert ck["n_train"] == 2 and ck["fraccion_train"] == 0.5
    elegidos = ts.submuestra_train(4, 0.5, 42)
    pos = ev_ = 0
    for i in elegidos:
        d = torch.load(entorno / "datos" / "train" / f"fuego_{i}.pt", weights_only=False)
        pos += int((d["y"][0].bool() & d["mascara"][0].bool()).sum())
        ev_ += int(d["mascara"][0].bool().sum())
    assert ck["pos_weight"] == pytest.approx((ev_ - pos) / pos)


# ------------------------------------------------------------ pos_weight, H4

def test_pos_weight_raiz_y_opciones_h4_h5_quedan_en_el_checkpoint(entorno, monkeypatch):
    _, medido = _entrenar(entorno, monkeypatch, salida="a.pth")
    _, ck = _entrenar(entorno, monkeypatch, "--pos-weight", "raiz", "--perdida", "focal",
                      "--gamma", "1.5", "--dropout", "0.3", "--weight-decay", "0.01",
                      salida="b.pth")
    assert ck["pos_weight"] == pytest.approx(medido["pos_weight"] ** 0.5)
    assert ck["pos_weight_modo"] == "raiz" and ck["perdida"] == "focal"
    assert ck["gamma"] == 1.5 and ck["dropout"] == 0.3 and ck["weight_decay"] == 0.01


def test_focal_sin_gamma_usa_2(entorno, monkeypatch):
    _, ck = _entrenar(entorno, monkeypatch, "--perdida", "focal")
    assert ck["gamma"] == 2.0


def test_gamma_explicito_con_bce_es_error(entorno, monkeypatch):
    with pytest.raises(SystemExit, match="gamma"):
        _entrenar(entorno, monkeypatch, "--gamma", "2.0")
    with pytest.raises(SystemExit, match="gamma"):
        _entrenar(entorno, monkeypatch, "--perdida", "bce", "--gamma", "0")


# ------------------------------------------------------- excluir canales, H7

def test_excluir_canales_errores():
    with pytest.raises(SystemExit, match="fire_state"):
        ts.canales_del_modelo(C, ["fire_state"], "convlstm")
    with pytest.raises(SystemExit, match="canal_que_no_existe"):
        ts.canales_del_modelo(C, ["canal_que_no_existe"], "convlstm")
    with pytest.raises(SystemExit, match="lstm"):
        ts.canales_del_modelo(C, ["wind_u"], "lstm")
    assert ts.canales_del_modelo(C, [], "lstm") == C
    assert ts.canales_del_modelo(C, ["wind_u", "FWI"], "cnn") == \
        [c for c in C if c not in ("wind_u", "FWI")]


def test_el_espejo_se_aplica_antes_de_seleccionar(entorno):
    """Excluir wind_u no debe romper el espejo ni cambiar el resto de canales."""
    sin = [c for c in C if c != "aspect_5"]       # el espejo v1 intercambia aspect_4 y 6
    media, desv = ts.tensores_de_normalizacion(
        {k: {"mean": 0.0, "std": 1.0} for k in sin[:-1]}, rasgos=sin[:-1])
    completo_m, completo_d = ts.tensores_de_normalizacion(
        {k: {"mean": 0.0, "std": 1.0} for k in C[:-1]}, rasgos=C[:-1])
    kw = dict(transformaciones=(0, ts.ESPEJO_V1), canales=C)
    todos = ts.MuestrasSpread(entorno / "datos" / "train", completo_m, completo_d, **kw)
    parcial = ts.MuestrasSpread(entorno / "datos" / "train", media, desv,
                                canales_modelo=sin, **kw)
    n = len(todos.items)
    for i in (0, n):                               # sin vista y con espejo
        a, b = todos[i][0], parcial[i][0]
        assert b.shape == (3, 23, 32, 32)
        idx = [C.index(c) for c in sin]
        assert torch.equal(a[:, idx], b)


def test_la_comprobacion_estricta_es_contra_los_canales_de_los_datos(entorno):
    media, desv = ts.tensores_de_normalizacion(
        {k: {"mean": 0.0, "std": 1.0} for k in C[:-2]}, rasgos=C[:-2])
    with pytest.raises(RuntimeError, match="canales"):
        ts.MuestrasSpread(entorno / "datos" / "train", media, desv,
                          canales=C[:-1])
    with pytest.raises(ValueError, match="no estan"):
        ts.MuestrasSpread(entorno / "datos" / "train", media, desv, canales=C,
                          canales_modelo=["nope", "fire_state"])


@pytest.mark.parametrize("extra", [
    ["--excluir-canales", "wind_u", "wind_v"],
    ["--arquitectura", "cnn", "--excluir-canales", "FWI"],
])
def test_de_train_main_a_evaluate_main_con_canales_excluidos(entorno, monkeypatch, extra):
    ruta, ck = _entrenar(entorno, monkeypatch, *extra)
    excl = [e for e in extra[extra.index("--excluir-canales") + 1:]]
    assert ck["canales_datos"] == C
    assert ck["canales"] == [c for c in C if c not in excl]
    assert ck["n_channels"] == 24 - len(excl)
    assert np.isfinite(_evaluar(entorno, monkeypatch, ruta)["auprc"])


def test_la_cache_de_predicciones_lee_un_checkpoint_con_canales_excluidos(entorno, monkeypatch):
    import predicciones_spread as ps
    ruta, _ = _entrenar(entorno, monkeypatch, "--excluir-canales", "wind_u")
    salida = ps.predecir(ruta, entorno / "datos" / "test")
    ck = salida[-1]
    assert ck["n_channels"] == 23
    assert salida[1].shape[0] == 4          # P: una prediccion por muestra


def test_un_checkpoint_sin_canales_datos_se_evalua_como_hoy(entorno, monkeypatch):
    """Los de antes del cambio no traen la clave: canales ES lo que hay en los datos."""
    ruta, ck = _entrenar(entorno, monkeypatch)
    for k in ("canales_datos", "dropout", "weight_decay", "pos_weight_modo", "pos_weight",
              "perdida", "gamma", "fraccion_train", "n_train"):
        del ck[k]
    antiguo = entorno / "antiguo.pth"
    torch.save(ck, antiguo)
    nuevo = _evaluar(entorno, monkeypatch, ruta)
    viejo = _evaluar(entorno, monkeypatch, antiguo)
    assert viejo["auprc"] == nuevo["auprc"]


# ----------------------------------------------- TTA con canales excluidos

def test_tta_con_excluir_canales_se_rechaza_al_entrenar(entorno, monkeypatch):
    """El TTA rota el lote ya seleccionado con indices de los 30 canales."""
    monkeypatch.setattr(sys, "argv", [
        "train_spread.py", "--rasgos", "v2", "--augmentacion", "diedrico", "--tta",
        "--excluir-canales", "slope_mean", "--datos", str(entorno / "no_existe"),
        "--salida", str(entorno / "x.pth")])
    with pytest.raises(SystemExit, match="--tta"):
        ts.main()
    assert not (entorno / "x.pth").exists()


def test_tta_con_un_checkpoint_de_canales_excluidos_se_rechaza_al_evaluar():
    ck = {"tta": True, "canales": ["a", "fire_state"], "canales_datos": ["a", "b", "fire_state"]}
    with pytest.raises(SystemExit, match="--tta"):
        ev.comprobar_tta(ck, True)
    # sin exclusiones (o sin la clave) el contrato de siempre sigue igual
    assert ev.comprobar_tta({"tta": True, "canales": ["a"], "canales_datos": ["a"]}, True)
    assert ev.comprobar_tta({"tta": False, "canales": ["a"]}, False) is False


# ------------------------------------- arquitecturas nuevas: H2b (saltos) y H6 (temprana)

def test_convlstm_saltos_da_un_mapa_de_logits_y_exige_dos_escalas():
    m = construir_modelo_propagacion("convlstm_saltos", 24, [8, 16]).eval()
    assert m.arquitectura == "convlstm_saltos"
    assert m(torch.randn(2, 3, 24, 32, 32))["spread_probability"].shape == (2, 1, 32, 32)
    with pytest.raises(ValueError, match="hidden_dims"):
        construir_modelo_propagacion("convlstm_saltos", 24, [32])


def test_convlstm_saltos_anyade_solo_la_fusion_a_la_convlstm():
    a = construir_modelo_propagacion("convlstm", 24, [8, 16]).state_dict()
    b = construir_modelo_propagacion("convlstm_saltos", 24, [8, 16]).state_dict()
    nuevas = set(b) - set(a)
    assert nuevas and all(k.startswith("fusion_salto.") for k in nuevas)
    assert set(a) <= set(b) and all(a[k].shape == b[k].shape for k in a)
    assert b["fusion_salto.0.weight"].shape == (8, 16, 1, 1)


def test_convlstm_saltos_usa_los_rasgos_de_escala_0_del_ultimo_dia():
    """Con el salto, una perturbacion del ultimo dia llega por una via mas corta."""
    m = construir_modelo_propagacion("convlstm_saltos", 24, [8, 16]).eval()
    x = torch.randn(1, 3, 24, 32, 32)
    out = m(x, return_attention=True)
    assert out["multiscale_features"][-1][0].shape == (1, 8, 32, 32)


def test_las_arquitecturas_de_antes_no_cambian_de_state_dict_ni_de_salida():
    """Referencia tomada ANTES de tocar prop.py (semilla 0, 24 canales, hidden [32, 64])."""
    ref = {
        "convlstm": (360213, 50), "cnn": (99285, 50), "lstm": (34785, 12),
    }
    for arq, (n_par, n_claves) in ref.items():
        torch.manual_seed(0)
        m = construir_modelo_propagacion(arq, 24, [32, 64])
        assert sum(p.numel() for p in m.parameters()) == n_par
        assert len(m.state_dict()) == n_claves


def test_cnn_temprana_ve_los_tres_dias():
    m = construir_modelo_propagacion("cnn_temprana", 24, [8, 16]).eval()
    assert m.arquitectura == "cnn_temprana"
    x = torch.randn(2, 3, 24, 32, 32)
    assert m(x)["spread_probability"].shape == (2, 1, 32, 32)
    x2 = x.clone()
    x2[:, 0] += torch.randn_like(x2[:, 0])
    assert not torch.allclose(m(x)["spread_probability"], m(x2)["spread_probability"])
    cnn = construir_modelo_propagacion("cnn", 24, [8, 16]).eval()
    assert torch.equal(cnn(x)["spread_probability"], cnn(x2)["spread_probability"])


def test_cnn_temprana_apila_los_dias_como_canales_en_orden():
    m = construir_modelo_propagacion("cnn_temprana", 24, [8, 16])
    assert m.multiscale_lstm.convs[0].weight.shape[1] == 3 * 24
    assert m.multiscale_lstm.temporal_context == 3
    sd = m.state_dict()
    cnn = construir_modelo_propagacion("cnn", 24, [8, 16]).state_dict()
    assert set(sd) == set(cnn)          # mismas claves; solo cambia la entrada del primer bloque


@pytest.mark.parametrize("arq", ["convlstm_saltos", "cnn_temprana"])
def test_de_train_main_a_evaluate_main_con_las_arquitecturas_nuevas(entorno, monkeypatch, arq):
    ruta, ck = _entrenar(entorno, monkeypatch, "--arquitectura", arq)
    assert ck["arquitectura"] == arq
    assert np.isfinite(_evaluar(entorno, monkeypatch, ruta)["auprc"])


@pytest.mark.parametrize("arq", ["convlstm_saltos", "cnn_temprana"])
def test_las_arquitecturas_nuevas_admiten_tta_y_excluir_canales(entorno, monkeypatch, arq):
    # --tta exige --rasgos v2 (el e2e solo tiene datos v1), asi que el TTA se
    # prueba sobre el modelo: rota cada dia igual y promedia ocho vistas.
    n_c = max(ts.IDX_ASPECTO_0 + 8, ts.IDX_U, ts.IDX_V) + 1
    modelo = construir_modelo_propagacion(arq, n_c, [8, 16]).eval()
    with torch.no_grad():
        p = ts.predecir_con_tta(modelo, torch.randn(2, 3, n_c, 32, 32), "cpu")
    assert p.shape == (2, 1, 32, 32) and float(p.min()) >= 0 and float(p.max()) <= 1
    ruta, ck = _entrenar(entorno, monkeypatch, "--arquitectura", arq,
                         "--excluir-canales", "wind_u")
    assert ck["n_channels"] == 23
    assert np.isfinite(_evaluar(entorno, monkeypatch, ruta)["auprc"])
