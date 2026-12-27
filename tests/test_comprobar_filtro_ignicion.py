"""El conteo de lo que descarta el filtro y las notas de los modelos fuera de el."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import xgboost as xgb

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))

import comprobar_filtro_ignicion as cf  # noqa: E402
from src.data.data_ignition_improved import IgnitionDataset  # noqa: E402
from src.data.parche_comprimido import descomprimir  # noqa: E402

DIAS = range(5, 30)


@pytest.fixture
def cubo(synthetic_datacube):
    """Mas celdas de Espanya, menos fuego y huecos en las tres variables del filtro."""
    ds, rng = synthetic_datacube, np.random.default_rng(3)
    forma = ds["FWI"].shape
    ds["is_spain"] = (("y", "x"), (rng.random(forma[1:]) < 0.7).astype(np.float32))
    ds["is_fire_firms"] = (("time", "y", "x"), (rng.random(forma) < 0.004).astype(np.uint8))
    ds["FWI"] = (("time", "y", "x"), rng.uniform(0, 5, forma).astype(np.float32))
    for v in ("FWI", "SWI_001", "RH_min"):
        a = ds[v].values
        a[rng.random(forma) < 0.05] = np.nan
    return ds


def _espanya(ds):
    return ds["is_spain"].values > 0.5


def _dataset(ds, **k):
    return IgnitionDataset(ds, [{"time_index": i} for i in DIAS], spatial_mask=_espanya(ds),
                           samples_per_epoch=0, max_fires_per_day=None, **k)


def test_el_codigo_0_es_lo_que_deja_pasar_el_generador(cubo):
    d = _dataset(cubo)
    cod = cf.codigos(cubo, 9)
    trozos = {v: cubo[v].values for v, *_ in cf.REGLAS}
    assert np.array_equal(cod == 0, d._physics_mask(trozos, 9, cod.shape))
    for y, x in ((0, 0), (3, 7), (41, 12), (70, 70), (22, 65)):
        assert (cod[y, x] == 0) == d._point_passes_physics(9, y, x)


def test_describir_el_codigo():
    assert cf.describir(0) == {"FWI": "cumple", "SWI_001": "cumple", "RH_min": "cumple"}
    assert cf.describir(1 + 2 * 9) == {"FWI": "no cumple", "SWI_001": "cumple",
                                       "RH_min": "sin dato"}


def test_dentro_del_filtro_cuenta_los_positivos_del_generador(cubo):
    r = cf.recorrer_mes(cubo, list(DIAS), _espanya(cubo), 50, np.random.default_rng(0))
    assert r["igniciones"][0] == _dataset(cubo).n_positive
    # Y con el filtro apagado, el generador encuentra tambien las descartadas.
    assert r["igniciones"].sum() == _dataset(cubo, apply_physics_filter=False).n_positive
    assert r["igniciones"][1:].sum() > 0


def test_las_descartadas_y_los_negativos_estan_fuera_y_sin_fuego_cerca(cubo):
    n = 200
    r = cf.recorrer_mes(cubo, list(DIAS), _espanya(cubo), n, np.random.default_rng(0))
    m = r["muestras"]
    fuego = cubo["is_fire_firms"].values > 0
    pos, neg = m[m.label == 1], m[m.label == 0]
    assert len(pos) == r["igniciones"][1:].sum() and len(neg) == n
    assert r["negativos_fuera"] == (r["dominio"] - r["igniciones"])[1:].sum()
    assert not m.duplicated(["t", "y", "x"]).any()
    for f in m.itertuples():
        assert cf.codigos(cubo, f.t + 1)[f.y, f.x] == f.codigo > 0
        assert _espanya(cubo)[f.y, f.x]
        assert fuego[f.t + 1, f.y, f.x] == bool(f.label)
        assert not fuego[f.t, max(0, f.y - 2):f.y + 3, max(0, f.x - 2):f.x + 3].any()


def test_el_ultimo_dia_no_es_objetivo_y_el_sorteo_se_repite(cubo):
    corto = cubo.isel(time=slice(0, 20))
    a, b = (cf.recorrer_mes(corto, list(range(5, 20)), _espanya(cubo), 30,
                            np.random.default_rng(1)) for _ in range(2))
    assert a["muestras"].equals(b["muestras"])
    assert a["muestras"].t.max() <= 18


def test_los_modelos_dan_las_notas_de_la_memoria():
    """Con parches reales del conjunto v3 y las predicciones publicadas."""
    ref = torch.load(RAIZ / "colab/datos/referencia_v3.pt", weights_only=False)["parches"]
    pub = cf.predicciones_publicadas()
    idx, xs = [], []
    for f in ref.values():
        for ruta, d in f.items():
            if ruta.startswith("test/"):
                idx.append(int(ruta.split("_")[1][:-3]))
                xs.append(descomprimir(d["x_zip"], d["x_forma"]))
    assert len(idx) >= 5
    notas = cf.Modelos("cpu").puntuar(torch.stack(xs))
    for k in cf.MIEMBROS:
        assert np.allclose(notas[k], pub[k].to_numpy()[idx], atol=2e-3), k


def _control(mes="2023-03"):
    """Los 40 primeros parches del mes: entradas y notas con las que se hizo la memoria."""
    pub = cf.predicciones_publicadas()
    pub = pub[pub["mes"] == mes].reset_index(drop=True)
    arboles = xgb.Booster(model_file=str(cf.DATOS / "xgboost_parche_ajustado_v3.ubj"))
    X = cf.entradas_publicadas()[mes]
    return X, {k: pub[k].to_numpy()[:len(X)].copy() for k in cf.MIEMBROS}, pub, arboles


def test_las_entradas_de_control_dan_las_notas_publicadas():
    assert set(cf.entradas_publicadas()) == set(cf.MESES)
    for mes in ("2023-03", "2024-08"):
        X, notas, _, arboles = _control(mes)
        assert X.shape == (cf.N_CONTROL, 12 * cf.N_CANALES)
        assert np.abs(arboles.predict(xgb.DMatrix(X)) - notas["xgboost"]).max() < 1e-6


def test_un_redondeo_que_cambia_de_rama_a_xgboost_no_para(capsys):
    """Marzo de 2023: el ultimo decimal de una media mueve 0,0287 una nota."""
    ref, notas, pub, arboles = _control()
    X = ref.copy()
    j = [cf.nombre_columna(k) for k in range(X.shape[1])].index("media de day_of_year_sin, dia 0")
    X[8, j] = np.nextafter(X[8, j], np.float32(-np.inf))
    notas["xgboost"] = arboles.predict(xgb.DMatrix(X))
    assert np.abs(notas["xgboost"] - pub["xgboost"][:len(X)]).max() > 0.02
    cf.comprobar_control("2023-03", X, notas, pub, ref, arboles)
    assert "XGBoost cambia de rama en 1" in capsys.readouterr().out


def test_un_dato_distinto_si_para_y_dice_cual():
    ref, notas, pub, arboles = _control()
    X = ref.copy()
    j = [cf.nombre_columna(k) for k in range(X.shape[1])].index("centro de FWI, dia 0")
    X[5, j] += 0.01
    with pytest.raises(SystemExit, match=r"parche 5.*centro de FWI, dia 0"):
        cf.comprobar_control("2023-03", X, notas, pub, ref, arboles)
    X[5, j] = np.nan
    with pytest.raises(SystemExit, match="centro de FWI, dia 0"):
        cf.comprobar_control("2023-03", X, notas, pub, ref, arboles)


def test_una_red_que_no_da_su_nota_para():
    ref, notas, pub, arboles = _control()
    notas["cnn"][3] += 0.01
    with pytest.raises(SystemExit, match="cnn"):
        cf.comprobar_control("2023-03", ref, notas, pub, ref, arboles)


def _escribir(cubo, ruta):
    ds = cubo.drop_vars("is_fire_firms")
    ds.to_netcdf(ruta, encoding={v: {"zlib": True, "chunksizes": (20, 40, 40)}
                                 for v in ds.data_vars if "time" in ds[v].dims})


class _Falsos:
    """Nota = FWI del centro, para no cargar las redes."""

    def puntuar(self, x):
        nota = np.clip(x[:, -1, cf.IGNITION_CHANNELS.index("FWI"), 32, 32].numpy() / 5, 0, 1)
        return {k: nota for k in cf.MIEMBROS}


def test_un_mes_entero_desde_el_nc(cubo, tmp_path, monkeypatch):
    nc, eti = tmp_path / "cubo.nc", tmp_path / "is_fire_firms.nc"
    _escribir(cubo, nc)
    cubo[["is_fire_firms"]].to_netcdf(eti)
    lector = cf.CuboPorVentanas(nc, eti, tmp_path / "cache")
    fuera = tmp_path / "2020-07.npz"
    cf.procesar_mes("2020-07", lector, _Falsos(), 20, fuera, publicado=None)
    z = np.load(fuera)
    m = z["grupo"]
    assert (m == cf.NEGATIVO).sum() == 20
    assert (m == cf.IGNICION).sum() == z["igniciones"][1:].sum()
    assert (m == cf.CONTROL).sum() == cf.N_CONTROL
    assert set(pd.to_datetime([pd.Timestamp.fromordinal(int(f)) for f in z["fecha_t"]]).month) == {7}
    assert np.isfinite(z["cnn"]).all()


def test_para_si_el_mes_no_reproduce_el_conjunto_publicado(cubo, tmp_path):
    nc, eti = tmp_path / "cubo.nc", tmp_path / "is_fire_firms.nc"
    _escribir(cubo, nc)
    cubo[["is_fire_firms"]].to_netcdf(eti)
    lector = cf.CuboPorVentanas(nc, eti, tmp_path / "cache")
    malo = pd.DataFrame({"y": [1], "fecha_t": [1], **{k: [0.5] for k in cf.MIEMBROS}})
    with pytest.raises(SystemExit, match="no reproduce"):
        cf.procesar_mes("2020-07", lector, _Falsos(), 20, tmp_path / "m.npz", publicado=malo)
    assert not (tmp_path / "m.npz").exists()


def test_el_mes_pasa_al_control_sus_primeros_parches_en_orden(cubo, tmp_path, monkeypatch):
    """Los 40 van en dos lotes, el segundo mezclado con los de fuera del filtro."""
    nc, eti = tmp_path / "cubo.nc", tmp_path / "is_fire_firms.nc"
    _escribir(cubo, nc)
    cubo[["is_fire_firms"]].to_netcdf(eti)
    lector = cf.CuboPorVentanas(nc, eti, tmp_path / "cache")
    visto = {}

    class Espia(IgnitionDataset):
        def __init__(self, ds, *a, **k):
            super().__init__(ds, *a, **k)
            fechas = [pd.Timestamp(ds.time.values[s["time_index"]]).toordinal() for s in self.samples]
            visto["pub"] = pd.DataFrame({"y": [int(s["label"]) for s in self.samples],
                                         "fecha_t": fechas})
            visto["X"] = np.stack([cf.vector_completo(self[i][0]) for i in range(cf.N_CONTROL)])

    monkeypatch.setattr(cf, "IgnitionDataset", Espia)
    monkeypatch.setattr(_Falsos, "arboles", None, raising=False)
    cf.procesar_mes("2020-07", lector, _Falsos(), 20, tmp_path / "a.npz", publicado=None)
    monkeypatch.setattr(cf, "comprobar_control", lambda mes, X, *resto: visto.update(control=X))
    cf.procesar_mes("2020-07", lector, _Falsos(), 20, tmp_path / "b.npz", publicado=visto["pub"])
    assert cf.LOTE < cf.N_CONTROL and np.array_equal(visto["control"], visto["X"])


def test_resumen_a_mano():
    """Dos meses. Dentro: 4 igniciones. Fuera: 1 (por SWI). Pesos distintos por mes."""
    dentro = pd.DataFrame({
        "mes": ["2023-01"] * 4 + ["2023-02"] * 4, "fecha_t": [1, 1, 2, 2, 40, 40, 41, 41],
        "y": [1, 1, 0, 0, 1, 1, 0, 0], "p": [.9, .1, .9, .1, .9, .9, .1, .1]})
    fuera = pd.DataFrame({
        "mes": ["2023-01", "2023-01", "2023-02", "2023-02", "2023-02"],
        "fecha_t": [1, 2, 40, 41, 41], "y": [1, 0, 0, 0, 0], "p": [.2, .1, .9, .1, .1],
        "codigo": [3, 3, 1, 1, 3]})
    N_dentro = {"2023-01": 100, "2023-02": 300}
    N_fuera = {"2023-01": 50, "2023-02": 150}
    r = cf.comparar(dentro, fuera, N_dentro, N_fuera, umbral=0.5)
    assert r["fpr_dentro"] == pytest.approx(50 / 400)       # 1 de 2 en enero, pesa 100
    assert r["fpr_fuera"] == pytest.approx(50 / 200)        # 1 de 3 en febrero, pesa 150
    assert r["recall_dentro"] == pytest.approx(3 / 4)
    assert r["recall_descartadas"] == 0.0
    assert r["fpr_fuera_por_regla"]["FWI"] == pytest.approx(0.5)
    assert r["fpr_fuera_por_regla"]["SWI_001"] == 0.0


def test_captura_con_y_sin_filtro():
    """La celda de mas nota esta fuera: ordenar todo el territorio la mete arriba."""
    y = np.array([1, 0, 1, 0]); p = np.array([.8, .1, .3, .95]); w = np.array([1, 97., 1, 1])
    fuera = np.array([False, False, True, True])
    assert cf.captura(y, p, w, 0.02) == pytest.approx(0.5)
    assert cf.captura(y, np.where(fuera, -1, p), w, 0.01) == pytest.approx(0.5)
    assert cf.captura(y, p, w, 0.03) == pytest.approx(1.0)


def test_conteo_por_regla():
    ig = np.zeros(27, int); ig[0], ig[1], ig[3], ig[4], ig[2] = 90, 4, 3, 2, 1
    c = cf.conteo(ig)
    assert c["total"] == 100 and c["descartadas"] == 10 and c["porcentaje"] == pytest.approx(10.0)
    assert c["por_regla"]["FWI"] == {"no_cumple": 6, "sin_dato": 1, "solo_esta_regla": 5}
    assert c["por_regla"]["SWI_001"] == {"no_cumple": 5, "sin_dato": 0, "solo_esta_regla": 3}
    json.dumps(c)


def test_la_parte_de_dentro_da_las_cifras_publicadas(tmp_path, monkeypatch, capsys):
    """Meses inventados fuera del filtro; dentro, el dominio real: tiene que salir
    la tasa de falsos positivos y la captura que ya estan en la memoria."""
    monkeypatch.setattr(cf, "REMUESTRAS", 20)
    real = json.loads((RAIZ / "outputs/prevalencia_real_ignicion.json").read_text())
    rng = np.random.default_rng(0)
    for mes, d in real["por_mes"]["test"].items():
        dom, ig = np.zeros(27, int), np.zeros(27, int)
        dom[0], ig[0], dom[3], ig[3] = d["dominio"], d["positivos"], 1_000_002, 2
        dia = pd.Timestamp(f"{mes}-05").toordinal()
        np.savez(tmp_path / f"{mes}.npz", dominio=dom, igniciones=ig, negativos_fuera=1_000_000,
                 grupo=[cf.CONTROL] + [cf.IGNICION] * 2 + [cf.NEGATIVO] * 10,
                 codigo=[0] + [3] * 12, fecha_t=[dia] * 13,
                 **{k: rng.uniform(0, .3, 13) for k in cf.MIEMBROS})
    r = cf.resumir(tmp_path)
    assert r["igniciones"]["total"] == 3418 + 48 and r["igniciones"]["descartadas"] == 48
    for k, pub in (("ensamble", "ensamble_elegido"), ("xgboost", "xgboost_parche_ajustado"),
                   ("convlstm", "convlstm")):
        m, p = r["modelos"][k], real["modelos_test"][pub]
        assert m["umbral"] == pytest.approx(p["umbral_val"])
        assert m["fpr_dentro"] == pytest.approx(p["fpr_real"], rel=1e-6)
        assert m["recall_dentro"] == pytest.approx(p["recall"])
        assert m["captura_top_1pct"]["solo_dentro"] == pytest.approx(p["captura_real"]["top_1pct"])
        assert m["fpr_fuera"] == 0.0 and m["recall_descartadas"] == 0.0
    cf.imprimir(r)
    assert "El filtro descarta 48 (1.4 %" in capsys.readouterr().out
    json.dumps(r)
