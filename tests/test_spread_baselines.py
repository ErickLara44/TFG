"""Las lineas base contra las que se mide el modelo de propagacion.

Existen porque la auditoria encontro que el modelo servido perdia contra copiar
el fuego de ayer y nadie lo sabia: no habia con que comparar. Van ANTES del
modelo a proposito.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier

from src.features import SPREAD_FEATURES, SPREAD_FEATURES_V1
from src.models.spread_baselines import (
    RASGOS_FRENTE,
    auprc_agrupado,
    calibrar_dilatacion,
    distancia_al_fuego,
    probabilidad_por_distancia,
    rasgos_por_pixel,
)


def test_la_distancia_es_cero_en_el_fuego_y_crece_hacia_fuera():
    """La dilatacion necesita saber a que distancia esta cada celda del frente."""
    fuego = np.zeros((5, 5), dtype=bool)
    fuego[2, 2] = True

    d = distancia_al_fuego(fuego)

    assert d[2, 2] == 0.0
    assert d[2, 3] == pytest.approx(1.0)
    assert d[0, 0] == pytest.approx(np.hypot(2, 2))


def test_la_dilatacion_se_calibra_con_la_tasa_observada_no_con_un_numero_inventado():
    """El 0,5 del modelo viejo no lo justificaba nadie.

    Aqui la probabilidad de cada anillo sale de contar: de las celdas a distancia
    1, que fraccion ardio.
    """
    dist = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    y = np.array([1, 1, 1, 0, 1, 0, 0, 0], dtype=bool)

    tabla = calibrar_dilatacion(dist, y)

    assert tabla[1.0] == pytest.approx(0.75)
    assert tabla[2.0] == pytest.approx(0.25)


def test_una_distancia_no_vista_en_train_no_se_inventa():
    """Un valor por defecto plausible es justo lo que las restricciones prohiben.

    Fuera del rango calibrado la probabilidad es la del anillo mas lejano que SI
    se observo, y eso se declara; no se extrapola una curva que nadie midio.
    """
    tabla = {1.0: 0.75, 2.0: 0.25}

    p = probabilidad_por_distancia(np.array([1.0, 2.0, 9.0]), tabla)

    assert p.tolist() == pytest.approx([0.75, 0.25, 0.25])


def test_el_auprc_solo_puntua_las_celdas_de_la_mascara():
    """C2: promediar sobre celdas vacias es lo que inflo la metrica vieja 5,5x.

    Las celdas que ya arden y las rellenadas no pueden contar.
    """
    y = np.array([[1, 0], [0, 1]], dtype=bool)
    p = np.array([[0.9, 0.9], [0.1, 0.1]])
    mascara = np.array([[True, True], [True, False]])   # fuera la (1,1)

    ap = auprc_agrupado([y], [p], [mascara])

    # quedan 3 celdas: (0,0)=1 con p=0,9 | (0,1)=0 con p=0,9 | (1,0)=0 con p=0,1
    assert ap == pytest.approx(0.5, abs=1e-6)


def _rasgos_antiguos(x, fuego):
    """Copia literal de `rasgos` en scripts/baselines_spread.py antes de Task 4.

    Con los indices fijos de la lista de 23 canales del modelo entregado. Es el
    oraculo: la version por nombre tiene que dar exactamente lo mismo en v1.
    """
    SLOPE, CLC_FOREST, CLC_SCRUB, WS_MAX, WIND_U, WIND_V, FWI, NDVI = (
        1, 5, 6, 14, 15, 16, 18, 19)
    dist, (iy, ix) = ndimage.distance_transform_edt(~fuego, return_indices=True)
    h, w = fuego.shape
    yy, xx = np.mgrid[0:h, 0:w]
    dy, dx = yy - iy, xx - ix
    norma = np.hypot(dy, dx)
    norma[norma == 0] = 1.0
    hoy = x[-1]
    alin = (hoy[WIND_U] * (dx / norma) + hoy[WIND_V] * (dy / norma))
    f = fuego.astype(np.float32)
    v3 = ndimage.uniform_filter(f, size=3, mode="constant") * 9.0
    v5 = ndimage.uniform_filter(f, size=5, mode="constant") * 25.0
    v7 = ndimage.uniform_filter(f, size=7, mode="constant") * 49.0
    return np.stack([
        dist.astype(np.float32), alin.astype(np.float32),
        v3.astype(np.float32), v5.astype(np.float32), v7.astype(np.float32),
        hoy[SLOPE], hoy[FWI], hoy[CLC_FOREST] + hoy[CLC_SCRUB],
        hoy[NDVI], hoy[WS_MAX],
    ], axis=-1)


def _fuego():
    fuego = np.zeros((32, 32), bool)
    fuego[10:13, 14:16] = True
    return fuego


def test_con_la_lista_v1_da_exactamente_lo_mismo_que_antes():
    canales = list(SPREAD_FEATURES_V1) + ["fire_state"]
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, len(canales), 32, 32)).astype(np.float32)
    fuego = _fuego()
    np.testing.assert_array_equal(rasgos_por_pixel(x, fuego, canales),
                                  _rasgos_antiguos(x, fuego))


def test_con_la_lista_v2_lee_el_viento_de_verdad():
    """Con 29 variables el indice 15 es dist_to_waterways_mean, no wind_u."""
    canales = list(SPREAD_FEATURES) + ["fire_state"]
    x = np.zeros((3, len(canales), 32, 32), dtype=np.float32)
    x[-1, canales.index("wind_u")] = 1.0
    x[-1, canales.index("dist_to_waterways_mean")] = 7.0  # el valor que se colaba
    r = rasgos_por_pixel(x, _fuego(), canales)
    alin = r[..., RASGOS_FRENTE.index("alineacion_viento")]
    assert np.abs(alin).max() > 0
    # con wind_v = 0 la alineacion es dx/norma, acotada en [-1, 1]: si leyera la
    # distancia a cauces valdria 7 * dx/norma y pasaria de 1
    assert np.abs(alin).max() <= 1.0 + 1e-6


def test_sin_fuego_en_t0_falla_en_vez_de_inventar_distancias():
    canales = list(SPREAD_FEATURES) + ["fire_state"]
    x = np.zeros((3, len(canales), 32, 32), dtype=np.float32)
    with pytest.raises(ValueError, match="fuego"):
        rasgos_por_pixel(x, np.zeros((32, 32), bool), canales)


def test_un_canal_que_falta_se_nombra():
    canales = list(SPREAD_FEATURES) + ["fire_state"]
    x = np.zeros((3, len(canales), 32, 32), dtype=np.float32)
    with pytest.raises(ValueError, match="wind_u"):
        rasgos_por_pixel(x, _fuego(), [c for c in canales if c != "wind_u"])


def test_la_lista_v1_tiene_las_23_del_modelo_entregado():
    assert len(SPREAD_FEATURES_V1) == 23
    assert SPREAD_FEATURES_V1[2:5] == ["aspect_4", "aspect_5", "aspect_6"]


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def _datos_sinteticos(n_rasgos=12, semilla=0):
    """Misma estructura que `recoger`: (Y, M, D, X, XR, YR, canales) por split."""
    rng = np.random.default_rng(semilla)
    datos = {}
    for s in ("train", "val", "test"):
        Y, M, XR = [], [], []
        for _ in range(3):
            m = np.ones((4, 4), dtype=bool)
            y = rng.random((4, 4)) < 0.3
            r = rng.normal(size=(16, n_rasgos)).astype(np.float32)
            r[:, 0] += 2 * y.ravel()          # senal para que haya algo que ordenar
            Y.append(y); M.append(m); XR.append(r)
        D = [np.zeros((4, 4)) for _ in Y]
        datos[s] = (Y, M, D, None, XR, None, None)
    return datos


def test_evaluar_rico_guarda_metricas_e_importancias_de_cualquier_modelo():
    """Un solo bloque para XGBoost y Random Forest: lo que cambia es el modelo."""
    from baselines_spread import evaluar_rico
    n = 12   # 4 * len(canales) + 4 rasgos, los que nombra nombres_ricos
    datos = _datos_sinteticos(n)
    canales = ["a", "fire_state"]
    xr = np.concatenate(datos["train"][4])
    yr = np.concatenate([y[m] for y, m in zip(datos["train"][0], datos["train"][1])])
    res = {}

    evaluar_rico("rf_prueba", RandomForestClassifier(n_estimators=5, random_state=0),
                 xr, yr, datos, canales, res, 0.2)

    r = res["rf_prueba"]
    for s in ("val", "test"):
        assert math.isfinite(r[s]["auprc"])
    assert r["n_variables"] == xr.shape[1]
    assert r["n_train"] == xr.shape[0]
    assert r["tasa_negativos_train"] == 0.2
    assert 0 < len(r["importancias_top15"]) <= 15


def test_solo_rf_sin_json_previo_falla_nombrando_la_ruta_antes_de_leer_datos(
        monkeypatch, tmp_path):
    """No debe tocar el disco externo para descubrir que falta el JSON."""
    import baselines_spread
    falta = tmp_path / "no_existe.json"
    monkeypatch.setattr(sys, "argv", ["x", "--solo-rf", "--out", str(falta),
                                      "--datos", str(tmp_path / "sin_disco")])
    with pytest.raises(SystemExit) as e:
        baselines_spread.main()
    assert str(falta) in str(e.value)


# ------------------------------------------- conjuntos con nombre (Task 2)
def test_evaluate_lee_las_lineas_base_de_la_ruta_pasada(tmp_path):
    from evaluate_spread import cargar_baselines
    ruta = tmp_path / "baselines_spread_firms.json"
    ruta.write_text('{"quemar_lo_detectado": {"test": 0.1}}')
    assert cargar_baselines(ruta)["quemar_lo_detectado"]["test"] == 0.1


def test_evaluate_sin_baselines_falla_nombrando_la_ruta(tmp_path):
    from evaluate_spread import cargar_baselines
    falta = tmp_path / "baselines_spread_firms.json"
    with pytest.raises(SystemExit) as e:
        cargar_baselines(falta)
    assert str(falta) in str(e.value)


def test_la_fila_de_referencia_solo_sale_si_se_pide_y_existe(tmp_path):
    from baselines_spread import resolver_referencia
    ref = tmp_path / "r.json"
    ref.write_text("{}")
    assert resolver_referencia(str(ref)) == ref
    assert resolver_referencia("") is None            # saltada a proposito
    assert resolver_referencia(str(tmp_path / "no.json")) is None  # no existe
