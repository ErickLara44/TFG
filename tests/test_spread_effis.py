"""El generador de muestras de propagacion sobre EFFIS.

Cada test fija un defecto MEDIDO en docs/auditoria_propagacion.md. Los numeros
que aparecen en los docstrings salen de esa auditoria, no de una estimacion.
"""
import numpy as np
import pytest

from src.data.spread_effis import (
    cabe_en_ventana,
    centro_de_incendio,
    etiqueta_casillas_nuevas,
    mascara_de_evaluacion,
)


def test_la_etiqueta_excluye_las_celdas_que_ya_ardian():
    """C1: el 74,6% de la huella de EFFIS ya ardia en t0.

    La etiqueta vieja era el mapa de fuego completo de manana, con el de hoy
    dentro de la entrada, asi que copiar puntuaba alto sin aprender nada:
    la persistencia daba IoU 0,5523 y el modelo servido 0,2695.
    """
    huella = np.zeros((8, 8), dtype=bool)
    huella[2:5, 2:5] = True          # 9 celdas quemadas por este incendio
    fuego_hoy = np.zeros((8, 8), dtype=bool)
    fuego_hoy[2:4, 2:4] = True       # 4 de ellas ya ardian

    y = etiqueta_casillas_nuevas(huella, fuego_hoy)

    assert y.sum() == 5, "la etiqueta debe traer solo las casillas NUEVAS"
    assert not (y & fuego_hoy).any(), "ninguna celda que ya ardia puede ser positiva"


def test_la_mascara_de_evaluacion_excluye_lo_que_ya_arde():
    """C2: acertar celdas que ya arden no es predecir propagacion.

    Puntuarlas regala el acierto igual que lo regalaba la etiqueta vieja.
    """
    fuego_hoy = np.zeros((4, 4), dtype=bool)
    fuego_hoy[0, 0] = True

    m = mascara_de_evaluacion(fuego_hoy)

    assert m.sum() == 15, "se evaluan las 16 celdas menos la que ya arde"
    assert not m[0, 0]


def test_el_centro_sale_de_las_detecciones_dentro_del_perimetro():
    """C3: _get_fire_center centraba en el centroide de TODO el fuego de Espana.

    El 59% de los dias de test tiene mas de un incendio, asi que ese centroide
    caia entre incendios: el 59,8% de los parches de test no contenia fuego.
    """
    ys = np.array([10, 10, 11, 40, 41])
    xs = np.array([20, 21, 20, 80, 81])
    detectadas = np.array([True, True, True, False, False])

    cy, cx = centro_de_incendio(ys, xs, detectadas)

    assert (cy, cx) == (10, 20), "el centro solo puede salir de las celdas detectadas"


def test_un_incendio_sin_deteccion_dentro_lanza():
    """C3: el fallback silencioso centraba el parche en mitad del mapa.

    data_prop_improved.py:192-194 devolvia una mascara de ceros ante un fallo de
    lectura y el parche acababa centrado en (H//2, W//2), sin avisar. Medido:
    27 de 3533 incendios de EFFIS (0,8%) no tienen ninguna deteccion dentro.
    """
    ys = np.array([10, 11])
    xs = np.array([20, 21])
    detectadas = np.array([False, False])

    with pytest.raises(ValueError, match="deteccion"):
        centro_de_incendio(ys, xs, detectadas)


def test_un_perimetro_que_no_cabe_se_detecta_en_vez_de_recortarse():
    """C5: recortar en silencio falsea la etiqueta.

    Medido: el 99,9% de los perimetros cabe en 32x32. El 0,1% que no debe
    descartarse y contarse, no truncarse.
    """
    ys_cabe = np.array([100, 105, 110])
    xs_cabe = np.array([200, 205, 210])
    assert cabe_en_ventana(ys_cabe, xs_cabe, cy=105, cx=205, radio=16)

    ys_no = np.array([100, 140])
    xs_no = np.array([200, 205])
    assert not cabe_en_ventana(ys_no, xs_no, cy=120, cx=202, radio=16)


def _effis_sintetico():
    """Tres incendios: uno bueno, uno sin deteccion dentro, uno que no cabe."""
    import pandas as pd
    filas = []
    for fid, celdas in {
        1: [(60, 70), (60, 71), (61, 70)],          # bueno
        2: [(50, 50), (50, 51)],                    # sin deteccion dentro
        3: [(80, 80), (80, 81), (140, 80)],         # 60 celdas de alto: no cabe
    }.items():
        for y, x in celdas:
            filas.append(dict(fire_id=fid, t_idx=5, y_idx=y, x_idx=x,
                              area_ha=100.0, year=2019))
    return pd.DataFrame(filas)


def _fuego_sintetico():
    """is_fire del dia 5: arde dentro de los incendios 1 y 3, no del 2."""
    m = np.zeros((200, 200), dtype=bool)
    m[60, 70] = True
    m[80, 80] = True
    return {5: m}


def test_el_indice_cuenta_los_descartes_en_vez_de_perderlos():
    """C5 y M10: un `except` que salta una muestra sin contarla.

    train_spread_v4.py:73 hacia `except Exception: pass` dentro del filtro, asi
    que un parche ilegible desaparecia del conjunto sin dejar rastro y nadie
    sabia sobre que datos se habia entrenado.
    """
    from src.data.spread_effis import construir_indice

    fuego = _fuego_sintetico()
    muestras, descartes = construir_indice(
        _effis_sintetico(), lambda t: fuego[t], radio=16, forma=(200, 200)
    )

    assert len(muestras) == 1, "solo el incendio 1 es utilizable"
    assert muestras[0]["fire_id"] == 1
    assert muestras[0]["centro"] == (60, 70)
    assert descartes == {"sin_deteccion": 1, "no_cabe": 1, "fuera_del_raster": 0,
                         "fuera_del_periodo_firms": 0}


def test_el_indice_lleva_el_split_de_cada_incendio():
    """El split temporal del proyecto: train <=2020, val 2021-2022, test 2023-2024."""
    from src.data.spread_effis import construir_indice

    effis = _effis_sintetico()
    effis.loc[effis.fire_id == 1, "year"] = 2022
    fuego = _fuego_sintetico()

    muestras, _ = construir_indice(effis, lambda t: fuego[t], radio=16,
                                  forma=(200, 200))

    assert muestras[0]["split"] == "val"


# ---------------------------------------------------------------------------
# Relleno de huecos. Medido sobre 40 ventanas reales de EFFIS: 11 de los 23
# canales traen NaN, los siete meteorologicos en el 2,344% de las celdas-dia, y
# 9 de cada 40 ventanas tienen al menos uno. La mitad de esos huecos cae DENTRO
# de is_spain y esta disperso por el interior, asi que no son celdas de mar.
# ---------------------------------------------------------------------------

def test_el_relleno_es_la_media_de_cada_canal_no_un_cero_global():
    """M7: rellenar con 0 pone elevacion a 0 m y LST a 0 K.

    `nan_fill_values` del registro devuelve 0,0 en los 23 canales de propagacion
    porque el unico marcado nan_neutral es LAI, que no esta en SPREAD_FEATURES.
    Usarla aqui seria `nan_to_num(nan=0.0)` con otro nombre.
    """
    from src.data.spread_effis import relleno_por_canal

    stats = {"elevation_mean": {"mean": 686.265, "std": 401.434},
             "LST": {"mean": 286.365, "std": 9.740}}

    r = relleno_por_canal(["elevation_mean", "LST"], stats)

    # float32: el tensor de entrada lo es, asi que el relleno tambien.
    assert r.dtype == np.float32
    assert r.tolist() == pytest.approx([686.265, 286.365], abs=1e-3)


def test_un_canal_sin_estadisticas_lanza_en_vez_de_rellenar_con_cero():
    """Un relleno inventado es un valor por defecto plausible, y esta prohibido."""
    from src.data.spread_effis import relleno_por_canal

    with pytest.raises(KeyError, match="FWI"):
        relleno_por_canal(["FWI"], {"elevation_mean": {"mean": 1.0, "std": 1.0}})


def test_rellenar_sustituye_canal_por_canal_y_cuenta_cuantas():
    """A2: un hueco que nadie cuenta es un conjunto de entrenamiento desconocido.

    El guardia de ignicion contaba por worker mientras el umbral dividia por el
    dataset entero, asi que toleraba el 4% creyendo tolerar el 1%.
    """
    from src.data.spread_effis import rellenar_huecos

    x = np.zeros((1, 2, 2, 2), dtype=np.float32)
    x[0, 0, 0, 0] = np.nan
    x[0, 1, 1, 1] = np.nan
    relleno = np.array([10.0, 20.0], dtype=np.float32)

    lleno, n = rellenar_huecos(x, relleno)

    assert n == 2
    assert lleno[0, 0, 0, 0] == 10.0, "el canal 0 se rellena con SU media"
    assert lleno[0, 1, 1, 1] == 20.0, "el canal 1 con la suya, no con la del 0"
    assert not np.isnan(lleno).any()


def test_demasiado_relleno_aborta_con_el_numero_en_el_mensaje():
    """A2: el disco externo tiene el mapa de objetos de APFS danyado.

    Si una muestra llega medio vacia hay que parar, no entrenar sobre ella.
    """
    from src.data.spread_effis import comprobar_relleno

    comprobar_relleno(rellenadas=5, total=1000, umbral=0.10)     # 0,5%: pasa

    with pytest.raises(RuntimeError, match="20"):
        comprobar_relleno(rellenadas=200, total=1000, umbral=0.10)


def test_la_mascara_de_evaluacion_excluye_tambien_las_celdas_sin_dato():
    """Una celda cuyo valor nos hemos inventado no puede puntuar."""
    fuego_hoy = np.zeros((4, 4), dtype=bool)
    fuego_hoy[0, 0] = True
    sin_dato = np.zeros((4, 4), dtype=bool)
    sin_dato[3, 3] = True

    m = mascara_de_evaluacion(fuego_hoy, sin_dato=sin_dato)

    assert m.sum() == 14, "16 celdas menos la que arde y la que no tiene dato"
    assert not m[0, 0] and not m[3, 3]


# ---------------------------------------------------------------------------
# Lectura de la ventana
# ---------------------------------------------------------------------------

def test_el_vector_viento_apunta_a_favor_del_viento():
    """C4: la API sirve el vector girado 180 grados respecto al entrenamiento.

    `wind_direction` dice de DONDE viene el viento, asi que el vector de
    desplazamiento lleva signo negativo. data_fetcher.py:448 lo calcula sin el,
    y ningun test ejecutaba ese camino. Aqui la convencion vive en UNA funcion
    para que no pueda haber dos.
    """
    from src.data.spread_effis import viento_uv

    u, v = viento_uv(np.array([10.0]), np.array([0.0]))       # viento del norte
    assert v[0] == pytest.approx(-10.0, abs=1e-6), "del norte sopla HACIA el sur"
    assert u[0] == pytest.approx(0.0, abs=1e-6)

    u, v = viento_uv(np.array([10.0]), np.array([90.0]))      # viento del este
    assert u[0] == pytest.approx(-10.0, abs=1e-6), "del este sopla HACIA el oeste"
    assert v[0] == pytest.approx(0.0, abs=1e-6)


def test_leer_ventana_pone_el_dia_de_hoy_en_el_ultimo_timestep(synthetic_datacube):
    """M5: la perdida fisica de SwinV2 leia x[:, 0] creyendo que era hoy.

    En SpreadDataset x_seq[0] es el dia MAS ANTIGUO. Medido: en el 79,9% de los
    incendios la ventana de anteayer esta vacia, asi que construir la zona
    alcanzable con ella penalizaba toda prediccion de fuego, tambien la correcta.
    """
    from src.data.spread_effis import leer_ventana

    ds = synthetic_datacube.copy(deep=True)
    ds["t2m_mean"][:] = 0.0
    ds["t2m_mean"][10] = 10.0      # anteayer
    ds["t2m_mean"][11] = 11.0      # ayer
    ds["t2m_mean"][12] = 12.0      # hoy

    w = leer_ventana(ds, "t2m_mean", t0=12, contexto=3, y1=0, y2=4, x1=0, x2=4)

    assert w.shape == (3, 4, 4)
    assert w[0].mean() == pytest.approx(10.0), "x[0] es el dia mas antiguo"
    assert w[-1].mean() == pytest.approx(12.0), "x[-1] es HOY, el dia de la prediccion"


def test_una_variable_estatica_se_difunde_a_los_tres_dias(synthetic_datacube):
    """La topografia no cambia entre ayer y hoy, pero el tensor pide T dias."""
    from src.data.spread_effis import leer_ventana

    w = leer_ventana(synthetic_datacube, "elevation_mean", t0=12, contexto=3,
                     y1=0, y2=4, x1=0, x2=4)

    assert w.shape == (3, 4, 4)
    assert np.array_equal(w[0], w[2])


def test_no_se_fabrica_historia_cuando_el_contexto_no_cabe(synthetic_datacube):
    """El clamp `t = max(0, ...)` repetia el primer dia como si fuera historia.

    data_prop_improved.py lo hace en dos sitios. Un dia repetido es una entrada
    inventada, y el modelo no puede distinguirla de tres dias de calma real.
    """
    from src.data.spread_effis import leer_ventana

    with pytest.raises(ValueError, match="contexto"):
        leer_ventana(synthetic_datacube, "t2m_mean", t0=1, contexto=3,
                     y1=0, y2=4, x1=0, x2=4)


def test_el_viento_leido_de_la_ventana_usa_la_convencion_del_entrenamiento(synthetic_datacube):
    """C4: una sola definicion del signo, la de viento_uv."""
    from src.data.spread_effis import leer_ventana

    ds = synthetic_datacube.copy(deep=True)
    ds["wind_speed_mean"][:] = 10.0
    ds["wind_direction_mean"][:] = 0.0                   # viento del norte

    v = leer_ventana(ds, "wind_v", t0=12, contexto=3, y1=0, y2=4, x1=0, x2=4)

    assert v.mean() == pytest.approx(-10.0, abs=0.01)


def test_el_clc_usa_el_inventario_del_anyo_no_el_de_2018_siempre(synthetic_datacube):
    """A5: la API sirve CLC_2018 para cualquier anyo.

    El comentario de DEFAULT_FEATURE_VARS dice que el CLC dinamico existe
    precisamente para no usar 2018 en fuegos antiguos.
    """
    from src.data.spread_effis import leer_ventana

    ds = synthetic_datacube.copy(deep=True)               # las fechas son de 2020
    ds["CLC_2006_forest_proportion"][:] = 0.1
    ds["CLC_2012_forest_proportion"][:] = 0.5
    ds["CLC_2018_forest_proportion"][:] = 0.9

    w = leer_ventana(ds, "CLC_current_forest_proportion", t0=12, contexto=3,
                     y1=0, y2=4, x1=0, x2=4)

    assert w.mean() == pytest.approx(0.9, abs=1e-5), "2020 cae en el bucket de 2018"


# ---------------------------------------------------------------------------
# La muestra completa
# ---------------------------------------------------------------------------

@pytest.fixture
def cubo_con_fuego(synthetic_datacube):
    """El datacubo sintetico no trae is_fire: SpreadDataset lo lee y ningun
    test podia ejercitarlo. Se anyade aqui un incendio conocido."""
    ds = synthetic_datacube.copy(deep=True)
    ds["is_fire"] = ds["is_fire_firms"] * 0
    ds["is_fire"][12, 40:42, 40:42] = 1        # hoy arden 4 celdas
    return ds


@pytest.fixture
def muestra_sintetica():
    """Un incendio de 9 celdas; 4 de ellas ya ardian en t0."""
    ys, xs = np.meshgrid(np.arange(40, 43), np.arange(40, 43), indexing="ij")
    return {"fire_id": 7, "t_idx": 12, "centro": (41, 41),
            "celdas": (ys.ravel(), xs.ravel()), "anyo": 2020, "split": "train"}


def _stats_planas(canales):
    return {c: {"mean": 0.0, "std": 1.0} for c in canales}


def test_la_muestra_tiene_la_forma_que_declara(cubo_con_fuego, muestra_sintetica):
    """El contrato de entrada: (T, canales+1, 2*radio, 2*radio)."""
    from src.data.spread_effis import construir_muestra

    canales = ["elevation_mean", "t2m_mean", "wind_u"]
    m = construir_muestra(cubo_con_fuego, muestra_sintetica, canales,
                          _stats_planas(canales), contexto=3, radio=8)

    assert m["x"].shape == (3, 4, 16, 16), "3 canales + fire_state"
    assert m["y"].shape == (16, 16)
    assert m["mascara"].shape == (16, 16)


def test_el_fire_state_trae_las_detecciones_reales(cubo_con_fuego, muestra_sintetica):
    """A5: la API fabrica un cuadrado 5x5 de unos en el centro.

    El modelo nunca ve el perimetro real, sino una forma inventada siempre igual.
    """
    from src.data.spread_effis import construir_muestra

    canales = ["elevation_mean"]
    m = construir_muestra(cubo_con_fuego, muestra_sintetica, canales,
                          _stats_planas(canales), contexto=3, radio=8)

    hoy = m["x"][-1, -1]
    assert hoy.sum() == 4, "las 4 celdas que arden de verdad, ni una mas"
    assert m["x"][0, -1].sum() == 0, "anteayer no ardia nada"


def test_la_etiqueta_son_las_casillas_nuevas_dentro_de_la_ventana(cubo_con_fuego, muestra_sintetica):
    """C1: la huella es de 9 celdas y 4 ya ardian. Quedan 5."""
    from src.data.spread_effis import construir_muestra

    canales = ["elevation_mean"]
    m = construir_muestra(cubo_con_fuego, muestra_sintetica, canales,
                          _stats_planas(canales), contexto=3, radio=8)

    assert m["y"].sum() == 5
    assert m["mascara"].sum() == 16 * 16 - 4, "las 4 que ya arden no se puntuan"


def test_una_muestra_con_demasiados_huecos_aborta(cubo_con_fuego, muestra_sintetica):
    """A2: el volumen externo corrompe ficheros sin que torch.load lo note."""
    from src.data.spread_effis import construir_muestra

    ds = cubo_con_fuego.copy(deep=True)
    ds["t2m_mean"][10:13, 33:49, 33:49] = np.nan       # la ventana entera
    canales = ["t2m_mean"]

    with pytest.raises(RuntimeError, match="rellenado"):
        construir_muestra(ds, muestra_sintetica, canales, _stats_planas(canales),
                          contexto=3, radio=8, umbral_relleno=0.10)


def test_las_celdas_rellenadas_no_puntuan(cubo_con_fuego, muestra_sintetica):
    """Una celda cuyo valor nos hemos inventado no puede contar ni a favor ni en
    contra. Medido: 11 de los 23 canales traen NaN y 9 de cada 40 ventanas
    tienen al menos uno, asi que esto pasa constantemente, no es un caso raro.
    """
    from src.data.spread_effis import construir_muestra

    ds = cubo_con_fuego.copy(deep=True)
    ds["t2m_mean"][12, 35:37, 35:37] = np.nan      # 4 celdas sin dato hoy
    canales = ["t2m_mean"]

    m = construir_muestra(ds, muestra_sintetica, canales, _stats_planas(canales),
                          contexto=3, radio=8)

    assert m["rellenadas"] == 4
    # la ventana empieza en (33, 33): las celdas (35,35)..(36,36) caen en (2,2)..(3,3)
    assert not m["mascara"][2:4, 2:4].any(), "las rellenadas quedan fuera de la evaluacion"
    assert m["mascara"].sum() == 16 * 16 - 4 - 4, "menos las 4 que arden y las 4 sin dato"


def test_la_reanudacion_va_por_identidad_no_por_conteo(tmp_path):
    """M7: prepare_spread_patches_v2 reanudaba con `if i < existing: continue`.

    Su `except` de mas abajo saltaba una muestra SIN incrementar el contador, asi
    que si una corrida fallo en la muestra k, al reanudar se saltaban muestras
    distintas de las guardadas. Es el defecto que los rulings R17 y R18 cerraron
    para ignicion en la Task 7; aqui la reanudacion mira QUE fire_id faltan.
    """
    from src.data.spread_effis import pendientes

    muestras = [{"fire_id": i} for i in (10, 20, 30, 40)]
    (tmp_path / "fuego_000010.pt").touch()
    (tmp_path / "fuego_000030.pt").touch()      # hueco: falto la 20

    faltan = pendientes(muestras, tmp_path)

    assert [m["fire_id"] for m in faltan] == [20, 40], (
        "reanudar por conteo se habria saltado la 20 y la 30"
    )


def test_una_ventana_que_se_sale_del_raster_se_descarta_y_se_cuenta():
    """La corrida real reviento aqui: isel devolvio 30 filas en vez de 32.

    `cabe_en_ventana` comprueba que el perimetro cabe en la VENTANA; nadie
    comprobaba que la ventana cabe en el MAPA. Rellenar con ceros inventaria
    terreno donde no hay, asi que la muestra se descarta. Medido: afecta a 7 de
    los 3533 incendios (0,2%).
    """
    from src.data.spread_effis import construir_indice
    import pandas as pd

    effis = pd.DataFrame([
        dict(fire_id=1, t_idx=5, y_idx=60, x_idx=70, area_ha=1.0, year=2019),
        dict(fire_id=2, t_idx=5, y_idx=3,  x_idx=20, area_ha=1.0, year=2019),  # borde norte
    ])
    m = np.zeros((200, 200), dtype=bool)
    m[60, 70] = True
    m[3, 20] = True

    muestras, descartes = construir_indice(effis, lambda t: m, radio=16,
                                           forma=(200, 200))

    assert [x["fire_id"] for x in muestras] == [1]
    assert descartes["fuera_del_raster"] == 1


def test_el_resumen_del_manifiesto_sale_del_disco_no_de_la_corrida(tmp_path):
    """El manifiesto de la primera corrida declaraba mal su propio alcance.

    `celdas_rellenadas` acumulaba durante la corrida mientras `ficheros_por_split`
    contaba el disco, asi que tras reanudar el manifiesto mezclaba las 2631
    muestras de la segunda corrida con las 3496 que habia en disco. Un manifiesto
    cuyo alcance no es el que dice sirve de poco en una auditoria.
    """
    import torch
    from src.data.spread_effis import resumen_de_disco

    for split, ids, rell in (("train", (1, 2), (0, 10)), ("val", (3,), (5,))):
        (tmp_path / split).mkdir()
        for fid, r in zip(ids, rell):
            torch.save({"rellenadas": r, "fraccion_rellenada": r / 100.0},
                       tmp_path / split / f"fuego_{fid:06d}.pt")

    r = resumen_de_disco(tmp_path)

    assert r["ficheros_por_split"] == {"train": 2, "val": 1, "test": 0}
    assert r["celdas_rellenadas"] == 15, "suma lo que hay EN DISCO, no lo de esta corrida"
    assert r["muestras_sin_huecos"] == 1


# ---------------------------------------------------------------------------
# El estado del fuego desde FIRMS (2026-11-15): is_fire del cubo son los
# poligonos finales de EFFIS rasterizados, asi que la etiqueta era el borde.
# ---------------------------------------------------------------------------

@pytest.fixture
def firms_sintetico(synthetic_datacube, tmp_path):
    """Un .nc de FIRMS cuyo eje EMPIEZA MAS TARDE que el del cubo (dia 5 del cubo).

    Replica el desajuste real: el cubo arranca en 2007 y FIRMS en 2012, asi que
    un indice del cubo no vale como indice de FIRMS.
    """
    import xarray as xr
    tiempos = synthetic_datacube.time.values
    t_firms = tiempos[5:25]
    datos = np.zeros((len(t_firms), synthetic_datacube.sizes["y"],
                      synthetic_datacube.sizes["x"]), dtype=np.float32)
    for i in range(len(t_firms)):
        # El indice FIRMS se codifica en el ESPACIO: cada dia marca UNA celda
        # distinta. Con la misma celda todos los dias, leer un dia equivocado
        # pasaba igual.
        datos[i, i // 4, i % 4] = 1
    ds = xr.Dataset({"is_fire_firms": (("time", "y", "x"), datos)},
                    coords={"time": t_firms,
                            "y": synthetic_datacube.y, "x": synthetic_datacube.x})
    ruta = tmp_path / "is_fire_firms.nc"
    ds.to_netcdf(ruta)
    return ruta, tiempos


def test_lector_firms_convierte_por_fecha_no_por_indice(firms_sintetico):
    from src.data.spread_effis import LectorFirms

    ruta, tiempos = firms_sintetico
    lector = LectorFirms(ruta, tiempos)

    assert lector.indice(5) == 0, "el primer dia de FIRMS es el 5 del cubo"
    assert lector.indice(12) == 7
    assert lector.indice(4) is None, "antes del inicio de FIRMS"
    assert lector.indice(30) is None, "despues del fin de FIRMS"
    assert lector.cubre(12, 3) and lector.cubre(7, 3)
    assert not lector.cubre(6, 3), "t0-2 = 4 cae antes de FIRMS"
    with pytest.raises(ValueError):
        lector.ventana(6, 3, 0, 4, 0, 4)


def _celdas(m):
    return set(zip(*np.nonzero(m)))


def test_lector_firms_mascara_marca_la_celda_del_indice_mapeado(firms_sintetico):
    from src.data.spread_effis import LectorFirms

    ruta, tiempos = firms_sintetico
    lector = LectorFirms(ruta, tiempos)
    m = lector.mascara(12)                      # indice FIRMS 7 -> celda (1, 3)
    assert m.dtype == bool
    assert _celdas(m) == {(1, 3)}, "ni la del indice 12 (3, 0) ni otra"


def test_lector_firms_ventana_tiene_t0_al_final(firms_sintetico):
    from src.data.spread_effis import LectorFirms

    ruta, tiempos = firms_sintetico
    lector = LectorFirms(ruta, tiempos)
    w = lector.ventana(12, 3, 0, 4, 0, 4)       # indices FIRMS 5, 6, 7
    assert w.shape == (3, 4, 4) and w.dtype == bool
    assert _celdas(w[0]) == {(1, 1)}, "anteayer = indice 5"
    assert _celdas(w[1]) == {(1, 2)}, "ayer = indice 6"
    assert _celdas(w[2]) == {(1, 3)}, "hoy = indice 7, en el ULTIMO paso"


def _leer_fuego_ayer_si_hoy_no(y1, x1):
    """Fuego sintetico: (40,40) ardia en t0-1 y no en t0; (41,41) arde hoy."""
    def leer(t0, contexto, y1_, y2_, x1_, x2_):
        f = np.zeros((contexto, y2_ - y1_, x2_ - x1_), dtype=bool)
        f[-2, 40 - y1_, 40 - x1_] = True
        f[-1, 41 - y1_, 41 - x1_] = True
        return f
    return leer


def test_ya_ardio_contexto_excluye_lo_que_ardia_ayer(cubo_con_fuego, muestra_sintetica):
    from src.data.spread_effis import construir_muestra

    canales = ["elevation_mean"]
    leer = _leer_fuego_ayer_si_hoy_no(33, 33)
    kw = dict(contexto=3, radio=8, leer_fuego=leer)
    ctx = construir_muestra(cubo_con_fuego, muestra_sintetica, canales,
                            _stats_planas(canales), ya_ardio="contexto", **kw)
    hoy = construir_muestra(cubo_con_fuego, muestra_sintetica, canales,
                            _stats_planas(canales), ya_ardio="hoy", **kw)

    # ventana empieza en (33, 33): la celda (40, 40) cae en (7, 7)
    assert not ctx["y"][7, 7] and not ctx["mascara"][7, 7]
    assert hoy["y"][7, 7] and hoy["mascara"][7, 7], "con 'hoy' ayer no cuenta"
    # lo que arde hoy queda fuera en ambos
    assert not ctx["y"][8, 8] and not hoy["y"][8, 8]
    # fire_state sale del lector, no del is_fire del cubo
    assert ctx["x"][-1, -1].sum() == 1 and ctx["x"][-2, -1].sum() == 1


def test_ya_ardio_invalido_lanza(cubo_con_fuego, muestra_sintetica):
    from src.data.spread_effis import construir_muestra

    canales = ["elevation_mean"]
    with pytest.raises(ValueError, match="ya_ardio"):
        construir_muestra(cubo_con_fuego, muestra_sintetica, canales,
                          _stats_planas(canales), contexto=3, radio=8,
                          ya_ardio="ayer")


def test_fuera_del_periodo_firms_se_descarta_y_no_es_sin_deteccion():
    from src.data.spread_effis import construir_indice

    fuego = _fuego_sintetico()
    muestras, descartes = construir_indice(
        _effis_sintetico(), lambda t: fuego[t], radio=16, forma=(200, 200),
        cubre=lambda t0: False,
    )
    assert muestras == []
    assert descartes["fuera_del_periodo_firms"] == 3
    assert descartes["sin_deteccion"] == 0


def test_no_se_mezclan_fuentes_al_reanudar(tmp_path):
    import json
    from scripts.prepare_spread_patches import comprobar_reanudacion

    from src.features import RETARDO_VEGETACION

    # manifiesto de EFFIS de hoy: sin fuente_estado cuenta como "effis"
    hoy = {"contexto": 3, "radio": 16, "clc": "por_anyo",
           "retardo_vegetacion": RETARDO_VEGETACION}
    (tmp_path / "manifiesto.json").write_text(json.dumps(hoy))
    comprobar_reanudacion(tmp_path, "effis", 3, 16)           # no lanza
    with pytest.raises(SystemExit, match="fuente_estado"):
        comprobar_reanudacion(tmp_path, "firms", 3, 16)
    with pytest.raises(SystemExit, match="radio"):
        comprobar_reanudacion(tmp_path, "effis", 3, 8)
    comprobar_reanudacion(tmp_path / "no_existe", "firms", 3, 16)   # sin manifiesto, vale

    # Un manifiesto anterior a A3 (CLC por la regla vieja, vegetacion del mismo
    # dia, como spread_firms del 15-11) no se completa con muestras nuevas.
    (tmp_path / "manifiesto.json").write_text(json.dumps({"contexto": 3, "radio": 16}))
    with pytest.raises(SystemExit, match="retardo_vegetacion"):
        comprobar_reanudacion(tmp_path, "effis", 3, 16)


def _args(estado, ruta_firms=None, contexto=3, radio=8):
    import argparse
    return argparse.Namespace(estado=estado, firms=str(ruta_firms),
                              contexto=contexto, radio=radio)


def test_preparar_estado_firms_usa_ya_ardio_contexto_y_cuenta_fuera_de_periodo(
        firms_sintetico, synthetic_datacube):
    import pandas as pd
    from scripts.prepare_spread_patches import preparar_estado

    ruta, _ = firms_sintetico                # FIRMS cubre t = 5..24 del cubo
    filas = []
    # incendio 1: t=12, su detectada es la celda (1, 3) que FIRMS marca en t=12
    for y, x in [(1, 3)]:
        filas.append(dict(fire_id=1, t_idx=12, y_idx=y, x_idx=x, area_ha=1.0, year=2020))
    # incendio 2: t=6, su contexto empieza en t=4, antes de FIRMS
    for y, x in [(1, 3)]:
        filas.append(dict(fire_id=2, t_idx=6, y_idx=y, x_idx=x, area_ha=1.0, year=2020))
    effis = pd.DataFrame(filas)

    muestras, descartes, kw, fuente = preparar_estado(
        _args("firms", ruta, radio=1), synthetic_datacube, effis)

    assert fuente == "firms"
    assert kw["ya_ardio"] == "contexto"
    assert kw["leer_fuego"].__self__.__class__.__name__ == "LectorFirms"
    assert descartes["fuera_del_periodo_firms"] == 1
    assert descartes["sin_deteccion"] == 0
    assert [m["fire_id"] for m in muestras] == [1]


def test_preparar_estado_effis_no_pasa_nada_extra(cubo_con_fuego):
    import pandas as pd
    from scripts.prepare_spread_patches import preparar_estado

    effis = pd.DataFrame([dict(fire_id=1, t_idx=12, y_idx=40, x_idx=40,
                               area_ha=1.0, year=2020)])
    muestras, descartes, kw, fuente = preparar_estado(
        _args("effis", radio=8), cubo_con_fuego, effis)
    assert fuente == "effis" and kw == {}
    assert descartes["fuera_del_periodo_firms"] == 0
    assert len(muestras) == 1
