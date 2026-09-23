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
        1: [(10, 20), (10, 21), (11, 20)],          # bueno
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
    m[10, 20] = True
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
        _effis_sintetico(), lambda t: fuego[t], radio=16
    )

    assert len(muestras) == 1, "solo el incendio 1 es utilizable"
    assert muestras[0]["fire_id"] == 1
    assert muestras[0]["centro"] == (10, 20)
    assert descartes == {"sin_deteccion": 1, "no_cabe": 1}


def test_el_indice_lleva_el_split_de_cada_incendio():
    """El split temporal del proyecto: train <=2020, val 2021-2022, test 2023-2024."""
    from src.data.spread_effis import construir_indice

    effis = _effis_sintetico()
    effis.loc[effis.fire_id == 1, "year"] = 2022
    fuego = _fuego_sintetico()

    muestras, _ = construir_indice(effis, lambda t: fuego[t], radio=16)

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
