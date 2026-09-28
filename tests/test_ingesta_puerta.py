"""La puerta de 2024: el criterio de aceptacion de toda la ingesta.

Reconstruye febrero, julio y octubre de 2024 con la cadena nueva y los compara
contra el cubo publicado. Los umbrales salen de la spec, seccion 5:

  - ERA5-Land y FWI: correlacion > 0,999. Es la misma fuente con interpolacion
    determinista; si no reproduce, la cadena esta mal y se para.
  - SWI, LST: correlacion > 0,99.
  - NDVI, LAI: se espera diferencia real (V2->V3 con correccion BRDF). El
    criterio no es coincidir sino cuanto se desvia MEDIDO EN SIGMAS del canal,
    porque un delta de 0,02 en NDVI significa cosas distintas segun su dispersion.
    < 0,25 sigma pasa; 0,25-0,5 pasa con aviso; > 0,5 para.
"""
import numpy as np
import pytest

from src.ingesta.puerta import (
    UMBRALES, comparar_variable, medir_sigma_informativo, obtener_stats,
    veredicto,
)


def _stats(media=0.4, sigma=0.2):
    return {"mean": media, "std": sigma}


def test_una_variable_de_era5_identica_pasa():
    rng = np.random.default_rng(0)
    a = rng.normal(20.0, 5.0, size=1000)
    mascara = np.ones(1000, dtype=bool)

    r = comparar_variable(a, a.copy(), mascara, "t2m_mean", _stats())

    assert r["veredicto"] == "pasa"
    assert r["correlacion"] == pytest.approx(1.0)


def test_una_variable_de_era5_desplazada_para_la_ejecucion():
    """Un sesgo constante mata la correlacion menos que el ruido, asi que el
    test usa ruido: si la cadena esta mal, no correlaciona."""
    rng = np.random.default_rng(1)
    a = rng.normal(20.0, 5.0, size=1000)
    b = rng.normal(20.0, 5.0, size=1000)  # independiente
    mascara = np.ones(1000, dtype=bool)

    r = comparar_variable(a, b, mascara, "t2m_mean", _stats())

    assert r["veredicto"] == "para"


def test_ndvi_con_desviacion_pequenya_pasa():
    rng = np.random.default_rng(2)
    ref = rng.normal(0.4, 0.2, size=1000)
    nuevo = ref + 0.02  # 0,1 sigma con sigma=0,2
    mascara = np.ones(1000, dtype=bool)

    r = comparar_variable(nuevo, ref, mascara, "NDVI", _stats(sigma=0.2))

    assert r["desviacion_sigma"] == pytest.approx(0.1, abs=0.02)
    assert r["veredicto"] == "pasa"


def test_ndvi_en_la_banda_intermedia_pasa_con_aviso():
    rng = np.random.default_rng(3)
    ref = rng.normal(0.4, 0.2, size=1000)
    nuevo = ref + 0.07  # 0,35 sigma
    mascara = np.ones(1000, dtype=bool)

    r = comparar_variable(nuevo, ref, mascara, "NDVI", _stats(sigma=0.2))

    assert r["veredicto"] == "pasa_con_aviso"


def test_ndvi_muy_desviado_para_la_ejecucion():
    """Por encima de 0,5 sigma no se distingue si el modelo empeora o es el sensor."""
    rng = np.random.default_rng(4)
    ref = rng.normal(0.4, 0.2, size=1000)
    nuevo = ref + 0.15  # 0,75 sigma
    mascara = np.ones(1000, dtype=bool)

    r = comparar_variable(nuevo, ref, mascara, "NDVI", _stats(sigma=0.2))

    assert r["veredicto"] == "para"


def test_la_mascara_excluye_las_celdas_de_fuera_de_espanya():
    """Comparar sobre el mar mete celdas que ninguna de las dos cadenas define."""
    ref = np.array([1.0, 2.0, 3.0, 999.0])
    nuevo = np.array([1.0, 2.0, 3.0, -999.0])
    mascara = np.array([True, True, True, False])

    r = comparar_variable(nuevo, ref, mascara, "t2m_mean", _stats())

    assert r["n_celdas"] == 3


def test_el_veredicto_global_es_el_peor_de_los_individuales():
    assert veredicto([{"veredicto": "pasa"}, {"veredicto": "pasa"}]) == "pasa"
    assert veredicto([{"veredicto": "pasa"},
                      {"veredicto": "pasa_con_aviso"}]) == "pasa_con_aviso"
    assert veredicto([{"veredicto": "pasa_con_aviso"},
                      {"veredicto": "para"}]) == "para"


def test_la_variable_exacta_identica_pasa():
    """Minor: la rama 'exacta' (is_holiday y binarias futuras) no tenia test."""
    referencia = np.array([0.0, 1.0, 0.0, 1.0])
    nuevo = referencia.copy()
    mascara = np.ones(4, dtype=bool)

    r = comparar_variable(nuevo, referencia, mascara, "is_holiday", _stats())

    assert r["veredicto"] == "pasa"


def test_la_variable_exacta_con_una_celda_distinta_para():
    """La otra mitad del mismo defecto: una sola celda que difiere debe parar,
    no pasar con aviso -- 'exacta' no tiene banda intermedia."""
    referencia = np.array([0.0, 1.0, 0.0, 1.0])
    nuevo = np.array([0.0, 1.0, 0.0, 0.0])
    mascara = np.ones(4, dtype=bool)

    r = comparar_variable(nuevo, referencia, mascara, "is_holiday", _stats())

    assert r["veredicto"] == "para"


def test_obtener_stats_sin_la_variable_para_con_su_nombre():
    """Defecto Importante: `stats.get(nombre, {"mean": 0.0, "std": 1.0})`
    inventaba un std cuando ignition_stats.json no cubria la variable, lo que
    convierte el umbral en sigmas en un numero sin sentido en vez de fallar.
    `obtener_stats` debe pararse nombrando la variable ausente."""
    with pytest.raises(KeyError, match="NDVI"):
        obtener_stats({"LAI": _stats()}, "NDVI")


def test_std_cero_para_en_vez_de_sustituir_por_uno():
    """Minor: `float(stats["std"]) or 1.0` sustituia un std de 0.0 por 1.0 en
    silencio. Debe pararse nombrando la variable, no inventar el umbral."""
    rng = np.random.default_rng(5)
    ref = rng.normal(0.4, 0.2, size=100)
    nuevo = ref + 0.05
    mascara = np.ones(100, dtype=bool)

    with pytest.raises(ValueError, match="NDVI"):
        comparar_variable(nuevo, ref, mascara, "NDVI", _stats(sigma=0.0))


def test_la_medicion_informativa_de_lst_no_pasa_por_umbrales():
    """Critico: la desviacion de la coleccion de PRODUCCION de LST es
    informacion, no criterio. `medir_sigma_informativo` no consulta UMBRALES
    ni devuelve un 'veredicto': estructuralmente no puede colarse en
    `resultados` ni cambiar lo que decide `veredicto()`."""
    rng = np.random.default_rng(6)
    ref = rng.normal(300.0, 5.0, size=200)
    nuevo = ref + 100.0  # desviacion enorme, digna de parar si fuera criterio
    mascara = np.ones(200, dtype=bool)

    # "LST_produccion_3km" no esta en UMBRALES a proposito: si la funcion
    # consultara UMBRALES[nombre] como comparar_variable, esto lanzaria
    # KeyError antes de llegar al assert.
    desviacion = medir_sigma_informativo(
        nuevo, ref, mascara, _stats(sigma=5.0), nombre="LST_produccion_3km")

    assert isinstance(desviacion, float)
    assert desviacion > 0.5


def test_ningun_umbral_se_escribe_a_mano_fuera_de_variables_dinamicas():
    """Guardia de regresion, no una comprobacion de logica.

    Hoy UMBRALES se construye recorriendo VARIABLES_DINAMICAS, asi que esto se
    cumple por construccion. Existe para que el dia que alguien escriba el
    diccionario a mano -- o anyada una variable dinamica nueva -- se entere de
    que ha dejado una sin umbral, en vez de que pase por la puerta sin que nadie
    la mire. Declarado tautologico a proposito en el escaneo previo.
    """
    from src.ingesta.cubo import VARIABLES_DINAMICAS
    sin_umbral = [v for v in VARIABLES_DINAMICAS if v not in UMBRALES]
    assert sin_umbral == []
