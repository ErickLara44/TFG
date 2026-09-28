"""La puerta lee LST de DOS ficheros por mes de control: revision de la Task 8.

Defecto Critico que fija: la version anterior leia `nuevo["LST"]` -- el build
de PRODUCCION (3 km V3) -- como criterio, y buscaba un `cubo_AAAAMM_lst_v3.nc`
informativo que nada en el repo produce. El criterio real tiene que ser el
build de CONTROL (5 km V2, la coleccion que uso el autor del cubo original),
porque es la unica comparacion que aisla si la cadena esta bien de si el
producto cambio. Estos tests reconstruyen ambos ficheros con datos sinteticos
y fijan tres cosas: que el criterio lee el de control, que su ausencia para
la ejecucion en vez de sustituirse en silencio, y que la medicion informativa
de LST de produccion no puede cambiar el veredicto por muy mal que salga.
"""
import json
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from scripts import validar_puerta_2024
from src import config
from src.features import IGNITION_CHANNELS
from src.ingesta.cubo import VARIABLES_DINAMICAS

_DIAS = pd.date_range("2024-02-01", periods=5, freq="D")
_Y = np.array([0.0, 1.0, 2.0])
_X = np.array([0.0, 1.0, 2.0])
_FORMA = (len(_DIAS), len(_Y), len(_X))


def _variables_comunes(rng):
    """Valores identicos para referencia y build de produccion, salvo LST.

    Todas con varianza real (nunca constantes): una correlacion sobre un
    vector constante es NaN, y NaN > 0.999 es False, lo que haria parar el
    test por una razon ajena a lo que se quiere fijar.
    """
    valores = {}
    for nombre in VARIABLES_DINAMICAS:
        if nombre == "is_holiday":
            valores[nombre] = rng.integers(0, 2, size=_FORMA).astype(np.uint8)
        elif nombre != "LST":
            valores[nombre] = rng.normal(10.0, 3.0, size=_FORMA)
    return valores


def _dataset(valores: dict, incluir_is_spain: bool,
             is_spain_fraccionaria: bool = False) -> xr.Dataset:
    data_vars = {
        nombre: (("time", "y", "x"), arr) for nombre, arr in valores.items()
    }
    coords = {"time": _DIAS, "y": _Y, "x": _X}
    if incluir_is_spain:
        if is_spain_fraccionaria:
            is_spain = np.ones((len(_Y), len(_X)), dtype=np.float32)
            is_spain[0, 0] = 0.3
        else:
            is_spain = np.ones((len(_Y), len(_X)), dtype=bool)
        data_vars["is_spain"] = (("y", "x"), is_spain)
    return xr.Dataset(data_vars, coords=coords)


def _preparar_entorno(tmp_path, monkeypatch, con_control: bool,
                      lst_produccion_desviada: bool = True,
                      is_spain_fraccionaria: bool = False,
                      is_holiday_discrepante: bool = False):
    rng = np.random.default_rng(7)
    comunes = _variables_comunes(rng)

    lst_referencia = rng.normal(300.0, 5.0, size=_FORMA)
    lst_control = lst_referencia.copy()
    if lst_produccion_desviada:
        # Independiente y desplazada: si el criterio leyera esto por error, la
        # correlacion cae muy por debajo de 0,99 y el veredicto se va a "para".
        lst_produccion = rng.normal(300.0, 5.0, size=_FORMA) + 40.0
    else:
        # Misma coleccion, diferencia de redondeo: 0,1 sigma con std = 1,0.
        lst_produccion = lst_referencia + 0.1

    produccion = {nombre: arr.copy() for nombre, arr in comunes.items()}
    if is_spain_fraccionaria:
        # La celda (0, 0) tiene is_spain = 0,3: con `> 0.5` queda FUERA del
        # dominio, con `.astype(bool)` queda dentro. Se le mete una barbaridad
        # para que la diferencia entre las dos lecturas sea visible.
        produccion["t2m_mean"][:, 0, 0] += 500.0
    if is_holiday_discrepante:
        produccion["is_holiday"][0, 1, 1] = 1 - produccion["is_holiday"][0, 1, 1]

    referencia = _dataset({**comunes, "LST": lst_referencia}, incluir_is_spain=True,
                          is_spain_fraccionaria=is_spain_fraccionaria)
    ruta_referencia = tmp_path / "referencia.nc"
    referencia.to_netcdf(ruta_referencia)
    monkeypatch.setattr(config, "DATACUBE_PATH", str(ruta_referencia))

    reconstruido = tmp_path / "reconstruido"
    reconstruido.mkdir()
    produccion_ds = _dataset({**produccion, "LST": lst_produccion},
                             incluir_is_spain=False)
    produccion_ds.to_netcdf(reconstruido / "cubo_202402.nc")
    if con_control:
        control_ds = xr.Dataset(
            {"LST": (("time", "y", "x"), lst_control)},
            coords={"time": _DIAS, "y": _Y, "x": _X},
        )
        control_ds.to_netcdf(reconstruido / "cubo_202402_lst_control.nc")

    procesado = tmp_path / "processed"
    procesado.mkdir()
    # Critico C2: el fixture anterior indexaba las estadisticas por VARIABLE
    # (`for nombre in VARIABLES_DINAMICAS`), o sea como el codigo queria en vez
    # de como el fichero real esta escrito, y por eso los tests no vieron que la
    # puerta no podia ejecutarse. `data/processed/ignition_stats.json` esta
    # indexado por CANAL: 36 claves, y las de direccion del viento son
    # `wind_direction_mean_sin` / `_cos` y `wind_direction_at_max_speed_sin` /
    # `_cos`. `wind_direction_mean` y `wind_direction_at_max_speed` NO estan, y
    # regenerar el fichero jamas los producira. El fixture se construye ahora
    # desde `src.features.IGNITION_CHANNELS`, que es de donde salen esas claves.
    stats = {canal: {"mean": 0.0, "std": 1.0} for canal in IGNITION_CHANNELS}
    assert "wind_direction_mean" not in stats
    (procesado / "ignition_stats.json").write_text(json.dumps(stats))
    monkeypatch.setenv("IBERFIRE_PROCESSED_DIR", str(procesado))

    monkeypatch.setattr(config, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(validar_puerta_2024, "MESES_DE_CONTROL", [(2024, 2)])
    monkeypatch.setattr(
        sys, "argv",
        ["validar_puerta_2024.py", "--reconstruido", str(reconstruido)])

    return reconstruido


def test_el_criterio_de_lst_usa_el_fichero_de_control(tmp_path, monkeypatch):
    _preparar_entorno(tmp_path, monkeypatch, con_control=True)

    codigo = validar_puerta_2024.main()

    salida = json.loads((tmp_path / "outputs" / "validacion_2024_reconstruido.json")
                        .read_text())
    fila_lst = next(v for v in salida["variables"] if v["variable"] == "LST")
    assert fila_lst["correlacion"] > 0.99
    assert fila_lst["veredicto"] == "pasa"
    assert salida["veredicto"] == "pasa"
    assert codigo == 0


def test_falta_el_fichero_de_control_para_la_ejecucion(tmp_path, monkeypatch):
    reconstruido = _preparar_entorno(tmp_path, monkeypatch, con_control=False)

    with pytest.raises(SystemExit) as excinfo:
        validar_puerta_2024.main()

    mensaje = str(excinfo.value)
    assert "cubo_202402_lst_control.nc" in mensaje
    assert "--lst-coleccion control" in mensaje
    assert not (tmp_path / "outputs" / "validacion_2024_reconstruido.json").exists()


def test_la_medicion_informativa_de_lst_no_cambia_el_veredicto(tmp_path, monkeypatch):
    _preparar_entorno(tmp_path, monkeypatch, con_control=True)

    codigo = validar_puerta_2024.main()

    salida = json.loads((tmp_path / "outputs" / "validacion_2024_reconstruido.json")
                        .read_text())
    informativo = next(i for i in salida["informativos"]
                       if i["mes"] == "2024-02")
    assert informativo["veredicto"] == "informativo"
    assert informativo["desviacion_sigma"] > 0.5
    assert salida["veredicto"] == "pasa"
    assert codigo == 0


def test_la_puerta_se_ejecuta_con_las_estadisticas_indexadas_por_canal(
        tmp_path, monkeypatch):
    """Critico C2: la puerta moria antes de dar ningun veredicto.

    `obtener_stats(stats, nombre)` se llamaba para las 18 variables, de forma
    ANSIOSA, antes de mirar si el umbral de esa variable necesita
    estadisticas. Como el fichero real esta indexado por canal,
    `wind_direction_mean` y `wind_direction_at_max_speed` lanzaban KeyError --
    con un consejo ("regenera con compute_ignition_stats.py") que no puede
    funcionar nunca -- y la ejecucion moria sobre dos variables que no
    necesitan estadisticas en absoluto.

    Este test corre la puerta entera contra un `ignition_stats.json` con las
    claves REALES. Si alguien vuelve a hacer la busqueda ansiosa, vuelve el
    KeyError y este test lo caza.
    """
    _preparar_entorno(tmp_path, monkeypatch, con_control=True)

    codigo = validar_puerta_2024.main()

    salida = json.loads((tmp_path / "outputs" / "validacion_2024_reconstruido.json")
                        .read_text())
    comparadas = {v["variable"] for v in salida["variables"]}
    assert "wind_direction_mean" in comparadas
    assert "wind_direction_at_max_speed" in comparadas
    assert codigo == 0


def test_un_lst_de_produccion_muy_desviado_avisa_de_la_limitacion(
        tmp_path, monkeypatch, capsys):
    """Hallazgo Importante I6: la medida informativa no tenia consecuencia.

    La desviacion de la coleccion V3 respecto al cubo (construido con V2) se
    media y se guardaba en `informativos`, sin umbral, y `veredicto` no puede
    verla por construccion -- mientras la spec, con razon, prohibe recalcular
    las estadisticas de normalizacion. Resultado: un LST V3 sesgado se
    normaliza con estadisticas de entrenamiento de V2 durante toda la ventana
    de test y el unico numero que habla de eso no decide nada.

    No corta la ejecucion, porque no es un defecto de la cadena. Pero por
    encima del umbral imprime un aviso que dice que el cambio de producto tiene
    que declararse como limitacion en la memoria.
    """
    _preparar_entorno(tmp_path, monkeypatch, con_control=True)

    codigo = validar_puerta_2024.main()

    salida = capsys.readouterr().out
    assert "AVISO" in salida
    assert "V2" in salida and "V3" in salida
    assert "limitacion" in salida and "memoria" in salida
    assert codigo == 0, "el aviso no puede cambiar el codigo de salida"


def test_un_lst_de_produccion_alineado_no_avisa_de_nada(
        tmp_path, monkeypatch, capsys):
    """La otra mitad: el aviso tiene umbral, no se imprime siempre. Un aviso
    que sale en todas las corridas no lo lee nadie."""
    _preparar_entorno(tmp_path, monkeypatch, con_control=True,
                      lst_produccion_desviada=False)

    validar_puerta_2024.main()

    assert "AVISO" not in capsys.readouterr().out


def test_la_mascara_de_espanya_usa_el_mismo_corte_que_el_resto_del_proyecto(
        tmp_path, monkeypatch):
    """Hallazgo Importante I8: `.astype(bool)` medía otro dominio.

    src/firms.py, compute_ignition_stats.py, precompute_data.py,
    baseline_persistence.py y calibrate_cluster_filter.py usan todos `> 0.5`.
    La puerta usaba `.astype(bool)`, que mete dentro cualquier valor
    fraccionario distinto de cero -- y `is_waterbody` demuestra que las capas
    de este cubo pueden serlo -- ademas de convertir NaN en True. Medir la
    puerta sobre un dominio mas grande que el que ve el modelo no es un detalle
    cosmetico: decide que celdas entran en la correlacion.

    Aqui la celda (0, 0) tiene is_spain = 0,3 y una diferencia enorme. Con
    `> 0.5` queda fuera y el mes pasa; con `.astype(bool)` entraria y t2m_mean
    pararia la ejecucion.
    """
    _preparar_entorno(tmp_path, monkeypatch, con_control=True,
                      is_spain_fraccionaria=True)

    codigo = validar_puerta_2024.main()

    salida = json.loads((tmp_path / "outputs" / "validacion_2024_reconstruido.json")
                        .read_text())
    fila = next(v for v in salida["variables"] if v["variable"] == "t2m_mean")
    assert fila["n_celdas"] == (len(_Y) * len(_X) - 1) * len(_DIAS)
    assert fila["veredicto"] == "pasa"
    assert codigo == 0


def test_si_is_holiday_no_cuadra_la_pista_habla_de_la_version_de_holidays(
        tmp_path, monkeypatch, capsys):
    """Minor M9: la pista que faltaba, y la que mas falta hace.

    is_holiday es la unica variable con tolerancia cero y la que mas
    probablemente falle por un motivo que NO es un defecto de la cadena: las
    tablas regionales espanyolas del paquete `holidays` cambian entre
    versiones y el cubo se construyo con una mucho mas antigua. La accion que
    sugiere la spec ("revisar el mapa de codigos de comunidad autonoma") seria
    el primer sospechoso equivocado.
    """
    _preparar_entorno(tmp_path, monkeypatch, con_control=True,
                      is_holiday_discrepante=True)

    codigo = validar_puerta_2024.main()

    salida = capsys.readouterr().out
    assert codigo == 1
    assert "holidays" in salida
    assert "version" in salida
