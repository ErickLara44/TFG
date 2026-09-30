"""El cubo nuevo tiene que ser indistinguible del viejo para el pipeline.

`scripts/precompute_data.py` abre DATACUBE_PATH y lee por nombre. Si el fichero
nuevo cambia un nombre, un dtype o una dimension, el fallo aparece horas despues
y lejos de la causa. Este test es el contrato.

Segundo defecto que fija: el disco externo se desmonta a mitad de una escritura
(ya mato una corrida de 11 horas). Un .nc a medias que la reanudacion da por
bueno es peor que no tenerlo. La escritura es atomica: temporal + rename.

Tercer defecto, encontrado en la revision de otra tarea de este plan: un
temporal de nombre fijo (`ruta + ".tmp"`), sin cerrojo, deja que dos ejecuciones
simultaneas del mismo mes se borren el temporal la una a la otra y, como
`Path.replace` renombra por ruta y no por descriptor, promuevan al destino el
fichero de la que termine ultima, quiza parcial. El temporal aqui incorpora el
pid para que dos procesos nunca compartan ruta.

Cuarto defecto, encontrado en la revision de esta misma tarea: el contrato
original recorria las variables de la REFERENCIA (el cubo viejo, 261
variables) y marcaba como "falta" cualquiera que este cubo (las 18 dinamicas
que produce `ensamblar_mes`; las estaticas se fusionan aparte, al final,
segundo plan) no produce por diseno. Cableado asi, cada mes habria reportado
mas de 240 "hallazgos" falsos, enterrando cualquier discrepancia real. El
contrato recorre ahora las variables que el cubo NUEVO produce y comprueba
como se leen contra la referencia; una variable que solo existe en la
referencia no es un hallazgo.

Quinto defecto, encontrado en la revision de esta misma tarea: el pid en el
nombre del temporal cierra la carrera entre dos ejecuciones simultaneas, pero
un proceso que muere sin lanzar -- SIGKILL, el disco externo desconectandose a
mitad, exactamente lo que ya paso en este proyecto -- deja su temporal en
disco para siempre, porque ningun pid futuro coincidira con el del proceso
muerto. Los meses pesan gigabytes y esta maquina tiene ~15 GB libres: los
huerfanos se acumulan en silencio hasta llenar el disco. Antes de escribir
cada mes se barren los temporales de esa ruta cuyo pid ya no esta vivo; los de
un pid vivo se dejan, por si son de otra ejecucion en marcha.
"""
import datetime
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.ingesta.cubo import (
    VARIABLES_DINAMICAS, contrato_de_variables_producidas, escribir_mes_atomico,
    limpiar_temporales_huerfanos,
)


def _mascara(alto=2, ancho=2):
    """La mascara de Espanya de un test: todas las celdas cuentan."""
    return np.ones((alto, ancho), dtype=bool)


def test_las_dinamicas_son_las_18_que_lee_el_pipeline():
    assert len(VARIABLES_DINAMICAS) == 18


def test_las_dinamicas_son_exactamente_las_que_lee_el_cubo_de_referencia():
    """Minor M1: el test anterior no podia fallar.

    Recomputaba `VARIABLES_DINAMICAS` con la comprension identica a la de
    `src/ingesta/cubo.py:14-17` y luego afirmaba que el resultado es
    subconjunto de si mismo. Aqui la lista va escrita a mano, tomada de la
    tabla de la spec (2026-09-25, seccion 4.1: las 18 dinamicas del cubo
    publicado, 11 de ERA5-Land, 5 de CLMS, FWI y is_holiday). Si la
    comprension del modulo cambia de resultado -- porque alguien toque
    IGNITION_FEATURES, SPREAD_FEATURES o un Kind -- este test se entera, que es
    justo lo que el anterior no podia hacer.
    """
    del_cubo_publicado = {
        "t2m_mean", "t2m_max", "t2m_range", "RH_min", "RH_max",
        "wind_speed_mean", "wind_speed_max", "wind_direction_mean",
        "wind_direction_at_max_speed", "surface_pressure_mean",
        "total_precipitation_mean",
        "NDVI", "LAI", "SWI_001", "SWI_020", "LST",
        "FWI",
        "is_holiday",
    }
    assert set(VARIABLES_DINAMICAS) == del_cubo_publicado


def test_nombre_fichero_mes_produccion_mantiene_el_nombre_historico():
    """Critico (revision Task 8): la coleccion de LST de produccion es la que
    ya escribe todo lo demas (precompute_data.py, la puerta), asi que su
    nombre de fichero no puede cambiar con la nueva opcion --lst-coleccion."""
    from scripts.construir_cubo import nombre_fichero_mes
    assert nombre_fichero_mes(2024, 2, "produccion") == "cubo_202402.nc"


def test_nombre_fichero_mes_control_no_pisa_el_de_produccion():
    """La otra mitad: el build de control (5 km V2, solo para la puerta) tiene
    que caer en un fichero distinto del de produccion del mismo mes, o la
    segunda ejecucion sobreescribiria a la primera."""
    from scripts.construir_cubo import nombre_fichero_mes
    produccion = nombre_fichero_mes(2024, 2, "produccion")
    control = nombre_fichero_mes(2024, 2, "control")
    assert control != produccion
    assert control == "cubo_202402_lst_control.nc"


def test_la_escritura_atomica_no_deja_fichero_si_falla(tmp_path):
    ruta = tmp_path / "mes.nc"

    class DatasetQueExplota:
        def to_netcdf(self, *a, **k):
            raise OSError("el disco se desmonto")

    with pytest.raises(OSError):
        escribir_mes_atomico(DatasetQueExplota(), ruta)

    assert not ruta.exists(), "quedo un .nc a medias que la reanudacion daria por bueno"
    assert not list(tmp_path.glob("*.tmp")), "quedo el temporal sin limpiar"


def test_la_escritura_atomica_deja_el_fichero_cuando_va_bien(tmp_path):
    ruta = tmp_path / "mes.nc"
    ds = xr.Dataset({"NDVI": ("time", np.array([0.5], dtype=np.float32))},
                    coords={"time": pd.to_datetime(["2025-07-01"])})

    devuelta = escribir_mes_atomico(ds, ruta)

    assert devuelta == ruta
    assert ruta.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_el_temporal_incluye_el_pid_y_no_lo_comparten_dos_procesos(tmp_path, monkeypatch):
    """Dos "procesos" con pid distinto no deben competir por el mismo temporal.

    Un nombre fijo (ruta + ".tmp") deja que el proceso B borre el temporal de A
    (o al reves) y que el que termine ultimo promueva su fichero al destino,
    completo o no. Con el pid en el nombre cada uno escribe el suyo.
    """
    ruta = tmp_path / "mes.nc"
    capturados = []

    class DatasetQueRegistraSuTemporal:
        def to_netcdf(self, destino, *a, **k):
            capturados.append(Path(destino))
            raise OSError("simulado: no llega a completar la escritura")

    monkeypatch.setattr("os.getpid", lambda: 11111)
    with pytest.raises(OSError):
        escribir_mes_atomico(DatasetQueRegistraSuTemporal(), ruta)
    temporal_pid_a = capturados[-1]
    assert "11111" in temporal_pid_a.name

    monkeypatch.setattr("os.getpid", lambda: 22222)
    with pytest.raises(OSError):
        escribir_mes_atomico(DatasetQueRegistraSuTemporal(), ruta)
    temporal_pid_b = capturados[-1]
    assert "22222" in temporal_pid_b.name

    assert temporal_pid_a != temporal_pid_b


def test_limpiar_temporales_huerfanos_borra_el_de_un_pid_muerto(tmp_path):
    """El pid en el nombre cierra la carrera entre procesos, pero abre un hueco
    distinto: si el proceso muere sin lanzar (SIGKILL, disco desconectado),
    nadie vuelve a tener ese pid y el temporal se queda para siempre. Este test
    fija que `limpiar_temporales_huerfanos` reconoce ese temporal como
    huerfano -- pid que ya no corresponde a ningun proceso -- y lo borra.
    """
    ruta = tmp_path / "mes.nc"
    proceso = subprocess.Popen([sys.executable, "-c", "pass"])
    proceso.wait()
    pid_muerto = proceso.pid
    huerfano = tmp_path / f"mes.nc.{pid_muerto}.tmp"
    huerfano.write_bytes(b"escritura truncada de un proceso que ya no existe")

    limpiar_temporales_huerfanos(ruta)

    assert not huerfano.exists()


def test_limpiar_temporales_huerfanos_no_toca_el_de_un_pid_vivo(tmp_path):
    """Un temporal cuyo pid sigue vivo puede pertenecer a otra ejecucion en
    marcha del mismo mes: borrarlo repetiria justo la carrera que el pid en el
    nombre vino a cerrar. Este test fija que `limpiar_temporales_huerfanos` no
    toca el temporal de un proceso vivo -- aqui, el propio proceso de test.
    """
    ruta = tmp_path / "mes.nc"
    vivo = tmp_path / f"mes.nc.{os.getpid()}.tmp"
    vivo.write_bytes(b"escritura en marcha")

    limpiar_temporales_huerfanos(ruta)

    assert vivo.exists()


def test_el_contrato_detecta_una_variable_producida_con_otro_nombre():
    """Si el pipeline nuevo escribe una variable bajo un nombre distinto al que
    lee `scripts/precompute_data.py` (p.ej. "ndvi" en vez de "NDVI"), esa
    variable no aparece tal cual en la referencia y el contrato debe decirlo,
    en vez de dejarla pasar por no estar contemplada como "ausencia".
    """
    referencia = xr.Dataset({"NDVI": ("time", np.array([0.5], dtype=np.float32))},
                            coords={"time": pd.to_datetime(["2025-07-01"])})
    nuevo = xr.Dataset({"ndvi": ("time", np.array([0.5], dtype=np.float32))},
                       coords={"time": pd.to_datetime(["2025-07-01"])})

    problemas = contrato_de_variables_producidas(nuevo, referencia)

    assert any("ndvi" in p for p in problemas)


def test_el_contrato_detecta_un_dtype_cambiado():
    """Una variable que el nuevo cubo SI produce, con un dtype distinto al de
    la referencia, tiene que aparecer como hallazgo: es justo lo que rompe a
    `scripts/precompute_data.py` horas despues y lejos de la causa.
    """
    referencia = xr.Dataset({"NDVI": ("time", np.array([0.5], dtype=np.float32))},
                            coords={"time": pd.to_datetime(["2025-07-01"])})
    nuevo = xr.Dataset({"NDVI": ("time", np.array([0.5], dtype=np.float64))},
                       coords={"time": pd.to_datetime(["2025-07-01"])})

    problemas = contrato_de_variables_producidas(nuevo, referencia)

    assert any("NDVI" in p and "dtype" in p for p in problemas)


def test_el_contrato_no_se_queja_cuando_todo_cuadra():
    ds = xr.Dataset({"NDVI": ("time", np.array([0.5], dtype=np.float32))},
                    coords={"time": pd.to_datetime(["2025-07-01"])})
    assert contrato_de_variables_producidas(ds, ds) == []


def test_el_contrato_no_marca_una_variable_que_solo_existe_en_la_referencia():
    """Defecto que fijamos en la revision de esta tarea: el cubo de referencia
    tiene 261 variables y `ds_nuevo` (lo que produce `ensamblar_mes`) solo
    lleva las 18 dinamicas -- las estaticas se fusionan aparte, al ensamblar
    el cubo final, no aqui --, asi que la referencia tiene algo que este mes
    nunca pretende producir, y eso no es un hallazgo. Cableado al reves, cada
    mes reportaria mas de 240 "faltas" falsas y enterraria cualquier
    discrepancia real entre ellas.
    """
    referencia = xr.Dataset({
        "NDVI": ("time", np.array([0.5], dtype=np.float32)),
        "variable_solo_del_cubo_viejo": ("time", np.array([1.0], dtype=np.float32)),
    }, coords={"time": pd.to_datetime(["2025-07-01"])})
    nuevo = xr.Dataset({"NDVI": ("time", np.array([0.5], dtype=np.float32))},
                       coords={"time": pd.to_datetime(["2025-07-01"])})

    assert contrato_de_variables_producidas(nuevo, referencia) == []


def test_ensamblar_falla_si_a_una_fuente_le_falta_un_dia():
    """Un mes con un dia ausente no se escribe: se para.

    Defecto que fijamos en la revision de esta tarea: la version anterior le
    quitaba el mismo dia a las 18 fuentes a la vez, asi que no distinguia "se
    comprueba cada fuente" de "se comprueba una y se asume que el resto esta
    alineado" -- justo el caso real que motiva la funcion es que UNA fuente
    meteorologica pierda un dia que las demas si tienen. Aqui solo una fuente
    llega corta; las otras 17 llegan completas, y el error tiene que nombrar
    la que falta, no una cualquiera.

    NDVI se puede rellenar desde el vecino decadal, pero a una meteorologica
    ausente no hay nada que la sustituya. Escribir el mes igualmente mete un
    hueco que no se descubre hasta la puerta, o peor, hasta las metricas.
    """
    from src.ingesta.cubo import ensamblar_mes

    dias = pd.date_range("2025-07-01", "2025-07-31", freq="D")
    incompletos = dias.delete(10)  # a esta fuente le falta el 11 de julio
    variable_corta = VARIABLES_DINAMICAS[len(VARIABLES_DINAMICAS) // 2]
    fuentes = {
        v: xr.DataArray(
            np.zeros((len(incompletos if v == variable_corta else dias), 2, 2),
                     dtype=np.float32),
            coords={
                "time": incompletos if v == variable_corta else dias,
                "y": [0, 1], "x": [0, 1],
            },
            dims=("time", "y", "x"))
        for v in VARIABLES_DINAMICAS
    }

    with pytest.raises(ValueError) as excinfo:
        ensamblar_mes(fuentes, dias, _mascara(2, 2))

    mensaje = str(excinfo.value)
    assert f"{variable_corta}: faltan 1 dias, el primero 2025-07-11" in mensaje
    otras = [v for v in VARIABLES_DINAMICAS if v != variable_corta]
    assert not any(f"{v}: faltan" in mensaje for v in otras)


def test_ensamblar_devuelve_las_18_dinamicas_cuando_no_falta_nada():
    from src.ingesta.cubo import ensamblar_mes

    dias = pd.date_range("2025-07-01", "2025-07-31", freq="D")
    fuentes = {v: xr.DataArray(
        np.zeros((len(dias), 2, 2), dtype=np.float32),
        coords={"time": dias, "y": [0, 1], "x": [0, 1]},
        dims=("time", "y", "x")) for v in VARIABLES_DINAMICAS}

    ds = ensamblar_mes(fuentes, dias, _mascara(2, 2))

    assert set(ds.data_vars) == set(VARIABLES_DINAMICAS)
    assert len(ds.time) == len(dias)


def test_el_cli_no_escribe_un_mes_si_el_contrato_falla(tmp_path, monkeypatch):
    """Si el mes ensamblado no coincide con el cubo de referencia, `construir_cubo.py`
    tiene que pararse antes de `escribir_mes_atomico`, no despues: escribir un
    .nc que `scripts/precompute_data.py` no puede leer por nombre es peor que no
    tener el fichero, porque la reanudacion lo da por bueno.
    """
    import src.config as config
    import src.ingesta.clms as clms
    import src.ingesta.era5 as era5
    import src.ingesta.fwi_ewds as fwi_ewds
    from scripts import construir_cubo
    from src.paths import processed_dir

    monkeypatch.setenv("IBERFIRE_PROCESSED_DIR", str(tmp_path / "processed"))
    procesado = processed_dir()

    y = np.array([0.0, 1000.0])
    x = np.array([0.0, 1000.0])
    comunidades = np.zeros((2, 2), dtype=np.int64)
    estaticas = xr.Dataset(
        {
            "AutonomousCommunities": (("y", "x"), comunidades),
            "is_spain": (("y", "x"), np.ones((2, 2), dtype=np.float32)),
        },
        coords={"y": y, "x": x},
    )
    estaticas.to_netcdf(procesado / "datacube_static.nc")

    dias = pd.date_range("2025-01-01", periods=31, freq="D")
    otras = [v for v in VARIABLES_DINAMICAS if v != "is_holiday"]
    fuentes_meteo = {
        v: xr.DataArray(
            np.zeros((len(dias), 2, 2), dtype=np.float32),
            coords={"time": dias, "y": y, "x": x},
            dims=("time", "y", "x"),
        )
        for v in otras
    }
    monkeypatch.setattr(era5, "proveer_mes",
                        lambda anyo, mes, ds_destino, **_kw: fuentes_meteo, raising=False)
    monkeypatch.setattr(fwi_ewds, "proveer_mes",
                        lambda anyo, mes, ds_destino, **_kw: {}, raising=False)
    monkeypatch.setattr(clms, "proveer_mes",
                        lambda anyo, mes, ds_destino, **_kw: {}, raising=False)

    referencia_vars = {
        v: (("time", "y", "x"), np.zeros((len(dias), 2, 2), dtype=np.float32))
        for v in otras
    }
    referencia_vars["is_holiday"] = (
        ("time", "y", "x"), np.zeros((len(dias), 2, 2), dtype=np.uint8))
    # El defecto a atrapar: la referencia lee NDVI en float64, el mes nuevo lo
    # produce en float32.
    referencia_vars["NDVI"] = (
        ("time", "y", "x"), np.zeros((len(dias), 2, 2), dtype=np.float64))
    referencia = xr.Dataset(referencia_vars, coords={"time": dias, "y": y, "x": x})
    ruta_referencia = tmp_path / "referencia.nc"
    referencia.to_netcdf(ruta_referencia)
    monkeypatch.setattr(config, "DATACUBE_PATH", str(ruta_referencia))

    monkeypatch.setattr(era5, "cobertura_disponible",
                        lambda *a, **k: (datetime.date(1950, 1, 1),
                                         datetime.date(2026, 9, 19)))
    monkeypatch.setattr(construir_cubo, "require_free_space", lambda *a, **k: None)
    monkeypatch.setattr(
        sys, "argv",
        ["construir_cubo.py", "--desde", "2025-01", "--hasta", "2025-01"])

    with pytest.raises(RuntimeError, match="NDVI"):
        construir_cubo.main()

    assert not (procesado / "cubo_nuevo" / "cubo_202501.nc").exists(), (
        "se escribio un mes cuyo contrato con el cubo de referencia fallaba")


def test_el_contrato_detecta_una_rejilla_desplazada_una_celda():
    """Hallazgo Importante I3: nada comprobaba la geometria del cubo producido.

    El contrato miraba nombre, dims y dtype, y la puerta compara `.values`
    crudos: un desplazamiento de UNA celda en y o en x pasa el contrato entero
    y en la puerta aparece como una correlacion mala que se atribuye a otra
    cosa -- al huso horario, a la formula de Magnus, al remallado. Aqui el
    contrato compara los valores de las coordenadas y dice cual de los dos ejes
    difiere y en cuanto.
    """
    dias = pd.to_datetime(["2025-07-01"])
    y = np.array([2_492_195.9911, 2_491_195.9911])
    x = np.array([2_674_734.3466, 2_675_734.3466])
    referencia = xr.Dataset(
        {"NDVI": (("time", "y", "x"), np.zeros((1, 2, 2), dtype=np.float32))},
        coords={"time": dias, "y": y, "x": x})
    nuevo = xr.Dataset(
        {"NDVI": (("time", "y", "x"), np.zeros((1, 2, 2), dtype=np.float32))},
        coords={"time": dias, "y": y - 1000.0, "x": x})

    problemas = contrato_de_variables_producidas(nuevo, referencia)

    assert any("y" in p and "1000" in p for p in problemas), problemas
    assert not any(p.startswith("coordenada x") for p in problemas)


def test_el_contrato_detecta_un_eje_con_otra_longitud():
    """La otra forma de romper la geometria: la rejilla no tiene ni el mismo
    numero de celdas. Comparar valores uno a uno reventaria; el contrato tiene
    que decirlo, no explotar."""
    dias = pd.to_datetime(["2025-07-01"])
    referencia = xr.Dataset(
        {"NDVI": (("time", "y", "x"), np.zeros((1, 2, 3), dtype=np.float32))},
        coords={"time": dias, "y": [2.0, 1.0], "x": [0.0, 1.0, 2.0]})
    nuevo = xr.Dataset(
        {"NDVI": (("time", "y", "x"), np.zeros((1, 2, 2), dtype=np.float32))},
        coords={"time": dias, "y": [2.0, 1.0], "x": [0.0, 1.0]})

    problemas = contrato_de_variables_producidas(nuevo, referencia)

    assert any("coordenada x" in p for p in problemas), problemas


def _fuentes_completas(dias, alto=4, ancho=4, valor=1.0):
    return {
        v: xr.DataArray(
            np.full((len(dias), alto, ancho), valor, dtype=np.float32),
            coords={"time": dias, "y": np.arange(alto), "x": np.arange(ancho)},
            dims=("time", "y", "x"))
        for v in VARIABLES_DINAMICAS
    }


def test_ensamblar_falla_si_una_variable_llega_entera_en_nan():
    """Hallazgo Importante I4: un canal muerto era invisible.

    `ensamblar_mes` solo validaba completitud temporal. Un NDVI o un LAI
    enteramente NaN -- el resultado natural de un tile de CLMS que no cubre la
    huella, o de bins vacios en `remallar_media` -- se escribia tan tranquilo.
    Y aguas abajo `nan_fill_values` y `LAI.nan_neutral=True` sustituyen el NaN
    por la media del canal, asi que un canal muerto durante TODO el test de
    2025-26 no aparece en ninguna comprobacion automatica: sale un modelo que
    "funciona" con un canal constante.
    """
    from src.ingesta.cubo import ensamblar_mes

    dias = pd.date_range("2025-07-01", "2025-07-31", freq="D")
    fuentes = _fuentes_completas(dias)
    fuentes["LAI"] = fuentes["LAI"] * np.nan

    with pytest.raises(ValueError) as excinfo:
        ensamblar_mes(fuentes, dias, _mascara(4, 4))

    mensaje = str(excinfo.value)
    assert "LAI" in mensaje
    assert "0.00" in mensaje


def test_ensamblar_acepta_los_huecos_legitimos_de_nubes():
    """La otra mitad: LST y NDVI tienen huecos de verdad, por nubes, y el
    umbral (0,50) esta puesto para no confundirlos con un canal muerto."""
    from src.ingesta.cubo import ensamblar_mes

    dias = pd.date_range("2025-07-01", "2025-07-31", freq="D")
    fuentes = _fuentes_completas(dias)
    con_nubes = fuentes["LST"].values.copy()
    con_nubes[:, :, :1] = np.nan          # la cuarta parte de la huella
    fuentes["LST"] = fuentes["LST"].copy(data=con_nubes)

    ds = ensamblar_mes(fuentes, dias, _mascara(4, 4))

    assert set(ds.data_vars) == set(VARIABLES_DINAMICAS)


def test_ensamblar_mide_la_fraccion_solo_dentro_de_espanya():
    """El umbral se mide sobre la mascara de Espanya, no sobre la rejilla
    entera: fuera de Espanya el NaN es lo normal (mar, Francia, Portugal
    segun la capa) y contarlo hundiria la fraccion de todas las variables.

    La version anterior de este test no podia fallar. Ponia NaN en dos de las
    cuatro columnas, o sea fraccion 0,500 sin mascara, contra un corte de
    `< 0,50` estricto: el mes se escribia mirase donde mirase, y la unica
    asercion (`"NDVI" in ds.data_vars`) se cumplia en los dos casos. Era el
    sexto test no discriminante de esta rama. Aqui los dos lados estan
    separados de verdad: 1,00 dentro de la mascara contra 0,25 fuera, con el
    corte en 0,50 en medio, y se comprueba que sin la mascara el mes se
    RECHAZA.
    """
    from src.ingesta.cubo import ensamblar_mes

    dias = pd.date_range("2025-07-01", "2025-07-31", freq="D")
    fuentes = _fuentes_completas(dias)
    solo_la_primera = fuentes["NDVI"].values.copy()
    solo_la_primera[:, :, 1:] = np.nan    # 3 de 4 columnas sin dato
    fuentes["NDVI"] = fuentes["NDVI"].copy(data=solo_la_primera)

    espanya = np.zeros((4, 4), dtype=bool)
    espanya[:, 0] = True                  # Espanya es la primera columna

    ds = ensamblar_mes(fuentes, dias, espanya)
    assert "NDVI" in ds.data_vars         # dentro de Espanya la fraccion es 1,00

    toda_la_rejilla = np.ones((4, 4), dtype=bool)
    with pytest.raises(ValueError) as excinfo:
        ensamblar_mes(fuentes, dias, toda_la_rejilla)
    assert "NDVI" in str(excinfo.value), (
        "sin mascara la fraccion es 0,25 y el mes tiene que rechazarse: si esto "
        "pasa, la fraccion no se esta midiendo sobre la mascara")


def test_pedir_un_proveer_mes_que_no_existe_nombra_la_pieza_que_falta():
    """Hallazgo Importante I5: `construir_cubo.py` no puede ejecutarse.

    Importaba `proveer_mes` de los tres modulos y no existe en ninguno
    (descoparlo fue correcto: necesita una cuenta de CDSE que todavia no hay).
    Quien siguiera la linea de uso de la docstring se llevaba un `ImportError`
    pelado justo despues de la comprobacion de espacio libre, sin ninguna
    indicacion de que la pieza que falta esta sin escribir a proposito.
    """
    from scripts.construir_cubo import exigir_proveer_mes

    class ModuloSinProveer:
        __name__ = "src.ingesta.inventado"

    with pytest.raises(NotImplementedError) as excinfo:
        exigir_proveer_mes(ModuloSinProveer(), "una fuente")

    mensaje = str(excinfo.value)
    assert "proveer_mes" in mensaje
    assert "una fuente" in mensaje
    # Sin disyuncion con `hasattr(era5, "proveer_mes")`: el mensaje lo produce
    # `exigir_proveer_mes` contra el modulo de pega de arriba, asi que no
    # depende de si la pieza real existe ya. Con la disyuncion, el dia que
    # `proveer_mes` se escriba la asercion se volveria vacia sin que nadie lo
    # note, aunque el texto que fija siga siendo el del codigo.
    assert "CDSE" in mensaje


def test_la_docstring_del_cli_avisa_mientras_proveer_mes_no_exista():
    """La otra mitad de I5: la docstring presentaba una linea de uso que
    funciona. El aviso deja de hacer falta el dia que las tres piezas existan,
    y entonces este test se vuelve vacio solo.
    """
    import src.ingesta.clms as clms
    import src.ingesta.era5 as era5
    import src.ingesta.fwi_ewds as fwi_ewds
    from scripts import construir_cubo

    faltan = [m for m in (era5, fwi_ewds, clms) if not hasattr(m, "proveer_mes")]
    if not faltan:
        return
    assert "proveer_mes" in construir_cubo.__doc__
    assert "todavia no" in construir_cubo.__doc__


def test_el_techo_temporal_es_el_MINIMO_de_todas_las_fuentes():
    """Conflicto C-3 del pre-flight, y medido: ERA5-Land NO pone el techo.

    El CLI cableaba "ERA5-Land es quien pone el techo temporal" citando la
    spec seccion 4. Medido contra las APIs el 2026-09-28: NDVI y LAI se paran
    el 2026-09-01, dieciocho dias antes que ERA5-Land (2026-09-19), y el LST
    de 5 km V2 esta PARADO en 2026-06-01.

    Construir un mes con el techo de ERA5 pediria decenas de NDVI que no
    existen, y `decadal_a_diario` -- que se niega a extrapolar, por disenyo --
    abortaria la corrida entera.
    """
    import datetime

    from scripts.construir_cubo import techo_efectivo

    coberturas = {
        "ERA5-Land": datetime.date(2026, 9, 19),
        "NDVI": datetime.date(2026, 9, 1),
        "LAI": datetime.date(2026, 9, 1),
        "SWI": datetime.date(2026, 9, 15),
        "LST": datetime.date(2026, 9, 21),
    }

    techo, quien = techo_efectivo(coberturas)

    assert techo == datetime.date(2026, 9, 1)
    assert set(quien) == {"NDVI", "LAI"}, (
        "tiene que decir QUIEN manda, no solo hasta cuando: es la diferencia "
        "entre 'espera a que NDVI publique' y 'no se sabe por que se corto'")


def test_el_nombre_del_mes_lleva_el_dia_cuando_es_parcial():
    """Residuo aparcado en la rama anterior: los ficheros de descarga llevan
    el ultimo dia cubierto en el nombre y se rehacen solos cuando la fuente
    avanza; el fichero MENSUAL del cubo no lo heredaba, asi que `exists()` lo
    saltaba para siempre. Le pega justo al panel NRT de 2026.
    """
    import datetime

    from scripts.construir_cubo import nombre_fichero_mes

    parcial = nombre_fichero_mes(2026, 9, "produccion", datetime.date(2026, 9, 19))
    completo = nombre_fichero_mes(2026, 9, "produccion", datetime.date(2026, 9, 30))

    assert parcial == "cubo_202609_hasta19.nc"
    assert completo == "cubo_202609.nc"
    assert nombre_fichero_mes(2026, 9, "produccion") == "cubo_202609.nc", (
        "sin ultimo_dia se comporta como antes: no rompe a los llamadores viejos")


def test_el_mes_de_control_reutiliza_el_de_produccion_y_solo_baja_LST(tmp_path):
    """El mes de control se diferencia del de produccion en UNA variable.

    Construirlo entero vuelve a bajar NDVI y LAI, que son 86 GB de los 157 de
    los tres meses de control -- duplicados para cambiar solo el LST. Era el
    menor M7 que se difirio en la rama anterior; con el coste medido delante
    deja de ser menor.

    Las 17 restantes salen del fichero de produccion ya escrito, que es
    ademas MAS correcto que rebajarlas: garantiza que produccion y control
    difieren exactamente en LST y en nada mas, asi que la desviacion que mida
    la puerta es atribuible al cambio de producto y no a dos descargas que
    cayeron en momentos distintos.
    """
    import numpy as np
    import pandas as pd
    import xarray as xr

    from scripts.construir_cubo import fuentes_de_control
    from src.ingesta.cubo import VARIABLES_DINAMICAS

    dias = pd.date_range("2024-02-01", periods=3, freq="D")
    y = np.array([2_492_195.9911, 2_491_195.9911])
    x = np.array([2_674_734.3466, 2_675_734.3466])
    produccion = xr.Dataset(
        {v: (("time", "y", "x"), np.full((3, 2, 2), 7.0)) for v in VARIABLES_DINAMICAS},
        coords={"time": dias, "y": y, "x": x})
    ruta = tmp_path / "cubo_202402.nc"
    produccion.to_netcdf(ruta)

    lst_control = xr.DataArray(np.full((3, 2, 2), 99.0), dims=("time", "y", "x"),
                               coords={"time": dias, "y": y, "x": x})

    fuentes = fuentes_de_control(ruta, lst_control)

    assert set(fuentes) == set(VARIABLES_DINAMICAS)
    assert float(fuentes["LST"].isel(time=0, y=0, x=0)) == 99.0, "el LST es el nuevo"
    for v in VARIABLES_DINAMICAS:
        if v != "LST":
            assert float(fuentes[v].isel(time=0, y=0, x=0)) == 7.0, (
                f"{v} tiene que venir del fichero de produccion, no rebajarse")


def test_con_sitio_de_sobra_el_crudo_del_mes_cerrado_se_queda(tmp_path):
    """Vaciar el area en cuanto cierra un mes tira trabajo del mes SIGUIENTE.

    Los productos se solapan: cuando febrero termina, la corrida ya lleva
    horas bajando el LST de julio en el mismo directorio. Borrarlo todo son
    8 GB que hay que volver a bajar para cambiar un fichero de sitio.

    Lo que de verdad limita es el espacio, no el mes: ~25 GB por mes contra
    425 GB libres. Asi que se conserva mientras quepa.
    """
    from scripts.construir_cubo import liberar_area_de_paso

    area = tmp_path / "paso"
    area.mkdir()
    for n in range(4):
        (area / f"c_gls_LST_2024070{n}1200.nc").write_bytes(b"x" * 1000)

    borrados = liberar_area_de_paso(area, minimo_libre_gb=50,
                                    libres_gb=lambda _: 425.0)

    assert borrados == []
    assert len(list(area.glob("*.nc"))) == 4, "se borro crudo habiendo sitio"


def test_sin_sitio_se_libera_lo_mas_viejo_primero(tmp_path):
    """Y cuando no cabe, se suelta lo mas antiguo hasta que quepa.

    Lo mas viejo es lo del mes que ya cerro; lo reciente es lo que la corrida
    esta usando ahora mismo. Borrar al reves seria tirar justo lo que hace
    falta.
    """
    import os
    import time

    from scripts.construir_cubo import liberar_area_de_paso

    area = tmp_path / "paso"
    area.mkdir()
    nombres = []
    for n, edad in enumerate([300, 200, 100, 0]):
        f = area / f"c_gls_LST_2024070{n}1200.nc"
        f.write_bytes(b"x" * 1000)
        os.utime(f, (time.time() - edad, time.time() - edad))
        nombres.append(f.name)

    # Cada borrado "libera" 20 GB en este doble; hacen falta dos para pasar de
    # 10 a 50.
    estado = {"libres": 10.0}

    def libres(_):
        return estado["libres"]

    def borrar_y_contar(ruta):
        ruta.unlink()
        estado["libres"] += 20.0

    borrados = liberar_area_de_paso(area, minimo_libre_gb=50, libres_gb=libres,
                                    _borrar=borrar_y_contar)

    assert borrados == nombres[:2], f"borro {borrados}, esperaba los dos mas viejos"
    assert (area / nombres[3]).exists(), "se borro el crudo mas reciente"


def test_ensamblar_castea_al_dtype_del_cubo_publicado():
    """Las fuentes llegan en float64 y el cubo guarda float32. Hay que castear.

    Verificado contra IberFire.nc: las 17 dinamicas continuas son float32 y
    `is_holiday` es uint8. Y verificado en produccion el 2026-09-29: febrero
    descargo sus 14 GB enteros, tardo dos horas y el contrato lo rechazo al
    final con las 17 variables en float64 -- porque CLMS y ERA5 publican en
    float64 y nadie casteaba.

    Escribir float64 no es "casi igual": duplica el fichero, y
    `scripts/precompute_data.py` lee el cubo por dtype.
    """
    from src.ingesta.cubo import DTYPE_DEL_CUBO, ensamblar_mes

    dias = pd.date_range("2025-07-01", "2025-07-31", freq="D")
    fuentes = {v: xr.DataArray(
        np.zeros((len(dias), 2, 2), dtype=np.float64),
        coords={"time": dias, "y": [0, 1], "x": [0, 1]},
        dims=("time", "y", "x")) for v in VARIABLES_DINAMICAS}

    ds = ensamblar_mes(fuentes, dias, _mascara(2, 2))

    for nombre in VARIABLES_DINAMICAS:
        assert ds[nombre].dtype == np.dtype(DTYPE_DEL_CUBO[nombre]), (
            f"{nombre}: {ds[nombre].dtype}")
    assert ds["is_holiday"].dtype == np.uint8
    assert ds["NDVI"].dtype == np.float32


def test_los_dtypes_declarados_son_los_del_cubo_publicado():
    """La tabla de dtypes no se escribe de memoria: se contrasta con el cubo.

    Si el autor republica el cubo con otro dtype, este test lo dice aqui en vez
    de en el contrato, dos horas de descarga despues.
    """
    from src import config
    from src.ingesta.cubo import DTYPE_DEL_CUBO

    ruta = Path(str(config.DATACUBE_PATH))
    if not ruta.exists():
        pytest.skip("el cubo publicado vive en el disco externo")
    with xr.open_dataset(ruta) as ds:
        for nombre, declarado in DTYPE_DEL_CUBO.items():
            assert ds[nombre].dtype == np.dtype(declarado), (
                f"{nombre}: el cubo tiene {ds[nombre].dtype}, "
                f"DTYPE_DEL_CUBO dice {declarado}")


def test_el_mes_de_control_reutiliza_el_de_produccion_y_solo_baja_el_lst(
        tmp_path, monkeypatch):
    """El mes de control se diferencia del de produccion en UNA variable.

    Bajar las otras diecisiete otra vez son 86 GB de los 157 que cuesta la
    puerta entera. Y reutilizarlas no es solo mas barato: garantiza que
    produccion y control difieren EXACTAMENTE en LST, asi que la desviacion
    que mide la puerta es atribuible al cambio de producto V2->V3 y no a dos
    descargas hechas en momentos distintos.
    """
    import src.config as config
    import src.ingesta.clms as clms
    import src.ingesta.era5 as era5
    import src.ingesta.fwi_ewds as fwi_ewds
    from scripts import construir_cubo
    from src.paths import processed_dir

    monkeypatch.setenv("IBERFIRE_PROCESSED_DIR", str(tmp_path / "processed"))
    procesado = processed_dir()

    y = np.array([0.0, 1000.0])
    x = np.array([0.0, 1000.0])
    xr.Dataset(
        {"AutonomousCommunities": (("y", "x"), np.zeros((2, 2), dtype=np.int64)),
         "is_spain": (("y", "x"), np.ones((2, 2), dtype=np.float32))},
        coords={"y": y, "x": x}).to_netcdf(procesado / "datacube_static.nc")

    dias = pd.date_range("2025-01-01", periods=31, freq="D")

    def capa(valor, dtype=np.float32):
        return xr.DataArray(np.full((len(dias), 2, 2), valor, dtype=dtype),
                            coords={"time": dias, "y": y, "x": x},
                            dims=("time", "y", "x"))

    # El mes de produccion ya construido: LST a 7, todo lo demas a 1.
    produccion = xr.Dataset({v: capa(7.0 if v == "LST" else 1.0,
                                     np.uint8 if v == "is_holiday" else np.float32)
                             for v in VARIABLES_DINAMICAS})
    (procesado / "cubo_nuevo").mkdir(parents=True, exist_ok=True)
    produccion.to_netcdf(procesado / "cubo_nuevo" / "cubo_202501.nc")

    def no_llamar(*a, **k):
        raise AssertionError("el mes de control no puede volver a bajar esto")

    monkeypatch.setattr(era5, "proveer_mes", no_llamar, raising=False)
    monkeypatch.setattr(fwi_ewds, "proveer_mes", no_llamar, raising=False)

    pedido = {}

    def clms_espia(anyo, mes, estaticas, **kw):
        pedido.update(kw)
        return {"LST": capa(99.0)}

    monkeypatch.setattr(clms, "proveer_mes", clms_espia, raising=False)

    referencia = xr.Dataset(
        {v: (("time", "y", "x"),
             np.zeros((len(dias), 2, 2),
                      dtype=np.uint8 if v == "is_holiday" else np.float32))
         for v in VARIABLES_DINAMICAS},
        coords={"time": dias, "y": y, "x": x})
    ruta_referencia = tmp_path / "referencia.nc"
    referencia.to_netcdf(ruta_referencia)
    monkeypatch.setattr(config, "DATACUBE_PATH", str(ruta_referencia))

    monkeypatch.setattr(era5, "cobertura_disponible",
                        lambda *a, **k: (datetime.date(1950, 1, 1),
                                         datetime.date(2026, 9, 19)))
    import src.ingesta.cdse as cdse
    monkeypatch.setattr(cdse, "cobertura_real",
                        lambda *a, **k: (datetime.date(1950, 1, 1),
                                         datetime.date(2026, 9, 19)))
    monkeypatch.setattr(construir_cubo, "require_free_space", lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv",
                        ["construir_cubo.py", "--desde", "2025-01",
                         "--hasta", "2025-01", "--lst-coleccion", "control"])

    assert construir_cubo.main() == 0

    assert tuple(pedido.get("variables", ())) == ("LST",), (
        f"a CLMS se le pidio {pedido.get('variables')}, no solo el LST")

    salida = xr.open_dataset(procesado / "cubo_nuevo" / "cubo_202501_lst_control.nc")
    assert float(salida["LST"].isel(time=0, y=0, x=0)) == 99.0, "el LST nuevo"
    assert float(salida["NDVI"].isel(time=0, y=0, x=0)) == 1.0, (
        "las otras 17 tienen que venir del fichero de produccion")
