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
variables) y marcaba como "falta" cualquiera que este cubo (18 dinamicas mas
estaticas) no produce por diseno. Cableado asi, cada mes habria reportado mas
de 240 "hallazgos" falsos, enterrando cualquier discrepancia real. El contrato
recorre ahora las variables que el cubo NUEVO produce y comprueba como se leen
contra la referencia; una variable que solo existe en la referencia no es un
hallazgo.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.features import CALENDAR_FEATURES, IGNITION_FEATURES, SPREAD_FEATURES, REGISTRY, Kind
from src.ingesta.cubo import (
    VARIABLES_DINAMICAS, contrato_de_variables_producidas, escribir_mes_atomico,
)


def test_las_dinamicas_son_las_18_que_lee_el_pipeline():
    assert len(VARIABLES_DINAMICAS) == 18


def test_las_dinamicas_cubren_ignicion_y_propagacion():
    """Si falta una, el tensor de entrada se construye con un canal vacio."""
    necesarias = {
        n for n in set(IGNITION_FEATURES) | set(SPREAD_FEATURES)
        if n not in CALENDAR_FEATURES and REGISTRY[n].kind is Kind.DYNAMIC
    }
    assert necesarias <= set(VARIABLES_DINAMICAS)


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
    tiene 261 variables y este solo produce 18 dinamicas mas estaticas: que la
    referencia tenga algo que este cubo nunca pretende producir no es un
    hallazgo. Cableado al reves, cada mes reportaria mas de 240 "faltas" falsas
    y enterraria cualquier discrepancia real entre ellas.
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

    NDVI se puede rellenar desde el vecino decadal, pero a una meteorologica
    ausente no hay nada que la sustituya. Escribir el mes igualmente mete un
    hueco que no se descubre hasta la puerta, o peor, hasta las metricas.
    """
    from src.ingesta.cubo import ensamblar_mes

    dias = pd.date_range("2025-07-01", "2025-07-31", freq="D")
    faltan = dias.delete(10)  # a la fuente le falta el 11 de julio
    fuentes = {v: xr.DataArray(
        np.zeros((len(faltan), 2, 2), dtype=np.float32),
        coords={"time": faltan, "y": [0, 1], "x": [0, 1]},
        dims=("time", "y", "x")) for v in VARIABLES_DINAMICAS}

    with pytest.raises(ValueError, match="2025-07-11"):
        ensamblar_mes(fuentes, dias)


def test_ensamblar_devuelve_las_18_dinamicas_cuando_no_falta_nada():
    from src.ingesta.cubo import ensamblar_mes

    dias = pd.date_range("2025-07-01", "2025-07-31", freq="D")
    fuentes = {v: xr.DataArray(
        np.zeros((len(dias), 2, 2), dtype=np.float32),
        coords={"time": dias, "y": [0, 1], "x": [0, 1]},
        dims=("time", "y", "x")) for v in VARIABLES_DINAMICAS}

    ds = ensamblar_mes(fuentes, dias)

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
        {"AutonomousCommunities": (("y", "x"), comunidades)},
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
                        lambda anyo, mes, ds_destino: fuentes_meteo, raising=False)
    monkeypatch.setattr(fwi_ewds, "proveer_mes",
                        lambda anyo, mes, ds_destino: {}, raising=False)
    monkeypatch.setattr(clms, "proveer_mes",
                        lambda anyo, mes, ds_destino: {}, raising=False)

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

    monkeypatch.setattr(construir_cubo, "require_free_space", lambda *a, **k: None)
    monkeypatch.setattr(
        sys, "argv",
        ["construir_cubo.py", "--desde", "2025-01", "--hasta", "2025-01"])

    with pytest.raises(RuntimeError, match="NDVI"):
        construir_cubo.main()

    assert not (procesado / "cubo_nuevo" / "cubo_202501.nc").exists(), (
        "se escribio un mes cuyo contrato con el cubo de referencia fallaba")
