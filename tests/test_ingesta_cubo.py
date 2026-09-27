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
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.features import CALENDAR_FEATURES, IGNITION_FEATURES, SPREAD_FEATURES, REGISTRY, Kind
from src.ingesta.cubo import (
    VARIABLES_DINAMICAS, contrato_de_variables, escribir_mes_atomico,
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


def test_el_contrato_detecta_un_nombre_cambiado():
    referencia = xr.Dataset({"NDVI": ("time", np.array([0.5], dtype=np.float32))},
                            coords={"time": pd.to_datetime(["2025-07-01"])})
    nuevo = xr.Dataset({"ndvi": ("time", np.array([0.5], dtype=np.float32))},
                       coords={"time": pd.to_datetime(["2025-07-01"])})

    problemas = contrato_de_variables(nuevo, referencia)

    assert any("NDVI" in p for p in problemas)


def test_el_contrato_detecta_un_dtype_cambiado():
    referencia = xr.Dataset({"NDVI": ("time", np.array([0.5], dtype=np.float32))},
                            coords={"time": pd.to_datetime(["2025-07-01"])})
    nuevo = xr.Dataset({"NDVI": ("time", np.array([0.5], dtype=np.float64))},
                       coords={"time": pd.to_datetime(["2025-07-01"])})

    problemas = contrato_de_variables(nuevo, referencia)

    assert any("dtype" in p for p in problemas)


def test_el_contrato_no_se_queja_cuando_todo_cuadra():
    ds = xr.Dataset({"NDVI": ("time", np.array([0.5], dtype=np.float32))},
                    coords={"time": pd.to_datetime(["2025-07-01"])})
    assert contrato_de_variables(ds, ds) == []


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
