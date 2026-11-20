"""La API tiene que arrancar, y decir lo que pasa, con el disco externo desmontado.

El disco externo de este proyecto se desconecta cuando va cargado y otras
sesiones entrenan sobre el. Hasta el 20-11-2026 eso tumbaba la API entera:

  - `src/__init__.py` importa `src.config`, que hacia `PROCESSED_DIR =
    processed_dir()` al importar, y `processed_dir()` lanza si el volumen no
    esta. No se podia importar nada de `src`.
  - `data_fetcher` resolvia la ruta de las estadisticas tambien al importar.
  - `get_datacube` se tragaba el fallo y devolvia `None`.
"""
import asyncio
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src import features as F
from src.api import consulta
from src.api import data_fetcher as df
from src.paths import LOCAL_DIR_ENV, PROCESSED_DIR_ENV, PROJECT_ROOT, local_dir
from tests.ayudas_api import LAT, LON

SIN_MONTAR = "/Volumes/DiscoQueNoExiste"


def _stats(valor=1.0):
    return json.dumps({n: {"mean": 0.0, "std": valor} for n in F.IGNITION_CHANNELS})


# --- Arranque ---

def test_la_api_se_importa_con_el_disco_externo_desmontado(tmp_path):
    """En un proceso aparte: lo que se prueba es el IMPORT, y en este proceso
    `src` ya esta importado."""
    entorno = {**os.environ,
               PROCESSED_DIR_ENV: f"{SIN_MONTAR}/datos",
               "DATACUBE_PATH": f"{SIN_MONTAR}/IberFire.nc",
               LOCAL_DIR_ENV: str(tmp_path)}
    r = subprocess.run([sys.executable, "-c", "import src.api.main"],
                       cwd=PROJECT_ROOT, env=entorno, capture_output=True,
                       text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]


def _config_sin_materializar(monkeypatch):
    """`src.config` sin `PROCESSED_DIR` ni `STATS_PATH` como atributos reales.

    Otros tests de la suite hacen `monkeypatch.setattr(config, "PROCESSED_DIR",
    ...)`. Al deshacerlo, monkeypatch restaura el valor anterior CON `setattr`,
    y el nombre deja de pasar por `__getattr__` para el resto del proceso. Sin
    quitarlo aqui, estos tests dependerian del orden en que corre la suite.
    """
    from src import config

    for nombre in ("PROCESSED_DIR", "STATS_PATH"):
        monkeypatch.delitem(vars(config), nombre, raising=False)
    return config


def test_processed_dir_sigue_fallando_para_quien_lo_usa(monkeypatch):
    """Lo que se aplaza es el momento del fallo, no el fallo: un script de
    entrenamiento con el disco desmontado tiene que seguir parandose."""
    config = _config_sin_materializar(monkeypatch)

    monkeypatch.setenv(PROCESSED_DIR_ENV, f"{SIN_MONTAR}/datos")
    with pytest.raises(RuntimeError, match="montado"):
        config.PROCESSED_DIR
    with pytest.raises(RuntimeError, match="montado"):
        config.STATS_PATH


def test_processed_dir_y_stats_path_siguen_existiendo(monkeypatch, tmp_path):
    config = _config_sin_materializar(monkeypatch)

    monkeypatch.setenv(PROCESSED_DIR_ENV, str(tmp_path / "datos"))
    assert config.PROCESSED_DIR == tmp_path / "datos"
    assert config.STATS_PATH == tmp_path / "datos" / "iberfire_normalization_stats.pkl"
    with pytest.raises(AttributeError):
        config.NO_EXISTE


# --- local_dir ---

def test_local_dir_esta_dentro_del_repo_por_defecto(monkeypatch):
    monkeypatch.delenv(LOCAL_DIR_ENV, raising=False)
    assert local_dir() == PROJECT_ROOT / "data" / "local"


def test_local_dir_se_puede_mover_y_se_crea(monkeypatch, tmp_path):
    monkeypatch.setenv(LOCAL_DIR_ENV, str(tmp_path / "otro" / "sitio"))
    assert local_dir() == tmp_path / "otro" / "sitio"
    assert local_dir().is_dir()


def test_local_dir_no_sigue_a_processed_dir(monkeypatch, tmp_path):
    """Existe para NO depender del volumen de los datos pesados."""
    monkeypatch.delenv(LOCAL_DIR_ENV, raising=False)
    monkeypatch.setenv(PROCESSED_DIR_ENV, f"{SIN_MONTAR}/datos")
    assert local_dir() == PROJECT_ROOT / "data" / "local"


# --- Estadisticas ---

@pytest.fixture
def rutas(monkeypatch, tmp_path):
    """Un 'disco externo' y un directorio local, los dos en tmp_path."""
    externo, interno = tmp_path / "externo", tmp_path / "interno"
    externo.mkdir()
    interno.mkdir()
    monkeypatch.setenv(PROCESSED_DIR_ENV, str(externo))
    monkeypatch.setenv(LOCAL_DIR_ENV, str(interno))
    monkeypatch.setattr(df, "IGNITION_STATS_PATH", None)
    monkeypatch.setattr(df, "__ignition_stats_cache", None)
    return externo, interno


def test_con_el_disco_montado_mandan_las_estadisticas_del_entrenamiento(rutas):
    externo, _ = rutas
    (externo / "ignition_stats.json").write_text(_stats())
    assert df._ruta_de_estadisticas() == externo / "ignition_stats.json"


def test_sin_el_disco_se_usa_la_copia_local(rutas, monkeypatch):
    _, interno = rutas
    (interno / "ignition_stats.json").write_text(_stats())
    monkeypatch.setenv(PROCESSED_DIR_ENV, f"{SIN_MONTAR}/datos")

    assert df._ruta_de_estadisticas() == interno / "ignition_stats.json"
    assert len(df._load_ignition_stats()) == len(F.IGNITION_CHANNELS)


def test_una_copia_que_no_coincide_con_el_original_para_la_api(rutas):
    """Normalizar con unas cifras y haber entrenado con otras no da ningun
    error: da probabilidades distintas, en silencio."""
    externo, interno = rutas
    (externo / "ignition_stats.json").write_text(_stats(1.0))
    (interno / "ignition_stats.json").write_text(_stats(2.0))

    with pytest.raises(RuntimeError, match="no coinciden"):
        df._ruta_de_estadisticas()


def test_sin_disco_y_sin_copia_el_error_dice_como_arreglarlo(rutas, monkeypatch):
    monkeypatch.setenv(PROCESSED_DIR_ENV, f"{SIN_MONTAR}/datos")
    with pytest.raises(RuntimeError, match="copia_local_api"):
        df._load_ignition_stats()


# --- El cubo ---

def test_sin_el_cubo_get_datacube_lo_dice(monkeypatch):
    monkeypatch.setattr(df, "__datacube", None)
    monkeypatch.setattr(df, "DATACUBE_PATH", f"{SIN_MONTAR}/IberFire.nc")

    with pytest.raises(df.CuboNoDisponible, match="disco externo"):
        df.get_datacube()


def test_una_consulta_del_cubo_sin_disco_es_un_aviso_claro(monkeypatch):
    monkeypatch.setattr(df, "__datacube", None)
    monkeypatch.setattr(df, "DATACUBE_PATH", f"{SIN_MONTAR}/IberFire.nc")

    r = asyncio.run(consulta.responder_ignicion(
        LAT, LON, "2024-08-15", hoy=datetime.date(2026, 11, 20)))

    assert set(r) == {"error"}
    assert "disco externo" in r["error"]
    assert "NoneType" not in r["error"]

    # Y ofrece la salida: el cubo real acaba el 31-12-2024, asi que desde el
    # 02-01-2025 (ventana hasta el 01-01) la consulta ya no lo necesita.
    assert "02/01/2025" in r["error"]


def test_si_el_disco_se_va_con_el_cubo_abierto_se_dice_y_se_suelta(
        monkeypatch, synthetic_datacube):
    """El `Dataset` abierto sobrevive a la desconexion y cada lectura falla
    con un error de netCDF que no nombra el disco."""
    class CuboRoto:
        """Se deja situar y falla al leer, como un fichero que ya no esta."""
        sizes = synthetic_datacube.sizes
        x, y = synthetic_datacube.x, synthetic_datacube.y
        time = synthetic_datacube.time
        cerrado = False

        def __getitem__(self, nombre):
            raise OSError("NetCDF: HDF error")

        def close(self):
            CuboRoto.cerrado = True

    roto = CuboRoto()
    monkeypatch.setattr(df, "__datacube", roto)
    monkeypatch.setattr(df, "DATACUBE_PATH", f"{SIN_MONTAR}/IberFire.nc")

    r = asyncio.run(consulta.responder_ignicion(
        LAT, LON, "2020-06-16", hoy=datetime.date(2026, 11, 20)))

    assert set(r) == {"error"}
    assert "disco externo" in r["error"]
    assert "HDF" not in r["error"]
    assert CuboRoto.cerrado, "el cubo roto se cierra"
    assert getattr(df, "__datacube") is None, "y se olvida, para reabrirlo al volver el disco"


def test_si_el_disco_vuelve_antes_de_la_siguiente_consulta_el_cubo_se_reabre(
        monkeypatch, synthetic_datacube, tmp_path):
    """El disco se va y vuelve ENTRE dos consultas: el fichero ya existe, pero
    el `Dataset` abierto sigue roto. Hay que soltarlo igualmente."""
    existente = tmp_path / "IberFire.nc"
    existente.write_bytes(b"")

    class CuboRoto:
        sizes = synthetic_datacube.sizes
        x, y = synthetic_datacube.x, synthetic_datacube.y
        time = synthetic_datacube.time
        cerrado = False

        def __getitem__(self, nombre):
            raise OSError("NetCDF: HDF error")

        def close(self):
            CuboRoto.cerrado = True

    aperturas = []

    def abrir(ruta):
        aperturas.append(ruta)
        return CuboRoto()

    monkeypatch.setattr(df, "__datacube", CuboRoto())
    monkeypatch.setattr(df, "DATACUBE_PATH", str(existente))
    monkeypatch.setattr(df.xr, "open_dataset", abrir)
    hoy = datetime.date(2026, 11, 20)

    r1 = asyncio.run(consulta.responder_ignicion(LAT, LON, "2020-06-16", hoy=hoy))
    assert set(r1) == {"error"}, "con el disco accesible, el fallo sigue siendo un aviso"
    assert r1["error"]
    assert CuboRoto.cerrado, "el cubo roto se suelta aunque el fichero exista"
    assert getattr(df, "__datacube") is None
    assert aperturas == []

    asyncio.run(consulta.responder_ignicion(LAT, LON, "2020-06-16", hoy=hoy))
    assert aperturas == [str(existente)], "la consulta siguiente reabre el cubo"
