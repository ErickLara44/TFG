"""Dos lecturas de NetCDF nunca van a la vez.

La web pide la celda y el cuadrado de alrededor al mismo tiempo: la celda se
lee en el hilo principal y el cuadrado en otro. La librería HDF5 no admite dos
hilos dentro, y xarray solo pone un turno por fichero, no uno para todos. El
27-12-2026 el servicio se cerró con un fallo de segmentación en `H5Pcreate`
tras una consulta de la web; con dos hilos abriendo ficheros se repite siempre.
"""
import asyncio
import threading
import time

import pytest

from src.api import data_fetcher as df
from tests.ayudas_api import LAT, LON, ULTIMO_DIA, preparar_fetcher

# La de verdad: `preparar_fetcher` la sustituye por una que devuelve el cubo falso.
abrir_cubo = df.get_datacube


@pytest.fixture
def cubo(synthetic_datacube, monkeypatch, tmp_path):
    ds = synthetic_datacube.copy(deep=True)
    ds["is_spain"].values[:] = 1.0
    preparar_fetcher(monkeypatch, tmp_path, ds)
    return ds


def test_la_celda_y_el_cuadrado_no_leen_a_la_vez(cubo, monkeypatch):
    dentro, maximo = 0, 0
    apunte = threading.Lock()
    original = df.FuenteCubo.dinamica

    def lenta(self, *args, **kwargs):
        nonlocal dentro, maximo
        with apunte:
            dentro += 1
            maximo = max(maximo, dentro)
        try:
            time.sleep(0.005)
            return original(self, *args, **kwargs)
        finally:
            with apunte:
                dentro -= 1

    monkeypatch.setattr(df.FuenteCubo, "dinamica", lenta)

    async def como_la_web():
        await asyncio.gather(df.get_ignition_bloque(LAT, LON, ULTIMO_DIA),
                             df.get_ignition_tensor(LAT, LON, ULTIMO_DIA))

    asyncio.run(como_la_web())
    assert maximo == 1


@pytest.mark.parametrize("lectura", [
    lambda ds: df.en_espanya(ds, 40, 40),
    lambda ds: df._es_espanya_alrededor(ds, 40, 40, 5),
    lambda ds: abrir_cubo(),
    lambda ds: df.get_estaticas(),
    lambda ds: df.olvidar_cubo(),
], ids=["en_espanya", "es_espanya_alrededor", "cubo", "estaticas", "olvidar_cubo"])
def test_ninguna_otra_lectura_se_salta_el_turno(cubo, monkeypatch, lectura):
    monkeypatch.setattr(df, "__datacube", cubo)   # ya abierto: no toca el disco
    acabada = threading.Event()
    hilo = threading.Thread(target=lambda: (lectura(cubo), acabada.set()))
    with df.TURNO_DE_LECTURA:
        hilo.start()
        assert not acabada.wait(0.1), "ha leído mientras otro hilo tenía el turno"
    assert acabada.wait(5)
    hilo.join()
