"""El FWI viene de EWDS, que NO es el CDS.

Defecto que fija: `~/.cdsapirc` apunta a cds.climate.copernicus.eu. Un
`cdsapi.Client()` sin argumentos ahi se va al servidor equivocado y falla con un
404 que no dice por que. El cliente de EWDS se construye desde .env.

Segundo defecto: el proyecto tiene `src/api/fwi.py`, que calcula el FWI en local
para la inferencia en vivo. Usarlo aqui daria un numero distinto del que lleva el
cubo para 2023-24 y contaminaria la comparacion.
"""
import os
from pathlib import Path

import pytest

from src.ingesta.fwi_ewds import COLECCION_FWI, cliente_ewds, peticion_fwi


def test_la_coleccion_es_la_de_cems_verificada_en_la_spec():
    assert COLECCION_FWI == "cems-fire-historical-v1"


def test_la_peticion_pide_el_indice_fwi():
    p = peticion_fwi(2025, 7)
    assert "fire_weather_index" in p["variable"]


def test_la_peticion_cubre_el_mes_entero():
    p = peticion_fwi(2025, 2)
    assert p["year"] == "2025"
    assert p["month"] == "02"
    assert len(p["day"]) == 28


def test_el_cliente_usa_el_endpoint_de_ewds_no_el_de_cds(monkeypatch):
    monkeypatch.setenv("EWDS_API_URL", "https://ewds.climate.copernicus.eu/api")
    monkeypatch.setenv("EWDS_API_KEY", "clave-de-mentira")
    cliente = cliente_ewds()
    assert "ewds" in cliente.url
    assert "cds.climate" not in cliente.url


def test_sin_credenciales_falla_diciendo_que_falta(monkeypatch):
    """Nada de valores por defecto plausibles: si falta la clave, se para."""
    monkeypatch.delenv("EWDS_API_KEY", raising=False)
    monkeypatch.delenv("EWDS_API_URL", raising=False)
    with pytest.raises(RuntimeError, match="EWDS_API_KEY"):
        cliente_ewds()
