"""El FWI viene de EWDS, que NO es el CDS.

Defecto que fija: `~/.cdsapirc` apunta a cds.climate.copernicus.eu. Un
`cdsapi.Client()` sin argumentos ahi se va al servidor equivocado y falla con un
404 que no dice por que. El cliente de EWDS se construye desde .env.

Segundo defecto: el proyecto tiene `src/api/fwi.py`, que calcula el FWI en local
para la inferencia en vivo. Usarlo aqui daria un numero distinto del que lleva el
cubo para 2023-24 y contaminaria la comparacion.

Tercer defecto (revision final, C3): `descargar_mes` no tenia NINGUN test y
llamaba a `cliente.retrieve` directamente sobre la ruta final -- el defecto que
la tarea de ERA5-Land habia calificado de Critico y arreglado en su gemelo, sin
que nadie lo propagase. Ahora los dos pasan por
`src.ingesta.descarga.descargar_a_temporal` y aqui se prueba el ensamblaje.
"""
import os
from pathlib import Path

import pytest

from src.ingesta.fwi_ewds import (
    COLECCION_FWI, cliente_ewds, descargar_mes, peticion_fwi,
)
from tests.test_ingesta_descarga import (
    ClienteFalso, ClienteQueReanuda, ClienteQueSeCae,
)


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


def test_descargar_un_mes_ya_existente_no_vuelve_a_pedirlo(tmp_path):
    """La reanudacion es el requisito, no un extra: el disco externo se desmonta."""
    cliente = ClienteFalso()
    destino = tmp_path / "fwi"

    primero = descargar_mes(2025, 7, destino, cliente)
    segundo = descargar_mes(2025, 7, destino, cliente)

    assert primero == segundo == destino / "fwi_202507.nc"
    assert len(cliente.peticiones) == 1


def test_descargar_mes_no_deja_fichero_truncado_si_la_descarga_falla(tmp_path):
    """Critico C3: el defecto que nunca se propago desde ERA5-Land.

    `cliente.retrieve` vuelca el stream sobre la ruta que se le pasa, sin .part
    ni rename atomico. Con la ruta final ahi, un corte a mitad -- el disco
    externo desmontandose -- deja un .nc truncado justo donde mira el
    `exists()` de `descargar_mes`, y la siguiente corrida lo da por bueno para
    siempre.
    """
    destino = tmp_path / "fwi"
    cliente = ClienteQueSeCae(coleccion_que_falla=COLECCION_FWI)

    with pytest.raises(OSError):
        descargar_mes(2025, 7, destino, cliente)

    fichero = destino / "fwi_202507.nc"
    assert not fichero.exists(), "quedo un .nc a medias que la reanudacion daria por bueno"
    assert not list(destino.glob("*.tmp")), "quedo un temporal sin limpiar"

    descargar_mes(2025, 7, destino, ClienteFalso())
    assert fichero.read_bytes() == b"netcdf-de-mentira"


def test_descargar_mes_borra_un_tmp_viejo_antes_de_reintentar(tmp_path):
    """La otra mitad: un `.tmp` sucio de un corte duro anterior no se reanuda.

    Con `resume_transfers=True` (el defecto por defecto de la cadena real), un
    `.tmp` truncado que no sea prefijo limpio del fichero completo produce un
    fichero de longitud completa pero corrupto. Se borra antes de reintentar.
    """
    destino = tmp_path / "fwi"
    destino.mkdir()
    (destino / "fwi_202507.nc.tmp").write_bytes(b"basura-de-un-corte-anterior")

    descargar_mes(2025, 7, destino, ClienteQueReanuda())

    assert (destino / "fwi_202507.nc").read_bytes() == b"netcdf-de-mentira"
    assert not list(destino.glob("*.tmp"))


def test_el_recuadro_del_fwi_es_el_mismo_que_el_de_era5():
    """Las dos fuentes se remallan sobre la MISMA rejilla de destino: si sus
    recuadros no coinciden, una de las dos deja celdas sin cubrir y el
    remallado de vecino mas proximo las rellena desde el borde en silencio."""
    from src.ingesta.era5 import RECUADRO_IBERIA as RECUADRO_ERA5
    from src.ingesta.fwi_ewds import RECUADRO_IBERIA as RECUADRO_FWI

    assert RECUADRO_FWI == RECUADRO_ERA5
