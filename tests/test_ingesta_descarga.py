"""La descarga atomica que comparten ERA5-Land y el FWI de EWDS.

Defecto Critico que fija (revision final, C3): el arreglo de descarga atomica
nacio dentro de `src/ingesta/era5.py` y nunca se propago a
`src/ingesta/fwi_ewds.py`, que se quedo con el defecto verbatim --
`cliente.retrieve(...)` directo sobre la ruta final, sin temporal, sin borrado
del temporal rancio y sin rename atomico -- y ademas sin ningun test. La Task 4
se cerro antes de que la Task 3 encontrara el defecto y nadie lo llevo de una a
otra. La cura de fondo no es copiar el arreglo dos veces: es que haya UNA
funcion, aqui, y que los dos modulos la llamen.

Los dobles de cliente viven en este fichero y los importan los tests de era5 y
de fwi_ewds: reproducen los dos modos de fallo REALES de la cadena cdsapi 0.7.7
-> ecmwf-datastores-client -> multiurl, no un fallo imaginado.
"""
from pathlib import Path

import pytest

from src.ingesta.descarga import descargar_a_temporal


class ClienteFalso:
    """cdsapi.Client de mentira: registra lo que se le pide y escribe un fichero.

    Expone SOLO lo que expone un cdsapi.Client real, que es `retrieve`. La
    cobertura de la fuente se pasa aparte, porque un doble de test no puede
    obligar al codigo de produccion a leer un atributo que el cliente real no
    tiene.
    """

    def __init__(self):
        self.peticiones = []

    def retrieve(self, coleccion, peticion, destino):
        self.peticiones.append((coleccion, peticion, destino))
        Path(destino).write_bytes(b"netcdf-de-mentira")


class ClienteQueReanuda:
    """Reproduce `resume_transfers=True`, el valor por defecto de la cadena
    real cdsapi 0.7.7 -> ecmwf-datastores-client -> multiurl: si la ruta de
    destino ya existe, sigue escribiendo a partir de ahi (un Range HTTP)
    en vez de empezar de cero.
    """

    def __init__(self):
        self.peticiones = []

    def retrieve(self, coleccion, peticion, destino):
        self.peticiones.append((coleccion, peticion, destino))
        ruta = Path(destino)
        modo = "ab" if ruta.exists() else "wb"
        with open(ruta, modo) as f:
            f.write(b"netcdf-de-mentira")


class ClienteQueSeCae:
    """Reproduce la cadena real cdsapi 0.7.7 -> ecmwf-datastores-client ->
    multiurl: `retrieve` escribe bytes directamente sobre la ruta que se le
    pasa, sin fichero .part ni rename atomico, y luego revienta a mitad de
    la coleccion indicada -- el equivalente a que el disco externo se
    desmonte durante la descarga.
    """

    def __init__(self, coleccion_que_falla):
        self.peticiones = []
        self._coleccion_que_falla = coleccion_que_falla

    def retrieve(self, coleccion, peticion, destino):
        self.peticiones.append((coleccion, peticion, destino))
        Path(destino).write_bytes(b"a medias")
        if coleccion == self._coleccion_que_falla:
            raise OSError("el disco externo se desmonto a mitad de la descarga")


def test_el_destino_final_solo_aparece_cuando_la_descarga_ha_terminado(tmp_path):
    """El cliente nunca escribe sobre la ruta final: escribe sobre el temporal."""
    destino = tmp_path / "loquesea.nc"
    cliente = ClienteFalso()

    descargar_a_temporal("una-coleccion", {"variable": ["x"]}, destino, cliente)

    _, _, ruta_pedida = cliente.peticiones[0]
    assert ruta_pedida.endswith(".tmp"), (
        "se le paso al cliente la ruta final: un corte a mitad dejaria un .nc "
        "truncado justo donde mira Path.exists()")
    assert destino.read_bytes() == b"netcdf-de-mentira"
    assert not list(tmp_path.glob("*.tmp"))


def test_un_corte_a_mitad_no_deja_ni_destino_ni_temporal(tmp_path):
    destino = tmp_path / "loquesea.nc"
    cliente = ClienteQueSeCae(coleccion_que_falla="una-coleccion")

    with pytest.raises(OSError):
        descargar_a_temporal("una-coleccion", {}, destino, cliente)

    assert not destino.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_un_temporal_rancio_se_borra_antes_de_reintentar(tmp_path):
    """El `.tmp` sobrevive a un corte duro (SIGKILL, disco desmontado) porque
    el `except` no llega a ejecutarse. Con `resume_transfers=True` la siguiente
    corrida haria un Range HTTP sobre ese truncado sucio y produciria un
    fichero de longitud completa pero corrupto, que ademas se promueve al
    destino y se da por bueno para siempre.
    """
    destino = tmp_path / "loquesea.nc"
    rancio = tmp_path / "loquesea.nc.tmp"
    rancio.write_bytes(b"basura-de-un-corte-anterior")

    descargar_a_temporal("una-coleccion", {}, destino, ClienteQueReanuda())

    assert destino.read_bytes() == b"netcdf-de-mentira"
    assert not list(tmp_path.glob("*.tmp"))
