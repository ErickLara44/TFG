"""La descarga de ERA5-Land: reanudable, y ruidosa cuando se le pide lo imposible.

Defecto que fija: `download_firms.py` ya aprendio que truncar en silencio es la
peor forma de fallar (un fichero corto que parece completo). Aqui se exige lo
mismo: pedir un mes que la fuente no cubre lanza excepcion con el rango real.
"""
import datetime
from pathlib import Path

import pytest

from src.ingesta.era5 import (
    COLECCION_DIARIA, cobertura_disponible, descargar_mes, peticion_diaria,
    peticion_horaria,
)


ULTIMO_DIA = datetime.date(2026, 9, 19)  # verificado contra el catalogo el 2026-09-25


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


def test_la_peticion_diaria_pide_un_recuadro_que_cubre_iberia_y_baleares():
    """Minor: comparar p["area"] contra RECUADRO_IBERIA era una tautologia
    (la funcion usa esa misma constante), pasaria igual aunque el recuadro
    estuviese mal. Se comprueba la geografia real: Tarifa (36,0 N), Estaca de
    Bares (43,79 N), Cabo Touriñan (-9,30 E) y la punta este de Menorca
    (4,32 E) tienen que caer dentro del recuadro [norte, oeste, sur, este].
    """
    norte, oeste, sur, este = peticion_diaria(2025, 7)["area"]

    assert sur <= 36.0, "Tarifa queda fuera del recuadro por el sur"
    assert norte >= 43.79, "Estaca de Bares queda fuera del recuadro por el norte"
    assert oeste <= -9.30, "Cabo Touriñan queda fuera del recuadro por el oeste"
    assert este >= 4.32, "la punta este de Menorca queda fuera del recuadro"


def test_la_peticion_diaria_cubre_el_mes_entero():
    p = peticion_diaria(2025, 2)
    assert p["year"] == "2025"
    assert p["month"] == "02"
    assert "28" in p["day"]
    assert "31" not in p["day"]


def test_la_peticion_horaria_pide_las_componentes_de_viento_y_el_rocio():
    """Sin u/v no hay direccion, y sin d2m no hay humedad relativa."""
    variables = peticion_horaria(2025, 7)["variable"]
    assert "10m_u_component_of_wind" in variables
    assert "10m_v_component_of_wind" in variables
    assert "2m_dewpoint_temperature" in variables


def test_la_precipitacion_se_pide_a_la_coleccion_horaria_y_nunca_a_la_diaria():
    """Critico 1: el catalogo del CDS dice, textualmente, que
    derived-era5-land-daily-statistics omite las variables acumuladas (entre
    ellas total_precipitation). Pedirla ahi nunca la devuelve. Tampoco vale
    sumar los pasos horarios como sustituto: ERA5-Land acumula desde las 00
    UTC, asi que sumar los 24 pasos cuenta la misma agua varias veces y
    multiplica la lluvia real. La unica coleccion que puede dar
    total_precipitation_mean es la horaria. No "arreglar" esto moviendola de
    vuelta a la diaria.
    """
    assert "total_precipitation" in peticion_horaria(2025, 7)["variable"]
    assert "total_precipitation" not in peticion_diaria(2025, 7)["variable"]


def test_peticion_diaria_exige_utc_y_no_calcula_un_offset_para_otro_huso(monkeypatch):
    """Caveat de la ronda 2: la version anterior (`_time_zone_cds`) derivaba
    el offset del CDS desde una fecha de referencia fija (2025-01-01),
    ignorando el mes que se estuviera pidiendo. Un huso con horario de
    verano habria emitido el offset de enero los doce meses del anyo -- mal
    para la mitad de ellos, y en silencio. Con HUSO_AGREGACION fijo a "UTC"
    ese calculo nunca se llegaba a ejercitar: solo podia acertar por
    coincidencia o fallar callado, que es peor que el literal que
    reemplazaba. El reemplazo no inventa un conversor: peticion_diaria solo
    sabe pedir UTC, y si algun dia cambia el huso de agregacion tiene que
    fallar alto en vez de calcular nada.
    """
    import src.ingesta.era5 as era5

    assert era5.HUSO_AGREGACION == "UTC"
    assert peticion_diaria(2025, 7)["time_zone"] == "utc+00:00"

    monkeypatch.setattr(era5, "HUSO_AGREGACION", "Europe/Madrid")

    with pytest.raises(NotImplementedError, match="Europe/Madrid"):
        peticion_diaria(2025, 7)


def test_pedir_un_mes_fuera_de_cobertura_lanza_excepcion_con_el_rango_real():
    with pytest.raises(ValueError, match="2026-09-19"):
        descargar_mes(2026, 10, Path("/tmp/no-se-usa"), ClienteFalso(), ULTIMO_DIA)


def test_descargar_un_mes_ya_existente_no_vuelve_a_pedirlo(tmp_path):
    """La reanudacion es el requisito, no un extra: el disco externo se desmonta."""
    cliente = ClienteFalso()
    destino = tmp_path / "era5"
    primero = descargar_mes(2025, 7, destino, cliente, ULTIMO_DIA)
    peticiones_tras_el_primero = len(cliente.peticiones)

    segundo = descargar_mes(2025, 7, destino, cliente, ULTIMO_DIA)

    assert primero == segundo
    assert len(cliente.peticiones) == peticiones_tras_el_primero


def test_descargar_mes_no_deja_fichero_truncado_si_la_descarga_falla(tmp_path):
    """Critico 2: `retrieve` vuelca el stream directamente sobre la ruta que
    se le pasa, sin fichero .part ni rename atomico (cdsapi 0.7.7 ->
    ecmwf-datastores-client -> multiurl). Si esa ruta fuese el destino final,
    un corte a mitad -- el disco externo desmontandose, que ya mato una
    corrida de 11 horas -- dejaria un .nc truncado justo donde `.exists()`
    mira, y la siguiente corrida lo daria por bueno sin volver a pedirlo.
    Aqui se planta ese corte real (el cliente falso escribe bytes y revienta)
    y se exige que no quede nada en el destino final ni ningun temporal
    suelto, y que la siguiente corrida vuelva a pedir esa coleccion.
    """
    destino = tmp_path / "era5"
    cliente_que_falla = ClienteQueSeCae(coleccion_que_falla=COLECCION_DIARIA)

    with pytest.raises(OSError):
        descargar_mes(2025, 7, destino, cliente_que_falla, ULTIMO_DIA)

    diario = destino / "era5land_diario_202507.nc"
    assert not diario.exists(), "quedo un .nc a medias que la reanudacion daria por bueno"
    assert not list(destino.glob("*.tmp")), "quedo un temporal sin limpiar"

    cliente_bueno = ClienteFalso()
    descargar_mes(2025, 7, destino, cliente_bueno, ULTIMO_DIA)

    colecciones_pedidas = [coleccion for coleccion, _, _ in cliente_bueno.peticiones]
    assert COLECCION_DIARIA in colecciones_pedidas, "no se volvio a pedir tras el fallo"
    assert diario.exists()


def test_descargar_mes_borra_un_tmp_viejo_antes_de_reintentar(tmp_path):
    """Caveat de la ronda 2: el rename atomico de la ronda 1 limpia el `.tmp`
    en su propio `except`, pero un corte duro -- SIGKILL, el disco
    desmontandose a mitad de escritura -- no ejecuta ese `except`, asi que un
    `.tmp` sucio puede sobrevivir a la corrida que lo dejo a medias. La
    cadena real deja resume_transfers=True por defecto: si la siguiente
    corrida apuntase `cliente.retrieve` a ese `.tmp` ya existente, pediria un
    Range HTTP a partir del offset truncado en vez de volver a empezar, y un
    truncado que no sea un prefijo limpio -- justo lo que deja un corte a
    mitad -- produce un fichero de longitud completa pero corrupto que se
    renombra al destino y se da por bueno para siempre. Se planta ese `.tmp`
    sucio a mano (simulando el corte anterior) contra un cliente que
    reanuda como el real, y se exige que el destino final lleve exactamente
    los bytes de la descarga que se ejecuta ahora, no una mezcla con la
    basura previa.
    """
    destino = tmp_path / "era5"
    destino.mkdir()
    tmp_viejo = destino / "era5land_diario_202507.nc.tmp"
    tmp_viejo.write_bytes(b"basura-de-un-corte-anterior")

    cliente = ClienteQueReanuda()
    descargar_mes(2025, 7, destino, cliente, ULTIMO_DIA)

    diario = destino / "era5land_diario_202507.nc"
    assert diario.read_bytes() == b"netcdf-de-mentira"
    assert not list(destino.glob("*.tmp"))


def test_cobertura_disponible_sale_del_catalogo_no_de_una_constante():
    """Se pregunta al catalogo. Cablear la fecha caduca en cuanto avanza la fuente."""
    def consultar_falso(coleccion):
        assert coleccion  # se consulta la coleccion que se le pide
        return ["1950-01-01T00:00:00+00:00", "2026-09-19T00:00:00+00:00"]

    inicio, fin = cobertura_disponible(COLECCION_DIARIA, consultar=consultar_falso)

    assert inicio == datetime.date(1950, 1, 1)
    assert fin == datetime.date(2026, 9, 19)
