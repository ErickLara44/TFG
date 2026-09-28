"""La descarga de ERA5-Land: reanudable, y ruidosa cuando se le pide lo imposible.

Defecto que fija: `download_firms.py` ya aprendio que truncar en silencio es la
peor forma de fallar (un fichero corto que parece completo). Aqui se exige lo
mismo: pedir un mes que la fuente no cubre lanza excepcion con el rango real.

Los dobles de cliente (`ClienteFalso`, `ClienteQueReanuda`, `ClienteQueSeCae`)
viven en `tests/test_ingesta_descarga.py` desde que la escritura atomica se
subio a `src/ingesta/descarga.py`, que es el modulo que comparten ERA5-Land y
el FWI. Los tests de aqui siguen siendo utiles porque prueban el ENSAMBLAJE
-- que `descargar_mes` no salta un fichero que no esta completo -- y no la
funcion compartida, que tiene los suyos.
"""
import datetime
from pathlib import Path

import numpy as np
import pyproj
import pytest

from tests.test_ingesta_descarga import (
    ClienteFalso, ClienteQueReanuda, ClienteQueSeCae,
)
from src.ingesta.era5 import (
    COLECCION_DIARIA, cobertura_disponible, descargar_mes, dias_cubiertos,
    peticion_diaria, peticion_horaria,
)


ULTIMO_DIA = datetime.date(2026, 9, 19)  # verificado contra el catalogo el 2026-09-25


def test_la_peticion_diaria_cubre_la_rejilla_ENTERA_del_cubo_no_solo_espanya():
    """Hallazgo Importante I1: "cubre Espanya" era el criterio equivocado.

    El test anterior exigia que el recuadro cubriera Tarifa, Estaca de Bares,
    Cabo Touriñan y Menorca -- geografia real, si, pero no la pregunta que hay
    que hacerse. Lo que hay que cubrir es la REJILLA DEL CUBO, que es mas
    grande que Espanya: son 920x1188 celdas de 1 km en EPSG:3035 y su
    envolvente en lat/lon llega a 45,38 N y a -10,59 E. Con el recuadro
    anterior ([44,5, -10,0, 35,0, 5,0]) se quedaban fuera 45.060 celdas, el
    4,12 % de la rejilla, y `remallar_vecino` las rellenaba desde el borde sin
    avisar. Caen fuera de `is_spain`, asi que la puerta de 2024 ni las mira,
    pero van en el fichero de 2025-2026 igual.

    La envolvente no se cablea: se reproyecta aqui la rejilla real (mismos
    x0/y0 que usa el resto de este fichero de tests) y se exige que el recuadro
    la cubra con margen. Se comprueban las dos convenciones -- bordes y centros
    de celda -- porque `malla_latlon_destino` muestrea centros y
    `celdas_desde_xy` razona con bordes.
    """
    norte, oeste, sur, este = peticion_diaria(2025, 7)[0]["area"]

    res = 1000.0
    y = 2_492_195.9911 - np.arange(920, dtype=np.float64) * res
    x = 2_674_734.3466 + np.arange(1188, dtype=np.float64) * res
    a_4326 = pyproj.Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)

    for etiqueta, (xs, ys) in {
        "bordes": (x, y),
        "centros": (x + res / 2, y - res / 2),
    }.items():
        x2d, y2d = np.meshgrid(xs, ys)
        lon2d, lat2d = a_4326.transform(x2d, y2d)
        assert norte >= lat2d.max() + 0.25, f"por el norte, {etiqueta}"
        assert sur <= lat2d.min() - 0.25, f"por el sur, {etiqueta}"
        assert oeste <= lon2d.min() - 0.25, f"por el oeste, {etiqueta}"
        assert este >= lon2d.max() + 0.25, f"por el este, {etiqueta}"


def test_la_peticion_diaria_cubre_el_mes_entero():
    p = peticion_diaria(2025, 2)[0]
    assert p["year"] == "2025"
    assert p["month"] == "02"
    assert "28" in p["day"]
    assert "31" not in p["day"]


def test_la_peticion_horaria_pide_las_componentes_de_viento_y_el_rocio():
    """Sin u/v no hay direccion, y sin d2m no hay humedad relativa."""
    variables = peticion_horaria(2025, 7)[0]["variable"]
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
    for peticion in peticion_horaria(2025, 7):
        assert "total_precipitation" in peticion["variable"]
    assert "total_precipitation" not in peticion_diaria(2025, 7)[0]["variable"]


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
    assert peticion_diaria(2025, 7)[0]["time_zone"] == "utc+00:00"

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

    diario = destino / "era5land_diario_202507_daily_mean.nc"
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
    tmp_viejo = destino / "era5land_diario_202507_daily_mean.nc.tmp"
    tmp_viejo.write_bytes(b"basura-de-un-corte-anterior")

    cliente = ClienteQueReanuda()
    descargar_mes(2025, 7, destino, cliente, ULTIMO_DIA)

    diario = destino / "era5land_diario_202507_daily_mean.nc"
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


def test_la_peticion_horaria_baja_el_paso_que_cierra_el_ultimo_dia_del_mes():
    """Critico C4: sin ese paso, la lluvia del ultimo dia sale un 4 % corta.

    ERA5-Land acumula desde las 00 UTC, asi que el total diario del dia D es el
    valor acumulado en el paso de las 00:00 del dia D+1, no el de las 23:00 del
    dia D. La version anterior pedia las horas 00:00-23:00 de los dias DEL
    PROPIO MES y nada mas: el paso de cierre del ultimo dia cae en el mes
    siguiente y no se pedia nunca, asi que quien implemente `proveer_mes`
    cogeria el de las 23:00 -- 23 horas de acumulacion en vez de 24, un defecto
    sistematico a la baja mas una discontinuidad en cada frontera de mes, sobre
    la variable que mas pesa en sentido contrario al fuego.
    """
    del_mes, cierre = peticion_horaria(2025, 7)

    assert del_mes["month"] == "07"
    assert del_mes["day"][-1] == "31"
    assert len(del_mes["time"]) == 24

    assert cierre["year"] == "2025"
    assert cierre["month"] == "08"
    assert cierre["day"] == ["01"]
    assert cierre["time"] == ["00:00"]


def test_el_paso_de_cierre_de_diciembre_cae_en_enero_del_anyo_siguiente():
    """El caso que se rompe si el mes siguiente se calcula como mes + 1."""
    _, cierre = peticion_horaria(2025, 12)

    assert cierre["year"] == "2026"
    assert cierre["month"] == "01"
    assert cierre["day"] == ["01"]
    assert cierre["time"] == ["00:00"]


def test_descargar_mes_baja_tambien_el_fichero_del_paso_de_cierre(tmp_path):
    """El paso de cierre viaja en su propio fichero: la API del CDS construye
    el producto cartesiano de year x month x day x time, asi que meter el dia 1
    del mes siguiente en la peticion del mes se llevaria el mes siguiente
    ENTERO."""
    cliente = ClienteFalso()
    destino = tmp_path / "era5"

    descargar_mes(2025, 7, destino, cliente, ULTIMO_DIA)

    assert (destino / "era5land_horario_202507.nc").exists()
    assert (destino / "era5land_horario_202507_cierre.nc").exists()


def test_un_mes_entero_dentro_de_la_cobertura_se_pide_entero():
    dias = dias_cubiertos(2025, 7, ULTIMO_DIA)
    assert len(dias) == 31
    assert dias[-1] == datetime.date(2025, 7, 31)


def test_un_mes_a_medio_cubrir_solo_llega_hasta_donde_llega_la_fuente():
    dias = dias_cubiertos(2026, 9, ULTIMO_DIA)   # ERA5-Land llega al 19
    assert len(dias) == 19
    assert dias[-1] == datetime.date(2026, 9, 19)


def test_un_mes_parcial_se_descarga_con_el_ultimo_dia_en_el_nombre(tmp_path):
    """Hallazgo Importante I7: los meses del borde se congelaban para siempre.

    `descargar_mes` solo rechazaba el mes cuyo PRIMER dia excede la cobertura.
    Septiembre de 2026 (ERA5-Land llega al 19) se pedia ENTERO; lo que
    devolviera el CDS aterrizaba en la ruta final, `Path.exists()` lo saltaba
    para siempre y `ensamblar_mes` abortaba ese mes en cada corrida posterior.
    La unica cura era saber que habia que borrar el fichero a mano. Y le pega
    justo al mes del panel NRT que pide la spec.

    Ahora un mes parcial se descarga, pero pidiendo solo los dias cubiertos y
    diciendo en el nombre hasta donde llega.
    """
    cliente = ClienteFalso()
    destino = tmp_path / "era5"

    extraido = descargar_mes(2026, 9, destino, cliente, ULTIMO_DIA)

    assert extraido == destino / "extraido" / "202609_hasta19"
    assert (destino / "era5land_diario_202609_hasta19_daily_mean.nc").exists()
    assert not (destino / "era5land_diario_202609_daily_mean.nc").exists(), (
        "sin marca _hasta, la corrida siguiente lo saltaria por existir")
    peticion_del_diario = next(p for c, p, _ in cliente.peticiones
                               if c == COLECCION_DIARIA)
    assert peticion_del_diario["day"][-1] == "19"
    assert "20" not in peticion_del_diario["day"]


def test_un_mes_parcial_se_vuelve_a_pedir_cuando_la_fuente_avanza(tmp_path):
    """La otra mitad del mismo defecto: el nombre tiene que cambiar.

    Con el nombre historico, la corrida siguiente -- con la fuente ya mas
    avanzada -- encontraba el fichero corto, lo saltaba por existir y se
    quedaba con el mes incompleto hasta el fin de los tiempos.
    """
    destino = tmp_path / "era5"
    descargar_mes(2026, 9, destino, ClienteFalso(), datetime.date(2026, 9, 19))

    cliente = ClienteFalso()
    extraido = descargar_mes(2026, 9, destino, cliente, datetime.date(2026, 9, 25))

    assert extraido == destino / "extraido" / "202609_hasta25"
    assert cliente.peticiones, "no se volvio a pedir con la cobertura nueva"
    assert (destino / "era5land_diario_202609_hasta19_daily_mean.nc").exists(), (
        "el parcial anterior sigue en disco, no se pisa ni se borra solo")


def test_un_mes_parcial_no_pide_un_paso_de_cierre_que_la_fuente_no_tiene():
    """El paso que cierra el ultimo dia cubierto es el 00:00 del dia siguiente,
    que en un mes parcial esta justo fuera de la cobertura. Pedirlo seria pedir
    lo que no existe; el precio es que el ultimo dia de un mes parcial no tiene
    total de precipitacion cerrable hasta que la fuente avance, y por eso el
    nombre del fichero lleva el dia: la corrida siguiente lo rehace."""
    peticiones = peticion_horaria(2026, 9, ULTIMO_DIA)

    assert len(peticiones) == 1
    assert peticiones[0]["day"][-1] == "19"


def test_un_mes_completo_si_pide_su_paso_de_cierre_aunque_se_pase_ultimo_dia():
    del_mes, cierre = peticion_horaria(2025, 7, ULTIMO_DIA)
    assert del_mes["day"][-1] == "31"
    assert cierre["month"] == "08"
    assert cierre["day"] == ["01"]


# --- Hallazgos de sondear el CDS de verdad (2026-09-28) -----------------------
# Los tres defectos de abajo los encontro una descarga real de dos dias de
# febrero de 2024, no el razonamiento: los tests sinteticos anteriores pasaban
# con una peticion que el CDS rechaza y con un formato que no es el que manda.

ESTADISTICOS = ("daily_mean", "daily_maximum", "daily_minimum")


def test_la_peticion_diaria_pide_UN_estadistico_por_peticion():
    """El CDS rechaza varios `daily_statistic` en la misma peticion.

    Textual, con HTTP 400: "Multiple daily statistic values in a single
    request is not supported". La version anterior pedia los tres a la vez y
    reventaba en la primera llamada real -- pero sus tests pasaban, porque
    ninguno tocaba la API. Mismo patron que la precipitacion indescargable de
    la rama anterior.
    """
    peticiones = peticion_diaria(2025, 7)

    assert isinstance(peticiones, list), "tiene que ser una lista de peticiones"
    assert len(peticiones) == 3
    pedidos = [p["daily_statistic"] for p in peticiones]
    assert pedidos == list(ESTADISTICOS)
    for p in peticiones:
        assert isinstance(p["daily_statistic"], str), (
            "una cadena, no una lista de una: la lista es lo que el CDS rechaza")


def test_todas_las_peticiones_diarias_comparten_dias_area_y_huso():
    """Lo que se parte en tres es el estadistico, no el resto: si una de las
    tres pidiera otros dias u otro recuadro, las tres mallas no encajarian y
    el fallo saldria al combinarlas, lejos de aqui.
    """
    peticiones = peticion_diaria(2025, 2)

    for clave in ("day", "area", "time_zone", "variable", "year", "month"):
        valores = [repr(p[clave]) for p in peticiones]
        assert len(set(valores)) == 1, f"{clave} difiere entre las tres peticiones"


def test_lo_que_devuelve_el_cds_es_un_zip_y_se_extrae(tmp_path):
    """El CDS manda un ZIP aunque se le pida `data_format: netcdf`.

    Medido: el diario trae un NetCDF POR VARIABLE
    (`2m_temperature_0_daily-mean.nc`, `surface_pressure_0_daily-mean.nc`) y
    el horario uno solo (`data_0.nc`). Guardarlos con extension .nc sin
    extraer da un fichero que xarray no puede abrir, y el fallo aparece al
    ensamblar, lejos de la descarga.
    """
    import zipfile

    from src.ingesta.era5 import extraer_si_es_zip

    falso_zip = tmp_path / "descarga.nc"
    with zipfile.ZipFile(falso_zip, "w") as z:
        z.writestr("2m_temperature_0_daily-mean.nc", b"contenido A")
        z.writestr("surface_pressure_0_daily-mean.nc", b"contenido B")

    salidas = extraer_si_es_zip(falso_zip, tmp_path / "extraido")

    assert sorted(p.name for p in salidas) == [
        "2m_temperature_0_daily-mean.nc", "surface_pressure_0_daily-mean.nc"]
    assert (tmp_path / "extraido" / "2m_temperature_0_daily-mean.nc").read_bytes() \
        == b"contenido A"


def test_un_netcdf_que_no_es_zip_se_deja_en_paz(tmp_path):
    """No todo lo que baja el CDS viene empaquetado, y desenvolver a ciegas
    lo que ya es un NetCDF lo destruiria."""
    from src.ingesta.era5 import extraer_si_es_zip

    de_verdad = tmp_path / "suelto.nc"
    de_verdad.write_bytes(b"\x89HDF\r\n\x1a\n" + b"lo que sea")

    assert extraer_si_es_zip(de_verdad, tmp_path / "extraido") == [de_verdad]
