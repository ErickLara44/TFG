"""El acceso a CDSE: token renovable, busqueda STAC y descarga atomica.

Tres defectos que estos tests impiden, los tres medidos contra la API real
el 2026-09-28 y no supuestos:

  - El token dura 1800 s. Una corrida de la ventana completa son ~15.500
    ficheros y muchas horas. Sin renovacion muere con un 401 despues de horas
    de trabajo VALIDO.
  - Un corte a mitad de descarga deja un fichero que parece bueno. Es el mismo
    defecto que ya se arreglo para el CDS, en otra cadena.
  - La ficha de una coleccion dice `[inicio, null]`, o sea "hasta ahora", y
    para LST 5 km V2 eso es falso por 119 dias.
"""
import datetime

import pytest


def test_el_token_se_renueva_cuando_le_quedan_menos_de_60_segundos():
    """Una corrida de 21 meses no cabe en la vida de un token de CDSE.

    Medido contra la API real: el token dura 1800 s. Descargar NDVI de un mes
    son 3 ficheros de 2,75 GiB; la ventana entera son ~15.500 ficheros y
    muchas horas. Sin renovacion, la corrida muere con un 401 despues de horas
    de trabajo VALIDO, y lo que duele no es el 401 sino que se pierde lo hecho.
    """
    from src.ingesta.cdse import TokenCache

    emitidos = []

    def emisor():
        emitidos.append(f"tok{len(emitidos)}")
        return emitidos[-1], 1800.0

    reloj = {"t": 0.0}
    cache = TokenCache(emisor, reloj=lambda: reloj["t"])

    assert cache.vigente() == "tok0"
    reloj["t"] = 1700.0
    assert cache.vigente() == "tok0", "a 100 s del final todavia vale"
    reloj["t"] = 1750.0
    assert cache.vigente() == "tok1", "a 50 s del final hay que renovar"
    assert len(emitidos) == 2, "no se pide un token nuevo en cada llamada"


class _CacheDePega:
    def vigente(self):
        return "tok-de-pega"


class _RespuestaQueSeCorta:
    """Escribe bytes y luego revienta, como un disco que se desmonta."""
    status_code = 200

    def __init__(self, antes_de_reventar=400):
        self._antes = antes_de_reventar

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        yield b"x" * self._antes
        raise ConnectionError("el disco externo se desmonto")

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _RespuestaCompleta:
    status_code = 200

    def __init__(self, cuerpo=b"netcdf de verdad"):
        self._cuerpo = cuerpo

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        yield self._cuerpo

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _SesionQueDevuelve:
    def __init__(self, *respuestas):
        self._respuestas = list(respuestas)
        self.cabeceras_vistas = []

    def get(self, url, headers=None, **kw):
        self.cabeceras_vistas.append(headers or {})
        return self._respuestas.pop(0)


def test_una_descarga_cortada_no_deja_el_fichero_en_la_ruta_final(tmp_path):
    """Mismo defecto que se arreglo para el CDS, en una cadena distinta.

    Si el stream se escribe sobre la ruta final, un corte deja un .nc truncado
    justo donde `exists()` mira, y la corrida siguiente lo da por bueno para
    siempre. Aqui la ruta final solo existe cuando el fichero esta entero.
    """
    from src.ingesta.cdse import descargar_item

    destino = tmp_path / "swi_20240701.nc"
    sesion = _SesionQueDevuelve(_RespuestaQueSeCorta())

    with pytest.raises(ConnectionError):
        descargar_item({"href": "https://ejemplo/x.nc"}, destino,
                       cache=_CacheDePega(), sesion=sesion)

    assert not destino.exists(), "la ruta final no puede existir tras un corte"
    assert list(tmp_path.glob("*.tmp")) == [], "el temporal tampoco se queda"


def test_un_temporal_rancio_se_borra_antes_de_reintentar(tmp_path):
    """Un corte DURO (SIGKILL, desmontaje) no ejecuta el except, asi que el
    .tmp sobrevive. Si no se borra, el reintento escribiria detras de basura.
    """
    from src.ingesta.cdse import descargar_item

    destino = tmp_path / "swi_20240701.nc"
    rancio = tmp_path / "swi_20240701.nc.tmp"
    rancio.write_bytes(b"basura de una corrida muerta")

    descargar_item({"href": "https://ejemplo/x.nc"}, destino,
                   cache=_CacheDePega(), sesion=_SesionQueDevuelve(_RespuestaCompleta()))

    assert destino.read_bytes() == b"netcdf de verdad", (
        "el reintento escribio detras del temporal rancio en vez de borrarlo")


def test_la_descarga_manda_el_bearer_del_token_vigente(tmp_path):
    """El token se pide a la cache en CADA descarga, no una vez al principio.

    Si se capturase al construir el cliente, una corrida de horas mandaria el
    mismo Bearer caducado hasta morir con un 401.
    """
    from src.ingesta.cdse import descargar_item

    sesion = _SesionQueDevuelve(_RespuestaCompleta())
    descargar_item({"href": "https://ejemplo/x.nc"}, tmp_path / "a.nc",
                   cache=_CacheDePega(), sesion=sesion)

    assert sesion.cabeceras_vistas[0]["Authorization"] == "Bearer tok-de-pega"


def _item(fecha, ident="itemX", bytes_=11_553_355):
    """Un item STAC con la forma REAL que devuelve CDSE.

    El asset se llama `Product`, su `href` es una ruta s3:// que no se puede
    pedir con un Bearer, y el que sirve es el `alternate.https.href` (el
    `$value` de OData). Confundirlos da un fallo de esquema de URL en la
    primera descarga real, que es justo donde menos se quiere descubrirlo.
    """
    return {"id": ident,
            "properties": {"datetime": fecha},
            "assets": {"Product": {
                "href": "s3://eodata/CLMS/.../fichero.nc",
                "file:size": bytes_,
                "alternate": {"https": {
                    "href": "https://download.dataspace.copernicus.eu/odata/v1/"
                            "Products(7e483d4b)/Nodes(x)/$value"}}}}}


class _SesionStac:
    """Sesion de pega que registra que se le pidio y a donde."""

    def __init__(self, paginas, ficha=None):
        self._paginas = list(paginas)
        self._ficha = ficha
        self.urls_pedidas = []
        self.cuerpos = []

    def post(self, url, json=None, **kw):
        self.urls_pedidas.append(url)
        self.cuerpos.append(json)
        return _RespuestaJson(self._paginas.pop(0))

    def get(self, url, **kw):
        self.urls_pedidas.append(url)
        return _RespuestaJson(self._ficha or {})


class _RespuestaJson:
    status_code = 200

    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_la_cobertura_sale_de_items_reales_y_no_del_null_de_la_ficha():
    """Hallazgo de la nota de CLMS, remedido el 2026-09-28: la ficha miente
    por omision.

    `GET /collections/{id}` devuelve `[inicio, null]` para las cinco
    colecciones, o sea "hasta ahora" en teoria. Para LST 5 km V2 eso es falso
    por 119 dias: su ultimo item es del 2026-06-01 y la serie esta PARADA, no
    retrasada (116 dias el 25 de septiembre, 119 el 28: exactamente los tres
    transcurridos). Un plan que se fie del null pide meses que no existen y
    revienta a mitad de corrida.
    """
    from src.ingesta.cdse import cobertura_real

    sesion = _SesionStac(
        paginas=[{"features": [_item("2026-06-01T06:30:00Z")], "links": []},
                 {"features": [_item("2019-01-01T00:00:00Z")], "links": []}],
        ficha={"extent": {"temporal": {"interval": [["2019-01-01T00:00:00Z", None]]}}})

    inicio, fin = cobertura_real("clms_lst_global_5km_hourly_v2_nc", sesion=sesion)

    assert fin == datetime.date(2026, 6, 1)
    assert inicio == datetime.date(2019, 1, 1)
    assert all("/collections/" not in u for u in sesion.urls_pedidas), (
        "la cobertura no puede salir de la ficha de la coleccion: su 'null' "
        "significa 'hasta ahora' y para LST 5 km V2 eso es falso por 119 dias")


def test_buscar_items_agota_la_paginacion():
    """STAC pagina. Quedarse con la primera pagina da un mes incompleto y el
    fallo aparece luego, en `ensamblar_mes`, nombrando la fuente como corta
    sin decir que en realidad se dejo de pedir.
    """
    from src.ingesta.cdse import buscar_items

    sesion = _SesionStac(paginas=[
        {"features": [_item("2024-07-01T12:00:00Z", "a"),
                      _item("2024-07-02T12:00:00Z", "b")],
         "links": [{"rel": "next", "href": "https://stac/search?page=2",
                    "body": {"token": "p2"}, "method": "POST"}]},
        {"features": [_item("2024-07-03T12:00:00Z", "c")], "links": []}])

    items = buscar_items("clms_swi_global_12.5km_daily_v4_nc",
                         datetime.date(2024, 7, 1), datetime.date(2024, 7, 3),
                         sesion=sesion)

    assert [i["id"] for i in items] == ["a", "b", "c"]
    assert items[0]["fecha"] == datetime.date(2024, 7, 1)
    assert items[0]["bytes"] == 11_553_355


def test_el_href_es_el_de_https_y_no_el_de_s3():
    """El `href` del asset es una ruta `s3://`, que no se puede pedir con un
    Bearer. El que sirve es el `alternate.https.href`. Confundirlos revienta
    en la primera descarga real con un error de esquema de URL.
    """
    from src.ingesta.cdse import buscar_items

    sesion = _SesionStac(paginas=[{"features": [_item("2024-07-01T12:00:00Z")],
                                   "links": []}])
    items = buscar_items("c", datetime.date(2024, 7, 1), datetime.date(2024, 7, 1),
                         sesion=sesion)

    assert items[0]["href"].startswith("https://"), items[0]["href"]
    assert "$value" in items[0]["href"]


def _item_con(cid_props, ident):
    it = _item("2000-01-01T00:00:00Z", ident)
    it["properties"] = cid_props
    return it


def test_la_fecha_de_un_item_de_SWI_sale_de_end_datetime_no_de_datetime():
    """Desfase de un dia, medido contra el propio NetCDF.

    STAC modela el SWI como una ventana de 24 h que TERMINA en la marca
    nominal del producto, asi que su `datetime` (el principio) va un dia por
    detras del dato. Verificado descargando el fichero y leyendo su coordenada
    `time` interna: el item `c_gls_SWI_202407031200` tiene
    `datetime=2024-07-02T12:00` y `end_datetime=2024-07-03T12:00`, y dentro
    pone `2024-07-03T12:00`.

    Por que importa tanto: la humedad del suelo es suave de un dia para otro,
    asi que un desplazamiento de un dia correla ~0,99 con la referencia y la
    puerta PUEDE dejarlo pasar. Es la clase de defecto que produce un conjunto
    de test plausible y equivocado.

    Propiedades copiadas de la API real el 2026-09-28.
    """
    from src.ingesta.cdse import fecha_del_item

    swi = _item_con({"datetime": "2024-07-02T12:00:00.000000Z",
                     "start_datetime": "2024-07-02T12:00:00.000000Z",
                     "end_datetime": "2024-07-03T12:00:00.000000Z"},
                    "c_gls_SWI_202407031200_GLOBE_ASCAT_V4.0.1_nc")

    assert fecha_del_item(swi, "clms_swi_global_12.5km_daily_v4_nc") == \
        datetime.date(2024, 7, 3)


@pytest.mark.parametrize("coleccion,props,esperada,ident", [
    ("clms_ndvi_global_300m_10daily_v3_nc",
     {"datetime": "2024-07-21T00:00:00.000000Z",
      "end_datetime": "2024-07-31T23:59:59.999999Z"},
     datetime.date(2024, 7, 21), "c_gls_NDVI300_202407210000_GLOBE_OLCI_V3.0.1_nc"),
    ("clms_lai_global_300m_10daily_v2_nc",
     {"datetime": "2024-07-21T00:00:00.000000Z",
      "end_datetime": "2024-07-31T23:59:59.999999Z"},
     datetime.date(2024, 7, 21), "c_gls_LAI300-RT6_202407310000_GLOBE_OLCI_V2.0.1_nc"),
    ("clms_lst_global_3km_hourly_v3_nc",
     {"datetime": "2024-07-02T13:00:00.000000Z",
      "end_datetime": "2024-07-02T13:15:00.000000Z"},
     datetime.date(2024, 7, 2), "c_gls_LST_202407021300_GLOBE_GEO_V3.0.1_nc"),
])
def test_los_demas_productos_fechan_por_datetime(coleccion, props, esperada, ident):
    """La convencion NO es uniforme, asi que una regla general seria peor que
    el bug de SWI.

    - NDVI y LAI: las decenas estan en los dias 1, 11 y 21, que es `datetime`.
      Confirmado de forma independiente contra el cubo PUBLICADO: su NDVI
      cambia los dias 07, 17 y 27, que es exactamente el punto medio entre
      observaciones en 01/11/21 con vecino mas proximo. Ojo con LAI: el nombre
      de su fichero lleva el FIN de la decena (`...20240731`), no su marca
      nominal, asi que fechar por el nombre lo desplazaria diez dias.
    - LST: `datetime` es la hora, y `end_datetime` solo suma los 15 minutos de
      la ventana de observacion. Usar el fin cruzaria de dia a las 23:xx.

    Propiedades copiadas de la API real el 2026-09-28.
    """
    from src.ingesta.cdse import fecha_del_item

    assert fecha_del_item(_item_con(props, ident), coleccion) == esperada


def test_buscar_items_no_devuelve_dias_fuera_de_la_ventana_pedida():
    """STAC empareja por SOLAPAMIENTO de intervalos, no por pertenencia.

    Medido contra la API real: pedir del 1 al 3 de julio de SWI devuelve
    CUATRO items, porque la ventana del cuarto (3 jul 12:00 -> 4 jul 12:00)
    solapa con el rango pedido. Quien llama pide "los dias del mes", no "los
    productos que rozan el mes": un dia de mas convierte un mes de 31 dias en
    uno de 32, y `ensamblar_mes` lo rechazaria nombrando una fuente larga sin
    poder decir que el exceso viene de la semantica de STAC.
    """
    from src.ingesta.cdse import buscar_items

    sesion = _SesionStac(paginas=[{"features": [
        _item_con({"datetime": "2024-06-30T12:00:00.000000Z",
                   "end_datetime": "2024-07-01T12:00:00.000000Z"}, "dia01"),
        _item_con({"datetime": "2024-07-01T12:00:00.000000Z",
                   "end_datetime": "2024-07-02T12:00:00.000000Z"}, "dia02"),
        _item_con({"datetime": "2024-07-02T12:00:00.000000Z",
                   "end_datetime": "2024-07-03T12:00:00.000000Z"}, "dia03"),
        _item_con({"datetime": "2024-07-03T12:00:00.000000Z",
                   "end_datetime": "2024-07-04T12:00:00.000000Z"}, "dia04_sobra"),
    ], "links": []}])

    items = buscar_items("clms_swi_global_12.5km_daily_v4_nc",
                         datetime.date(2024, 7, 1), datetime.date(2024, 7, 3),
                         sesion=sesion)

    assert [i["fecha"] for i in items] == [datetime.date(2024, 7, d) for d in (1, 2, 3)]
    assert all(i["id"] != "dia04_sobra" for i in items)


class _SesionQueLimitaLaTasa:
    """Devuelve 429 las primeras veces y luego cede, como CDSE de verdad."""

    def __init__(self, veces_429, payload=None, retry_after=None):
        self._quedan = veces_429
        self._payload = payload or {"features": [], "links": []}
        self._retry_after = retry_after
        self.esperas = []

    def post(self, url, json=None, **kw):
        if self._quedan > 0:
            self._quedan -= 1
            cab = {"Retry-After": self._retry_after} if self._retry_after else {}
            return _RespuestaHttp(429, cabeceras=cab)
        return _RespuestaJson(self._payload)


class _RespuestaHttp:
    def __init__(self, status_code, cabeceras=None):
        self.status_code = status_code
        self.headers = cabeceras or {}

    def raise_for_status(self):
        import requests
        raise requests.exceptions.HTTPError(f"{self.status_code} Client Error",
                                            response=self)

    def json(self):
        return {}


def test_un_429_se_reintenta_con_espera_en_vez_de_matar_la_corrida():
    """Encontrado por la prueba de humo, no por razonamiento: CDSE devuelve
    429 al encadenar busquedas.

    La ventana completa son 21 meses x 5 colecciones de busquedas mas ~15.500
    descargas. Chocar con el limite de tasa no es probable, es seguro. Sin
    reintento, el primer 429 mata una corrida de horas y se pierde todo lo
    hecho -- el mismo modo de fallo que el token caducado, por otra puerta.
    """
    from src.ingesta.cdse import buscar_items

    esperas = []
    sesion = _SesionQueLimitaLaTasa(veces_429=2, payload={
        "features": [_item("2024-07-01T12:00:00Z", "a")], "links": []})

    items = buscar_items("clms_ndvi_global_300m_10daily_v3_nc",
                         datetime.date(2024, 7, 1), datetime.date(2024, 7, 1),
                         sesion=sesion, dormir=esperas.append)

    assert [i["id"] for i in items] == ["a"], "cedio al tercer intento"
    assert len(esperas) == 2, f"espero {len(esperas)} veces, se esperaban 2"
    assert esperas[1] > esperas[0], "la espera tiene que crecer, no ser fija"


def test_la_espera_respeta_el_Retry_After_que_manda_el_servidor():
    """Si el servidor dice cuanto esperar, se le hace caso: adivinar por
    debajo de su cifra encadena mas 429 y puede acabar en un bloqueo mas
    largo que el que se intentaba evitar.
    """
    from src.ingesta.cdse import buscar_items

    esperas = []
    sesion = _SesionQueLimitaLaTasa(veces_429=1, retry_after="7",
                                    payload={"features": [], "links": []})

    buscar_items("c", datetime.date(2024, 7, 1), datetime.date(2024, 7, 1),
                 sesion=sesion, dormir=esperas.append)

    assert esperas == [7.0]


def test_un_429_que_no_cede_acaba_parando_y_no_reintenta_para_siempre():
    """Un reintento sin tope convierte un limite permanente en un cuelgue
    silencioso. Se para nombrando el numero de intentos.
    """
    from src.ingesta.cdse import buscar_items
    import requests

    sesion = _SesionQueLimitaLaTasa(veces_429=99)

    with pytest.raises(requests.exceptions.HTTPError):
        buscar_items("c", datetime.date(2024, 7, 1), datetime.date(2024, 7, 1),
                     sesion=sesion, dormir=lambda s: None)


class _SesionDescargaQueLimita:
    def __init__(self, veces_429):
        self._quedan = veces_429
        self.intentos = 0

    def get(self, url, headers=None, **kw):
        self.intentos += 1
        if self._quedan > 0:
            self._quedan -= 1
            return _RespuestaHttpContexto(429)
        return _RespuestaCompleta()


class _RespuestaHttpContexto(_RespuestaHttp):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_una_descarga_reintenta_ante_un_429(tmp_path):
    """La ventana completa son ~15.500 descargas. El limite de tasa las pilla
    igual que a las busquedas, y sin reintento la corrida muere -- pero aqui
    ademas despues de haber gastado ancho de banda, que es lo caro.
    """
    from src.ingesta.cdse import descargar_item

    sesion = _SesionDescargaQueLimita(veces_429=2)
    destino = tmp_path / "x.nc"

    descargar_item({"href": "https://ejemplo/x.nc"}, destino,
                   cache=_CacheDePega(), sesion=sesion, dormir=lambda s: None)

    assert destino.read_bytes() == b"netcdf de verdad"
    assert sesion.intentos == 3


def test_una_descarga_que_sigue_limitada_acaba_parando(tmp_path):
    """Con tope, para que un limite permanente no sea un cuelgue silencioso."""
    from src.ingesta.cdse import descargar_item
    import requests

    destino = tmp_path / "x.nc"
    with pytest.raises(requests.exceptions.HTTPError):
        descargar_item({"href": "https://ejemplo/x.nc"}, destino,
                       cache=_CacheDePega(),
                       sesion=_SesionDescargaQueLimita(veces_429=99),
                       dormir=lambda s: None)

    assert not destino.exists(), "y no deja el destino a medias"
    assert list(tmp_path.glob("*.tmp")) == []
