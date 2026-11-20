"""Acceso programatico a CDSE: token, busqueda STAC y descarga.

CLMS no se sirve por el CDS ni por el EWDS, asi que esta es una cadena
distinta de la de `src/ingesta/descarga.py`: HTTP directo contra OData con un
Bearer, en vez de `cdsapi`. Lo que NO es distinto es la leccion que costo una
corrida de 11 horas: se escribe a un temporal y se renombra, y cualquier
temporal previo se borra antes de reintentar.

Autenticacion por `client_credentials`, no por usuario y contrasenya: la
credencial de cliente no expone la contrasenya de la cuenta y se revoca por
separado. Verificado contra la API real el 2026-09-28.
"""
from __future__ import annotations

import os
import time

URL_TOKEN = ("https://identity.dataspace.copernicus.eu/auth/realms/CDSE"
             "/protocol/openid-connect/token")

# Margen con el que se renueva el token antes de que caduque. El token dura
# 1800 s (medido, no supuesto). 60 s de margen cubren de sobra una peticion
# lenta que empiece justo antes del corte: el fichero mas grande que se baja
# es un NDVI de 2,75 GiB y el margen solo tiene que cubrir el ARRANQUE de la
# peticion, porque el Bearer se valida al abrirla, no en cada trozo.
MARGEN_DE_RENOVACION_S = 60.0


class TokenCache:
    """Un token de CDSE que se renueva solo antes de caducar.

    `emisor` devuelve `(token, segundos_de_vida)`. Se inyecta, igual que
    `reloj`, para poder probar la caducidad sin red y sin esperas reales: un
    test que comprobase esto durmiendo 1800 segundos no lo correria nadie.
    """

    def __init__(self, emisor, reloj=time.monotonic):
        self._emisor = emisor
        self._reloj = reloj
        self._token: str | None = None
        self._caduca_en = 0.0

    def vigente(self) -> str:
        if (self._token is None
                or self._reloj() >= self._caduca_en - MARGEN_DE_RENOVACION_S):
            self._token, vida = self._emisor()
            self._caduca_en = self._reloj() + float(vida)
        return self._token


def token_cdse(client_id: str | None = None,
               client_secret: str | None = None) -> tuple[str, float]:
    """Emite un token. Devuelve `(token, segundos_de_vida)`.

    Esa forma es la que espera `TokenCache` de su emisor, asi que
    `TokenCache(token_cdse)` funciona sin envoltorio.

    Si falta una credencial se para nombrandola. No se intenta una peticion
    anonima: devolveria un 401 que parece un problema de permisos cuando en
    realidad es una variable de entorno sin poner.
    """
    import requests

    client_id = client_id or os.environ.get("CDSE_CLIENT_ID")
    client_secret = client_secret or os.environ.get("CDSE_CLIENT_SECRET")
    for nombre, valor in (("CDSE_CLIENT_ID", client_id),
                          ("CDSE_CLIENT_SECRET", client_secret)):
        if not valor:
            raise RuntimeError(
                f"Falta {nombre}. Se crea un cliente OAuth en el panel de CDSE "
                "(User Settings -> OAuth clients) y sus dos valores van a .env, "
                "que esta en .gitignore. No se intenta una peticion anonima "
                "porque su 401 parece un problema de permisos.")

    r = requests.post(URL_TOKEN, timeout=30, data={
        "grant_type": "client_credentials",
        "client_id": client_id,
        "client_secret": client_secret})
    r.raise_for_status()
    j = r.json()
    return j["access_token"], float(j["expires_in"])


class ErrorDeToken(RuntimeError):
    """No se pudo obtener el token de usuario: falla la pasada entera, no un item.

    Subclase de `RuntimeError` para no romper a quien ya lo captura.
    """


# El cliente publico de CDSE: el unico `client_id` con el que el servicio de
# descarga acepta un token pedido con usuario y contrasenya.
CLIENTE_PUBLICO = "cdse-public"


def token_cdse_usuario(usuario: str | None = None,
                       contrasenya: str | None = None) -> tuple[str, float]:
    """Token de USUARIO (`grant_type=password`). Es el que acepta la descarga.

    Medido el 16-11-2026: el token de cliente de `token_cdse` sigue valiendo
    para el STAC, pero el servicio de descarga lo rechaza con
    `401 DAT-ZIP-609 "Token audience not allowed"`. El de usuario, pedido con
    el cliente publico `cdse-public`, es la via que documenta la nota del
    25-09 (docs/superpowers/notas/2026-09-25-via-clms.md).

    Misma forma que `token_cdse` -- `(token, segundos_de_vida)` --, asi que
    `TokenCache(token_cdse_usuario)` funciona igual. Este token dura 10
    minutos y no 30: la cache lo renueva sola.
    """
    import requests

    usuario = usuario or os.environ.get("CDSE_USERNAME")
    contrasenya = contrasenya or os.environ.get("CDSE_PASSWORD")
    for nombre, valor in (("CDSE_USERNAME", usuario), ("CDSE_PASSWORD", contrasenya)):
        if not valor:
            raise ErrorDeToken(
                f"Falta {nombre}. La descarga de CLMS exige un token de usuario: "
                "pon CDSE_USERNAME y CDSE_PASSWORD (la cuenta de "
                "dataspace.copernicus.eu) en .env, que esta en .gitignore. El "
                "token de cliente (CDSE_CLIENT_ID) vale para buscar, no para bajar.")

    # Ningun fallo de aqui puede arrastrar el usuario ni la contrasenya: salen
    # en el cuerpo de la peticion (`error.request.body`), y un error de la
    # libreria enganchado como `__context__` o `__cause__` lo llevaria
    # consigo aunque no se imprima. Por eso en el `except` solo se guarda el
    # texto del fallo y el `RuntimeError` se levanta FUERA del bloque, donde
    # no hay excepcion en curso a la que engancharlo.
    fallo = None
    try:
        r = requests.post(URL_TOKEN, timeout=30, data={
            "grant_type": "password",
            "client_id": CLIENTE_PUBLICO,
            "username": usuario,
            "password": contrasenya})
        r.raise_for_status()
        j = r.json()
        return j["access_token"], float(j["expires_in"])
    except Exception as error:   # noqa: BLE001 -- se reemplaza por un mensaje sin secretos
        codigo = getattr(getattr(error, "response", None), "status_code", None)
        fallo = f"HTTP {codigo}" if codigo else type(error).__name__
    raise ErrorDeToken(f"CDSE no ha dado el token de usuario ({fallo}). "
                       "Revisa CDSE_USERNAME y CDSE_PASSWORD.")


def descargar_item(item: dict, destino, cache: TokenCache, sesion=None,
                   dormir=None):
    """Descarga un item de CDSE al destino, atomicamente.

    Mismo contrato que `src.ingesta.descarga.descargar_a_temporal`, pero no se
    puede reutilizar aquella: espera un cliente con `.retrieve(coleccion,
    peticion, ruta)` al estilo de cdsapi, y aqui el transporte es HTTP directo
    contra OData con un Bearer que puede renovarse a mitad de corrida. Lo que
    si se reutiliza es la LECCION.

    El Bearer se pide a la cache en cada llamada, no se captura al construir
    nada: una corrida de horas con un token capturado al principio manda el
    mismo Bearer caducado hasta morir.

    El `.tmp` previo se borra siempre antes de empezar. Un corte duro --
    SIGKILL, el disco desmontandose a mitad de escritura -- no ejecuta el
    `except`, asi que el temporal sobrevive; escribir detras de el produce un
    fichero de longitud plausible y contenido corrupto, que luego se renombra
    al destino y se da por bueno para siempre. Volver a descargar es barato;
    encajar un truncado sucio no se puede deshacer.
    """
    from pathlib import Path

    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporal = destino.with_suffix(destino.suffix + ".tmp")
    temporal.unlink(missing_ok=True)

    if sesion is None:
        import requests
        sesion = requests.Session()
    if dormir is None:
        dormir = time.sleep

    def _abrir():
        # El Bearer se pide DENTRO, no fuera: entre un reintento y el
        # siguiente pueden pasar minutos, y con esperas que se duplican el
        # token puede haber caducado justo en medio.
        return sesion.get(item["href"],
                          headers={"Authorization": f"Bearer {cache.vigente()}"},
                          stream=True, timeout=300)

    try:
        with _con_reintentos(_abrir, dormir, item.get("href", "")) as r:
            r.raise_for_status()
            with open(temporal, "wb") as f:
                for trozo in r.iter_content(chunk_size=1 << 20):
                    f.write(trozo)
    except BaseException:
        temporal.unlink(missing_ok=True)
        raise
    temporal.replace(destino)
    return destino


STAC = "https://stac.dataspace.copernicus.eu/v1"

# El mismo recuadro que `RECUADRO_IBERIA` de era5.py, en el orden que pide STAC
# (oeste, sur, este, norte) en vez del del CDS (norte, oeste, sur, este).
# Cubre la envolvente medida de la rejilla del cubo -- lat 35,461..45,379,
# lon -10,591..4,872 -- con 0,25 grados de margen. El criterio es "cubre la
# rejilla", no "cubre Espanya": con el recuadro anterior se quedaban fuera
# 45.060 celdas de 1.092.960 (4,12 %), que se rellenaban en silencio.
BBOX_IBERIA = [-11.0, 34.5, 5.5, 46.0]


# Colecciones cuya marca nominal es el FIN de su ventana, no el principio.
# STAC modela el SWI como una ventana de 24 h que TERMINA en la marca del
# producto, asi que su `datetime` va un dia por detras del dato que contiene.
# Verificado descargando `c_gls_SWI_202407031200` y leyendo su coordenada
# `time` interna: dice 2024-07-03T12:00, mientras que su `datetime` de STAC
# dice 2024-07-02T12:00.
_FECHADAS_POR_EL_FIN = {"clms_swi_global_12.5km_daily_v4_nc"}


def fecha_del_item(item: dict, coleccion: str):
    """El dia al que pertenece el dato del item. NO es uniforme entre productos.

    Medido contra la API real el 2026-09-28, colección por colección:

      - SWI: `datetime` va UN DIA por detras (ver `_FECHADAS_POR_EL_FIN`). Y el
        desplazamiento es invisible aguas abajo: la humedad del suelo es suave
        de un dia para otro, asi que correla ~0,99 con la referencia y la
        puerta puede dejarlo pasar.
      - NDVI y LAI: las decenas estan en los dias 1, 11 y 21, que es
        `datetime`. Confirmado de forma independiente contra el cubo
        PUBLICADO: su NDVI cambia los dias 07, 17 y 27, el punto medio exacto
        entre observaciones en 01/11/21 con vecino mas proximo. Cuidado con
        LAI: el nombre de su fichero lleva el FIN de la decena
        (`c_gls_LAI300-RT6_202407310000` para la decena del 21), asi que
        fechar por el nombre la desplazaria diez dias.
      - LST: `datetime` es la hora; `end_datetime` solo suma los 15 minutos de
        la ventana de observacion, y usarlo cruzaria de dia a las 23:xx.

    Por eso la convencion se decide por coleccion y no por heuristica: una
    regla general habria sido peor que el defecto que corrige.
    """
    import datetime as _dt

    props = item["properties"]
    clave = "end_datetime" if coleccion in _FECHADAS_POR_EL_FIN else "datetime"
    marca = props.get(clave) or props["datetime"]
    return _dt.date.fromisoformat(marca[:10])


def _href(item: dict) -> str:
    """El href descargable del item.

    El `href` del asset `Product` es una ruta `s3://`, que no acepta un Bearer
    OIDC; el que sirve es el `alternate.https.href`, el `$value` de OData.
    Si no hay ninguno se para nombrando el item: seguir con el s3:// daria un
    error de esquema de URL en la primera descarga, lejos de la causa.
    """
    activo = item.get("assets", {}).get("Product")
    if not activo:
        raise KeyError(f"El item {item.get('id')} no trae asset 'Product'")
    alterno = activo.get("alternate", {}).get("https", {}).get("href")
    if alterno:
        return alterno
    href = activo.get("href", "")
    if href.startswith("https://"):
        return href
    raise KeyError(
        f"El item {item.get('id')} no tiene href https descargable, solo "
        f"{href!r}. Una ruta s3:// no acepta el Bearer de OIDC.")


def _normalizar(item: dict, coleccion: str) -> dict:
    activo = item.get("assets", {}).get("Product", {})
    return {"id": item.get("id"), "fecha": fecha_del_item(item, coleccion),
            "href": _href(item), "bytes": activo.get("file:size")}


# Reintentos ante limite de tasa. Encontrado por la prueba de humo, no por
# razonamiento: encadenar busquedas contra el STAC de CDSE devuelve 429. La
# ventana completa son 21 meses x 5 colecciones de busquedas mas ~15.500
# descargas, asi que chocar con el limite no es probable, es seguro. Sin
# reintento, el primer 429 mata una corrida de horas.
INTENTOS_MAXIMOS = 6
ESPERA_INICIAL_S = 2.0


def _con_reintentos(hacer_peticion, dormir, que=""):
    """Ejecuta `hacer_peticion()` reintentando ante 429 y 5xx.

    Sirve para el POST de busqueda y para el GET de descarga: es el mismo
    modo de fallo por dos puertas distintas.

    Se respeta `Retry-After` cuando el servidor lo manda: adivinar por debajo
    de su cifra encadena mas 429 y puede acabar en un bloqueo mas largo que el
    que se intentaba evitar. Y hay tope de intentos, porque un reintento sin
    tope convierte un limite permanente en un cuelgue silencioso.
    """
    espera = ESPERA_INICIAL_S
    for intento in range(INTENTOS_MAXIMOS):
        r = hacer_peticion()
        codigo = getattr(r, "status_code", 200)
        if codigo != 429 and codigo < 500:
            return r
        if intento == INTENTOS_MAXIMOS - 1:
            break
        cabecera = (getattr(r, "headers", {}) or {}).get("Retry-After")
        # Cerrar la respuesta fallida antes de dormir: con `stream=True` una
        # respuesta sin consumir retiene su conexion, y una corrida larga con
        # muchos 429 agotaria el pool esperando a reintentar.
        cerrar = getattr(r, "close", None)
        if callable(cerrar):
            cerrar()
        dormir(float(cabecera) if cabecera else espera)
        espera *= 2
    r.raise_for_status()
    raise RuntimeError(
        f"CDSE siguio devolviendo {getattr(r, 'status_code', '?')} tras "
        f"{INTENTOS_MAXIMOS} intentos{f' contra {que}' if que else ''}")


def buscar_items(coleccion: str, inicio, fin, bbox=None, sesion=None,
                 orden=None, limite=None, dormir=None) -> list[dict]:
    """Items REALES de la coleccion en la ventana, agotando la paginacion.

    Quedarse con la primera pagina da un mes incompleto, y el fallo aparece
    despues en `ensamblar_mes`, que nombra la fuente como corta sin poder
    decir que en realidad se dejo de pedir.
    """
    if sesion is None:
        import requests
        sesion = requests.Session()
    if dormir is None:
        dormir = time.sleep

    cuerpo = {"collections": [coleccion],
              "bbox": list(bbox if bbox is not None else BBOX_IBERIA),
              "datetime": f"{inicio.isoformat()}T00:00:00Z/{fin.isoformat()}T23:59:59Z"}
    if orden:
        cuerpo["sortby"] = orden
    if limite:
        cuerpo["limit"] = limite

    # STAC empareja por SOLAPAMIENTO de intervalos: pedir del 1 al 3 de julio
    # de SWI devuelve tambien el producto cuya ventana va del 3 al 4, porque
    # roza el rango. Quien llama pide los DIAS del mes, no los productos que
    # lo rozan, asi que se filtra despues de fechar. Sin esto, un mes de 31
    # dias llega con 32 y `ensamblar_mes` lo rechaza nombrando una fuente
    # larga, sin poder decir que el exceso es semantica de STAC.
    # `limite` se aplica DESPUES del filtro por la misma razon.
    salida: list[dict] = []
    while True:
        cuerpo_actual = cuerpo
        r = _con_reintentos(
            lambda: sesion.post(f"{STAC}/search", json=cuerpo_actual, timeout=120),
            dormir, f"{STAC}/search")
        r.raise_for_status()
        pagina = r.json()
        salida.extend(x for x in (_normalizar(i, coleccion)
                                  for i in pagina.get("features", []))
                      if inicio <= x["fecha"] <= fin)
        if limite and len(salida) >= limite:
            return salida[:limite]
        siguiente = next((l for l in pagina.get("links", [])
                          if l.get("rel") == "next"), None)
        if not siguiente:
            return salida
        cuerpo = {**cuerpo, **(siguiente.get("body") or {})}


def cobertura_real(coleccion: str, sesion=None, hasta=None, dormir=None):
    """Primera y ultima fecha con items REALES, no la extension de la ficha.

    `GET /collections/{id}` devuelve `[inicio, null]` para las cinco
    colecciones de CLMS, o sea "hasta ahora" en teoria. Medido el 2026-09-28,
    eso es falso para LST 5 km V2: su ultimo item es del 2026-06-01. Y no va
    retrasado, esta PARADO -- 116 dias de retraso el 25 de septiembre y 119 el
    28, exactamente los tres transcurridos. Fiarse del `null` planifica una
    ventana que no existe.
    """
    import datetime as _dt

    hasta = hasta or _dt.date.today()
    desde = _dt.date(2000, 1, 1)
    ultimos = buscar_items(coleccion, desde, hasta, sesion=sesion, limite=1,
                           dormir=dormir,
                           orden=[{"field": "datetime", "direction": "desc"}])
    primeros = buscar_items(coleccion, desde, hasta, sesion=sesion, limite=1,
                            dormir=dormir,
                            orden=[{"field": "datetime", "direction": "asc"}])
    if not ultimos or not primeros:
        raise RuntimeError(
            f"La coleccion {coleccion} no devuelve ningun item en "
            f"{desde}..{hasta}. O el identificador esta mal escrito o la "
            "coleccion no cubre el recuadro de Iberia.")
    return primeros[0]["fecha"], ultimos[0]["fecha"]
