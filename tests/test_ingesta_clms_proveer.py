"""`proveer_mes` de CLMS: cuatro productos, dos cadencias, 531 GB de crudo.

El patron descarga->recorta->borra no es una optimizacion. Medido: NDVI son
2,75 GiB por fichero y los cuatro productos ~531 GB en la ventana de
produccion, contra 474 GB libres en el disco externo y 13 GB en el local.
"""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

LAT = np.array([43.75, 43.5, 43.25])
LON = np.array([-10.75, -10.5, -10.25])


@pytest.fixture
def estaticas():
    return xr.Dataset(coords={
        "y": np.array([2_492_195.9911, 2_491_195.9911]),
        "x": np.array([2_674_734.3466, 2_675_734.3466, 2_676_734.3466])})


def _escribir(ruta, **variables):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset({k: (("lat", "lon"), v) for k, v in variables.items()},
               coords={"lat": LAT, "lon": LON}).to_netcdf(ruta)
    return ruta


def _descargador(registro, area):
    """Doble de `descargar_item` que escribe un NetCDF plausible y anota."""
    def descargar(item, destino, cache=None, **kw):
        registro.append(item["id"])
        destino = area / destino.name if area else destino
        campo = np.full((len(LAT), len(LON)), 1.0)
        if "SWI" in item["id"]:
            _escribir(destino, **{f"SWI_{n:03d}": campo * n for n in
                                  (1, 5, 10, 15, 20, 40, 60, 100)})
        elif "NDVI" in item["id"]:
            _escribir(destino, NDVI=campo * 0.5)
        elif "LAI" in item["id"]:
            _escribir(destino, LAI=campo * 2.0)
        else:
            _escribir(destino, LST=campo * 300.0)
        return destino
    return descargar


def _buscador(items_por_coleccion):
    def buscar(coleccion, inicio, fin, **kw):
        return [i for i in items_por_coleccion.get(coleccion, [])
                if inicio <= i["fecha"] <= fin]
    return buscar


def _items(prefijo, fechas):
    return [{"id": f"{prefijo}_{f:%Y%m%d}", "fecha": f, "href": "https://x",
             "bytes": 1} for f in fechas]


@pytest.fixture
def fuentes():
    from src.ingesta.clms import (COLECCION_LAI, COLECCION_LST_PRODUCCION,
                                  COLECCION_NDVI, COLECCION_SWI)
    dias = pd.date_range("2024-01-25", "2024-02-05", freq="D").date
    decenas = [d.date() for d in pd.to_datetime(
        ["2024-01-21", "2024-02-01", "2024-02-11"])]
    horas = [d.date() for d in pd.date_range("2024-02-01", "2024-02-05", freq="D")]
    return {COLECCION_SWI: _items("c_gls_SWI", dias),
            COLECCION_NDVI: _items("c_gls_NDVI300", decenas),
            COLECCION_LAI: _items("c_gls_LAI300", decenas),
            COLECCION_LST_PRODUCCION: _items("c_gls_LST", horas)}


def test_el_area_de_paso_nunca_acumula_mas_de_un_fichero(tmp_path, estaticas, fuentes):
    """Medido: NDVI son 2,75 GiB por fichero y los cuatro productos ~531 GB en
    la ventana, contra 474 GB libres. Acumular no es una opcion.

    Se mira DURANTE el proceso, no al final: un `proveer_mes` que bajase los
    tres NDVI del mes y luego borrase los tres pasaria un test que solo mirase
    el estado final, y aun asi habria tenido 8,25 GiB en vuelo.
    """
    from src.ingesta.clms import proveer_mes

    area = tmp_path / "paso"
    area.mkdir()
    maximo = {"n": 0}
    registro = []
    base = _descargador(registro, area)

    def espiar(item, destino, cache=None, **kw):
        maximo["n"] = max(maximo["n"], len(list(area.glob("*.nc"))))
        return base(item, destino, cache, **kw)

    dias = pd.date_range("2024-02-01", "2024-02-05", freq="D")
    proveer_mes(2024, 2, estaticas, area_de_paso=area, _dias=dias,
                _buscar=_buscador(fuentes), _descargar=espiar)

    assert maximo["n"] <= 1, f"llego a haber {maximo['n']} ficheros a la vez"
    assert list(area.glob("*.nc")) == [], "y al final no queda ninguno"


def test_swi_001_y_swi_020_salen_del_mismo_fichero(tmp_path, estaticas, fuentes):
    """Verificado contra un item real: el NetCDF diario de SWI trae las 8
    capas (SWI_001..SWI_100). Bajarlo dos veces duplicaria trafico y tiempo."""
    from src.ingesta.clms import proveer_mes

    area = tmp_path / "paso"
    area.mkdir()
    registro = []
    dias = pd.date_range("2024-02-01", "2024-02-05", freq="D")

    salida = proveer_mes(2024, 2, estaticas, area_de_paso=area, _dias=dias,
                         _buscar=_buscador(fuentes),
                         _descargar=_descargador(registro, area))

    de_swi = [i for i in registro if "SWI" in i]
    assert len(de_swi) == 5, f"{len(de_swi)} descargas de SWI para 5 dias"
    assert {"SWI_001", "SWI_020"} <= set(salida)
    assert float(salida["SWI_020"].isel(time=0, y=0, x=0)) == pytest.approx(20.0)


def test_produce_las_cinco_variables_de_clms(tmp_path, estaticas, fuentes):
    from src.ingesta.clms import VARIABLES_QUE_PRODUCE, proveer_mes

    area = tmp_path / "paso"
    area.mkdir()
    dias = pd.date_range("2024-02-01", "2024-02-05", freq="D")

    salida = proveer_mes(2024, 2, estaticas, area_de_paso=area, _dias=dias,
                         _buscar=_buscador(fuentes),
                         _descargar=_descargador([], area))

    assert set(salida) == set(VARIABLES_QUE_PRODUCE)
    for n, da in salida.items():
        assert da.dims == ("time", "y", "x"), n
        assert da.shape == (5, 2, 3), f"{n}: {da.shape}"


def test_las_decenas_se_piden_flanqueando_el_mes(tmp_path, estaticas, fuentes):
    """`decadal_a_diario` EXIGE que los dias pedidos esten flanqueados por
    observaciones a los dos lados y se para si no: no extrapola, por disenyo.
    Pedir solo las decenas del propio mes deja el dia 1 sin flanco por la
    izquierda y aborta el mes entero.
    """
    from src.ingesta.clms import COLECCION_NDVI, proveer_mes

    area = tmp_path / "paso"
    area.mkdir()
    pedidos = []

    def buscar(coleccion, inicio, fin, **kw):
        if coleccion == COLECCION_NDVI:
            pedidos.append((inicio, fin))
        return _buscador(fuentes)(coleccion, inicio, fin)

    dias = pd.date_range("2024-02-01", "2024-02-05", freq="D")
    proveer_mes(2024, 2, estaticas, area_de_paso=area, _dias=dias,
                _buscar=buscar, _descargar=_descargador([], area))

    inicio, fin = pedidos[0]
    assert inicio < pd.Timestamp("2024-02-01").date(), (
        "hay que pedir la decena ANTERIOR para flanquear el dia 1")
    assert fin > pd.Timestamp("2024-02-05").date(), (
        "y la posterior para flanquear el ultimo dia")


def _swi_en_disco(area, item, marca):
    """Deja en el area de paso un SWI completo con SWI_020 marcado.

    Se usa SWI y no NDVI a proposito: la vegetacion va por `remallar_media`,
    que da NaN donde la rejilla sintetica del fixture no cubre el destino, asi
    que no se puede leer un valor en la salida. SWI va por
    `remallar_con_respaldo`, que si lo propaga -- y propagarlo es justo lo que
    hay que demostrar: no basta con no volver a bajarlo, el que ya estaba
    tiene que ENTRAR en la salida.
    """
    campo = np.full((len(LAT), len(LON)), 1.0)
    capas = {f"SWI_{n:03d}": campo * n for n in (1, 5, 10, 15, 20, 40, 60, 100)}
    capas["SWI_020"] = campo * marca
    return _escribir(area / f"{item['id']}.nc", **capas)


def test_un_crudo_ya_completo_en_disco_no_se_vuelve_a_bajar(tmp_path, estaticas,
                                                            fuentes):
    """Reanudar una corrida muerta no puede costar la descarga otra vez.

    `descargar_item` renombra el temporal al destino solo cuando ha escrito el
    fichero entero, asi que un .nc sin .tmp al lado esta COMPLETO por
    construccion. Lo que lo deja ahi es un corte duro entre el renombrado y el
    borrado del `finally` -- SIGKILL, el disco desmontandose -- que es
    exactamente el escenario del 2026-09-29: dos muertes en tres horas, y cada
    una volvia a bajar 2,3 GiB de NDVI que ya estaban en el disco.
    """
    from src.ingesta.clms import COLECCION_SWI, proveer_mes

    area = tmp_path / "paso"
    area.mkdir()
    primer_dia = [i for i in fuentes[COLECCION_SWI]
                  if i["fecha"] == pd.Timestamp("2024-02-01").date()][0]
    _swi_en_disco(area, primer_dia, 77.0)

    registro = []
    dias = pd.date_range("2024-02-01", "2024-02-05", freq="D")
    salida = proveer_mes(2024, 2, estaticas, area_de_paso=area, _dias=dias,
                         _buscar=_buscador(fuentes),
                         _descargar=_descargador(registro, area))

    assert primer_dia["id"] not in registro, (
        "se volvio a bajar un crudo que ya estaba completo en disco")
    assert float(salida["SWI_020"].isel(time=0, y=0, x=0)) == pytest.approx(77.0), (
        "el crudo que estaba en disco tiene que entrar en la salida")


def test_un_crudo_corrupto_se_vuelve_a_bajar(tmp_path, estaticas, fuentes):
    """Reutilizar a ciegas es peor que bajar de mas.

    Un fichero de longitud plausible y contenido roto se remallaria a valores
    mal sin que nada se quejase, y ese error viaja entero hasta el modelo. Si
    no abre, no vale: se borra y se baja otra vez.
    """
    from src.ingesta.clms import COLECCION_SWI, proveer_mes

    area = tmp_path / "paso"
    area.mkdir()
    primer_dia = [i for i in fuentes[COLECCION_SWI]
                  if i["fecha"] == pd.Timestamp("2024-02-01").date()][0]
    (area / f"{primer_dia['id']}.nc").write_bytes(b"CDF\x01" + b"\x00" * 4096)

    registro = []
    dias = pd.date_range("2024-02-01", "2024-02-05", freq="D")
    salida = proveer_mes(2024, 2, estaticas, area_de_paso=area, _dias=dias,
                         _buscar=_buscador(fuentes),
                         _descargar=_descargador(registro, area))

    assert primer_dia["id"] in registro, "un crudo que no abre hay que volver a bajarlo"
    assert float(salida["SWI_020"].isel(time=0, y=0, x=0)) == pytest.approx(20.0), (
        "y el valor que vale es el del fichero recien bajado")


def test_conservar_crudos_deja_el_mes_entero_para_reanudar(tmp_path, estaticas,
                                                           fuentes):
    """Con el interruptor puesto, una segunda pasada no baja NADA.

    Es el modo para una maquina que mata procesos: un mes cuesta ~25 GB de
    crudo (531 GB medidos en la ventana de 21 meses), y con 472 GB libres eso
    cabe de sobra MIENTRAS se construye el mes. Quien lo enciende se
    compromete a vaciar el area de paso al cerrar el mes; si no, la ventana
    entera no cabe en el disco.
    """
    from src.ingesta.clms import proveer_mes

    area = tmp_path / "paso"
    area.mkdir()
    dias = pd.date_range("2024-02-01", "2024-02-05", freq="D")

    primera = []
    proveer_mes(2024, 2, estaticas, area_de_paso=area, _dias=dias,
                _buscar=_buscador(fuentes),
                _descargar=_descargador(primera, area), conservar_crudos=True)

    assert primera, "la primera pasada tiene que bajar algo"
    assert list(area.glob("*.nc")), "y dejarlo en el area de paso"

    segunda = []
    proveer_mes(2024, 2, estaticas, area_de_paso=area, _dias=dias,
                _buscar=_buscador(fuentes),
                _descargar=_descargador(segunda, area), conservar_crudos=True)

    assert segunda == [], f"la segunda pasada volvio a bajar {len(segunda)} ficheros"


GLOBAL_LAT_DESC = np.arange(80.0, -60.0, -1.0)      # como CLMS: norte -> sur
GLOBAL_LON = np.arange(-180.0, 180.0, 1.0)


def _global(ruta, nombre, lat=None):
    lat = GLOBAL_LAT_DESC if lat is None else lat
    campo = np.add.outer(lat, np.zeros_like(GLOBAL_LON))   # el valor ES la lat
    ruta.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset({nombre: (("lat", "lon"), campo)},
               coords={"lat": lat, "lon": GLOBAL_LON}).to_netcdf(ruta)
    return ruta


def test_el_recorte_a_iberia_deja_solo_la_ventana_y_no_mueve_los_valores(tmp_path):
    """Medido en un NDVI300 real: 47040 x 120960 celdas en float64 = 42,4 GiB.

    `.values` sobre eso en una maquina de 16 GB es una muerte por OOM
    garantizada, y fue la causa de los cuatro SIGKILL del 2026-09-29. Recortado
    a Iberia son ~21 M de celdas, 171 MiB.

    El valor de cada celda es su latitud, asi que un recorte que ademas
    invirtiera el eje se delataria: la primera fila dejaria de valer lo que
    dice su coordenada.
    """
    from src.ingesta.clms import BBOX_IBERIA, _recortar_a_iberia

    ds = xr.open_dataset(_global(tmp_path / "g.nc", "NDVI"))
    lon_min, lat_min, lon_max, lat_max = BBOX_IBERIA

    recortado = _recortar_a_iberia(ds)

    assert recortado.sizes["lat"] < ds.sizes["lat"], "no recorto nada"
    assert float(recortado.lat.min()) >= lat_min
    assert float(recortado.lat.max()) <= lat_max
    assert float(recortado.lon.min()) >= lon_min
    assert float(recortado.lon.max()) <= lon_max
    np.testing.assert_allclose(recortado["NDVI"].isel(lon=0).values,
                               recortado.lat.values)


def test_el_recorte_funciona_con_el_eje_de_latitud_al_reves(tmp_path):
    """CLMS publica norte->sur, pero no todos sus productos lo prometen.

    `slice(46, 34.5)` sobre un eje ascendente devuelve VACIO sin avisar, y un
    mes entero se construiria con NaN en vez de pararse.
    """
    from src.ingesta.clms import _recortar_a_iberia

    ascendente = np.arange(-60.0, 80.0, 1.0)
    ds = xr.open_dataset(_global(tmp_path / "asc.nc", "LAI", lat=ascendente))

    recortado = _recortar_a_iberia(ds)

    assert recortado.sizes["lat"] > 0, "el eje ascendente devolvio un recorte vacio"
    assert 34.5 <= float(recortado.lat.min()) <= 46.0
    np.testing.assert_allclose(recortado["LAI"].isel(lon=0).values,
                               recortado.lat.values)


def _global_del_item(item, ruta):
    """Escribe el crudo que tocaria a ese item, pero con extension GLOBAL."""
    lat, lon = GLOBAL_LAT_DESC, GLOBAL_LON
    campo = np.add.outer(lat, np.zeros_like(lon))
    if "SWI" in item["id"]:
        capas = {f"SWI_{n:03d}": campo for n in (1, 5, 10, 15, 20, 40, 60, 100)}
    elif "NDVI" in item["id"]:
        capas = {"NDVI": campo}
    elif "LAI" in item["id"]:
        capas = {"LAI": campo}
    else:
        capas = {"LST": campo}
    ruta.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset({k: (("lat", "lon"), v) for k, v in capas.items()},
               coords={"lat": lat, "lon": lon}).to_netcdf(ruta)
    return ruta


def test_lo_que_llega_a_remallar_esta_recortado_no_es_el_array_global(
        tmp_path, estaticas, fuentes, monkeypatch):
    """La prueba que importa: el recorte pasa ANTES del `.values`, no despues.

    Recortar dentro de `remallar_media` no serviria de nada -- para entonces
    las 42,4 GiB ya estan en RAM y el proceso ya ha muerto.
    """
    from src.ingesta import rejilla
    from src.ingesta.clms import proveer_mes

    area = tmp_path / "paso"
    area.mkdir()
    vistas = []
    destino_forma = (estaticas.sizes["y"], estaticas.sizes["x"])

    def espia_media(valores, *a, **k):
        vistas.append(valores.shape)
        return np.zeros(destino_forma)

    def espia_interp(valores, *a, **k):
        vistas.append(valores.shape)
        return np.zeros(destino_forma)

    monkeypatch.setattr(rejilla, "remallar_media", espia_media)
    monkeypatch.setattr(rejilla, "remallar_con_respaldo", espia_interp)

    dias = pd.date_range("2024-02-01", "2024-02-05", freq="D")
    proveer_mes(2024, 2, estaticas, area_de_paso=area, _dias=dias,
                _buscar=_buscador(fuentes),
                _descargar=lambda item, destino, cache=None, **kw:
                    _global_del_item(item, area / destino.name))

    assert vistas, "no se llamo a ningun remallado"
    for forma in vistas:
        assert forma[-2] < len(GLOBAL_LAT_DESC), (
            f"a remallar le llego el array global {forma}: son 42,4 GiB en un "
            "NDVI real y la maquina muere antes de llegar aqui")


def test_un_crudo_que_no_cubre_iberia_para_la_corrida(tmp_path):
    """Un recorte vacio tiene que reventar, no devolver un dataset de tamanyo 0.

    Sin el corte, el mes se construye entero con NaN y el contrato de
    `construir_cubo.py` lo deja pasar: NaN es float32 valido. El canal muerto
    se descubre en la puerta, tres horas de descarga despues.
    """
    from src.ingesta.clms import _recortar_a_iberia

    lejos = np.arange(-50.0, -40.0, 1.0)
    ds = xr.open_dataset(_global(tmp_path / "lejos.nc", "NDVI", lat=lejos))

    with pytest.raises(ValueError, match="vacio"):
        _recortar_a_iberia(ds)


def _escribir_con_time(ruta, **variables):
    """Como `_escribir`, pero con el eje `time` de tamanyo 1 que trae CLMS.

    Verificado en los crudos reales de NDVI300, LAI300-RT6 y SWI: todos
    publican (time: 1, lat, lon), no (lat, lon).
    """
    ruta.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset({k: (("time", "lat", "lon"), v[None, ...])
                for k, v in variables.items()},
               coords={"time": [np.datetime64("2024-02-01")],
                       "lat": LAT, "lon": LON}).to_netcdf(ruta)
    return ruta


def test_el_eje_time_de_tamanyo_uno_no_llega_a_la_salida(tmp_path, estaticas,
                                                         fuentes):
    """Los crudos de CLMS son (time: 1, lat, lon) y ese eje hay que quitarlo.

    Si sobrevive, el remallado devuelve (1, y, x), apilar por dias da
    (n_dias, 1, y, x) y `proveer_mes` revienta con "different number of
    dimensions on data and dims: 4 vs 3". Es el fallo real que tumbo los tres
    intentos de 2024-02 el 2026-09-29 -- y lo tumbo en SWI, no en NDVI, porque
    `remallar_media` absorbe el eje de mas y `remallar_con_respaldo` lo
    conserva.
    """
    from src.ingesta.clms import VARIABLES_QUE_PRODUCE, proveer_mes

    area = tmp_path / "paso"
    area.mkdir()

    def descargar(item, destino, cache=None, **kw):
        destino = area / destino.name
        campo = np.full((len(LAT), len(LON)), 1.0)
        if "SWI" in item["id"]:
            return _escribir_con_time(destino, **{
                f"SWI_{n:03d}": campo * n
                for n in (1, 5, 10, 15, 20, 40, 60, 100)})
        if "NDVI" in item["id"]:
            return _escribir_con_time(destino, NDVI=campo * 0.5)
        if "LAI" in item["id"]:
            return _escribir_con_time(destino, LAI=campo * 2.0)
        return _escribir_con_time(destino, LST=campo * 300.0)

    dias = pd.date_range("2024-02-01", "2024-02-05", freq="D")
    salida = proveer_mes(2024, 2, estaticas, area_de_paso=area, _dias=dias,
                         _buscar=_buscador(fuentes), _descargar=descargar)

    assert set(salida) == set(VARIABLES_QUE_PRODUCE)
    for nombre, da in salida.items():
        assert da.dims == ("time", "y", "x"), f"{nombre}: {da.dims}"
        assert da.shape == (5, 2, 3), f"{nombre}: {da.shape}"


def test_un_eje_sobrante_con_mas_de_un_valor_no_se_elige_en_silencio(tmp_path):
    """Quitar un eje de tamanyo 1 es seguro; elegir uno de varios no lo es.

    Si CLMS empieza a publicar varias pasadas por fichero, coger la primera en
    silencio mete en el cubo un dato que no es el del dia, y nada se queja.
    """
    from src.ingesta.clms import _variable

    campo = np.zeros((3, len(LAT), len(LON)))
    ds = xr.Dataset({"NDVI": (("time", "lat", "lon"), campo)},
                    coords={"time": pd.date_range("2024-02-01", periods=3),
                            "lat": LAT, "lon": LON})

    with pytest.raises(ValueError, match="time"):
        _variable(ds, "NDVI")


def test_rellenar_temporal_coge_el_dia_valido_mas_proximo():
    """Los productos diarios de satelite tienen huecos de pasada; el cubo no.

    Medido contra IberFire.nc en febrero de 2024, dentro de `is_spain`: el cubo
    tiene SWI_001 y SWI_020 al 98,9% y LST al 99,4%. La cadena producia 73,4%,
    91,2% y 94,2%. La diferencia es que ASCAT no cubre toda la peninsula cada
    dia -- SWI_001, con ventana de UN dia, es el mas agujereado -- y el autor
    del cubo relleno en el tiempo, como ya hace `decadal_a_diario` con NDVI y
    LAI.

    Sin esto, julio de 2024 ni siquiera se ensambla: SWI_001 se queda en el
    46,15% y la guarda de variable vacia para el mes entero.
    """
    from src.ingesta.clms import rellenar_temporal

    nan = np.nan
    # Tres celdas en una fila, cinco dias. La celda 0 tiene un hueco en medio,
    # la 1 empieza sin dato, la 2 no tiene ninguno.
    pila = np.array([
        [[10.0, nan, nan]],
        [[nan,  nan, nan]],
        [[nan,  5.0, nan]],
        [[20.0, nan, nan]],
        [[nan,  nan, nan]],
    ])

    lleno = rellenar_temporal(pila, maximo_dias=10)

    assert lleno[1, 0, 0] == 10.0, "el hueco toma el dia 0, que esta a 1 y el otro a 2"
    assert lleno[2, 0, 0] == 20.0, "empate a distancia 1: gana el mas reciente"
    assert lleno[0, 0, 1] == 5.0, "un hueco al principio se rellena hacia atras"
    assert lleno[4, 0, 1] == 5.0, "y uno al final hacia delante"
    assert np.all(np.isnan(lleno[:, 0, 2])), "una celda sin ningun dato sigue vacia"


def test_rellenar_temporal_no_cruza_un_hueco_demasiado_largo():
    """Rellenar sin limite inventa datos: un hueco de tres semanas no es una
    pasada perdida, es que ahi no hay producto, y taparlo mete en el cubo un
    valor que nadie midio."""
    from src.ingesta.clms import rellenar_temporal

    pila = np.full((10, 1, 1), np.nan)
    pila[0, 0, 0] = 30.0

    lleno = rellenar_temporal(pila, maximo_dias=3)

    assert lleno[3, 0, 0] == 30.0, "a 3 dias todavia se rellena"
    assert np.isnan(lleno[4, 0, 0]), "a 4 dias ya no"


def test_un_dia_sin_fichero_de_swi_se_rellena_con_el_vecino(tmp_path, estaticas,
                                                            fuentes):
    """El relleno tiene que llegar a la salida de `proveer_mes`, no quedarse
    en una funcion suelta. Antes, un dia sin item daba una capa entera de NaN.
    """
    from src.ingesta.clms import COLECCION_SWI, proveer_mes

    area = tmp_path / "paso"
    area.mkdir()
    sin_el_dia_3 = dict(fuentes)
    sin_el_dia_3[COLECCION_SWI] = [
        i for i in fuentes[COLECCION_SWI]
        if i["fecha"] != pd.Timestamp("2024-02-03").date()]

    dias = pd.date_range("2024-02-01", "2024-02-05", freq="D")
    salida = proveer_mes(2024, 2, estaticas, area_de_paso=area, _dias=dias,
                         _buscar=_buscador(sin_el_dia_3),
                         _descargar=_descargador([], area))

    dia_3 = salida["SWI_020"].sel(time="2024-02-03").values
    assert np.isfinite(dia_3).all(), "el dia sin fichero se quedo vacio"
    assert float(dia_3[0, 0]) == pytest.approx(20.0)


def test_se_puede_pedir_solo_el_lst_sin_tocar_las_demas_colecciones(
        tmp_path, estaticas, fuentes):
    """El mes de CONTROL solo cambia el LST: las otras 17 salen del de produccion.

    Sin esto, construir los tres meses de control vuelve a bajar NDVI, LAI y
    SWI -- 86 GB de los 157 que cuesta la puerta entera -- para cambiar una
    sola variable.
    """
    from src.ingesta.clms import COLECCION_LST_CONTROL, proveer_mes

    area = tmp_path / "paso"
    area.mkdir()
    consultadas = []
    horas = [d.date() for d in pd.date_range("2024-02-01", "2024-02-05", freq="D")]
    con_control = dict(fuentes)
    con_control[COLECCION_LST_CONTROL] = _items("c_gls_LST", horas)

    def buscar(coleccion, inicio, fin, **kw):
        consultadas.append(coleccion)
        return _buscador(con_control)(coleccion, inicio, fin)

    dias = pd.date_range("2024-02-01", "2024-02-05", freq="D")
    salida = proveer_mes(2024, 2, estaticas, coleccion_lst=COLECCION_LST_CONTROL,
                         area_de_paso=area, variables=("LST",), _dias=dias,
                         _buscar=buscar,
                         _descargar=_descargador([], area))

    assert set(salida) == {"LST"}, f"devolvio {sorted(salida)}"
    assert consultadas == [COLECCION_LST_CONTROL], (
        f"consulto colecciones que no hacian falta: {consultadas}")
