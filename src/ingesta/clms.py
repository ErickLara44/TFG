"""Productos del Copernicus Land Monitoring Service en la rejilla del cubo.

NDVI y LAI son decadales y el cubo es diario. El autor coloca cada valor en su
fecha decadal y rellena con interpolate_na(dim="time", method="nearest"), lo que
produce una serie ESCALONADA con los saltos en los puntos medios entre decadas.
Medido contra el cubo, no supuesto: ver tests/test_ingesta_clms.py.

`decadal_a_diario` no extrapola: exige que la serie decadal recibida abarque
(bracket) el rango de dias pedido. La futura `proveer_mes` es quien debe pedir
un dekad antes y uno despues del mes objetivo para satisfacer ese contrato.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd
import xarray as xr

from src.ingesta.cdse import BBOX_IBERIA, ultimas_versiones

# Colecciones de LST
COLECCION_LST_PRODUCCION = "clms_lst_global_3km_hourly_v3_nc"
COLECCION_LST_CONTROL = "clms_lst_global_5km_hourly_v2_nc"


def decadal_a_diario(da_decadal: xr.DataArray, dias) -> xr.DataArray:
    """Reindexa a diario y rellena los huecos con el vecino temporal mas proximo.

    No extrapola: si `dias` se sale del rango cubierto por `da_decadal`, lanza
    ValueError en vez de inventar un valor en el borde. El llamador debe
    proveer un dekad antes del primer dia pedido y uno despues del ultimo.

    Se queda en xarray de principio a fin: `da_decadal` puede tener dimensiones
    espaciales ademas de tiempo (NDVI y LAI se expanden sobre toda la rejilla,
    no pixel a pixel), y `reindex`/`interpolate_na` operan a lo largo de "time"
    sin tocar esas otras dimensiones.
    """
    dias = pd.DatetimeIndex(dias)
    tiempos_decadales = pd.DatetimeIndex(da_decadal["time"].values)
    primera_decada = tiempos_decadales.min()
    ultima_decada = tiempos_decadales.max()

    dias_antes = dias[dias < primera_decada]
    if len(dias_antes) > 0:
        raise ValueError(
            f"faltan {len(dias_antes)} dias antes de la primera decada "
            f"({primera_decada.date()}): la serie decadal no llega tan atras "
            "como el rango pedido, y esta funcion no extrapola"
        )

    dias_despues = dias[dias > ultima_decada]
    if len(dias_despues) > 0:
        raise ValueError(
            f"faltan {len(dias_despues)} dias despues de la ultima decada "
            f"({ultima_decada.date()}): la serie decadal no llega tan adelante "
            "como el rango pedido, y esta funcion no extrapola"
        )

    tiempos_union = tiempos_decadales.union(dias)
    reindexado = da_decadal.reindex(time=tiempos_union)
    interpolado = reindexado.interpolate_na(dim="time", method="nearest")
    return interpolado.sel(time=dias)


# Fraccion minima de las 24 horas del dia que tienen que llegar con valor para
# que la media diaria signifique algo. El denominador son las 24 horas y no los
# pasos presentes en el fichero a proposito: un dia al que le faltan veinte
# pasos ENTEROS -- no en NaN, ausentes -- es justo el caso que hay que cazar, y
# contando solo los presentes daria fraccion 1,0.
FRACCION_MINIMA_DE_HORAS = 0.25
_HORAS_POR_DIA = 24


def media_diaria_desde_horaria(da_horaria: xr.DataArray) -> xr.DataArray:
    """Media diaria. `skipna=True` por defecto en xarray: una hora ausente no
    anula el dia entero, que es lo que hace falta con las pasadas de satelite.

    Con un minimo de horas validas, eso si. Sin el, un dia con un solo paso
    valido produce una "media diaria" con la misma pinta que la de un dia con
    24 y una varianza completamente distinta -- un numero plausible y falso,
    que es peor que un hueco. Por debajo de `FRACCION_MINIMA_DE_HORAS` el dia
    sale NaN, que aguas abajo es un hueco declarado.
    """
    media = da_horaria.resample(time="1D").mean()
    horas_validas = da_horaria.notnull().resample(time="1D").sum()
    minimo = FRACCION_MINIMA_DE_HORAS * _HORAS_POR_DIA
    return media.where(horas_validas >= minimo)


def escribir_tal_cual(valores):
    """Identidad explicita: la ingesta NO recorta los valores de relleno.

    Existe como funcion y no como "no hacer nada" para que el test la pueda
    nombrar y la decision quede fijada. `src/features.py:217` recorta las
    variables con clip_fill dentro de apply_transform, o sea AL LEER; el cubo
    original guarda el relleno crudo. Recortar aqui romperia el parecido con el
    cubo justo en las celdas con hueco de sensor, y duplicaria una decision que
    ya tiene dueno.
    """
    return valores


COLECCION_NDVI = "clms_ndvi_global_300m_10daily_v3_nc"
COLECCION_LAI = "clms_lai_global_300m_10daily_v2_nc"
COLECCION_SWI = "clms_swi_global_12.5km_daily_v4_nc"
# La que uso IberFire. Medido el 27-12-2026 contra ocho parches del cubo de
# 2022-2024: SWI_001 r=0,997 y error medio 1,0 sobre 100; con la V4, 0,89 y 15.
# Y en verano cubre el 99 % de Espanya, donde la V4 enmascara mas de la mitad
# (agosto de 2025: 60 % sin dato, y no se rellena porque falta el mes entero).
# Se acaba el 2025-07-15. Como la fecha IberFire: `cdse._DESFASE_DIAS`.
COLECCION_SWI_V3 = "clms_swi_global_12.5km_daily_v3_nc"

VARIABLES_QUE_PRODUCE = ("NDVI", "LAI", "SWI_001", "SWI_020", "LST")

# Margen con el que se piden las decenas: `decadal_a_diario` EXIGE que los
# dias esten flanqueados por observaciones a los dos lados y se para si no
# (no extrapola, por disenyo). Una decena dura 10 dias, asi que 12 garantizan
# flanco por los dos extremos sin traer una decena extra innecesaria.
MARGEN_DECADAL_DIAS = 12

# Nombres candidatos de cada variable dentro de su NetCDF. Se busca en vez de
# cablear porque es exactamente donde esta rama ya tropezo dos veces: el CDS
# abrevia sus estadisticos y el EWDS cambia el nombre del eje temporal entre
# versiones. Si no aparece ninguno, se para enumerando lo que SI hay.
_CANDIDATOS = {
    "NDVI": ("NDVI", "ndvi"),
    "LAI": ("LAI", "lai"),
    "SWI_001": ("SWI_001", "swi_001"),
    "SWI_020": ("SWI_020", "swi_020"),
    "LST": ("LST", "lst"),
}


EJES_ESPACIALES = ("lat", "lon", "latitude", "longitude")


def _solo_espacial(da, destino: str):
    """Quita los ejes que no son lat/lon, exigiendo que sobre uno solo.

    Los crudos de CLMS son (time: 1, lat, lon), no (lat, lon) -- verificado en
    NDVI300, LAI300-RT6 y SWI. Si ese eje sobrevive al remallado, apilar por
    dias produce (n_dias, 1, y, x) y `proveer_mes` revienta con "different
    number of dimensions on data and dims: 4 vs 3". Es lo que tumbo los tres
    intentos de 2024-02 el 2026-09-29, y tumbo SWI y no NDVI porque
    `remallar_media` absorbe el eje de mas y `remallar_con_respaldo` lo
    conserva.

    Con mas de un valor se PARA. Coger el primero en silencio meteria en el
    cubo un dato que no es el del dia, sin que nada se queje.
    """
    for eje in [d for d in da.dims if d not in EJES_ESPACIALES]:
        if da.sizes[eje] != 1:
            raise ValueError(
                f"{destino}: el eje '{eje}' trae {da.sizes[eje]} valores y no "
                f"se puede elegir uno. Dimensiones: {dict(da.sizes)}. Si CLMS "
                "ha empezado a publicar varias pasadas por fichero, hay que "
                "decidir explicitamente cual entra en el cubo.")
        da = da.isel({eje: 0}, drop=True)
    return da


def _variable(ds, destino: str):
    for nombre in _CANDIDATOS[destino]:
        if nombre in ds.data_vars:
            return _solo_espacial(ds[nombre], destino)
    raise KeyError(
        f"El NetCDF no trae ninguna de {_CANDIDATOS[destino]} para {destino}. "
        f"Las que tiene: {sorted(ds.data_vars)}. Si CLMS ha renombrado la "
        f"banda, anyadela a _CANDIDATOS en vez de renombrar a mano.")


def _ejes(ds):
    """(lat, lon) del NetCDF, con los dos nombres que usa CLMS."""
    for par in (("lat", "lon"), ("latitude", "longitude")):
        if par[0] in ds.coords and par[1] in ds.coords:
            return ds[par[0]].values, ds[par[1]].values
    raise KeyError(f"No encuentro los ejes lat/lon. Coordenadas: {sorted(ds.coords)}")


def _recortar_a_iberia(ds):
    """Recorta el crudo global a la ventana iberica ANTES de tocar los valores.

    No es una optimizacion, es la diferencia entre que la corrida termine y que
    el sistema operativo mate el proceso. Medido en un NDVI300 real del
    2024-03-11: 47040 x 120960 celdas en float64, o sea **42,4 GiB** en cuanto
    alguien pide `.values`. En una maquina de 16 GB eso es un SIGKILL
    garantizado, y fue lo que mato cuatro corridas seguidas el 2026-09-29.
    Recortado son ~21 M de celdas, 171 MiB.

    Tiene que pasar aqui y no dentro del remallado: para cuando el array llega
    al remallado ya esta entero en RAM y el proceso ya ha muerto. `sel` sobre
    un dataset recien abierto es perezoso, asi que del disco solo sube la
    ventana.

    El sentido del corte se decide mirando el eje, no suponiendolo: CLMS
    publica norte->sur, pero `slice(46, 34.5)` sobre un eje ascendente
    devuelve VACIO sin avisar, y el mes entero se construiria con NaN en vez
    de pararse.
    """
    lon_min, lat_min, lon_max, lat_max = BBOX_IBERIA
    for nlat, nlon in (("lat", "lon"), ("latitude", "longitude")):
        if nlat in ds.coords and nlon in ds.coords:
            break
    else:
        raise KeyError(
            f"No encuentro los ejes lat/lon para recortar. "
            f"Coordenadas: {sorted(ds.coords)}")

    def _corte(eje, menor, mayor):
        valores = ds[eje].values
        del_reves = len(valores) > 1 and valores[0] > valores[-1]
        return slice(mayor, menor) if del_reves else slice(menor, mayor)

    recortado = ds.sel({nlat: _corte(nlat, lat_min, lat_max),
                        nlon: _corte(nlon, lon_min, lon_max)})
    if recortado.sizes[nlat] == 0 or recortado.sizes[nlon] == 0:
        raise ValueError(
            f"El recorte a Iberia {BBOX_IBERIA} deja el crudo vacio: su "
            f"{nlat} va de {float(ds[nlat].min())} a {float(ds[nlat].max())} y "
            f"su {nlon} de {float(ds[nlon].min())} a {float(ds[nlon].max())}. "
            "Parar es lo correcto: seguir construye el mes entero con NaN.")
    return recortado


# Dias que se pueden cruzar rellenando un hueco de los productos diarios. Con
# ventana de un dia, ASCAT no cubre toda la peninsula a diario y SWI_001 sale
# lleno de agujeros de pasada; el cubo publicado no los tiene. Diez dias tapan
# una racha de pasadas perdidas sin llegar a inventar: un hueco mas largo no es
# una pasada perdida, es que ahi no hay producto.
MAXIMO_DIAS_DE_RELLENO = 10


def rellenar_temporal(pila, maximo_dias: int = MAXIMO_DIAS_DE_RELLENO):
    """Rellena cada celda con el valor valido mas proximo EN EL TIEMPO.

    `pila` es (dia, y, x). Es la misma idea que `decadal_a_diario` aplica a
    NDVI y LAI, aqui para los productos diarios.

    Medido contra IberFire.nc en febrero de 2024, dentro de `is_spain`: el cubo
    tiene SWI_001 y SWI_020 al 98,9% y LST al 99,4%, y la cadena sin rellenar
    daba 73,4%, 91,2% y 94,2%. Con esto sube al 98%. Julio ni siquiera se
    ensamblaba: SWI_001 se quedaba en el 46,15% y la guarda de variable vacia
    paraba el mes.

    Ojo con lo que NO arregla: rellenar sube la densidad pero deja la
    correlacion con el cubo practicamente igual (SWI_001 pasa de 0,776 a
    0,781). El hueco y la discrepancia de valores son dos problemas distintos.
    """
    import numpy as np

    pila = np.asarray(pila, dtype=np.float64)
    hay = np.isfinite(pila)
    lejos = maximo_dias + 1

    def _arrastrar(valores, validos):
        """Arrastra el ultimo valor valido hacia delante, contando la distancia."""
        salida = np.empty_like(valores)
        distancia = np.empty(valores.shape, dtype=np.int32)
        ultimo = np.full(valores.shape[1:], np.nan)
        desde = np.full(valores.shape[1:], lejos, dtype=np.int32)
        for t in range(valores.shape[0]):
            desde = np.where(validos[t], 0, np.minimum(desde + 1, lejos))
            ultimo = np.where(validos[t], valores[t], ultimo)
            salida[t] = ultimo
            distancia[t] = desde
        return salida, distancia

    adelante, d_adelante = _arrastrar(pila, hay)
    atras, d_atras = _arrastrar(pila[::-1], hay[::-1])
    atras, d_atras = atras[::-1], d_atras[::-1]

    # Empate a la misma distancia: gana el de ATRAS, o sea el dia mas reciente.
    # Da igual cual se elija mientras sea siempre el mismo, pero elegirlo a
    # proposito evita que el resultado dependa del orden de los bucles.
    gana_atras = d_atras <= d_adelante
    elegido = np.where(gana_atras, atras, adelante)
    distancia = np.where(gana_atras, d_atras, d_adelante)
    return np.where(distancia <= maximo_dias, elegido, np.nan)


def area_de_paso_por_defecto() -> Path:
    """Donde aterrizan los crudos de CLMS: el disco EXTERNO, nunca el local.

    Una sola definicion porque hay dos duenyos: `proveer_mes` escribe ahi y
    `scripts/construir_cubo.py` la vacia al cerrar cada mes cuando se pide
    retencion. Con la ruta duplicada, el dia que una cambie la otra vacia un
    directorio vacio y el disco se llena en silencio.
    """
    from src.paths import processed_dir
    return processed_dir() / "clms_paso"


def proveer_mes(anyo: int, mes: int, estaticas,
                coleccion_lst: str = COLECCION_LST_PRODUCCION,
                area_de_paso=None, conservar_crudos: bool = False,
                variables=VARIABLES_QUE_PRODUCE,
                _dias=None, _buscar=None, _descargar=None,
                coleccion_swi: str = COLECCION_SWI) -> dict:
    """Las 5 variables de CLMS del mes, sobre la rejilla del cubo.

    PATRON OBLIGATORIO, fichero a fichero: descargar -> abrir -> recortar a
    Iberia -> quedarse con lo recortado -> BORRAR el crudo. Nunca dos crudos a
    la vez. Medido: NDVI son 2,75 GiB por fichero y los cuatro productos ~531
    GB en la ventana de produccion, contra 474 GB libres en el disco externo y
    13 GB en el local. No es una optimizacion: es la diferencia entre que la
    corrida termine y que llene el disco a mitad, que es el fallo que ya mato
    una corrida de 11 horas en este proyecto.

    `area_de_paso` va en el disco EXTERNO por defecto: 13 GB en local no dan
    ni para cinco ficheros de NDVI.

    NDVI y LAI se promedian al remallar (300 m -> 1 km); SWI y LST van por
    interpolacion con respaldo, como ERA5 (ver `remallar_con_respaldo`).
    """
    import datetime

    import numpy as np
    import pandas as pd
    import xarray as xr

    from src.ingesta.rejilla import (malla_latlon_destino, remallar_con_respaldo,
                                     remallar_media)

    if _buscar is None or _descargar is None:
        from src.ingesta.cdse import (TokenCache, buscar_items, descargar_item,
                                      token_cdse)
        cache = TokenCache(token_cdse)
        _buscar = _buscar or buscar_items
        if _descargar is None:
            def _descargar(item, destino, **kw):
                return descargar_item(item, destino, cache)

    if area_de_paso is None:
        area_de_paso = area_de_paso_por_defecto()
    area_de_paso = Path(area_de_paso)
    area_de_paso.mkdir(parents=True, exist_ok=True)

    dias = pd.DatetimeIndex(_dias if _dias is not None
                            else pd.date_range(f"{anyo}-{mes:02d}-01",
                                               periods=pd.Period(f"{anyo}-{mes:02d}")
                                               .days_in_month, freq="D"))
    primero, ultimo = dias[0].date(), dias[-1].date()
    lat_d, lon_d = malla_latlon_destino(estaticas)
    y_d = np.asarray(estaticas.y.values, dtype=np.float64)
    x_d = np.asarray(estaticas.x.values, dtype=np.float64)

    def _extraer_de(ruta, extraer):
        # El recorte va aqui, en el unico sitio por el que pasan los cuatro
        # productos, y antes de que nadie pida valores.
        with xr.open_dataset(ruta) as ds:
            return extraer(_recortar_a_iberia(ds))

    def _ya_servible(ruta, extraer):
        """True si el crudo que ya esta en disco produce la extraccion.

        No vale con que el fichero exista, ni con que `open_dataset` no falle:
        medido con un NetCDF truncado, xarray lo abre tan contento y revienta
        despues al buscar los ejes. Y un fichero de longitud plausible con
        contenido roto que SI abriera se remallaria a valores mal sin que nada
        se quejase, y ese error viaja entero hasta el modelo. El unico criterio
        honesto es hacer la extraccion de verdad: si sale, el crudo vale.

        Lo que falla se borra aqui mismo. Dejarlo garantiza que el reintento
        siguiente vuelva a tropezar con el, y la corrida no avanza nunca.
        """
        if not ruta.exists():
            return None
        try:
            return (_extraer_de(ruta, extraer),)
        except Exception:   # noqa: BLE001 -- cualquier fallo lo descalifica
            ruta.unlink(missing_ok=True)
            return None

    def _traer(coleccion, inicio, fin, extraer):
        """Baja los items uno a uno, extrae lo que hace falta y BORRA el crudo.

        Con `conservar_crudos` el crudo NO se borra: es el modo para una
        maquina que mata procesos a media corrida. Un mes son ~25 GB de crudo
        (531 GB medidos en la ventana de 21 meses), que caben de sobra en los
        472 GB libres MIENTRAS dura el mes; quien lo enciende se compromete a
        vaciar el area de paso al cerrarlo.
        """
        recogido = []
        for item in ultimas_versiones(_buscar(coleccion, inicio, fin)):
            ruta = area_de_paso / f"{item['id']}.nc"
            try:
                servido = _ya_servible(ruta, extraer)
                if servido is None:
                    servido = (_extraer_de(_descargar(item, ruta), extraer),)
                recogido.append((item["fecha"], servido[0]))
            finally:
                # El crudo se borra SIEMPRE, tambien si la extraccion revento:
                # dejarlo llena el disco silenciosamente a lo largo de la
                # corrida, que es peor que el error que lo dejo.
                if not conservar_crudos:
                    for sobra in (ruta, area_de_paso / ruta.name):
                        Path(sobra).unlink(missing_ok=True)
        return recogido

    def _a_diario_decadal(recogido, nombre):
        """Decenas -> dias, por escalon (no interpola). Promedia al remallar."""
        if not recogido:
            raise ValueError(
                f"{nombre}: no hay ninguna decena en la ventana pedida. "
                "`decadal_a_diario` necesita flanco a los dos lados.")
        fechas = pd.DatetimeIndex([f for f, _ in recogido])
        capas = np.stack([v for _, v in recogido])
        da = xr.DataArray(capas, dims=("time", "y", "x"),
                          coords={"time": fechas, "y": y_d, "x": x_d})
        return decadal_a_diario(da, dias)

    def _media(ds, destino):
        """300 m -> 1 km por PROMEDIO, como manda la spec para la vegetacion."""
        lat_o, lon_o = _ejes(ds)
        return remallar_media(_variable(ds, destino).values, lat_o, lon_o, estaticas)

    def _interp(ds, destino):
        lat_o, lon_o = _ejes(ds)
        return remallar_con_respaldo(_variable(ds, destino).values,
                                     lat_o, lon_o, lat_d, lon_d, destino)

    # `variables` restringe QUE se baja, no solo que se devuelve: el mes de
    # CONTROL solo cambia el LST, y pedir las otras diecisiete otra vez son
    # 86 GB de los 157 que cuesta la puerta entera.
    pedidas = set(variables)
    de_mas = pedidas - set(VARIABLES_QUE_PRODUCE)
    if de_mas:
        raise ValueError(
            f"CLMS no produce {sorted(de_mas)}. Produce {VARIABLES_QUE_PRODUCE}.")

    margen = datetime.timedelta(days=MARGEN_DECADAL_DIAS)
    salida = {}
    for nombre, coleccion in (("NDVI", COLECCION_NDVI), ("LAI", COLECCION_LAI)):
        if nombre not in pedidas:
            continue
        recogido = _traer(coleccion, primero - margen, ultimo + margen,
                          lambda ds, n=nombre: _media(ds, n))
        salida[nombre] = _a_diario_decadal(recogido, nombre)

    def _por_dias(recogido, nombre):
        if not recogido:
            raise ValueError(f"{nombre}: ningun fichero en {primero}..{ultimo}")
        por_fecha = {}
        for fecha, capas in recogido:
            por_fecha.setdefault(pd.Timestamp(fecha), []).append(capas)
        with warnings.catch_warnings():
            # "Mean of empty slice": las celdas de mar y las que ASCAT no
            # cubrio ese dia son NaN por diseno, y nanmean avisa por cada una.
            warnings.simplefilter("ignore", category=RuntimeWarning)
            pila = np.stack([
                np.nanmean(por_fecha[d], axis=0) if d in por_fecha
                else np.full(lat_d.shape, np.nan) for d in dias])
        # Los productos diarios de satelite tienen huecos de pasada y el cubo
        # publicado no: ver `rellenar_temporal`.
        pila = rellenar_temporal(pila)
        return xr.DataArray(pila, dims=("time", "y", "x"),
                            coords={"time": dias, "y": y_d, "x": x_d})

    if pedidas & {"SWI_001", "SWI_020"}:
        swi = _traer(coleccion_swi, primero, ultimo,
                     lambda ds: (_interp(ds, "SWI_001"), _interp(ds, "SWI_020")))
    else:
        swi = []
    for i, nombre in enumerate(("SWI_001", "SWI_020")):
        if nombre in pedidas:
            salida[nombre] = _por_dias([(f, v[i]) for f, v in swi], nombre)

    if "LST" in pedidas:
        # LST es horario: 24 items por dia. Se promedia por dia DESPUES de
        # remallar cada paso, no antes, porque cada item es un fichero distinto.
        lst = _traer(coleccion_lst, primero, ultimo, lambda ds: _interp(ds, "LST"))
        salida["LST"] = _por_dias(lst, "LST")
    return salida
