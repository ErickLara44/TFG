"""Descarga de ERA5-Land desde el CDS, un fichero por mes y reanudable.

Dos colecciones, porque hacen falta las dos:
  - derived-era5-land-daily-statistics: las agregaciones diarias ya hechas.
    El catalogo del CDS dice, textualmente, que las variables acumuladas
    (precipitacion, escorrentia...) se omiten de esta coleccion: nunca puede
    dar total_precipitation.
  - reanalysis-era5-land (horaria): lo que necesita la hora concreta -- las
    componentes u/v del viento, el punto de rocio -- y tambien la
    precipitacion, que solo existe aqui.

ERA5-Land acumula las variables acumuladas (total_precipitation incluida)
desde las 00 UTC: el valor de un paso horario es lo acumulado hasta esa hora,
no la lluvia caida en esa hora sola. El total diario correcto es el valor
acumulado en el ultimo paso del dia, NUNCA la suma de los pasos horarios --
sumarlos cuenta la misma agua varias veces y multiplica la lluvia real. En un
modelo de incendios la lluvia es la senal mas fuerte hacia "no hay fuego":
inflarla no es un error cosmetico.

Ese "ultimo paso del dia" es el de las 00:00 del dia SIGUIENTE, no el de las
23:00 del mismo dia. Por eso `peticion_horaria` devuelve dos peticiones: la del
mes y la del paso que cierra su ultimo dia, que cae ya en el mes siguiente.
"""
from __future__ import annotations

import calendar
import datetime
from pathlib import Path

from src.ingesta.descarga import descargar_a_temporal
from src.ingesta.era5_derivadas import HUSO_AGREGACION

COLECCION_DIARIA = "derived-era5-land-daily-statistics"
COLECCION_HORARIA = "reanalysis-era5-land"

# norte, oeste, sur, este -- el orden que espera el CDS.
#
# Cubre la REJILLA DEL CUBO, no Espanya: son cosas distintas y la diferencia
# eran 45.060 celdas. La envolvente de las 920x1188 celdas de 1 km en EPSG:3035,
# reproyectada a lat/lon, es 35,46..45,38 N y -10,59..4,87 E; el recuadro
# anterior ([44,5, -10,0, 35,0, 5,0]) dejaba fuera el 4,12 % de la rejilla
# (40.175 celdas por el norte y 4.885 por el oeste) y `remallar_vecino` las
# rellenaba con el valor del borde, traido de hasta un grado de distancia, sin
# NaN y sin aviso. Esas celdas caen fuera de `is_spain`, asi que la puerta de
# 2024 es ciega a ellas, pero van en el fichero de 2025-2026.
#
# El margen sobre la envolvente medida es de 0,25 grados por los cuatro lados.
# El mismo recuadro para ERA5-Land y para el FWI: se remallan sobre la misma
# rejilla de destino.
RECUADRO_IBERIA = [46.0, -11.0, 34.5, 5.5]

COBERTURA_MINIMA = datetime.date(1950, 1, 1)

# Un fichero por peticion horaria, en el orden que devuelve `peticion_horaria`:
# el mes, y el paso de las 00:00 del dia siguiente al ultimo, que es el que
# cierra su total diario.
_SUFIJOS_HORARIOS = ["", "_cierre"]

VARIABLES_DIARIAS = [
    "2m_temperature",
    "surface_pressure",
]
VARIABLES_HORARIAS = [
    "2m_temperature",
    "2m_dewpoint_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "total_precipitation",
]


def dias_cubiertos(anyo: int, mes: int,
                   ultimo_dia: datetime.date | None = None) -> list[datetime.date]:
    """Los dias de ese mes que la fuente cubre de verdad.

    Fuente unica de "que dias tiene este mes para nosotros": la usan las dos
    peticiones, el nombre del fichero y `scripts/construir_cubo.py` para saber
    que dias tiene que exigirle a `ensamblar_mes`. Con `ultimo_dia=None` no se
    sabe nada de la cobertura y se devuelve el mes entero.
    """
    dias_del_mes = calendar.monthrange(anyo, mes)[1]
    ultimo = dias_del_mes
    if ultimo_dia is not None and ultimo_dia < datetime.date(anyo, mes, dias_del_mes):
        ultimo = (ultimo_dia - datetime.date(anyo, mes, 1)).days + 1
    if ultimo < 1:
        raise ValueError(
            f"Se ha pedido {anyo}-{mes:02d}, pero la fuente solo llega a "
            f"{ultimo_dia.isoformat()}: no hay ni un dia cubierto en ese mes. "
            "Espera a que la fuente avance o recorta el rango.")
    return [datetime.date(anyo, mes, d) for d in range(1, ultimo + 1)]


def mes_completo(anyo: int, mes: int, ultimo_dia: datetime.date | None) -> bool:
    return len(dias_cubiertos(anyo, mes, ultimo_dia)) == calendar.monthrange(anyo, mes)[1]


def _para_el_cds(dias: list[datetime.date]) -> list[str]:
    return [f"{d.day:02d}" for d in dias]


ESTADISTICOS_DIARIOS = ("daily_mean", "daily_maximum", "daily_minimum")

# Como se llama cada estadistico DENTRO del ZIP, que no es como se pide.
# Copiado de una descarga real de febrero de 2024 (2026-09-28): el ZIP trae
# `2m_temperature_0_daily-mean.nc`, `..._daily-max.nc` y `..._daily-min.nc`.
# La transformacion no es "guion bajo por guion": los extremos ademas se
# abrevian, y la media no. Derivar el nombre de la peticion acierta con una de
# las tres y falla con las otras dos.
ETIQUETA_DE_FICHERO = {
    "daily_mean": "daily-mean",
    "daily_maximum": "daily-max",
    "daily_minimum": "daily-min",
}


def peticion_diaria(anyo: int, mes: int,
                    ultimo_dia: datetime.date | None = None) -> list[dict]:
    """Las peticiones diarias del mes: UNA POR ESTADISTICO.

    No es una eleccion de disenyo, es lo que la API acepta. El CDS rechaza
    varios `daily_statistic` juntos con HTTP 400 y el texto "Multiple daily
    statistic values in a single request is not supported". Medido contra la
    API real el 2026-09-28; la version anterior los pedia los tres a la vez y
    habria reventado en la primera llamada de verdad, con todos sus tests en
    verde porque ninguno tocaba la red.
    """
    if HUSO_AGREGACION != "UTC":
        raise NotImplementedError(
            f"HUSO_AGREGACION = {HUSO_AGREGACION!r}: peticion_diaria solo sabe "
            "pedir 'utc+00:00' al CDS. Falta escribir la conversion a time_zone "
            "para este huso antes de usarlo aqui -- no se inventa un conversor "
            "sin un caso real delante."
        )
    comun = {
        "variable": VARIABLES_DIARIAS,
        "year": str(anyo),
        "month": f"{mes:02d}",
        "day": _para_el_cds(dias_cubiertos(anyo, mes, ultimo_dia)),
        "time_zone": "utc+00:00",
        "frequency": "1_hourly",
        "area": RECUADRO_IBERIA,
        "data_format": "netcdf",
    }
    return [{**comun, "daily_statistic": e} for e in ESTADISTICOS_DIARIOS]


def diarios_desde_horario(raiz: Path) -> None:
    """Escribe los ficheros diarios a partir del horario, con sus mismos nombres.

    `derived-era5-land-daily-statistics` es la media, el maximo y el minimo de
    las 24 horas UTC de `reanalysis-era5-land`: se piden con
    `frequency=1_hourly` y `time_zone=utc+00:00`, asi que son la misma cuenta.
    La diferencia es la cola. El 27-12-2026 la coleccion derivada tenia 1.500
    peticiones esperando y tardaba de 47 minutos a mas de 4 horas por fichero,
    con tres ficheros por mes.
    """
    import xarray as xr

    raiz = Path(raiz)
    with xr.open_dataset(raiz / "horario_mes" / "data_0.nc") as ds:
        for largo, corto in (("2m_temperature", "t2m"), ("surface_pressure", "sp")):
            # float64 al promediar: con float32 la suma de 24 presiones pierde
            # cifras. Se guarda en float32, como lo entrega el CDS.
            por_dia = ds[corto].astype("float64").groupby(
                ds["valid_time"].dt.floor("D").rename("dia"))
            for metodo, estadistico in (("mean", "daily_mean"), ("max", "daily_maximum"),
                                        ("min", "daily_minimum")):
                diario = getattr(por_dia, metodo)("valid_time").rename({"dia": "valid_time"})
                diario.astype("float32").to_dataset(name=corto).to_netcdf(
                    raiz / f"{largo}_0_{ETIQUETA_DE_FICHERO[estadistico]}.nc")


def peticion_horaria(anyo: int, mes: int,
                     ultimo_dia: datetime.date | None = None,
                     variables=None) -> list[dict]:
    """Las peticiones horarias de un mes: la del mes y la del paso de cierre.

    CUAL ES EL PASO QUE REPRESENTA EL TOTAL DE CADA DIA: ERA5-Land acumula las
    variables acumuladas (`total_precipitation` entre ellas) desde las 00 UTC,
    asi que el total del dia D es el valor del paso de las **00:00 del dia
    D+1**, no el de las 23:00 del dia D ni la suma de los 24 pasos. El paso de
    las 23:00 lleva 23 horas de lluvia: usarlo es un defecto sistematico de
    ~4 % a la baja sobre la senyal que mas pesa en sentido contrario al fuego.

    De ahi las DOS peticiones. El paso que cierra el ultimo dia del mes cae ya
    en el mes siguiente, y no se puede meter en la peticion del mes: la API del
    CDS construye el producto cartesiano de year x month x day x time, de modo
    que anyadir el mes siguiente a `month` se traeria el mes siguiente ENTERO.
    La segunda peticion pide un unico paso -- dia 1 del mes siguiente a las
    00:00 -- con su anyo correcto, que en diciembre es el anyo siguiente.

    Quien implemente `proveer_mes` tiene que leer los dos ficheros y tomar,
    para cada dia, el paso de las 00:00 del dia posterior.

    Si el mes esta a medio cubrir (`ultimo_dia` cae dentro del mes) se pide
    solo hasta ahi y NO se pide el paso de cierre, porque esta fuera de la
    cobertura: devuelve una sola peticion.
    """
    variables = list(variables or VARIABLES_HORARIAS)
    horas = [f"{h:02d}:00" for h in range(24)]
    dias = dias_cubiertos(anyo, mes, ultimo_dia)
    del_mes = {
        "variable": variables,
        "year": str(anyo),
        "month": f"{mes:02d}",
        "day": _para_el_cds(dias),
        "time": horas,
        "area": RECUADRO_IBERIA,
        "data_format": "netcdf",
    }
    cierre_fecha = dias[-1] + datetime.timedelta(days=1)
    if ultimo_dia is not None and cierre_fecha > ultimo_dia:
        # Mes parcial: el paso que cerraria su ultimo dia cubierto es el 00:00
        # del dia siguiente, que la fuente todavia no ha publicado. No se pide
        # lo que no existe. La consecuencia -- que el ultimo dia de un mes
        # parcial se queda sin total de precipitacion cerrable -- la absorbe el
        # nombre del fichero, que lleva el ultimo dia: cuando la fuente avance,
        # la corrida siguiente produce otro nombre y rehace el mes.
        return [del_mes]
    cierre = {
        "variable": variables,
        "year": str(cierre_fecha.year),
        "month": f"{cierre_fecha.month:02d}",
        "day": [f"{cierre_fecha.day:02d}"],
        "time": ["00:00"],
        "area": RECUADRO_IBERIA,
        "data_format": "netcdf",
    }
    return [del_mes, cierre]


def extraer_si_es_zip(ruta: Path, destino: Path) -> list[Path]:
    """Extrae el ZIP que manda el CDS, o deja en paz lo que ya es un NetCDF.

    El CDS devuelve un ZIP aunque se le pida `data_format: netcdf`. Medido el
    2026-09-28 contra la API real: el diario trae un NetCDF POR VARIABLE
    (`2m_temperature_0_daily-mean.nc`, `surface_pressure_0_daily-mean.nc`) y
    el horario uno solo (`data_0.nc`). Guardarlo con extension `.nc` sin
    extraer deja un fichero que xarray no sabe abrir, y el fallo sale al
    ensamblar, muy lejos de la descarga.

    Se mira el CONTENIDO, no la extension: desenvolver a ciegas destruiria un
    NetCDF que viniese suelto, y el CDS no promete ninguna de las dos formas.
    """
    import zipfile

    ruta = Path(ruta)
    if not zipfile.is_zipfile(ruta):
        return [ruta]

    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ruta) as z:
        nombres = [n for n in z.namelist() if not n.endswith("/")]
        z.extractall(destino, members=nombres)
    return [destino / n for n in nombres]


def _consultar_catalogo(coleccion: str) -> list[str]:
    """Extension temporal de la coleccion, tal como la publica el catalogo del CDS."""
    import requests

    r = requests.get(
        f"https://cds.climate.copernicus.eu/api/catalogue/v1/collections/{coleccion}",
        timeout=30)
    r.raise_for_status()
    return r.json()["extent"]["temporal"]["interval"][0]


def cobertura_disponible(coleccion: str = COLECCION_DIARIA,
                         consultar=None) -> tuple[datetime.date, datetime.date]:
    """Rango real de la fuente. Se pregunta al catalogo, no se cablea: avanza cada dia.

    `consultar` se inyecta en los tests para no depender de la red. En
    produccion usa `_consultar_catalogo`.
    """
    inicio, fin = (consultar or _consultar_catalogo)(coleccion)
    return (datetime.date.fromisoformat(inicio[:10]),
            datetime.date.fromisoformat(fin[:10]))


def descargar_mes(anyo: int, mes: int, destino: Path, cliente,
                  ultimo_dia: datetime.date, diarias: str = "cds") -> Path:
    """Descarga un mes si no esta ya en disco. Devuelve el directorio extraido.

    Devuelve el DIRECTORIO y no una ruta suelta porque lo que manda el CDS no
    es un fichero: son tres archivos diarios (uno por estadistico, porque la
    API rechaza pedirlos juntos) mas dos horarios, y cada uno es un ZIP con
    uno o varios NetCDF dentro. Quien consume los necesita todos, y
    reconstruir sus nombres por su cuenta duplicaria esta logica en dos sitios
    que pueden divergir en silencio.

    Un mes que la fuente no cubre EN ABSOLUTO se rechaza diciendo hasta donde
    llega de verdad, igual que `scripts/download_firms.py:147-153`.

    Un mes a medio cubrir SI se descarga, pero de forma autodescriptiva: se
    piden solo los dias cubiertos y el nombre del fichero lleva el ultimo,
    `era5land_diario_202609_hasta19.nc`. La version anterior solo rechazaba el
    mes cuyo PRIMER dia excede la cobertura, asi que septiembre de 2026 se
    pedia entero, lo que devolviera el CDS aterrizaba en la ruta final y
    `Path.exists()` lo saltaba para siempre: `ensamblar_mes` abortaba ese mes
    en todas las corridas posteriores y la unica cura era saber que habia que
    borrar el fichero a mano. Con el ultimo dia en el nombre, una corrida
    posterior con mas cobertura pide un nombre distinto y rehace el mes; el
    parcial viejo se queda en disco, que es barato y permite ver que paso.

    Un caso que este esquema NO cubre: el mes cuya cobertura termina justo en
    su ultimo dia cuenta como completo, asi que no lleva marca `_hasta` -- y
    tampoco tiene todavia el paso horario que cierra ese ultimo dia, porque
    cae fuera de la cobertura. El fichero horario de cierre se pide solo, con
    su propio `exists()`, asi que una corrida posterior lo baja sin rehacer
    nada; pero el mes del CUBO ya construido con ese hueco no se rehace solo.
    Ver el aviso de `scripts/construir_cubo.py` sobre borrar a mano.

    Con `diarias="horario"` no se piden los tres archivos diarios: se calculan
    aqui a partir del horario (ver `diarios_desde_horario`).
    """
    if diarias not in ("cds", "horario"):
        raise ValueError(f"diarias={diarias!r}: tiene que ser 'cds' u 'horario'")
    dias = dias_cubiertos(anyo, mes, ultimo_dia)

    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    sufijo = "" if mes_completo(anyo, mes, ultimo_dia) else f"_hasta{dias[-1].day:02d}"
    sello = f"{anyo}{mes:02d}{sufijo}"
    extraido = destino / "extraido" / sello

    # Tres archivos diarios, uno por estadistico: el CDS rechaza pedirlos
    # juntos (ver `peticion_diaria`). El estadistico va en el nombre del
    # archivo porque tambien va en el del NetCDF que trae dentro -- la
    # variable se llama `t2m` en los tres, asi que el nombre es lo UNICO que
    # los distingue.
    for peticion in peticion_diaria(anyo, mes, ultimo_dia) if diarias == "cds" else []:
        etiqueta = peticion["daily_statistic"]
        archivo = destino / f"era5land_diario_{sello}_{etiqueta}.nc"
        if not archivo.exists():
            descargar_a_temporal(COLECCION_DIARIA, peticion, archivo, cliente)
        extraer_si_es_zip(archivo, extraido)

    # Dos archivos horarios: el del mes y el del paso que cierra su ultimo dia
    # (ver `peticion_horaria`). Son dos peticiones porque el CDS cruza
    # year x month x day x time y no hay forma de pedir un solo paso del mes
    # siguiente dentro de la peticion del mes.
    #
    # Si de el salen los diarios, lleva ademas la presion, y otro nombre: un
    # horario sin presion bajado antes no sirve.
    variables, marca = VARIABLES_HORARIAS, ""
    if diarias == "horario":
        variables, marca = [*VARIABLES_HORARIAS, "surface_pressure"], "_con_presion"
    for sufijo_horario, peticion in zip(_SUFIJOS_HORARIOS,
                                        peticion_horaria(anyo, mes, ultimo_dia, variables)):
        archivo = destino / f"era5land_horario_{sello}{marca}{sufijo_horario}.nc"
        if not archivo.exists():
            descargar_a_temporal(COLECCION_HORARIA, peticion, archivo, cliente)
        # A su propia carpeta: el horario trae dentro un solo NetCDF y siempre
        # se llama `data_0.nc`, asi que los dos archivos horarios chocarian en
        # el mismo nombre si compartieran directorio.
        extraer_si_es_zip(archivo, extraido / f"horario{sufijo_horario or '_mes'}")
    if diarias == "horario":
        diarios_desde_horario(extraido)

    return extraido


# Las 11 de ERA5-Land, derivadas de VARIABLES_DINAMICAS y no enumeradas a
# mano: el plan las enumeraba y se equivocaba en tres (inventaba `t2m_min` y
# `RH_mean`, que el cubo no guarda, y se dejaba `wind_speed_max`, que si).
VARIABLES_QUE_PRODUCE = (
    "t2m_mean", "t2m_max", "t2m_range",
    "RH_min", "RH_max",
    "wind_speed_mean", "wind_speed_max",
    "wind_direction_mean", "wind_direction_at_max_speed",
    "surface_pressure_mean", "total_precipitation_mean",
)

_CERO_ABSOLUTO_C = 273.15


def _diario(raiz: Path, largo: str, etiqueta: str, corto: str):
    """Abre un NetCDF diario del ZIP del CDS.

    El estadistico esta en el NOMBRE del fichero y no dentro: la variable se
    llama `t2m` igual en `daily-mean` que en `daily-maximum`, asi que abrir el
    fichero equivocado no da ningun error, solo otros numeros.
    """
    import xarray as xr

    raiz = Path(raiz)
    ruta = raiz / f"{largo}_0_{etiqueta}.nc"
    if not ruta.exists():
        hay = sorted(f.name for f in raiz.glob("*.nc"))
        raise FileNotFoundError(
            f"Falta {ruta.name} en {raiz}.\n"
            f"Lo que SI hay: {hay or '(nada)'}\n"
            "Lo produce `descargar_mes` al extraer el ZIP del CDS. Si la lista "
            "de arriba trae ficheros parecidos pero con otro sufijo, el "
            "problema es como se deriva la etiqueta (ver ETIQUETA_DE_FICHERO: "
            "el CDS abrevia 'daily_maximum' a 'daily-max'); si esta vacia, la "
            "descarga de ese estadistico no llego a completarse.")
    return xr.open_dataset(ruta)[corto]


def proveer_mes(anyo: int, mes: int, estaticas, cliente=None,
                ultimo_dia: datetime.date | None = None, destino: Path | None = None,
                _extraido: Path | None = None, _dias=None,
                diarias: str = "cds") -> dict:
    """Las 11 variables de ERA5-Land del mes, sobre la rejilla del cubo.

    Orquesta lo que ya existe -- descarga atomica, derivadas que fijan Magnus
    y la convencion de viento, remallado que reproyecta de verdad -- y anyade
    lo que solo tiene sentido aqui: las conversiones de unidad y la lectura
    del paso que cierra cada dia.

    LAS CONVERSIONES SE HACEN AQUI, no en las derivadas. ERA5-Land entrega
    kelvin, pascales y metros; el cubo guarda grados Celsius, hectopascales y
    milimetros. Las derivadas reciben Celsius por contrato. Olvidar una de las
    tres da una correlacion de 1,000000000 exacta contra la referencia, asi
    que solo la cazan el sesgo y el ratio de desviaciones de la puerta.

    `_extraido` y `_dias` se inyectan en los tests para no depender del CDS.
    """
    import numpy as np
    import pandas as pd
    import xarray as xr

    from src.ingesta.era5_derivadas import (
        humedad_relativa, rango_termico_crudo, velocidad_y_direccion,
    )
    from src.ingesta.rejilla import malla_latlon_destino, remallar_con_respaldo

    dias = pd.DatetimeIndex(_dias if _dias is not None
                            else dias_cubiertos(anyo, mes, ultimo_dia))
    if _extraido is None:
        from src.paths import processed_dir
        destino = Path(destino) if destino else processed_dir() / "era5"
        _extraido = descargar_mes(anyo, mes, destino, cliente, ultimo_dia, diarias)
    raiz = Path(_extraido)

    # --- diarias: un fichero por estadistico -------------------------------
    media = ETIQUETA_DE_FICHERO["daily_mean"]
    t2m_mean_K = _diario(raiz, "2m_temperature", media, "t2m")
    t2m_max_K = _diario(raiz, "2m_temperature", ETIQUETA_DE_FICHERO["daily_maximum"], "t2m")
    t2m_min_K = _diario(raiz, "2m_temperature", ETIQUETA_DE_FICHERO["daily_minimum"], "t2m")
    sp_Pa = _diario(raiz, "surface_pressure", media, "sp")

    # --- horarias: el mes y el paso de cierre ------------------------------
    horarios = [xr.open_dataset(raiz / "horario_mes" / "data_0.nc")]
    cierre = raiz / "horario_cierre" / "data_0.nc"
    if cierre.exists():
        horarios.append(xr.open_dataset(cierre))
    # Un mes parcial no tiene paso de cierre: su ultimo dia se queda sin total
    # de precipitacion cerrable, y sale NaN en vez de un total de 23 horas.
    # Ver `descargar_mes`.
    completo = xr.concat(horarios, dim="valid_time").sortby("valid_time")

    # El paso de cierre pertenece al dia SIGUIENTE al ultimo del mes: entra en
    # `completo` porque la precipitacion lo necesita, pero no puede entrar en
    # las estadisticas horarias del mes, donde anyadiria un dia de una sola
    # hora. RH, velocidad y direccion se calculan sobre `horario`; solo `tp`
    # mira `completo`.
    del_dia_completo = completo["valid_time"].dt.floor("D")
    horario = completo.sel(valid_time=del_dia_completo.isin(np.asarray(dias)))

    del_dia = horario["valid_time"].dt.floor("D")

    rh = xr.DataArray(
        humedad_relativa(horario["t2m"].values - _CERO_ABSOLUTO_C,
                         horario["d2m"].values - _CERO_ABSOLUTO_C),
        coords=horario["t2m"].coords, dims=horario["t2m"].dims)

    velocidad_v, direccion_v = velocidad_y_direccion(horario["u10"].values,
                                                     horario["v10"].values)
    velocidad = xr.DataArray(velocidad_v, coords=horario["u10"].coords,
                             dims=horario["u10"].dims)
    direccion = xr.DataArray(direccion_v, coords=horario["u10"].coords,
                             dims=horario["u10"].dims)

    def _por_dia(da, como):
        agrupado = da.groupby(del_dia.rename("dia"))
        return getattr(agrupado, como)().rename({"dia": "valid_time"})

    # La direccion MEDIA es la del vector medio, no la media de los angulos:
    # promediar 350 y 10 grados da 180, que apunta al lado contrario. La
    # velocidad media, en cambio, es la media escalar de las velocidades, que
    # es la definicion meteorologica al uso.
    u_medio = _por_dia(horario["u10"], "mean")
    v_medio = _por_dia(horario["v10"], "mean")
    _, direccion_media_v = velocidad_y_direccion(u_medio.values, v_medio.values)

    # La direccion en la hora del maximo: no es un promedio de nada.
    #
    # Se hace dia a dia y con numpy en vez de con `groupby(...).argmax(...)`
    # por una razon que solo aparece con dato real: ERA5-Land es un producto
    # de TIERRA, asi que sobre el mar la serie entera es NaN, y `argmax` de
    # una franja toda-NaN lanza "All-NaN slice encountered". Los tests
    # sinteticos nunca lo vieron porque no tenian mar.
    #
    # Y se itera por dia en vez de remodelar a (dias, 24, lat, lon) porque esa
    # forma asume 24 horas exactas y contiguas por dia, que es justo lo que un
    # mes del borde de cobertura no cumple.
    velocidad_v = velocidad.values
    direccion_v = direccion.values
    dias_de_cada_hora = np.asarray(del_dia.values)
    forma_dia = velocidad_v.shape[1:]
    velocidad_maxima = np.full((len(dias),) + forma_dia, np.nan)
    direccion_al_maximo_v = np.full((len(dias),) + forma_dia, np.nan)
    for i, dia in enumerate(np.asarray(dias)):
        de_este_dia = dias_de_cada_hora == dia
        if not de_este_dia.any():
            continue
        vel_dia = velocidad_v[de_este_dia]
        dir_dia = direccion_v[de_este_dia]
        hay_dato = ~np.all(np.isnan(vel_dia), axis=0)
        # -inf en los NaN para que argmax no tropiece; las celdas que eran
        # toda-NaN se vuelven a poner a NaN justo despues.
        indice = np.argmax(np.where(np.isnan(vel_dia), -np.inf, vel_dia), axis=0)
        tomado_vel = np.take_along_axis(vel_dia, indice[None], axis=0)[0]
        tomado_dir = np.take_along_axis(dir_dia, indice[None], axis=0)[0]
        velocidad_maxima[i] = np.where(hay_dato, tomado_vel, np.nan)
        direccion_al_maximo_v[i] = np.where(hay_dato, tomado_dir, np.nan)

    # LA PRECIPITACION DEL CUBO NO ES LA LLUVIA DEL DIA. Es el estadistico
    # `_mean`, como `t2m_mean`: la media diaria del campo ACUMULADO horario.
    # Fisicamente es raro (la media de una rampa no es una cantidad de agua),
    # pero el requisito es reproducir el cubo, no mejorarlo.
    #
    # Contrastado contra febrero de 2024 del cubo publicado, celda a celda
    # dentro de Espanya:
    #     total del dia (acumulado de cierre)  r=0,938  sesgo=+1,18  ratio=1,84
    #     MEDIA diaria del acumulado           r=0,997  sesgo=-0,002 ratio=1,002
    #     suma de los pasos horarios           r=0,995  sesgo=+27,8  ratio=23,99
    #
    # La primera es la que pedia un ruling de la rama anterior: el
    # razonamiento sobre que ES el total diario era correcto, lo que estaba
    # mal era suponer que el cubo guarda eso.
    tp_media = _por_dia(horario["tp"], "mean")

    lat_o = completo["latitude"].values
    lon_o = completo["longitude"].values
    lat_d, lon_d = malla_latlon_destino(estaticas)
    y_destino = np.asarray(estaticas.y.values, dtype=np.float64)
    x_destino = np.asarray(estaticas.x.values, dtype=np.float64)

    def _a_la_rejilla(valores):
        """Remalla una serie (tiempo, lat, lon) a la rejilla del cubo.

        Interpolacion bilineal con respaldo por vecino en la costa: medido
        contra febrero de 2024 del cubo publicado, interpolar es
        uniformemente mejor que el vecino en las cinco variables
        contrastadas, pero pierde ~2,7 puntos de cobertura costera porque
        ERA5-Land es un producto de tierra (ver `remallar_con_respaldo`).
        """
        crudo = remallar_con_respaldo(valores, lat_o, lon_o, lat_d, lon_d, "ERA5-Land")
        return xr.DataArray(crudo, dims=("time", "y", "x"),
                            coords={"time": dias, "y": y_destino, "x": x_destino})

    def _dias_de(da):
        """Los valores del array, recortados a los dias del mes y en su orden."""
        eje = "valid_time" if "valid_time" in da.dims else da.dims[0]
        return da.reindex({eje: dias}).values

    t2m_max_C = t2m_max_K.values - _CERO_ABSOLUTO_C
    t2m_min_C = t2m_min_K.values - _CERO_ABSOLUTO_C

    return {
        "t2m_mean": _a_la_rejilla(t2m_mean_K.values - _CERO_ABSOLUTO_C),
        "t2m_max": _a_la_rejilla(t2m_max_C),
        # Desplazada -273,15, reproduciendo el artefacto del cubo publicado:
        # `Transform.OFFSET_K` se la vuelve a sumar aguas abajo.
        "t2m_range": _a_la_rejilla(rango_termico_crudo(t2m_max_C, t2m_min_C)),
        # RH por HORAS y luego reducida: depende de t2m y d2m en la MISMA
        # hora, asi que calcularla desde los extremos diarios usaria un rocio
        # que no es el de esa hora.
        "RH_min": _a_la_rejilla(_dias_de(_por_dia(rh, "min"))),
        "RH_max": _a_la_rejilla(_dias_de(_por_dia(rh, "max"))),
        "wind_speed_mean": _a_la_rejilla(_dias_de(_por_dia(velocidad, "mean"))),
        "wind_speed_max": _a_la_rejilla(velocidad_maxima),
        "wind_direction_mean": _a_la_rejilla(direccion_media_v),
        "wind_direction_at_max_speed": _a_la_rejilla(direccion_al_maximo_v),
        "surface_pressure_mean": _a_la_rejilla(sp_Pa.values / 100.0),
        "total_precipitation_mean": _a_la_rejilla(_dias_de(tp_media) * 1000.0),
    }
