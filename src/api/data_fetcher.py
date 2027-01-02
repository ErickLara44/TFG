import xarray as xr
import pyproj
import numpy as np
import datetime
import json
import dataclasses
import functools
from dataclasses import dataclass
from pathlib import Path
import os
import sys
import pickle
import threading
import httpx

# Add project root to path if needed
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.config import DATACUBE_PATH
from src.api.fwi import compute_fwi
from src.api.legacy_spread_config import SPREAD_CHANNELS, SPREAD_STATS
from src.paths import local_dir, processed_dir
from src.ingesta import recorte
from src.features import (
    IGNITION_FEATURES, IGNITION_CHANNELS, N_IGNITION_CHANNELS,
    CLC_ACTUAL, REGISTRY, RELLENO_ACTUAL, RETARDO_VEGETACION, Kind, Transform,
    apply_transform, nan_fill_values, retardo_dias, variable_clc,
)

# Globals
__datacube = None
__transformer_to_3035 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
__transformer_to_4326 = pyproj.Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
__scaler = None


def _bordes_celda(ds, x_3035: float, y_3035: float) -> list[list[float]]:
    """Esquinas [lat, lon] de la celda del datacubo que contiene al punto.

    Es la celda que evalua el modelo, no un cuadrado alrededor del punto
    pedido. El que se devolvia antes iba centrado en x_3035/y_3035, o sea
    donde el usuario hizo click: hasta 500 m de desfase en cada eje entre lo
    que se dibuja y lo que se predice.

    La celda sale de `src.grid.celda_desde_xy`, la misma llamada con la que
    `get_ignition_tensor` elige el parche. Convencion de BORDE: ds.x[col] es el
    borde oeste y ds.y[fil] el borde norte, y la celda ocupa
    [x, x + res] x [y - res, y]. Una version anterior de esta funcion buscaba
    la coordenada mas cercana y centraba el cuadrado en ella: media celda de
    desfase con el tensor, el defecto que src/grid.py existe para evitar.

    Anillo cerrado de 5 puntos, en el mismo orden que src/web/lib/laea.ts.
    """
    from src.grid import celda_desde_xy, resolucion

    fil, col = celda_desde_xy(ds, x_3035, y_3035)
    res = resolucion(ds)
    oeste = float(ds.x.values[col])
    norte = float(ds.y.values[fil])

    esquinas = [
        (oeste, norte - res),
        (oeste, norte),
        (oeste + res, norte),
        (oeste + res, norte - res),
    ]
    bordes = []
    for x, y in esquinas:
        lon, lat = __transformer_to_4326.transform(x, y)
        bordes.append([lat, lon])
    bordes.append(bordes[0])
    return bordes


# Estadísticas de normalización de ignición: el mismo archivo que usa el
# entrenamiento (scripts/compute_ignition_stats.py). `None` significa "resolver
# al usarlas" (ver `_ruta_de_estadisticas`); los tests la fijan a mano.
#
# Antes era `processed_dir() / "ignition_stats.json"` evaluado AL IMPORTAR, y
# `processed_dir()` lanza si el disco externo no esta montado: la API no
# arrancaba sin el disco ni siquiera para las fechas que no lo necesitan. [F-07]
IGNITION_STATS_PATH = None
NOMBRE_DE_ESTADISTICAS = "ignition_stats.json"

# `SPREAD_CHANNELS` y `SPREAD_STATS` (arriba) son del modelo de propagación
# heredado, no del registro: ver src/api/legacy_spread_config.py.

__ignition_stats_cache = None


class CuboNoDisponible(RuntimeError):
    """IberFire.nc no se puede abrir. Casi siempre: el disco externo no esta montado.

    Es un `RuntimeError` para que el borde de la API lo convierta en un aviso
    con su propio texto. Antes `get_datacube` se tragaba el fallo, devolvia
    `None`, y la consulta moria mas abajo con un `AttributeError` sobre `None`
    que no decia nada del disco.
    """


# Un solo turno para todas las lecturas de NetCDF. La web pide la celda y el
# cuadrado de alrededor a la vez, la primera se lee en el hilo principal y la
# segunda en otro, y HDF5 no admite dos hilos dentro: el proceso se cerraba con
# un fallo de segmentacion. xarray pone un turno por fichero, no uno comun.
# Reentrante, porque `ventana_normalizada` lee a traves de otras funciones que
# tambien lo piden.
TURNO_DE_LECTURA = threading.RLock()


def _en_turno(lectura):
    @functools.wraps(lectura)
    def con_turno(*args, **kwargs):
        with TURNO_DE_LECTURA:
            return lectura(*args, **kwargs)
    return con_turno


# Las estaticas del cubo, en el repo: 113 MB versionados desde c60c032, con la
# misma rejilla que IberFire.nc (x[0] = 2674734.3466, y[0] = 2492195.9911) y
# sus atributos globales. De aqui salen las 14 estaticas del modelo,
# `is_spain` y `AutonomousCommunities` cuando el disco externo no esta.
RUTA_ESTATICAS = Path(__file__).resolve().parents[2] / "data" / "datacube_static.nc"
__estaticas = None


@_en_turno
def get_estaticas():
    global __estaticas
    if __estaticas is None:
        if not RUTA_ESTATICAS.exists():
            raise RuntimeError(
                f"No está {RUTA_ESTATICAS}. Es un fichero versionado: recupéralo "
                "con `git checkout -- data/datacube_static.nc`."
            )
        __estaticas = xr.open_dataset(RUTA_ESTATICAS)
    return __estaticas


def ultimo_dia_cubo() -> datetime.date:
    """El ultimo dia de IberFire.nc, leido del atributo `end_date` de las estaticas.

    Decide la ruta de una consulta, y por eso no puede salir del cubo: hay
    que poder decidir que NO hace falta el cubo sin abrirlo.
    """
    return datetime.date.fromisoformat(str(get_estaticas().attrs["end_date"])[:10])


def mensaje_sin_cubo() -> str:
    primer_dia_en_vivo = ultimo_dia_cubo() + datetime.timedelta(days=2)
    return (
        "El datacubo está en el disco externo y ahora no está conectado "
        f"({DATACUBE_PATH}). Conecta el disco y repite la consulta, o elige una "
        f"fecha a partir del {primer_dia_en_vivo.strftime('%d/%m/%Y')}: esas se "
        "calculan con datos en vivo y no lo necesitan."
    )


def cubo_accesible() -> bool:
    return Path(DATACUBE_PATH).exists()


@_en_turno
def olvidar_cubo() -> None:
    """Suelta el cubo abierto, para volver a abrirlo cuando el disco regrese.

    El disco externo se desconecta con la API en marcha. El `Dataset` que
    quedaba abierto apunta a un fichero que ya no esta: cada lectura falla, y
    seguiria fallando despues de reconectar el disco si no se tirase.
    """
    global __datacube
    if __datacube is not None:
        try:
            __datacube.close()
        except Exception:   # noqa: BLE001 -- cerrar un fichero que ya no esta
            pass
    __datacube = None


def get_scaler():
    global __scaler
    if __scaler is None:
        ruta = processed_dir() / "scaler.pkl"
        if ruta.exists():
            with open(ruta, "rb") as f:
                __scaler = pickle.load(f)
        else:
            print(f"⚠️ Scaler not found at {ruta}")
    return __scaler

@_en_turno
def get_datacube():
    global __datacube
    if __datacube is None:
        if not cubo_accesible():
            raise CuboNoDisponible(mensaje_sin_cubo())
        try:
            __datacube = xr.open_dataset(DATACUBE_PATH)
        except OSError as exc:
            raise CuboNoDisponible(mensaje_sin_cubo()) from exc
    return __datacube

# --- CLIMATE FETCHING ---


def _paired_hourly(speeds, dirs):
    """Empareja velocidad y dirección hora a hora; descarta la hora entera
    si a cualquiera de las dos le falta el dato.

    Filtrarlas por separado (`[v for v in speeds if v is not None]` y lo
    mismo para `dirs`) las desalinea si una hora tiene velocidad nula pero
    dirección presente, o al revés: el índice N de la lista de velocidades
    filtrada deja de corresponder al índice N de la de direcciones
    filtrada, y `dirs[argmax(spd)]` apunta a la dirección de una hora
    distinta a la de la velocidad máxima real. [R36]
    """
    pairs = [(s, d) for s, d in zip(speeds, dirs) if s is not None and d is not None]
    return [s for s, _ in pairs], [d for _, d in pairs]


def _circular_mean_deg(angles_deg):
    """Media de ángulos vía componentes. La aritmética de 350 y 10 daba 180. [V-06]"""
    if not angles_deg:
        return None
    rad = np.deg2rad(np.asarray(angles_deg, dtype=np.float64))
    mean = np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean()))
    # Un solo `% 360.0` no basta: para ángulos casi opuestos que promedian a
    # ~0 (p.ej. 350 y 10), `mean` puede salir como -1.6e-15 por redondeo de
    # punto flotante, y -1.6e-15 % 360.0 da exactamente 360.0 (360.0 no
    # tiene precisión suficiente para representar 360 - 1.6e-15 como algo
    # distinto de sí mismo). Un segundo mod pliega ese 360.0 sobrante a 0.0.
    return float((mean % 360.0) % 360.0)


URL_ARCHIVO = "https://archive-api.open-meteo.com/v1/archive"
URL_PRONOSTICO = "https://api.open-meteo.com/v1/forecast"

# Hasta donde llega hacia atras el endpoint de pronostico. Medido el
# 20-11-2026: acepta `start_date` desde hoy - 93 dias, pero mas alla de las
# ultimas semanas contesta HTTP 200 con todos los valores en null. Por eso el
# limite no basta y cada dia se comprueba campo a campo.
DIAS_ATRAS_PRONOSTICO = 92

_DIARIAS = (
    "temperature_2m_mean", "temperature_2m_max", "temperature_2m_min",
    "relative_humidity_2m_min", "relative_humidity_2m_max",
    "precipitation_sum", "surface_pressure_mean",
)

# Horas con velocidad Y direccion que hacen falta para dar por bueno el viento
# de un dia. Es el mismo criterio que `FRACCION_MINIMA_DE_HORAS` de
# src/ingesta/clms.py (un cuarto del dia): una media de una sola hora tiene la
# misma pinta que la de 24 y no significa lo mismo.
HORAS_MINIMAS_DE_VIENTO = 6


class MeteoIncompleta(ValueError):
    """Open-Meteo no tiene todos los datos de algun dia de la ventana.

    Hereda de `ValueError` porque es lo que la API ya convierte en un aviso
    para el usuario. Antes este caso no existia: cada hueco se sustituia por
    un valor verosimil (20 grados, 40 % de humedad, 5 m/s) y la prediccion
    salia con datos que nadie habia medido.
    """


async def _pedir_open_meteo(url: str, lat: float, lon: float,
                            inicio: datetime.date, fin: datetime.date) -> dict:
    """Una peticion a Open-Meteo. Separada para poder sustituirla en los tests."""
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": inicio.isoformat(), "end_date": fin.isoformat(),
        "daily": list(_DIARIAS),
        "hourly": ["wind_speed_10m", "wind_direction_10m"],
        "wind_speed_unit": "ms", "timezone": "Europe/Madrid",
    }
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(url, params=params)
        resp.raise_for_status()
        return resp.json()


def _registros_completos(data: dict, fuente: str) -> dict:
    """`{dia ISO: registro}` solo para los dias que llegan ENTEROS.

    Un dia al que le falta cualquier campo diario, o que no llega a
    `HORAS_MINIMAS_DE_VIENTO` horas de viento emparejadas, no sale: quien
    llama decide si lo pide a otro endpoint o si se para.
    """
    daily = data.get("daily") or {}
    hourly = data.get("hourly") or {}
    dias = daily.get("time") or []

    # El viento se agrupa por la fecha de cada hora, no por bloques de 24: un
    # dia de cambio de hora no tiene 24, y cortar a ciegas desplazaria todos
    # los dias siguientes.
    viento = {}
    for marca, vel, direccion in zip(hourly.get("time") or [],
                                     hourly.get("wind_speed_10m") or [],
                                     hourly.get("wind_direction_10m") or []):
        viento.setdefault(marca[:10], ([], []))
        viento[marca[:10]][0].append(vel)
        viento[marca[:10]][1].append(direccion)

    salida = {}
    for i, dia in enumerate(dias):
        diario = {}
        for campo in _DIARIAS:
            serie = daily.get(campo) or []
            diario[campo] = serie[i] if i < len(serie) else None
        if any(valor is None for valor in diario.values()):
            continue
        spd, dirs = _paired_hourly(*viento.get(dia, ([], [])))
        if len(spd) < HORAS_MINIMAS_DE_VIENTO:
            continue
        tmax, tmin = diario["temperature_2m_max"], diario["temperature_2m_min"]
        salida[dia] = {
            "date": dia,
            # "archivo" o "pronóstico": viaja hasta la hoja de condiciones.
            "fuente": fuente,
            "t2m_mean": diario["temperature_2m_mean"],
            "t2m_max": tmax,
            "t2m_range": tmax - tmin,
            "RH_min": diario["relative_humidity_2m_min"],
            "RH_max": diario["relative_humidity_2m_max"],
            "wind_speed_mean": float(np.mean(spd)),
            "wind_speed_max": float(np.max(spd)),
            "wind_direction_mean": _circular_mean_deg(dirs),
            "wind_direction_at_max_speed": float(dirs[int(np.argmax(spd))]),
            # Open-Meteo devuelve hPa. El datacubo también: ver
            # surface_pressure_mean en src/features.py (mediana medida
            # 947.4 hPa). Ya coinciden en unidades -- NO multiplicar por
            # 100 aquí, eso convertiría hPa en Pa y desalinearía el canal
            # respecto a lo que el entrenamiento vio. [F-07, Amendment 2]
            "surface_pressure_mean": diario["surface_pressure_mean"],
            "total_precipitation_mean": diario["precipitation_sum"],
        }
    return salida


async def fetch_climate_window(lat: float, lon: float, end_date: str, n_days: int = 7,
                               hoy: datetime.date | None = None) -> list[dict]:
    """La meteo de los `n_days` dias que acaban en `end_date`, uno por dia.

    Primero el archivo (reanalisis). Los dias que el archivo no tenga enteros
    se piden al endpoint de pronostico, y cada registro dice de cual de los
    dos sale. Si despues de eso falta algo, se lanza `MeteoIncompleta`: aqui
    no se rellena nada con un valor supuesto.

    Medido el 20-11-2026 a las 18:30 sobre (40,0 N, 4,0 O): el archivo
    devolvia los 13 dias pedidos completos, hasta el propio dia 20 incluido,
    y rechaza con HTTP 400 un `end_date` posterior a hoy. O sea que el
    respaldo de pronostico casi nunca hara falta, pero cuando haga falta el
    fallo del archivo es silencioso (HTTP 200 con null), y por eso se mira.
    """
    hoy = hoy or datetime.date.today()
    fin = datetime.date.fromisoformat(end_date)
    inicio = fin - datetime.timedelta(days=n_days - 1)
    dias = [(inicio + datetime.timedelta(days=i)).isoformat() for i in range(n_days)]

    por_dia = {}
    if inicio <= hoy:
        datos = await _pedir_open_meteo(URL_ARCHIVO, lat, lon, inicio, min(fin, hoy))
        por_dia.update(_registros_completos(datos, "archivo"))

    faltan = [d for d in dias if d not in por_dia]
    limite = hoy - datetime.timedelta(days=DIAS_ATRAS_PRONOSTICO)
    if faltan and datetime.date.fromisoformat(faltan[0]) >= limite:
        datos = await _pedir_open_meteo(
            URL_PRONOSTICO, lat, lon,
            datetime.date.fromisoformat(faltan[0]), datetime.date.fromisoformat(faltan[-1]))
        for dia, registro in _registros_completos(datos, "pronóstico").items():
            por_dia.setdefault(dia, registro)

    faltan = [d for d in dias if d not in por_dia]
    if faltan:
        legibles = ", ".join(datetime.date.fromisoformat(d).strftime("%d/%m/%Y") for d in faltan)
        raise MeteoIncompleta(
            f"Open-Meteo no tiene la meteorología completa del {legibles}. "
            "No se rellena con un valor supuesto: sin esos días no hay predicción."
        )
    return [por_dia[d] for d in dias]

def compute_fwi_window(climate_window: list[dict]) -> float:
    p_ffmc, p_dmc, p_dc = 85.0, 6.0, 15.0
    fwi_val = 0.0
    for day in climate_window:
        d = datetime.date.fromisoformat(day["date"])
        res = compute_fwi(temp=day["t2m_mean"], rh=day["RH_min"], wind_kmh=day["wind_speed_mean"]*3.6, rain=day["total_precipitation_mean"],
                            month=d.month, prev_ffmc=p_ffmc, prev_dmc=p_dmc, prev_dc=p_dc)
        p_ffmc, p_dmc, p_dc = res["FFMC"], res["DMC"], res["DC"]
        fwi_val = res["FWI"]
    return fwi_val

# --- TENSOR BUILDING: IGNITION (sobre el registro, src.features) ---

# Variables de IGNITION_FEATURES que llegan de la climatología en tiempo
# real (Open-Meteo / fetch_climate_window), no del datacubo. El resto de
# variables DYNAMIC sí viven en el datacubo (NDVI, SWI, FWI, LST,
# is_holiday) y se leen de ahí, igual que en entrenamiento.
_CLIMATE_DYNAMIC_VARS = frozenset({
    "t2m_mean", "t2m_max", "t2m_range",
    "RH_min", "RH_max",
    "wind_speed_mean", "wind_speed_max",
    "wind_direction_mean", "wind_direction_at_max_speed",
    "surface_pressure_mean", "total_precipitation_mean",
})


def _calendar_block(var: str, date, n_frames: int) -> np.ndarray:
    """Serie `(n_frames,)`: un valor de calendario por día, uno por frame.

    El frame `n_frames - 1` es `date`; el frame 0 es `date - (n_frames-1)`
    días; los de en medio son los días intermedios. El entrenamiento calcula
    el calendario día a día dentro de la ventana temporal
    (`data_ignition_improved.py`, `_precompute_virtual_vars` +
    `__getitem__`), no solo desde el día objetivo -- calcular un único valor
    desde `date` y replicarlo en los tres frames aplana `is_weekend` a
    `[0, 0, 0]` para cualquier ventana que cruce un fin de semana, aunque
    entrenamiento viera `[1, 1, 0]`. Es la misma clase de divergencia que
    F-07 documenta, reintroducida por el propio arreglo de F-07. [R35]
    """
    d0 = datetime.date.fromisoformat(date) if isinstance(date, str) else date
    two_pi = 2.0 * np.pi
    values = np.empty(n_frames, dtype=np.float32)
    for t in range(n_frames):
        d = d0 - datetime.timedelta(days=(n_frames - 1 - t))
        if var == "is_weekend":
            values[t] = 1.0 if d.weekday() >= 5 else 0.0
        elif var == "day_of_year_sin":
            values[t] = np.sin(two_pi * d.timetuple().tm_yday / 365.25)
        elif var == "day_of_year_cos":
            values[t] = np.cos(two_pi * d.timetuple().tm_yday / 365.25)
        else:
            raise KeyError(f"variable de calendario desconocida: {var}")
    return values


@dataclass(frozen=True)
class BloqueDinamico:
    """Lo que una fuente devuelve para una variable dinamica que no es meteo.

    `fechas` y `fuentes` van por frame porque en la ruta en vivo cada dia de
    la ventana busca su propio "ultimo dato en o antes", y dos frames pueden
    salir de ficheros distintos.
    """
    valores: np.ndarray   # (T, H, W), unidades CRUDAS
    fechas: list          # ISO, la fecha del dato usado en cada frame
    fuentes: list         # de donde sale cada frame ("IberFire", "CLMS", "CEMS")
    # Solo el ultimo frame, y solo si la fuente rellena huecos: `(dias, fuentes)`
    # de `recorte.leer_con_origen`, de que dia y fuente salio cada celda.
    origen_ultimo: tuple | None = None


class FuenteCubo:
    """La ruta de siempre: estaticas y dinamicas salen de IberFire.nc.

    El codigo de `dinamica` es el que vivia en `_read_feature_block`, sin
    tocar: `tests/test_data_fetcher.py` fija con un sha256 que el tensor de
    esta ruta es identico al de antes de introducir las fuentes.
    """
    ruta = "cubo"

    def __init__(self, ds, ultimo_dia: str):
        target_dt = np.datetime64(ultimo_dia)
        if target_dt > ds.time.values[-1]:
            raise ValueError(
                f"La fecha {ultimo_dia} está fuera del datacubo (último día: "
                f"{str(ds.time.values[-1])[:10]}). Antes se remapeaba en silencio al "
                "mismo día de 2021, lo que servía predicciones con topografía y NDVI "
                "de otro año sin avisar. [F-07]"
            )
        self.rejilla = ds
        self._t_idx = int(np.abs(ds.time.values - target_dt).argmin())

    def dinamica(self, var, T, y_s, y_e, x_s, x_e, retardo: int = 0) -> BloqueDinamico:
        """Los T dias que acaban `retardo` dias antes del ultimo de la ventana.

        Con `retardo` 0, la ventana de siempre. NDVI y LAI de los modelos
        nuevos llevan 20: el cubo asigna cada compuesto decenal a dias
        anteriores a sus imagenes, y leido sin retardo el modelo veia el futuro.
        Antes del principio del cubo se repite el primer dia, como al entrenar.
        """
        ds, t_idx = self.rejilla, self._t_idx
        H, W = y_e - y_s, x_e - x_s
        if var not in ds.data_vars:
            raise KeyError(f"{var} (DYNAMIC) no está en el datacubo")
        if "time" not in ds[var].dims:
            spatial = ds[var].isel(y=slice(y_s, y_e), x=slice(x_s, x_e)).values
            valores = np.broadcast_to(spatial, (T, H, W)).astype(np.float32).copy()
            return BloqueDinamico(valores, [None] * T, [recorte.FUENTE_CUBO] * T)

        t_fin = t_idx - retardo
        indices = [max(0, t_fin - (T - 1) + t) for t in range(T)]
        # Una sola lectura contigua del tramo; los dias repetidos (antes del
        # principio del cubo) se sacan de ella.
        tramo = ds[var].isel(
            time=slice(indices[0], indices[-1] + 1), y=slice(y_s, y_e), x=slice(x_s, x_e)
        ).values.astype(np.float32)
        slice_dc = tramo[[i - indices[0] for i in indices]]
        fechas = [str(ds.time.values[i])[:10] for i in indices]
        return BloqueDinamico(slice_dc, fechas, [recorte.FUENTE_CUBO] * T)


# El FWI cambia de un dia a otro: pasado este plazo, el ultimo dato no dice nada
# del dia que se consulta. CEMS dejo de publicarlo en noviembre de 2026. Son los
# mismos diez dias que la ingesta admite al rellenar huecos de satelite.
MAXIMO_DIAS_FWI = 10


class FuenteEnVivo:
    """Dias posteriores al cubo. No toca el disco externo.

    Las estaticas salen de `data/datacube_static.nc`: son una foto fija sin
    eje temporal (CLC 2018, poblacion 2020, relieve), asi que el modelo las
    vio identicas en 2008 y en 2024.

    Las cinco de satelite y el FWI salen del recorte diario: para cada dia de
    la ventana, el ultimo dato EN O ANTES de ese dia, nunca uno posterior
    (decision U2 del diseno). Si no hay nada mas nuevo, ese ultimo dato es la
    copia del ultimo dia del cubo, y la procedencia lo dice.

    El FWI puede faltar. Si no hay ninguno, o el ultimo tiene mas de
    `MAXIMO_DIAS_FWI`, ese dia va como hueco: el modelo recibe la media del
    canal, igual que un hueco del entrenamiento, y la hoja dice «sin dato».
    Medido en test (scripts/exploracion/ignicion_sin_fwi.py): XGBoost pasa de
    0,744 a 0,738 de AUPRC y la LSTM no cambia.

    `is_holiday` no se puede leer de ningun sitio despues de 2024: se calcula
    con la misma funcion con la que la ingesta reproduce el canal del cubo.
    """
    ruta = "en vivo"

    def __init__(self, estaticas, almacen, ultimo_dia: str):
        self.rejilla = estaticas
        self._almacen = Path(almacen)
        self._ultimo = datetime.date.fromisoformat(ultimo_dia)

    def dinamica(self, var, T, y_s, y_e, x_s, x_e, retardo: int = 0) -> BloqueDinamico:
        # Con retardo, cada dia de la ventana busca su dato `retardo` dias antes.
        dias = [self._ultimo - datetime.timedelta(days=T - 1 - t + retardo) for t in range(T)]

        if var == "is_holiday":
            from src.ingesta.calendario import construir_is_holiday

            comunidades = self.rejilla["AutonomousCommunities"].isel(
                y=slice(y_s, y_e), x=slice(x_s, x_e)).values
            festivo = construir_is_holiday(dias, comunidades).astype(np.float32)
            return BloqueDinamico(festivo, [d.isoformat() for d in dias], ["calendario"] * T)

        valores = np.empty((T, y_e - y_s, x_e - x_s), dtype=np.float32)
        fechas, fuentes, origen = [], [], None
        for t, dia in enumerate(dias):
            leido = recorte.leer_con_origen(self._almacen, var, dia, y_s, y_e, x_s, x_e)
            if var == "FWI" and (leido is None or (dia - leido[1]).days > MAXIMO_DIAS_FWI):
                valores[t] = np.nan
                fechas.append(leido[1].isoformat() if leido else None)
                fuentes.append(leido[2] if leido else "CEMS")
                origen = None
                continue
            if leido is None:
                raise RuntimeError(
                    f"No hay ningún dato de {var} en o antes del "
                    f"{dia.strftime('%d/%m/%Y')} en {self._almacen}. Se rellena "
                    "con scripts/copia_local_api.py (una vez, con el disco "
                    "externo conectado), que copia los últimos días del cubo."
                )
            valores[t], fecha, fuente, origen = leido
            fechas.append(fecha.isoformat())
            fuentes.append(fuente)
        return BloqueDinamico(valores, fechas, fuentes, origen)


def situar(rejilla, lat: float, lon: float) -> tuple[int, int, float, float]:
    """(fil, col, x_3035, y_3035) del punto sobre la rejilla del cubo.

    La celda sale de `src.grid.celda_desde_xy`, que NO recorta al dominio: un
    punto dentro del recuadro que valida la API pero fuera de la rejilla (el
    mar al sur de 35,46 N, por ejemplo) daria un indice negativo o mayor que
    el tamanyo, y de ahi un parche de alto negativo que revienta lejos de la
    causa. Se para aqui, con un mensaje que el usuario entiende.
    """
    from src.grid import celda_desde_xy

    x_3035, y_3035 = __transformer_to_3035.transform(lon, lat)
    fil, col = celda_desde_xy(rejilla, x_3035, y_3035)
    if not (0 <= fil < rejilla.sizes["y"] and 0 <= col < rejilla.sizes["x"]):
        raise ValueError(
            "El punto cae fuera de la rejilla del datacubo, que cubre la "
            "Península y Baleares."
        )
    return fil, col, float(x_3035), float(y_3035)


@_en_turno
def en_espanya(rejilla, fil: int, col: int) -> bool:
    """True si la celda es de España segun `is_spain`, la mascara del cubo.

    Es la misma mascara con la que se muestrearon los positivos y los
    negativos del entrenamiento: fuera de ella el modelo no vio nada.
    """
    return bool(float(rejilla["is_spain"].isel(y=fil, x=col).values) > 0.5)


def fuente_para(ultimo_dia: datetime.date):
    """La fuente del tensor para una ventana que acaba en `ultimo_dia`.

    Si la ventana acaba dentro del cubo, todo sale del cubo, como siempre. Si
    acaba despues, la ruta en vivo.
    """
    if ultimo_dia <= ultimo_dia_cubo():
        return FuenteCubo(get_datacube(), ultimo_dia.isoformat())
    return FuenteEnVivo(get_estaticas(), recorte.directorio_por_defecto(),
                        ultimo_dia.isoformat())


def _procedencia_de_la_celda(bloque: BloqueDinamico, py: int, px: int) -> BloqueDinamico:
    """El bloque, con fecha y fuente del ultimo frame cambiadas por las del dato
    que de verdad hay en la celda consultada.

    Una celda que el item no traia y se relleno con un dia anterior se lee de
    ese dia: declarar la fecha del item la haria parecer mas reciente de lo que
    es. Si tras retroceder hasta el tope sigue sin dato, se deja la del item (el
    valor sale `null`, no hay otra fecha que decir).
    """
    if bloque.origen_ultimo is None:
        return bloque
    dias, fuentes = bloque.origen_ultimo
    ordinal = int(dias[py, px])
    if ordinal == 0:
        return bloque
    fecha = datetime.date.fromordinal(ordinal).isoformat()
    return dataclasses.replace(
        bloque,
        fechas=[*bloque.fechas[:-1], fecha],
        fuentes=[*bloque.fuentes[:-1], fuentes[ordinal]],
    )


def _read_feature_block(fuente, var, feat, y_s, y_e, x_s, x_e, last_3, date, T,
                        clc: str = CLC_ACTUAL,
                        retardo_vegetacion: int = RETARDO_VEGETACION):
    """Bloque `(T, H, W)` en unidades CRUDAS (antes de `apply_transform`).

    Devuelve `(bloque, procedencia)`; `procedencia` es un `BloqueDinamico`
    para las variables que lee la fuente y `None` para el resto.

    El origen depende de `feat.kind`:
      - STATIC: de la rejilla de la fuente, replicada en T.
      - DYNAMIC: si `var` viene de Open-Meteo (`_CLIMATE_DYNAMIC_VARS`), de
        `last_3` (los 3 últimos días de climatología real); si no, de
        `fuente.dinamica` -- en la ruta del cubo, la ventana de T días que
        termina en `date`, igual que hace el entrenamiento en
        data_ignition_improved.py.
      - CALENDAR: un valor por frame vía `_calendar_block`, no uno solo
        replicado (ver su docstring).
    """
    H, W = y_e - y_s, x_e - x_s
    ds = fuente.rejilla

    if feat.kind is Kind.STATIC:
        # El canal conserva su nombre (CLC_2018_*), pero un modelo entrenado con
        # `clc="por_anyo"` lee el ultimo CORINE anterior a los fuegos del anyo:
        # el de 2018 ya traia quemados los de 2015-2017. El anyo es el del
        # ultimo dia de la ventana, no el del dia que se predice.
        origen = variable_clc(var, int(str(date)[:4]), clc)
        if origen not in ds.data_vars:
            raise KeyError(f"{origen} (STATIC) no está en el datacubo")
        spatial = ds[origen].isel(y=slice(y_s, y_e), x=slice(x_s, x_e)).values
        return np.broadcast_to(spatial, (T, H, W)).astype(np.float32).copy(), None

    if feat.kind is Kind.CALENDAR:
        values = _calendar_block(var, date, T)
        return np.broadcast_to(values[:, None, None], (T, H, W)).astype(np.float32).copy(), None

    # DYNAMIC
    if var in _CLIMATE_DYNAMIC_VARS:
        block = np.empty((T, H, W), dtype=np.float32)
        for t in range(T):
            value = last_3[t][var]
            if var == "t2m_range":
                # El registro declara t2m_range con Transform.OFFSET_K
                # porque el valor CRUDO del datacubo llega desplazado
                # -273.15 (una resta K-C mal hecha, ver src/features.py).
                # apply_transform espera ese mismo desplazamiento sin
                # importar la fuente, así que replicamos aquí el
                # desplazamiento aunque el valor de Open-Meteo
                # (t2m_max - t2m_min) ya sea físicamente correcto -- si no,
                # apply_transform le sumaría 273.15 de más.
                value = value - 273.15
            block[t] = value
        return block, None

    retardo = retardo_dias(var, retardo_vegetacion)
    bloque = (fuente.dinamica(var, T, y_s, y_e, x_s, x_e, retardo=retardo) if retardo
              else fuente.dinamica(var, T, y_s, y_e, x_s, x_e))
    return bloque.valores, bloque


# La hoja de condiciones: que se ensenya, en que unidad y de donde sale.
# (clave, etiqueta, unidad, decimales, grupo, origen, variable, factor, suma)
# `valor = crudo * factor + suma`. El viento llega en m/s y se lee en km/h; el
# bosque es una fraccion y se lee en %; LST llega en kelvin y se lee en grados.
_HOJA = (
    ("temperatura", "temperatura", "°C", 1, "meteorología", "clima", "t2m_mean", 1.0, 0.0),
    ("humedad", "humedad mín.", "%", 1, "meteorología", "clima", "RH_min", 1.0, 0.0),
    ("viento", "viento", "km/h", 1, "meteorología", "clima", "wind_speed_mean", 3.6, 0.0),
    ("direccion", "dirección", "°", 0, "meteorología", "clima", "wind_direction_mean", 1.0, 0.0),
    ("precipitacion", "precipitación", "mm", 1, "meteorología", "clima", "total_precipitation_mean", 1.0, 0.0),
    ("elevacion", "elevación", "m", 0, "terreno", "estatica", "elevation_mean", 1.0, 0.0),
    ("bosque", "bosque", "%", 1, "terreno", "estatica", "CLC_2018_forest_proportion", 100.0, 0.0),
    ("fwi", "FWI", "", 1, "satélite e índices", "dinamica", "FWI", 1.0, 0.0),
    ("ndvi", "NDVI", "", 2, "satélite e índices", "dinamica", "NDVI", 1.0, 0.0),
    ("lai", "LAI", "m²/m²", 2, "satélite e índices", "dinamica", "LAI", 1.0, 0.0),
    ("swi_001", "SWI 1 d", "%", 1, "satélite e índices", "dinamica", "SWI_001", 1.0, 0.0),
    ("swi_020", "SWI 20 d", "%", 1, "satélite e índices", "dinamica", "SWI_020", 1.0, 0.0),
    ("lst", "LST", "°C", 1, "satélite e índices", "dinamica", "LST", 1.0, -273.15),
)

FUENTE_CUBO = recorte.FUENTE_CUBO


def _variables_de_la_hoja(clima: dict, crudo: dict, bloques: dict,
                          ultimo_dia: str, en_vivo: bool,
                          retardo_vegetacion: int = 0) -> list[dict]:
    """Las lecturas del collar, cada una con de donde sale y de que fecha es.

    `crudo[var]` es el valor de la celda consultada en el ultimo frame, en
    las unidades del cubo y ANTES de transformar; `bloques[var]` trae la
    fecha y la fuente de cada variable dinamica que no es meteo.

    Un hueco se manda como `None`, no como cero: NaN no es JSON, y un cero
    seria un dato inventado. Lo mismo para un valor de relleno de sensor
    fuera del rango fisico (`clip_fill`): el modelo lo ve recortado al borde
    del rango, pero ensenyarlo como lectura seria presentar el relleno como
    medida.
    """
    fin = datetime.date.fromisoformat(ultimo_dia)
    salida = []
    for clave, etiqueta, unidad, decimales, grupo, origen, var, factor, suma in _HOJA:
        fila = {"clave": clave, "etiqueta": etiqueta, "unidad": unidad,
                "decimales": decimales, "grupo": grupo, "respaldo": False,
                "retardo_dias": 0}
        if origen == "clima":
            valor = clima[var]
            fila.update(fuente="Open-Meteo · " + clima["fuente"], fecha_dato=clima["date"],
                        antiguedad_dias=(fin - datetime.date.fromisoformat(clima["date"])).days)
        elif origen == "estatica":
            valor = crudo[var]
            fila.update(fuente=FUENTE_CUBO, fecha_dato=None, antiguedad_dias=None)
        else:
            valor = crudo[var]
            feat = REGISTRY[var]
            if feat.clip_fill and not (feat.vmin <= valor <= feat.vmax):
                valor = float("nan")
            bloque = bloques[var]
            fecha, fuente = bloque.fechas[-1], bloque.fuentes[-1]
            # Una lectura con retardo es del dia que tiene que ser, no un dato
            # atrasado: su antigüedad se cuenta desde ese dia, y el retardo se
            # dice aparte.
            retardo = retardo_dias(var, retardo_vegetacion)
            esperado = fin - datetime.timedelta(days=retardo)
            fila.update(fuente=fuente, fecha_dato=fecha, retardo_dias=retardo,
                        antiguedad_dias=(None if fecha is None else
                                         (esperado - datetime.date.fromisoformat(fecha)).days),
                        respaldo=en_vivo and fuente == FUENTE_CUBO)
        valor = float(valor)
        fila["valor"] = None if np.isnan(valor) else valor * factor + suma
        salida.append(fila)
    return salida


def _ruta_de_estadisticas() -> Path:
    """De donde se leen las estadisticas: el disco externo si esta, la copia si no.

    El original (el que usa el entrenamiento) manda mientras se pueda leer.
    La copia de `local_dir()` existe para que la API funcione sin el disco
    externo, y por eso mismo puede quedarse vieja: si alguien recalcula las
    estadisticas y no repite la copia, la API normalizaria con unas cifras y
    el entrenamiento con otras. Cuando estan las dos se comparan, y si
    difieren se para nombrando las dos rutas.
    """
    if IGNITION_STATS_PATH is not None:
        return Path(IGNITION_STATS_PATH)

    copia = local_dir() / NOMBRE_DE_ESTADISTICAS
    try:
        original = processed_dir() / NOMBRE_DE_ESTADISTICAS
    except RuntimeError:
        return copia          # el volumen de IBERFIRE_PROCESSED_DIR no esta montado
    if not original.exists():
        return copia
    if copia.exists() and copia.read_bytes() != original.read_bytes():
        raise RuntimeError(
            f"Las estadísticas de normalización de {original} y su copia local "
            f"{copia} no coinciden. Una de las dos está vieja. Repite la copia "
            "con scripts/copia_local_api.py, o bórrala si ya no hace falta."
        )
    return original


def _load_ignition_stats() -> dict:
    """Las mismas estadísticas que usó el entrenamiento. Si faltan, es un error."""
    global __ignition_stats_cache
    if __ignition_stats_cache is not None:
        return __ignition_stats_cache
    ruta = _ruta_de_estadisticas()
    if not ruta.exists():
        raise RuntimeError(
            f"No están las estadísticas de normalización en {ruta}. "
            "Sin ellas el modelo recibe valores crudos (elevación ~1000, presión "
            "~1013) y satura a p≈0,99 para cualquier punto. [F-07] "
            "Genera con: python scripts/compute_ignition_stats.py --end-year 2020. "
            "Si existen pero están en el disco externo y no está conectado, hay "
            "que copiarlas antes con scripts/copia_local_api.py."
        )
    with open(ruta) as fh:
        __ignition_stats_cache = json.load(fh)
    return __ignition_stats_cache


@_en_turno
def ventana_normalizada(fuente, cy: int, cx: int, media: int, date: str,
                        last_3: list[dict], T: int, relleno=RELLENO_ACTUAL,
                        clc: str = CLC_ACTUAL,
                        retardo_vegetacion: int = RETARDO_VEGETACION,
                        ) -> tuple[np.ndarray, dict, dict]:
    """La ventana `(T, C, 2*media, 2*media)` centrada en `(cy, cx)`, ya
    rellenada y normalizada: filas `[cy-media, cy+media)`.

    Es lo que `get_ignition_tensor` hacia dentro, sacado para que el parche de
    la consulta de celda (`media=32`) y el bloque del cuadrado de alrededor
    (`media=32+radio`) salgan del MISMO codigo. Cada paso (transformacion,
    relleno, normalizacion) es por pixel, asi que una vista de 64 x 64 del
    bloque grande es identica al parche que se habria construido para su
    centro. Devuelve tambien el valor crudo y la procedencia de la celda
    `(cy, cx)`, que es lo que ensenya la hoja de condiciones.
    """
    ds = fuente.rejilla
    half = media; y_s = max(0, cy-half); y_e = min(ds.sizes['y'], cy+half); x_s = max(0, cx-half); x_e = min(ds.sizes['x'], cx+half)

    n_ch = N_IGNITION_CHANNELS
    H, W = y_e - y_s, x_e - x_s
    # Ventana centrada en el pixel pedido, como en el entrenamiento
    # (IgnitionDataset.__getitem__): lo que cae fuera del cubo es NaN y lo
    # rellena nan_fill_values; el calendario se difunde al parche entero.
    # Antes el recorte se centraba en el parche ("dy = (64-H)//2") y se rellenaba
    # con 0 crudo: en el borde, el pixel pedido no quedaba en (32,32). [A1]
    oy, ox = y_s - (cy - half), x_s - (cx - half)
    raw = np.full((T, n_ch, 2 * half, 2 * half), np.nan, dtype=np.float32)

    # Valor crudo de la celda consultada en el ultimo frame, y procedencia de
    # las dinamicas: lo que ensenya la hoja de condiciones. Se toma del MISMO
    # bloque que entra al tensor, asi que la lectura y lo que ve el modelo no
    # pueden ser de celdas distintas. `py, px` indexan el bloque leido (H x W),
    # no el parche de 64 x 64.
    py, px = cy - y_s, cx - x_s
    crudo_centro, bloques = {}, {}

    c = 0
    for var in IGNITION_FEATURES:
        feat = REGISTRY[var]
        block, procedencia = _read_feature_block(fuente, var, feat, y_s, y_e, x_s, x_e, last_3, date, T,
                                                 clc=clc, retardo_vegetacion=retardo_vegetacion)
        crudo_centro[var] = float(block[T - 1, py, px])
        if procedencia is not None:
            bloques[var] = _procedencia_de_la_celda(procedencia, py, px)
        transformed = apply_transform(var, block)
        planos = transformed if feat.transform is Transform.CIRCULAR_DEG else (transformed,)
        for plano in planos:
            if feat.kind is Kind.CALENDAR:
                raw[:, c] = plano[:, :1, :1]
            else:
                raw[:, c, oy:oy + H, ox:ox + W] = plano
            c += 1

    assert c == n_ch, f"se escribieron {c} canales, se esperaban {n_ch}"

    # Limpiar NaNs en unidades crudas, ANTES de normalizar -- igual que hace el
    # entrenamiento (`IgnitionDataset.__getitem__`, "Limpiar NaNs en la entrada").
    # Variables con huecos de sensor reales (NDVI bajo nubes, por ejemplo) traen
    # NaN de verdad, no solo valores de relleno fuera de rango (eso ya lo cubre
    # `clip_fill`). Limpiar DESPUÉS de normalizar --como hacía antes esta
    # función-- convierte ese hueco en 0.0 en unidades NORMALIZADAS (z-score),
    # mientras que el entrenamiento lo deja en 0.0 en unidades CRUDAS (que tras
    # normalizar es (0-media)/std, un valor distinto de cero). Detectado por el
    # test de paridad entrenamiento/producción: en el parche de prueba, NDVI
    # trae 123 NaN de 12288 valores y esa diferencia de orden bastaba para que
    # la media del canal difiriera en 2.5 sigma en el peor pixel. [F-07]
    # Relleno POR CANAL, no un 0.0 uniforme: los canales marcados nan_neutral
    # (LAI) reciben su media, que tras normalizar vale exactamente 0. El
    # entrenamiento usa el mismo vector desde el mismo registro. [R56]
    # Las estadisticas primero: si faltan, es lo que hay que decir, antes de
    # ir a por el modelo.
    stats = _load_ignition_stats()
    politica = relleno() if callable(relleno) else relleno
    _fill = np.array(nan_fill_values(IGNITION_CHANNELS, stats, politica),
                     dtype=np.float32).reshape(1, -1, 1, 1)
    raw = np.where(np.isnan(raw), _fill, raw)

    # Normalización con las mismas estadísticas que usó el entrenamiento.
    means = np.array([stats[n]["mean"] for n in IGNITION_CHANNELS], dtype=np.float32)
    stds = np.array([stats[n]["std"] for n in IGNITION_CHANNELS], dtype=np.float32)
    raw = (raw - means.reshape(1, -1, 1, 1)) / stds.reshape(1, -1, 1, 1)

    if np.isnan(raw).any():
        canales_con_nan = sorted({IGNITION_CHANNELS[c]
                                  for c in np.unique(np.where(np.isnan(raw))[1])})
        raise ValueError(
            f"Quedan NaN tras el relleno por canal en: {canales_con_nan}. "
            f"Antes esto se tapaba forzando a 0.0 el tensor ya normalizado, "
            f"lo que convierte el hueco en la media del canal sin avisar. "
            f"Revisa nan_fill_values y las estadisticas."
        )

    return raw, crudo_centro, bloques


async def get_ignition_tensor(lat: float, lon: float, date: str,
                              fuente=None,
                              relleno=RELLENO_ACTUAL,
                              clc: str = CLC_ACTUAL,
                              retardo_vegetacion: int = RETARDO_VEGETACION,
                              ) -> tuple[np.ndarray, dict]:
    """Tensor de ignicion y metadatos de la consulta.

    `date` es el ULTIMO DIA DE LA VENTANA de entrada, no el dia para el que
    se predice: el modelo predice el dia siguiente (`t_target = t + 1` en
    data_ignition_improved.py). El desplazamiento entre la fecha que elige el
    usuario y esta lo hace `src/api/consulta.py`, en el borde de la API.

    `fuente` decide de donde salen estaticas y dinamicas. Sin ella, la ruta
    del cubo de siempre.

    `relleno` es la politica con la que se rellenaron los huecos al entrenar
    el modelo que se va a servir ("media" o "cero"). La declara su checkpoint,
    y quien sirve la pasa: un modelo entrenado con huecos a 0 crudo no puede
    recibirlos a la media. Admite el valor o una funcion que lo devuelva
    (`src.api.inference.relleno_del_modelo`), que se llama al rellenar.

    `clc` y `retardo_vegetacion` son lo mismo para las dos correcciones del
    03-12-2026: que CORINE se lee ("por_anyo" o "2018") y con cuantos dias de
    retardo se leen NDVI y LAI. Tambien los declara el checkpoint
    (`src.api.inference.contrato_del_modelo`). Por defecto, como el
    entrenamiento de hoy.
    """
    if fuente is None:
        fuente = FuenteCubo(get_datacube(), date)
    ds = fuente.rejilla
    # `situar` para si el punto cae fuera de la rejilla: `celda_desde_xy` no
    # recorta al dominio y de ahi salia un parche inventado. [G6]
    cy, cx, x_3035, y_3035 = situar(ds, lat, lon)

    # Solo los T dias que entran al tensor. Antes se pedian 7 para calcular un
    # FWI propio que ya no se ensenya (el de la hoja es el que ve el modelo):
    # pedir de mas hacia fallar la consulta por un hueco en un dia que el
    # tensor ni usa.
    T = 3
    climate_window = await fetch_climate_window(lat, lon, date, T)
    today = climate_window[-1]

    raw, crudo_centro, bloques = ventana_normalizada(
        fuente, cy, cx, 32, date, climate_window[-T:], T,
        relleno=relleno, clc=clc, retardo_vegetacion=retardo_vegetacion)

    cell_bounds = _bordes_celda(ds, x_3035, y_3035)

    return raw[np.newaxis, ...], {
        "x_3035": float(x_3035),
        "y_3035": float(y_3035),
        "variables": _variables_de_la_hoja(
            today, crudo_centro, bloques, date, en_vivo=fuente.ruta != "cubo",
            retardo_vegetacion=retardo_vegetacion),
        "celda": {"fil": cy, "col": cx, "bordes": cell_bounds},
        "ruta": fuente.ruta,
        "ultimo_dia": date,
    }


# --- EL CUADRADO ALREDEDOR DEL PUNTO ---
# Spec: docs/superpowers/specs/2026-12-03-riesgo-alrededor-design.md

# 11 x 11 celdas: el punto y 5 a cada lado. Erick eligio 11 km frente a 15 por
# tiempo de respuesta en CPU.
RADIO_ALREDEDOR = 5


@_en_turno
def _es_espanya_alrededor(rejilla, cy: int, cx: int, radio: int) -> np.ndarray:
    """Mascara `(2r+1, 2r+1)`: True donde la celda es de España (`is_spain`).

    Lo que cae fuera de la rejilla es False: no hay celda que evaluar. Un
    NaN en `is_spain` tambien (`NaN > 0.5` es False), como en `en_espanya`.
    """
    lado = 2 * radio + 1
    mascara = np.zeros((lado, lado), dtype=bool)
    n_y, n_x = rejilla.sizes["y"], rejilla.sizes["x"]
    y0, y1 = max(0, cy - radio), min(n_y, cy + radio + 1)
    x0, x1 = max(0, cx - radio), min(n_x, cx + radio + 1)
    if y0 < y1 and x0 < x1:
        valores = rejilla["is_spain"].isel(y=slice(y0, y1), x=slice(x0, x1)).values
        mascara[y0 - (cy - radio):y1 - (cy - radio),
                x0 - (cx - radio):x1 - (cx - radio)] = valores > 0.5
    return mascara


async def get_ignition_bloque(lat: float, lon: float, date: str,
                              fuente=None,
                              radio: int = RADIO_ALREDEDOR,
                              relleno=RELLENO_ACTUAL,
                              clc: str = CLC_ACTUAL,
                              retardo_vegetacion: int = RETARDO_VEGETACION,
                              ) -> tuple[np.ndarray, dict]:
    """El bloque `(T, C, 64+2r, 64+2r)` del que salen los parches del cuadrado.

    Una sola peticion a Open-Meteo, la del punto, difundida a todo el bloque
    como ya se difunde a los 64 x 64 del parche de la consulta de celda. La
    lectura va en un hilo aparte: con el disco externo tarda, y la API tiene
    que seguir atendiendo mientras tanto.

    `date` es el ultimo dia de la ventana, como en `get_ignition_tensor`.
    """
    import asyncio

    if fuente is None:
        fuente = FuenteCubo(get_datacube(), date)
    ds = fuente.rejilla
    cy, cx, _, _ = situar(ds, lat, lon)

    T = 3
    climate_window = await fetch_climate_window(lat, lon, date, T)
    bucle = asyncio.get_running_loop()
    bloque, _, _ = await bucle.run_in_executor(
        None, lambda: ventana_normalizada(
            fuente, cy, cx, 32 + radio, date, climate_window[-T:], T,
            relleno=relleno, clc=clc, retardo_vegetacion=retardo_vegetacion))

    return bloque, {
        "centro": {"fil": cy, "col": cx},
        "es_espanya": _es_espanya_alrededor(ds, cy, cx, radio),
        "ruta": fuente.ruta,
        "ultimo_dia": date,
    }


def parche_de(bloque: np.ndarray, radio: int, dfil: int, dcol: int) -> np.ndarray:
    """El parche `(T, C, 64, 64)` de la celda `(dfil, dcol)` respecto al centro.

    Una vista del bloque, sin copia.
    """
    return bloque[:, :, radio + dfil:radio + dfil + 64, radio + dcol:radio + dcol + 64]


# --- TENSOR BUILDING: SPREAD (legado, sin migrar -- ver legacy_spread_config.py) ---

async def get_spread_tensor(lat: float, lon: float, date: str) -> tuple[np.ndarray, dict]:
    from src.grid import celda_desde_xy

    ds = get_datacube(); x_3035, y_3035 = __transformer_to_3035.transform(lon, lat)
    # R21: unico convenio de rejilla (src.grid) tambien aqui -- antes este
    # camino usaba su propio argmin (CENTRO), la misma clase de defecto que
    # el commit de esta tarea cerro en get_ignition_tensor. La ventana de
    # 64x64 servida por este camino legado puede desplazarse hasta 1 celda
    # (1 km) frente a lo que argmin habria servido; ver el report de la
    # tarea para la magnitud medida. Este camino no tiene entrenamiento con
    # el que guardar paridad (ver cabecera de esta seccion) y Task 11 va a
    # medir su validez contra una baseline de persistencia, asi que ese
    # desplazamiento no es el riesgo que protege esta tarea.
    cy, cx = celda_desde_xy(ds, x_3035, y_3035)
    half = 32; y_s = max(0, cy-half); y_e = min(ds.sizes['y'], cy+half); x_s = max(0, cx-half); x_e = min(ds.sizes['x'], cx+half)

    climate_window = await fetch_climate_window(lat, lon, date, 7)
    today = climate_window[-1]
    fwi_val = compute_fwi_window(climate_window)
    last_3_clim = climate_window[-3:]

    T, C, H, W = 3, 12, y_e - y_s, x_e - x_s
    raw = np.zeros((T, C, H, W), dtype=np.float32)

    # Pre-cargar LST para Hydric Stress
    target_dt = np.datetime64(date); t_idx = np.abs(ds.time.values - target_dt).argmin()
    lst_map = ds['LST'].isel(time=t_idx, y=slice(y_s, y_e), x=slice(x_s, x_e)).values if 'LST' in ds.data_vars else np.zeros((H,W))
    if np.nanmean(lst_map) < 270: lst_map = (today['t2m_mean'] + 273.15) + 5.0

    for c, var in enumerate(SPREAD_CHANNELS):
        if var in ['elevation_mean', 'slope_mean', 'dist_to_roads_mean']:
            if var in ds.data_vars: raw[:, c, :H, :W] = ds[var].isel(y=slice(y_s, y_e), x=slice(x_s, x_e)).values
        elif var == 'wind_u':
            for t in range(T):
                ws = last_3_clim[t]['wind_speed_mean']; wd = last_3_clim[t]['wind_direction_mean']
                raw[t, c, :, :] = ws * np.sin(np.deg2rad(wd))
        elif var == 'wind_v':
            for t in range(T):
                ws = last_3_clim[t]['wind_speed_mean']; wd = last_3_clim[t]['wind_direction_mean']
                raw[t, c, :, :] = ws * np.cos(np.deg2rad(wd))
        elif var == 'hydric_stress':
            for t in range(T): raw[t, c, :, :] = np.clip(lst_map - (last_3_clim[t]['t2m_mean'] + 273.15), -20, 20)
        elif var == 'solar_risk':
            for t in range(T): raw[t, c, :, :] = last_3_clim[t]['t2m_max'] * 0.3
        elif var == 'CLC_current_forest_proportion':
            raw[:, c, :H, :W] = ds['CLC_2018_forest_proportion'].isel(y=slice(y_s, y_e), x=slice(x_s, x_e)).values / 100.0
        elif var == 'CLC_current_scrub_proportion':
            raw[:, c, :H, :W] = ds['CLC_2018_scrub_proportion'].isel(y=slice(y_s, y_e), x=slice(x_s, x_e)).values / 100.0
        elif var == 'FWI':
            raw[:, c, :, :] = fwi_val
        elif var == 'NDVI':
            raw[:, c, :H, :W] = ds['NDVI'].isel(time=t_idx, y=slice(y_s, y_e), x=slice(x_s, x_e)).values if 'time' in ds['NDVI'].dims else ds['NDVI'].isel(y=slice(y_s, y_e), x=slice(x_s, x_e)).values
        elif var == 'fire_state':
            # 5x5 center fire signal
            cy_c, cx_c = H // 2, W // 2
            raw[:, c, max(0, cy_c-2):min(H, cy_c+3), max(0, cx_c-2):min(W, cx_c+3)] = 1.0

    # Padding a 64x64
    if H < 64 or W < 64:
        padded = np.zeros((3, 12, 64, 64), dtype=np.float32)
        dy, dx = (64 - H) // 2, (64 - W) // 2
        padded[:, :, dy:dy+H, dx:dx+W] = raw
        raw = padded

    # Normalización Específica Spread (Hardcoded Stats from training)
    m_v = np.zeros(12, dtype=np.float32); s_v = np.ones(12, dtype=np.float32)
    for c, var in enumerate(SPREAD_CHANNELS):
        if var in SPREAD_STATS: m_v[c] = SPREAD_STATS[var]['mean']; s_v[c] = SPREAD_STATS[var]['std']
    raw = (raw - m_v.reshape(1, 12, 1, 1)) / (s_v.reshape(1, 12, 1, 1) + 1e-8)

    # --- METADATA FOR FRONTEND ---
    ext_feat = {
        "FWI": fwi_val,
        "t2m": today["t2m_mean"],
        "wind_speed": today["wind_speed_mean"],
        "wind_direction": today["wind_direction_mean"],
        "elevation": float(ds['elevation_mean'].sel(x=x_3035, y=y_3035, method="nearest").values),
        "slope": float(ds['slope_mean'].sel(x=x_3035, y=y_3035, method="nearest").values),
        "forest_prop": float(ds['CLC_2018_forest_proportion'].sel(x=x_3035, y=y_3035, method="nearest").values),
        "scrub_prop": float(ds['CLC_2018_scrub_proportion'].sel(x=x_3035, y=y_3035, method="nearest").values),
    }

    # OJO: aqui NO va `_bordes_celda`. Este `cell_bounds` no es la casilla
    # resaltada -- es el marco de georreferenciacion de todo el parche 64x64
    # que devuelve el modelo. `inference.py:205-221` divide este marco entre
    # 64 para sacar el tamano de un pixel (`lat_step`/`lon_step`), asumiendo
    # que el marco cubre el parche entero (64 km) y no una sola celda (1 km).
    # Usar `_bordes_celda` aqui encoge el marco a 1 km: cada paso pasaria de
    # 1 km a 15.6 m y el perimetro de incendio dibujado saldria 64 veces mas
    # pequeno en cada eje (4096 veces menos area) que el real -- mientras que
    # `area_hectares` (inference.py:233-235) se calcula aparte a partir de
    # `pixels_burned` y seguiria dando la cifra correcta. Un numero correcto
    # junto a un poligono 4096 veces mas pequeno, sin que nada avise: el tipo
    # de discrepancia silenciosa que este proyecto esta quitando, no anadiendo.
    #
    # Calculate cell bounds (64km patch para mapear 64x64 a 1km/pixel)
    res = 32000
    p1 = __transformer_to_4326.transform(x_3035 - res, y_3035 - res)
    p2 = __transformer_to_4326.transform(x_3035 - res, y_3035 + res)
    p3 = __transformer_to_4326.transform(x_3035 + res, y_3035 + res)
    p4 = __transformer_to_4326.transform(x_3035 + res, y_3035 - res)
    cell_bounds = [[p1[1], p1[0]], [p2[1], p2[0]], [p3[1], p3[0]], [p4[1], p4[0]], [p1[1], p1[0]]]

    # Camino de propagacion (legado, sin migrar al registro -- ver cabecera de
    # esta seccion). No comparte el contrato de relleno-antes-de-normalizar de
    # get_ignition_tensor porque no hay entrenamiento con el que guardar
    # paridad; se conserva el mismo relleno a 0.0 que ya habia, sin el nombre
    # de la funcion que Task 8 prohibio en el camino de ignicion. [F-07, ambito]
    raw = np.where(np.isnan(raw), 0.0, raw)

    return raw[np.newaxis, ...], {
        "features": ext_feat,
        "x_3035": float(x_3035),
        "y_3035": float(y_3035),
        "cell_bounds": cell_bounds
    }

# Main exports remain but point to specialized engines
# Sigue aqui porque la importan guiones de depuracion de la raiz del repo (debug_*.py, verify_*.py).
async def get_tensor_for_point(lat: float, lon: float, date: str) -> tuple[np.ndarray, dict]:
    # El tensor que va al modelo se rellena con la politica con la que el modelo
    # se entreno (la declara su checkpoint), no con la de hoy por defecto.
    from src.api.inference import contrato_del_modelo
    return await get_ignition_tensor(lat, lon, date, **contrato_del_modelo())

async def get_spread_tensor_for_point(lat: float, lon: float, date: str) -> tuple[np.ndarray, dict]:
    return await get_spread_tensor(lat, lon, date)
