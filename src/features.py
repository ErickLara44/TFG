"""
Registro único de variables de IberFire.

Toda lista de features del proyecto —datasets de entrenamiento, fetcher de la API,
scripts de estadísticas y de validación— importa de aquí. No se declaran variables
en ningún otro sitio.

Cambios respecto a las listas anteriores, con su motivo:
  - Las direcciones de viento pasan a sin/cos: un ángulo crudo en grados tiene una
    discontinuidad artificial en el norte (359 y 1 distan 358 numéricamente). [V-04]
  - popdens y las distancias llevan log1p: asimetría de hasta 17,2 y máximos a más
    de 40 sigma tras el z-score. [V-04]
  - Se eliminan RH_range y surface_pressure_range: son diferencias exactas de otros
    dos canales presentes en la lista. [V-03]
  - Se reduce SWI a dos capas y la vegetación a NDVI: el resto son casi colineales. [V-03]
  - is_waterbody se excluye deliberadamente de IGNITION_FEATURES y se incluye
    deliberadamente en SPREAD_FEATURES. Para ignición era un detector perfecto de
    mar (media 1.000 sobre el mar, 0.006 sobre España) que dejaba al modelo separar
    media clase negativa sin aprender nada sobre el fuego. Para propagación es una
    barrera física legítima: el fuego no cruza el agua. No es una asimetría a
    corregir.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


class Kind(str, Enum):
    STATIC = "static"       # sin eje temporal en el datacubo
    DYNAMIC = "dynamic"     # con eje temporal en el datacubo
    CALENDAR = "calendar"   # derivada del eje time, constante espacialmente
    DERIVED = "derived"     # la calcula compute_derived_features


class Transform(str, Enum):
    NONE = "none"
    LOG1P = "log1p"
    CIRCULAR_DEG = "circular_deg"   # ángulo 0-360 -> (sin, cos)
    OFFSET_K = "offset_k"           # suma 273.15: construida restando K de C


@dataclass(frozen=True)
class Feature:
    name: str
    kind: Kind
    units: str
    vmin: float
    vmax: float
    transform: Transform = Transform.NONE
    # True si la variable trae valores de relleno de sensor fuera de su rango
    # fisico. Se recortan al leerla, y el validador los reporta como aviso
    # informativo en vez de como problema: el rango declarado sigue siendo el
    # honesto, y el relleno queda documentado en lugar de tapado. [R17]
    clip_fill: bool = False
    nan_neutral: bool = False
    """El hueco se rellena con la MEDIA del canal, no con 0.0.

    El relleno generico a 0.0 en unidades crudas funciona cuando el cero no
    significa nada fisico. Para LAI si significa: 0 m^2/m^2 es 'suelo sin una
    sola hoja'. Como a LAI le falta el 15% de los valores dentro de España
    (frente al 0,2% de NDVI), rellenar con cero inyectaria 'sin vegetacion' en
    uno de cada siete casos. Con la media, el valor cae en 0.0 ya normalizado:
    neutro, que es lo que 'no lo se' deberia valer. [R56]
    """


def _f(name, kind, units, vmin, vmax, transform=Transform.NONE, clip_fill=False,
       nan_neutral=False):
    return Feature(name, kind, units, vmin, vmax, transform, clip_fill, nan_neutral)


_ALL: list[Feature] = [
    # --- Topografía ---
    _f("elevation_mean", Kind.STATIC, "m", -10.0, 3500.0),
    _f("slope_mean", Kind.STATIC, "deg", 0.0, 90.0),
    _f("aspect_1", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("aspect_2", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("aspect_3", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("aspect_4", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("aspect_5", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("aspect_6", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("aspect_7", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("aspect_8", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("aspect_NODATA", Kind.STATIC, "fraction", 0.0, 1.0),

    # --- Cobertura del suelo (CORINE 2018) ---
    _f("CLC_2018_forest_proportion", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("CLC_2018_scrub_proportion", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("CLC_2018_agricultural_proportion", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("CLC_2018_urban_fabric_proportion", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("CLC_2018_artificial_proportion", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("CLC_2018_industrial_proportion", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("CLC_2018_mine_proportion", Kind.STATIC, "fraction", 0.0, 1.0),

    # --- Contexto antrópico y barreras ---
    _f("dist_to_roads_mean", Kind.STATIC, "km", 0.0, 60.0, Transform.LOG1P),
    _f("dist_to_railways_mean", Kind.STATIC, "km", 0.0, 60.0, Transform.LOG1P),
    _f("dist_to_waterways_mean", Kind.STATIC, "km", 0.0, 60.0, Transform.LOG1P),
    _f("popdens_2020", Kind.STATIC, "hab/km2", 0.0, 35000.0, Transform.LOG1P),
    _f("is_waterbody", Kind.STATIC, "bool", 0.0, 1.0),
    _f("is_natura2000", Kind.STATIC, "bool", 0.0, 1.0),

    # --- Meteorología ---
    # Todas las dinamicas continuas son nan_neutral (media del canal). El cubo
    # trae NaN fuera de Espanya (~74 % de las celdas) y dentro (1,1 % un dia de
    # agosto de 2019); con 0,0 crudo eran 0 hPa, 0 K, 0 % de humedad o 0 C en
    # agosto, y el 21-25 % de los parches de ignicion llevaba esas celdas, mas
    # en positivos que en negativos. Ver tests/test_relleno_ignicion.py.
    _f("t2m_mean", Kind.DYNAMIC, "degC", -30.0, 55.0, nan_neutral=True),
    _f("t2m_max", Kind.DYNAMIC, "degC", -25.0, 55.0, nan_neutral=True),
    # Llega del datacubo desplazada exactamente -273.15: se construyo restando un
    # valor en kelvin de otro en celsius. NO esta rota. Corregida da mediana 9,06 C
    # de amplitud diaria, 0,0000% negativa y correlacion 0,96 con (t2m_max-t2m_mean).
    # vmin/vmax declaran el dato CRUDO (observado [-272,57, -251,93]); OFFSET_K lo
    # corrige al construir el tensor. [R12 revisado]
    _f("t2m_range", Kind.DYNAMIC, "degC (crudo: desplazado -273.15)", -275.0, -250.0, Transform.OFFSET_K, nan_neutral=True),
    _f("RH_min", Kind.DYNAMIC, "percent", 0.0, 100.0, nan_neutral=True),
    _f("RH_max", Kind.DYNAMIC, "percent", 0.0, 101.0, nan_neutral=True),
    _f("wind_speed_mean", Kind.DYNAMIC, "m/s", 0.0, 45.0, nan_neutral=True),
    _f("wind_speed_max", Kind.DYNAMIC, "m/s", 0.0, 70.0, nan_neutral=True),
    _f("wind_direction_mean", Kind.DYNAMIC, "deg", 0.0, 360.0, Transform.CIRCULAR_DEG, nan_neutral=True),
    _f("wind_direction_at_max_speed", Kind.DYNAMIC, "deg", 0.0, 360.0, Transform.CIRCULAR_DEG, nan_neutral=True),
    _f("surface_pressure_mean", Kind.DYNAMIC, "hPa", 700.0, 1100.0, nan_neutral=True),
    _f("total_precipitation_mean", Kind.DYNAMIC, "mm", 0.0, 400.0, nan_neutral=True),

    # --- Vegetación y suelo ---
    _f("NDVI", Kind.DYNAMIC, "index", -1.0, 1.0, nan_neutral=True),
    # LAI entra y FAPAR no: medido dentro de España, FAPAR correlaciona 0,946
    # con NDVI (es casi la misma senyal) mientras LAI se queda en 0,835. A las
    # dos les falta el 15%, asi que solo compensa pagar ese hueco por la que
    # aporta algo distinto. [R56]
    _f("LAI", Kind.DYNAMIC, "m2/m2", 0.0, 8.0, nan_neutral=True),
    _f("SWI_001", Kind.DYNAMIC, "percent", 0.0, 100.0, nan_neutral=True),
    _f("SWI_020", Kind.DYNAMIC, "percent", 0.0, 100.0, nan_neutral=True),
    _f("FWI", Kind.DYNAMIC, "index", 0.0, 200.0, nan_neutral=True),
    _f("LST", Kind.DYNAMIC, "K", 170.0, 350.0, clip_fill=True, nan_neutral=True),

    # --- Cobertura dinámica y física derivada ---
    _f("CLC_current_forest_proportion", Kind.DERIVED, "fraction", 0.0, 1.0),
    _f("CLC_current_scrub_proportion", Kind.DERIVED, "fraction", 0.0, 1.0),
    _f("CLC_current_agricultural_proportion", Kind.DERIVED, "fraction", 0.0, 1.0),
    _f("wind_u", Kind.DERIVED, "m/s", -70.0, 70.0),
    _f("wind_v", Kind.DERIVED, "m/s", -70.0, 70.0),

    # --- Calendario ---
    _f("is_holiday", Kind.DYNAMIC, "bool", 0.0, 1.0),
    _f("is_weekend", Kind.CALENDAR, "bool", 0.0, 1.0),
    _f("day_of_year_sin", Kind.CALENDAR, "unit", -1.0, 1.0),
    _f("day_of_year_cos", Kind.CALENDAR, "unit", -1.0, 1.0),
]

REGISTRY: dict[str, Feature] = {f.name: f for f in _ALL}

# Variables que no existen en el NetCDF: se calculan desde el eje time.
CALENDAR_FEATURES = frozenset(
    f.name for f in _ALL if f.kind is Kind.CALENDAR
)

# Conjuntos por modelo. Este es el contrato: si cambian, hay que reentrenar.
IGNITION_FEATURES: list[str] = [
    "elevation_mean", "slope_mean",
    "CLC_2018_forest_proportion", "CLC_2018_scrub_proportion",
    "CLC_2018_agricultural_proportion", "CLC_2018_urban_fabric_proportion",
    "CLC_2018_artificial_proportion", "CLC_2018_industrial_proportion",
    "CLC_2018_mine_proportion",
    "dist_to_roads_mean", "dist_to_railways_mean", "dist_to_waterways_mean",
    "popdens_2020", "is_natura2000",
    "t2m_mean", "t2m_max", "t2m_range",
    "RH_min", "RH_max",
    "wind_speed_mean", "wind_speed_max",
    "wind_direction_mean", "wind_direction_at_max_speed",
    "surface_pressure_mean", "total_precipitation_mean",
    "NDVI", "LAI", "SWI_001", "SWI_020", "FWI", "LST",
    "is_holiday", "is_weekend", "day_of_year_sin", "day_of_year_cos",
]

SPREAD_FEATURES: list[str] = [
    "elevation_mean", "slope_mean",
    # Los OCHO sectores, contiguos y en orden de brujula (1=N, 2=NE ... 8=NO).
    # Quedarse con las caras sur (4,5,6) es correcto para IGNICION: son las mas
    # secas. Para PROPAGACION no: el fuego sube por la ladera mire donde mire, y
    # con tres sectores el modelo veia el 41 % de la orientacion definida.
    # El orden importa: src/data/aspecto.py permuta este bloque ciclicamente.
    "aspect_1", "aspect_2", "aspect_3", "aspect_4",
    "aspect_5", "aspect_6", "aspect_7", "aspect_8",
    # Terreno llano, sin orientacion definida: el 39,5 % de las celdas validas.
    # Va FUERA del bloque porque es invariante a rotacion.
    "aspect_NODATA",
    "CLC_current_forest_proportion", "CLC_current_scrub_proportion",
    "CLC_current_agricultural_proportion",
    # Barreras. Las tres codifican cosas distintas y ninguna sale de las otras:
    #   - dist_to_roads_mean: cortafuegos de facto y via de acceso de los medios.
    #     Presente en agosto igual que en enero, a diferencia de la red de drenaje.
    #     Es la barrera que usa Mesogeos, la referencia mediterranea mas cercana.
    #     Estaba en los 12 canales del modelo heredado que sirve la API y la lista
    #     de la auditoria la habia perdido.
    #   - dist_to_waterways_mean: buena parte de la red son ramblas SECAS en agosto,
    #     asi que como barrera fisica es debil. Se conserva porque la vegetacion de
    #     ribera sigue mas humeda aunque el cauce no lleve agua: mide humedad de
    #     combustible, no solo obstaculo.
    #   - is_waterbody: agua permanente. Barrera real. Ver la nota de cabecera.
    "dist_to_roads_mean", "dist_to_waterways_mean", "is_waterbody",
    "t2m_mean", "t2m_max", "RH_min",
    # wind_speed_mean NO va aqui: wind_u y wind_v se construyen como
    # (-ws*sin(theta), -ws*cos(theta)), asi que u^2 + v^2 = wind_speed_mean^2 de
    # forma exacta. Es redundancia algebraica, no correlacion alta. wind_speed_max
    # SI se queda: las rachas no son recuperables de la media.
    "wind_speed_max", "wind_u", "wind_v",
    "total_precipitation_mean", "FWI", "NDVI",
    "SWI_001", "SWI_020", "LST",
]


# Las 23 variables del modelo de propagacion entregado (models/spread_effis_v1.pth),
# tal como estaban en ece38f7. SPREAD_FEATURES crecio a 29; esta lista congela las
# de v1 para reproducir sus condiciones de entrenamiento sin depender de que la
# lista viva vuelva a cambiar.
SPREAD_FEATURES_V1: list[str] = [
    "elevation_mean", "slope_mean",
    "aspect_4", "aspect_5", "aspect_6",
    "CLC_current_forest_proportion", "CLC_current_scrub_proportion",
    "CLC_current_agricultural_proportion",
    # Barreras. Las tres codifican cosas distintas y ninguna sale de las otras:
    #   - dist_to_roads_mean: cortafuegos de facto y via de acceso de los medios.
    #     Presente en agosto igual que en enero, a diferencia de la red de drenaje.
    #     Es la barrera que usa Mesogeos, la referencia mediterranea mas cercana.
    #     Estaba en los 12 canales del modelo heredado que sirve la API y la lista
    #     de la auditoria la habia perdido.
    #   - dist_to_waterways_mean: buena parte de la red son ramblas SECAS en agosto,
    #     asi que como barrera fisica es debil. Se conserva porque la vegetacion de
    #     ribera sigue mas humeda aunque el cauce no lleve agua: mide humedad de
    #     combustible, no solo obstaculo.
    #   - is_waterbody: agua permanente. Barrera real. Ver la nota de cabecera.
    "dist_to_roads_mean", "dist_to_waterways_mean", "is_waterbody",
    "t2m_mean", "t2m_max", "RH_min",
    # wind_speed_mean NO va aqui: wind_u y wind_v se construyen como
    # (-ws*sin(theta), -ws*cos(theta)), asi que u^2 + v^2 = wind_speed_mean^2 de
    # forma exacta. Es redundancia algebraica, no correlacion alta. wind_speed_max
    # SI se queda: las rachas no son recuperables de la media.
    "wind_speed_max", "wind_u", "wind_v",
    "total_precipitation_mean", "FWI", "NDVI",
    "SWI_001", "SWI_020", "LST",
]


def channel_names(features: list[str]) -> list[str]:
    """Nombres de los canales del tensor, en orden. Los ángulos ocupan dos."""
    out: list[str] = []
    for name in features:
        feat = REGISTRY[name]
        if feat.transform is Transform.CIRCULAR_DEG:
            out.append(f"{name}_sin")
            out.append(f"{name}_cos")
        else:
            out.append(name)
    return out


def n_channels(features: list[str]) -> int:
    return len(channel_names(features))


def apply_transform(name: str, arr: np.ndarray):
    """Aplica la transformación declarada. CIRCULAR_DEG devuelve la tupla (sin, cos)."""
    feat = REGISTRY[name]           # KeyError si la variable no está registrada
    if feat.clip_fill:
        arr = np.clip(arr, feat.vmin, feat.vmax)
    if feat.transform is Transform.LOG1P:
        return np.log1p(np.clip(arr, 0.0, None)).astype(np.float32)
    if feat.transform is Transform.OFFSET_K:
        return (arr.astype(np.float32) + 273.15).astype(np.float32)
    if feat.transform is Transform.CIRCULAR_DEG:
        rad = np.deg2rad(arr.astype(np.float32))
        return np.sin(rad).astype(np.float32), np.cos(rad).astype(np.float32)
    return arr.astype(np.float32)


IGNITION_CHANNELS: list[str] = channel_names(IGNITION_FEATURES)
SPREAD_CHANNELS: list[str] = channel_names(SPREAD_FEATURES)

N_IGNITION_CHANNELS: int = len(IGNITION_CHANNELS)
N_SPREAD_CHANNELS: int = len(SPREAD_CHANNELS)


# Politica de relleno de los parches que se generan hoy. La declara el checkpoint
# (src.train.guardar_checkpoint) y la API la lee de el: un modelo entrenado con
# otra politica tiene que servirse con la suya.
#   "media": nan_neutral (todas las dinamicas continuas) -> media del canal.
#   "cero":  la anterior a 6c75ef5: solo LAI con su media, el resto 0.0 crudo.
RELLENO_ACTUAL = "media"
_MEDIA_EN_RELLENO_CERO = frozenset({"LAI"})


# Que inventario CORINE alimenta los canales CLC_2018_* de ignicion. Tambien lo
# declara el checkpoint, como el relleno.
#   "por_anyo": el ultimo inventario cuyas imagenes son ANTERIORES a los fuegos
#               del anyo (inventario_clc). El canal conserva el nombre
#               CLC_2018_* (es la ranura del inventario vigente), pero en 2012-13
#               lleva CLC_2006 y en 2014-18 CLC_2012.
#   "2018":     el anterior a A3: CLC_2018 para todos los anyos.
#
# Por que (A3, 03-12; outputs/fuga_clc_postincendio{,_firms}.json): las imagenes
# de CLC 2018 son de 2017-18 y ya traen quemados los fuegos de train. Sobre la
# etiqueta de ignicion (fuego nuevo FIRMS), en las celdas que arrancaron en
# 2012-2017 el bosque cae 0,008-0,016 entre CLC 2012 y 2018, frente a 0,002 de
# fondo, y la clase «zona quemada» (334) de CLC 2018 es 13-40 veces la de fondo
# en las de 2015-2017 (con el area quemada EFFIS: caida 0,03-0,05, 334 35-180
# veces). Las de 2019-2020, posteriores a las imagenes, quedan como el fondo.
# Con CLC_2018 fijo la estatica delataba la etiqueta en train y no en test.
# CLC 2012 tampoco vale para 2013: su clase 334 es 37 veces la de fondo en las
# celdas que arrancaron ese anyo (390 con EFFIS). Las de 2018 asoman algo en
# CLC 2018 (334 unas cinco veces el fondo), asi que 2018 va con CLC 2012.
CLC_ACTUAL = "por_anyo"
_CLC_FIJO = "CLC_2018_"


# Retardo, en dias, con que se leen NDVI y LAI. Tambien lo declara el
# checkpoint ("retardo_vegetacion"; sin la clave, 0).
#
# Por que (03-12, outputs/fuga_composites_vegetacion.json): son compuestos
# decenales de Copernicus y el cubo asigna cada uno a dias ANTERIORES a las
# imagenes que contiene (cambian los dias 6/16/26 el LAI y 7/17/27 el NDVI). En
# los grandes incendios, restando un anillo sin quemar alrededor, a la vispera
# ya aparece un tercio de la caida que deja el fuego; Losacio (17-07-2022) sale
# en el LAI del dia 16. Eso mira al futuro en todos los anyos, test incluido.
# Leyendo el valor de hace RETARDO_VEGETACION dias, la serie de las celdas que
# van a arder no se separa todavia de la del anillo.
RETARDO_VEGETACION = 20
_VEGETACION = frozenset({"NDVI", "LAI"})


def retardo_dias(var: str, retardo: int = RETARDO_VEGETACION) -> int:
    """Cuantos dias antes se lee `var`: `retardo` si es vegetacion, 0 si no."""
    return retardo if var in _VEGETACION else 0


def inventario_clc(anyo: int) -> str:
    """El ultimo CORINE cuyas imagenes no ven los fuegos de `anyo`."""
    if anyo <= 2013:
        return "CLC_2006"
    if anyo <= 2018:
        return "CLC_2012"
    return "CLC_2018"


def variable_clc(var: str, anyo: int, clc: str = CLC_ACTUAL) -> str:
    """Variable del cubo que alimenta el canal `var` en una muestra de `anyo`.

    Los canales que no son CLC_2018_* salen tal cual. El anyo es el del ultimo
    dia de la ventana de entrada (t0), no el del objetivo (t0+1): en Nochevieja
    da el inventario anterior, que nunca ve el fuego.
    """
    if clc not in ("por_anyo", "2018"):
        raise ValueError(f"clc desconocido: {clc!r} (por_anyo | 2018)")
    if clc == "2018" or not var.startswith(_CLC_FIJO):
        return var
    return f"{inventario_clc(anyo)}_{var[len(_CLC_FIJO):]}"


def nan_fill_values(channels: list[str], stats: dict,
                    relleno: str = RELLENO_ACTUAL) -> list[float]:
    """Valor de relleno por canal, en unidades CRUDAS.

    Existe para que entrenamiento y API rellenen identico: los dos limpian NaN
    ANTES de normalizar (contrato fijado por el test de paridad, [F-07]), asi
    que el valor debe expresarse en crudo en ambos sitios. Un canal marcado
    `nan_neutral` recibe su media, que tras normalizar es exactamente 0.
    """
    if relleno not in ("media", "cero"):
        raise ValueError(f"relleno desconocido: {relleno!r} (media | cero)")
    out = []
    for name in channels:
        base = name.rsplit("_sin", 1)[0].rsplit("_cos", 1)[0]
        feat = REGISTRY.get(base)
        con_media = (feat is not None and feat.nan_neutral) if relleno == "media" \
            else base in _MEDIA_EN_RELLENO_CERO
        if con_media:
            if name not in stats:
                raise KeyError(
                    f"{name} necesita su media para rellenar huecos y no esta "
                    f"en las estadisticas. Recalcula con compute_ignition_stats.py"
                )
            out.append(float(stats[name]["mean"]))
        else:
            out.append(0.0)
    return out
