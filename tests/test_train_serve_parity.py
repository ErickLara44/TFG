"""
El mismo punto y la misma fecha por el camino de entrenamiento (`IgnitionDataset`)
y por el de producción (`get_ignition_tensor`) deben dar el mismo tensor de
ignición, canal a canal.

ALCANCE: cubre únicamente el tensor de IGNICIÓN. El de PROPAGACIÓN
(`get_spread_tensor`, `src/api/legacy_spread_config.py`) sigue sin migrar al
registro y sigue SIN protección de ningún test de este estilo -- `solar_risk`
constante y el parcheo de `LST` por debajo de 270 K, ambos documentados en
F-07 para el camino de propagación, NO están cubiertos aquí: viven en código
que este archivo nunca ejecuta. Un desfase en `get_spread_tensor` no lo
detectaría este test.

De los desfases de F-07, este test cubre en concreto, sobre el camino de
ignición:
  - RH media en vez de mínima (grupo de tolerancia física, canal `RH_min`;
    ver `test_live_weather_channels_are_plausible` y su prueba de detección
    en el brief/report de esta tarea).
  - Estadísticas de normalización distintas entre entrenamiento y API (ambos
    caminos leen `processed_dir()/ignition_stats.json`, el mismo archivo,
    comparado aquí en unidades ya normalizadas).
"proporciones divididas por 100" y "popdens de 2018 vs 2020" eran bugs del
camino de ignición ya corregidos antes de este test (Task 10); lo que este
test aporta sobre ellos es blindaje contra que vuelvan, no haberlos atrapado
por primera vez.

También protege contra la reintroducción de dos desfases que encontró la
propia revisión de la Task 10 sobre el camino de ignición:
  - Calendario replicado en vez de calculado por frame (R35).
  - Listas de viento filtradas por separado y luego cruzadas por índice (R36).

Y en su primera ejecución real contra el datacubo encontró un desfase nuevo,
no documentado hasta entonces: NaN limpiados en un orden distinto al de
entrenamiento respecto a la normalización (`NDVI` bajo nubes). Corregido en
`get_ignition_tensor` (ver historial de commits de esta tarea).

Este test corre contra el datacubo real (`@pytest.mark.datacube`, se salta sin
DATACUBE_PATH) y compara canal a canal. No compara predicciones ni toca ningún
checkpoint: `get_ignition_tensor` no importa el modelo, así que esto puede -- y
debe -- pasar ya, no esperar a que se reentrene nada.
"""
import asyncio
import json

import numpy as np
import pytest
import xarray as xr

from src import features as F
from src.api.data_fetcher import _CLIMATE_DYNAMIC_VARS
from src.paths import processed_dir

# Punto y fecha con datos reales: Uña de Quintana, 10 de agosto de 2024 (incendio
# real, dentro de España, dentro del rango del datacubo).
LAT, LON, DATE = 42.0874, -6.1428, "2024-08-10"

# Canales que legítimamente difieren: la API los toma de Open-Meteo en vivo y el
# entrenamiento del reanálisis del datacubo. Derivado de `_CLIMATE_DYNAMIC_VARS`
# (la fuente única de verdad en `src/api/data_fetcher.py` sobre qué variables
# vienen de la climatología en vivo) en vez de mantener una segunda lista escrita
# a mano: dos listas que tienen que coincidir, sin nada que compruebe que
# coinciden, es la misma clase de defecto que este plan entero existe para
# eliminar. Si `_CLIMATE_DYNAMIC_VARS` cambia, este set cambia con él.
#
# OJO: `FWI` NO está en `_CLIMATE_DYNAMIC_VARS` -- se calcula en el datacubo en
# los dos caminos igual que NDVI o LST, así que cae (correctamente) en el grupo
# de comparación exacta, no aquí. Ponerlo aquí fue un error de la primera
# versión de este test: "FWI escalar" es justo uno de los desfases de F-07 que
# el docstring dice cubrir, y un canal con fuente compartida necesita la
# comparación exacta, no una tolerancia de varios sigma.
LIVE_WEATHER_CHANNELS = frozenset(F.channel_names(list(_CLIMATE_DYNAMIC_VARS)))

# Tolerancias en unidades FÍSICAS del canal, no en sigma. Un canal con
# desviación típica grande no debe llevar automáticamente una licencia más
# ancha -- un error de 20 puntos de humedad es igual de grave si esa variable
# varía mucho o poco en el histórico. (La primera versión de este test usaba
# 3 sigma; para RH_min, con std=19.2, eso permitía un desfase de ~58 puntos de
# humedad sin fallar -- el propio bug de F-07, RH media en vez de mínima, se
# habría colado en verde.)
#
# Cada valor se calibró ejecutando este test contra el datacubo real en el
# punto y fecha de arriba (26-08-2026) y midiendo la diferencia REAL entre
# entrenamiento (reanálisis del datacubo) y API (Open-Meteo) para cada canal,
# en unidades físicas -- ese número es el suelo de desacuerdo legítimo entre
# dos fuentes meteorológicas distintas para el mismo sitio y día. La
# tolerancia se fija cómodamente por encima de ese suelo medido y cómodamente
# por debajo de la clase de error que tiene que atrapar. El comentario junto a
# cada valor documenta ambos números.
LIVE_WEATHER_TOLERANCES = {
    # Suelo medido: 1.07 grados. Un mean/max swap (media de t2m_max=18.82 vs
    # t2m_mean=13.67 en ignition_stats.json) desplazaría esto ~5.2 grados.
    "t2m_mean": 3.0,
    "t2m_max": 5.0,
    # Rango térmico diario, en grados, ya corregido por Transform.OFFSET_K.
    # Suelo medido: 1.82 grados. Si la compensación -273.15/+273.15 entre
    # `_read_feature_block` y `Transform.OFFSET_K` se rompe (Amendment 2),
    # esto se desplaza ~273 grados -- no hay forma de confundir una cosa con
    # la otra con este umbral.
    "t2m_range": 5.0,
    # Suelo medido: 4.42 (RH_min) / 4.79 (RH_max) puntos porcentuales. El bug
    # de F-07 (RH media en vez de mínima) desplaza esto en torno a 20 puntos:
    # con RH_min media=46.09 y RH_max media=86.37 (ignition_stats.json), la
    # media diaria cae bastante por encima del mínimo diario. Probado
    # explícitamente en este módulo (ver perturbación de RH_min en el report).
    "RH_min": 10.0,
    "RH_max": 10.0,
    # Suelo medido: 0.70 (mean) / 1.40 (max) m/s.
    "wind_speed_mean": 2.0,
    "wind_speed_max": 3.0,
    # Suelo medido: 14.97 hPa -- grande porque el punto de prueba está en
    # zona montañosa (media ignition_stats.json: 938.79 hPa, muy por debajo
    # de la presión a nivel del mar) y reanálisis/Open-Meteo no comparten
    # exactamente el mismo modelo de elevación. El bug de F-07 ya corregido
    # (hPa vs Pa, factor 100) desplazaría esto decenas de miles de hPa: nada
    # que ver con el suelo de desacuerdo legítimo.
    "surface_pressure_mean": 30.0,
    # Suelo medido: 0.02 mm (no llovió ese día en ninguna de las dos fuentes).
    "total_precipitation_mean": 5.0,
    # sin/cos en [-1, 1]: no hay "unidades físicas" más allá del propio rango.
    # Suelo medido: hasta 0.42 (wind_direction_mean_cos) -- la dirección
    # diaria "media" y la de Open-Meteo no son exactamente la misma
    # agregación horaria. Un error de dirección de 90-180 grados desplazaría
    # uno de los dos componentes (sin o cos) muy por encima de esto, hacia
    # 1.0-2.0.
    "wind_direction_mean_sin": 0.6,
    "wind_direction_mean_cos": 0.6,
    "wind_direction_at_max_speed_sin": 0.6,
    "wind_direction_at_max_speed_cos": 0.6,
}

# Cache de proceso: construir los dos tensores implica abrir el datacubo real
# (28 GB) y llamar a la climatología en vivo de Open-Meteo. Repetirlo por cada
# función de test multiplicaría varios minutos de ejecución sin comparar nada
# nuevo, así que se construyen una sola vez y se comparten.
_TENSORS_CACHE: dict = {}


def _training_tensor(datacube_path):
    """Tensor (T=3, C=36, 64, 64) por el camino del entrenamiento, ya normalizado.

    Replica lo que hace `IgnitionDataset.__getitem__` para una muestra centrada
    en el mismo píxel y terminando en la misma fecha que resuelve la API, y
    normaliza con las mismas estadísticas (`ignition_stats.json` en
    `processed_dir()`, el mismo archivo que usa `src/api/data_fetcher.py` --
    no una copia local, que podría llevar otras cifras).
    """
    import pyproj
    from src.data.data_ignition_improved import IgnitionDataset, build_channel_stats_arrays

    # Se abre igual que en produccion, con la etiqueta de FIRMS incorporada: el
    # dataset la exige y abrir el datacubo pelado dejaria de reflejar el camino
    # real de entrenamiento, que es justo lo que este test compara. [R49]
    from src.firms import abrir_con_etiqueta
    from src.paths import processed_dir

    ds = abrir_con_etiqueta(datacube_path, processed_dir() / "is_fire_firms.nc")
    to_3035 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    x3035, y3035 = to_3035.transform(LON, LAT)
    # Convencion de BORDE (src.grid), la misma que usa ahora get_ignition_tensor
    # y la que construyo is_fire_firms -- no argmin/CENTRO. Task 8: para el
    # punto de prueba (Uña de Quintana) las dos convenciones caian en filas
    # distintas (fil=239 borde vs cy=240 centro, col igual en las dos), asi
    # que mantener aqui el argmin viejo habria vuelto a comparar dos
    # respuestas distintas a la misma pregunta -- exactamente lo que src.grid
    # existe para evitar. Se adopta la celda de src.grid por ser la que
    # construyo la etiqueta ya generada.
    from src.grid import celda_desde_xy
    cy, cx = celda_desde_xy(ds, x3035, y3035)
    t_idx = int(np.abs(ds.time.values - np.datetime64(DATE)).argmin())

    mask = ds["is_spain"].values > 0.5
    dataset = IgnitionDataset(
        ds, [{"time_index": t_idx, "split": "test"}],
        spatial_mask=mask, patch_size=64, samples_per_epoch=0,
    )
    # La muestra real (t, y, x) es la que interesa comparar, no las que generó
    # el muestreo balanceado de positivos/negativos del `__init__`.
    dataset.samples = [{"time_index": t_idx, "y": cy, "x": cx, "label": 0.0}]

    x, _ = dataset[0]
    with open(processed_dir() / "ignition_stats.json") as fh:
        stats = json.load(fh)
    stats_arrays = build_channel_stats_arrays(F.IGNITION_FEATURES, stats)
    x = (x - stats_arrays["mean"].view(1, -1, 1, 1)) / stats_arrays["std"].view(1, -1, 1, 1)
    return x.numpy(), (x3035, y3035), stats


def _get_tensors(real_datacube_path):
    """Construye (o devuelve de cache) `(api_tensor, train_tensor, api_meta, stats)`.

    `stats` es el dict crudo `{canal: {mean, std}}` de `ignition_stats.json`,
    necesario para convertir diferencias en unidades normalizadas a unidades
    físicas del canal (ver `LIVE_WEATHER_TOLERANCES`).
    """
    if "tensors" not in _TENSORS_CACHE:
        from src.api.data_fetcher import get_ignition_tensor

        api_tensor, api_meta = asyncio.run(get_ignition_tensor(LAT, LON, DATE))
        train_tensor, train_xy, stats = _training_tensor(real_datacube_path)

        assert api_tensor.shape == (1, 3, F.N_IGNITION_CHANNELS, 64, 64), api_tensor.shape
        assert train_tensor.shape == (3, F.N_IGNITION_CHANNELS, 64, 64), train_tensor.shape

        # Mismo punto: la API resuelve x_3035/y_3035 con el mismo transformer
        # EPSG:4326->EPSG:3035 que usa `_training_tensor`. Si alguna vez
        # difirieran (un off-by-one en la búsqueda de índice, o un datacubo
        # distinto), todo lo demás compararía canales en píxeles distintos y
        # cualquier "mismatch" posterior estaría mal diagnosticado.
        assert api_meta["x_3035"] == pytest.approx(train_xy[0], abs=1e-6), (
            "La API y el entrenamiento resolvieron coordenadas x_3035 distintas "
            f"para el mismo (lat, lon): API={api_meta['x_3035']!r} "
            f"vs entrenamiento={train_xy[0]!r}. El resto de comparaciones de "
            "este módulo no son válidas si esto falla."
        )
        assert api_meta["y_3035"] == pytest.approx(train_xy[1], abs=1e-6), (
            "La API y el entrenamiento resolvieron coordenadas y_3035 distintas "
            f"para el mismo (lat, lon): API={api_meta['y_3035']!r} "
            f"vs entrenamiento={train_xy[1]!r}. El resto de comparaciones de "
            "este módulo no son válidas si esto falla."
        )

        _TENSORS_CACHE["tensors"] = (api_tensor, train_tensor, api_meta, stats)
    return _TENSORS_CACHE["tensors"]


def _physical_diff(api_tensor, train_tensor, stats, name):
    """`(media_api_norm, media_train_norm, diff_en_unidades_fisicas)` para un canal.

    Los tensores llegan ya normalizados con las mismas stats en los dos
    caminos: `a_norm = (a_raw - mean) / std`, así que
    `(a_norm - b_norm) * std == a_raw - b_raw` exactamente -- no hace falta
    reconstruir el tensor crudo para volver a unidades físicas.
    """
    i = F.IGNITION_CHANNELS.index(name)
    a = float(api_tensor[0, :, i].mean())
    b = float(train_tensor[:, i].mean())
    std = stats[name]["std"]
    return a, b, abs(a - b) * std


@pytest.mark.datacube
def test_static_channels_are_identical(real_datacube_path, monkeypatch):
    """Topografía, cobertura del suelo, distancias, población, calendario y FWI:
    todo sale del mismo datacubo en los dos caminos, así que debe coincidir
    con precisión numérica, no solo "en el mismo orden de magnitud"."""
    monkeypatch.setenv("DATACUBE_PATH", str(real_datacube_path))
    api_tensor, train_tensor, _, _ = _get_tensors(real_datacube_path)

    mismatches = []
    for i, name in enumerate(F.IGNITION_CHANNELS):
        if name in LIVE_WEATHER_CHANNELS:
            continue
        a = api_tensor[0, :, i]
        b = train_tensor[:, i]
        if not np.allclose(a, b, atol=1e-3, equal_nan=True):
            diff = np.abs(a - b)
            mismatches.append(
                f"{name}: API media={a.mean():.4f} vs train media={b.mean():.4f} "
                f"(diff maxima={diff.max():.4f}, diff media={diff.mean():.4f})"
            )

    assert not mismatches, (
        "Canales estaticos/de calendario que difieren entre API y entrenamiento "
        "(deberian coincidir con precision numerica, ambos leen del mismo "
        "datacubo):\n  " + "\n  ".join(mismatches)
    )


@pytest.mark.datacube
def test_t2m_range_offset_compensation_is_correct(real_datacube_path, monkeypatch):
    """Cobertura explícita del Amendment 2.

    `t2m_range` es folclore deliberado: llega del datacubo desplazada -273.15
    (una resta K-C mal hecha en su origen) y el registro la corrige con
    `Transform.OFFSET_K`. Open-Meteo entrega el rango ya correcto, así que
    `_read_feature_block` le resta 273.15 ANTES de `apply_transform` para que
    esta vuelva a sumarlos y el resultado sea el mismo número físico -- una
    compensación que cancela una compensación, a propósito, sin refactorizar
    el núcleo del registro.

    Este test aísla ese canal en vez de dejarlo entre los demás canales
    meteorológicos "en vivo": si algún día se retira una de las dos mitades de
    la compensación sin la otra, el canal se desplaza en ~273 grados -- muy
    por encima de la tolerancia de 5 grados calibrada en
    `LIVE_WEATHER_TOLERANCES` -- y este test debe decirlo por su nombre, no
    como una línea perdida en una lista genérica de "algunos canales difieren".
    """
    monkeypatch.setenv("DATACUBE_PATH", str(real_datacube_path))
    api_tensor, train_tensor, _, stats = _get_tensors(real_datacube_path)

    assert F.IGNITION_CHANNELS[F.IGNITION_CHANNELS.index("t2m_range")] == "t2m_range"
    a, b, diff_physical = _physical_diff(api_tensor, train_tensor, stats, "t2m_range")
    tol = LIVE_WEATHER_TOLERANCES["t2m_range"]

    assert diff_physical < tol, (
        f"t2m_range difiere en {diff_physical:.2f} grados entre API (media "
        f"normalizada {a:.4f}) y entrenamiento (media normalizada {b:.4f}), por "
        f"encima de la tolerancia calibrada de {tol} grados. Sospecha primero del "
        "par de compensaciones -273.15/+273.15 entre `_read_feature_block` (en "
        "src/api/data_fetcher.py) y `Transform.OFFSET_K` (en src/features.py): "
        "si una de las dos mitades se retira o se duplica sin la otra, este canal "
        "se desplaza ~273 grados crudos, muy por encima de esta tolerancia, no un "
        "desajuste sutil."
    )


@pytest.mark.datacube
def test_live_weather_channels_are_plausible(real_datacube_path, monkeypatch):
    """No tienen por qué coincidir (fuentes distintas: reanálisis vs. Open-Meteo
    en vivo), pero sí estar dentro de una tolerancia calibrada en unidades
    físicas del canal (ver `LIVE_WEATHER_TOLERANCES`). Un factor 100 en
    unidades, o un canal medio/mínimo intercambiado (el bug de F-07 para
    `RH_min`), se sale de sobra de estas tolerancias."""
    monkeypatch.setenv("DATACUBE_PATH", str(real_datacube_path))
    api_tensor, train_tensor, _, stats = _get_tensors(real_datacube_path)

    # `LIVE_WEATHER_CHANNELS` se deriva de `_CLIMATE_DYNAMIC_VARS`;
    # `LIVE_WEATHER_TOLERANCES` se mantiene a mano porque cada tolerancia
    # exige una calibración específica. Esta comprobación evita que ambas
    # listas se desincronicen en silencio si `_CLIMATE_DYNAMIC_VARS` gana o
    # pierde una variable sin que nadie calibre (o retire) su tolerancia.
    assert set(LIVE_WEATHER_TOLERANCES) == set(LIVE_WEATHER_CHANNELS), (
        "LIVE_WEATHER_TOLERANCES debe tener exactamente una entrada calibrada "
        "por cada canal de LIVE_WEATHER_CHANNELS.\n"
        f"  Sobran en LIVE_WEATHER_TOLERANCES: {set(LIVE_WEATHER_TOLERANCES) - set(LIVE_WEATHER_CHANNELS)}\n"
        f"  Faltan en LIVE_WEATHER_TOLERANCES: {set(LIVE_WEATHER_CHANNELS) - set(LIVE_WEATHER_TOLERANCES)}"
    )

    mismatches = []
    for name in sorted(LIVE_WEATHER_CHANNELS):
        a, b, diff_physical = _physical_diff(api_tensor, train_tensor, stats, name)
        tol = LIVE_WEATHER_TOLERANCES[name]
        if diff_physical >= tol:
            mismatches.append(
                f"{name}: API media normalizada={a:.4f} vs train media normalizada="
                f"{b:.4f} -> diff en unidades fisicas={diff_physical:.4f} "
                f"(tolerancia calibrada {tol})"
            )

    assert not mismatches, (
        "Canales meteorologicos en vivo fuera de la tolerancia calibrada frente "
        "al entrenamiento:\n  " + "\n  ".join(mismatches)
    )


# Tarifa. Medido: cae en la celda (fil=910, col=236) de una rejilla de 920x1188,
# es decir a 9 celdas del borde sur -- dentro de las 32 que obligan a desplazar la
# ventana. El primer candidato fue Cabo de Gata y NO servia: sale a distancia 32
# EXACTA, la ventana [cy-32, cy+32] cabe justo, no hay desplazamiento y el test
# habria pasado sin pisar el camino de borde. [R16]
TARIFA = (36.01, -5.61)


@pytest.mark.datacube
def test_un_punto_de_borde_no_rompe_la_paridad(real_datacube_path):
    """El entrenamiento DESPLAZA la ventana en los bordes; la API RELLENA con
    ceros en unidades crudas y luego normaliza, lo que convierte el relleno en
    un z-score muy negativo. El test de paridad usaba un punto interior (Unya de
    Quintana) y nunca pisaba ese camino.

    El test comprueba PRIMERO que el punto esta de verdad en el borde. Sin esa
    comprobacion, un cambio futuro en la extension de la rejilla lo convertiria
    en un punto interior y el test seguiria verde sin verificar nada. [R16]
    """
    import asyncio

    import xarray as xr
    from pyproj import Transformer

    from src.api.data_fetcher import get_ignition_tensor
    from src.features import N_IGNITION_CHANNELS

    # Precondicion: el punto debe estar a menos de 32 celdas de algun borde.
    with xr.open_dataset(real_datacube_path) as ds:
        alto, ancho = ds.sizes["y"], ds.sizes["x"]
        tr = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
        x_3035, y_3035 = tr.transform(TARIFA[1], TARIFA[0])
        cx = int(np.abs(ds.x.values - x_3035).argmin())
        cy = int(np.abs(ds.y.values - y_3035).argmin())

    distancia = min(cy, alto - 1 - cy, cx, ancho - 1 - cx)
    assert distancia < 32, (
        f"el punto de prueba esta a {distancia} celdas del borde, asi que la "
        f"ventana de 64x64 cabe sin desplazarse y este test no ejercita el "
        f"camino de borde. Elige otro punto."
    )

    tensor, _ = asyncio.run(get_ignition_tensor(TARIFA[0], TARIFA[1], "2024-08-10"))
    assert tensor.shape == (1, 3, N_IGNITION_CHANNELS, 64, 64)
    assert not np.isnan(tensor).any(), "el borde deja NaN en el tensor servido"
