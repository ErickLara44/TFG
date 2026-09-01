"""El fichero de estadisticas debe cubrir la lista de variables que dice cubrir.

Por que existe este test: al anyadir `dist_to_roads_mean` a SPREAD_FEATURES, la
suite entera siguio en verde y el fallo solo aparecio al construir los tensores
de normalizacion de verdad --- un KeyError en tiempo de entrenamiento. Ningun
test tocaba el `spread_stats.json` real: todos usan estadisticas sinteticas, que
por construccion cubren lo que se les pida.

`build_normalization_tensors` ya falla ruidosamente cuando falta un canal
[F-08, V-08]. Lo que faltaba era que ese fallo se viera en la suite y no tres
pasos despues, cuando ya has lanzado un entrenamiento.

El test se salta solo si el fichero no esta (vive en el disco externo, junto al
resto de datos derivados), asi que no rompe en una maquina sin ese volumen
montado.
"""
import pytest

from src.data.data_prop_improved import DEFAULT_STATS_PATH, load_default_stats
from src.features import SPREAD_FEATURES, channel_names


@pytest.fixture
def stats():
    loaded = load_default_stats()
    if not loaded:
        pytest.skip(f"spread_stats.json no disponible en {DEFAULT_STATS_PATH}")
    return loaded


def test_las_stats_cubren_todos_los_canales_de_spread(stats):
    """Cada canal del tensor necesita su media y su desviacion."""
    faltan = [c for c in channel_names(SPREAD_FEATURES) if c not in stats]
    assert not faltan, (
        f"Faltan estadisticas para {len(faltan)} canales: {faltan}. "
        "Regenera con: .venv/bin/python scripts/compute_spread_stats.py --end-year 2020"
    )


def test_ninguna_desviacion_es_cero(stats):
    """Una std de 0 divide por 1e-8 y manda el canal al infinito."""
    degenerados = [
        nombre for nombre in channel_names(SPREAD_FEATURES)
        if nombre in stats and stats[nombre]["std"] <= 0.0
    ]
    assert not degenerados, (
        f"Desviacion tipica <= 0 en {degenerados}: normalizar por ese valor "
        "produce infinitos o NaN en el tensor de entrada."
    )


def test_los_tensores_de_normalizacion_se_construyen(stats):
    """La comprobacion de extremo a extremo: lo que hace el entrenamiento."""
    from src.data.data_prop_improved import build_normalization_tensors

    mean_t, std_t = build_normalization_tensors(
        SPREAD_FEATURES, stats, include_fire_state=True
    )
    esperados = len(channel_names(SPREAD_FEATURES)) + 1  # +1 = fire_state
    assert mean_t.shape[2] == esperados
    assert std_t.shape[2] == esperados
