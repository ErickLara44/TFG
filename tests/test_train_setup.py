"""El montaje del entrenamiento: donde se junta todo lo corregido.

Los dos fallos que fija este fichero no daban error, daban resultados. Por eso
tienen test y el resto de la configuracion no.
"""
import json

import pytest
import torch

from src.features import IGNITION_CHANNELS, N_IGNITION_CHANNELS
from src.train import cargar_stats, indices_existentes


def test_indices_se_leen_del_disco_no_se_suponen(tmp_path):
    """range(n_ficheros) rompe con huecos, y los parches reales los tienen.

    Medido en la generacion: 3.577 indices ausentes de 94.365 en train. Con
    `range` se pedirian ficheros inexistentes y se dejarian fuera los de indice
    alto. [R57]
    """
    for i in (0, 1, 5, 9):          # faltan el 2, 3, 4, 6, 7, 8
        (tmp_path / f"patch_{i}.pt").write_bytes(b"x")

    idx = indices_existentes(tmp_path)

    assert idx == [0, 1, 5, 9], f"esperaba los ids reales, salieron {idx}"
    assert idx != list(range(len(idx))), (
        "si esto coincide con range(), el test no discrimina"
    )


def test_ficheros_con_nombre_raro_no_rompen(tmp_path):
    (tmp_path / "patch_3.pt").write_bytes(b"x")
    (tmp_path / "patch_abc.pt").write_bytes(b"x")
    (tmp_path / "patch_.pt").write_bytes(b"x")

    assert indices_existentes(tmp_path) == [3]


def test_los_canales_del_modelo_son_los_del_tensor():
    """El modelo se construia con len(IGNITION_FEATURES), que cuenta VARIABLES.

    Las dos direcciones de viento se expanden a seno y coseno, asi que hay dos
    canales mas que variables. El modelo se habria construido con dos entradas
    de menos. [R57]
    """
    from src.features import IGNITION_FEATURES

    assert N_IGNITION_CHANNELS == len(IGNITION_CHANNELS)
    assert N_IGNITION_CHANNELS != len(IGNITION_FEATURES), (
        "si estos coinciden, el error original ya no se puede reproducir y "
        "este test deja de proteger nada"
    )
    assert N_IGNITION_CHANNELS == len(IGNITION_FEATURES) + 2


def test_sin_estadisticas_falla_en_vez_de_seguir(monkeypatch, tmp_path):
    """Antes avisaba y continuaba con stats=None: el tensor entraba sin
    normalizar y LAI perdia la media con la que se rellenan sus huecos. [R57]"""
    import src.train as train

    monkeypatch.setattr(train, "DEFAULT_STATS_PATH", tmp_path / "no_existe.json")
    with pytest.raises(SystemExit, match="estadisticas"):
        cargar_stats()


def test_estadisticas_incompletas_fallan(monkeypatch, tmp_path):
    """Cubrir 30 de 37 canales es peor que no cubrir ninguno: pasa inadvertido."""
    import src.train as train

    p = tmp_path / "parciales.json"
    p.write_text(json.dumps({c: {"mean": 0.0, "std": 1.0}
                             for c in IGNITION_CHANNELS[:-3]}))
    monkeypatch.setattr(train, "DEFAULT_STATS_PATH", p)
    with pytest.raises(SystemExit, match="no cubren"):
        cargar_stats()


def test_los_parches_ilegibles_se_descartan(tmp_path, monkeypatch):
    """El disco tiene bloques danyados; un parche ilegible reventaria el
    entrenamiento a mitad de epoca. Se descartan y se informa. [R58]"""
    import src.train as train

    split = tmp_path / "train"
    split.mkdir()
    for i in range(5):
        (split / f"patch_{i}.pt").write_bytes(b"x")
    # el 2 figura en la lista de exclusiones que escribio la verificacion
    (tmp_path / train.FICHERO_EXCLUSIONES).write_text('{"train": [2]}')

    idx = indices_existentes(split, verbose=False)

    assert idx == [0, 1, 3, 4], f"el 2 debia descartarse, salio {idx}"


def test_sin_lista_de_exclusiones_no_falla(tmp_path):
    """La lista es opcional: si no se ha corrido la verificacion, se usa solo
    el filtro por stat()."""
    split = tmp_path / "train"
    split.mkdir()
    (split / "patch_7.pt").write_bytes(b"x")

    assert indices_existentes(split, verbose=False) == [7]
