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


def test_el_conversor_da_los_tres_vectores():
    """mean, std y fill salen del mismo sitio.

    Tenerlos separados fue lo que rompio el entrenamiento: el constructor de
    PrecomputedIgnitionDataset esperaba el JSON por canal y __getitem__ los
    arrays, asi que el primer parche reventaba con KeyError('mean'). [R59]
    """
    from src.data.data_ignition_improved import build_channel_stats_arrays
    from src.features import IGNITION_FEATURES

    stats = {c: {"mean": 1.0, "std": 2.0} for c in IGNITION_CHANNELS}
    out = build_channel_stats_arrays(IGNITION_FEATURES, stats)

    assert set(out) == {"mean", "std", "fill"}
    for k in out:
        assert len(out[k]) == N_IGNITION_CHANNELS, f"{k} no cubre todos los canales"


def test_las_dinamicas_continuas_reciben_su_media_y_el_resto_cero():
    """Las dinamicas continuas (LAI desde [R56]; la meteorologia y el resto de la
    vegetacion desde el 21-11, ver tests/test_relleno_ignicion.py) reciben la
    media del canal. Proporciones, booleanos y calendario siguen a 0.0 crudo."""
    from src.data.data_ignition_improved import build_channel_stats_arrays
    from src.features import IGNITION_FEATURES, REGISTRY

    stats = {c: {"mean": 7.0, "std": 1.0} for c in IGNITION_CHANNELS}
    fill = build_channel_stats_arrays(IGNITION_FEATURES, stats)["fill"]

    for j, c in enumerate(IGNITION_CHANNELS):
        base = c.rsplit("_sin", 1)[0].rsplit("_cos", 1)[0]
        esperado = 7.0 if REGISTRY.get(base) and REGISTRY[base].nan_neutral else 0.0
        assert float(fill[j]) == esperado, c
    assert float(fill[IGNITION_CHANNELS.index("LAI")]) == 7.0
    assert float(fill[IGNITION_CHANNELS.index("surface_pressure_mean")]) == 7.0
    assert float(fill[IGNITION_CHANNELS.index("CLC_2018_forest_proportion")]) == 0.0


def _dataset_falso(tmp_path, n=20):
    """Parches minimos con la forma real, para probar la sustitucion."""
    import torch
    from src.data.data_ignition_improved import PrecomputedIgnitionDataset

    for i in range(n):
        torch.save({"x": torch.zeros(3, N_IGNITION_CHANNELS, 64, 64),
                    "y": torch.tensor([0.0])}, tmp_path / f"patch_{i}.pt")
    ds = PrecomputedIgnitionDataset(tmp_path, list(range(n)), stats=None)
    ds.ESPERAS_REINTENTO = (0.0,)     # sin esperas reales en los tests
    return ds


def test_un_parche_ilegible_no_mata_el_entrenamiento(tmp_path):
    """El disco pierde bloques DURANTE la epoca. Un OSError en un lector
    paralelo mataba el proceso entero: asi se perdieron dos horas. [R60]"""
    ds = _dataset_falso(tmp_path)
    (tmp_path / "patch_5.pt").write_bytes(b"basura que no es un tensor")

    x, y = ds[5]                      # antes: excepcion y proceso muerto

    assert x.shape == (3, N_IGNITION_CHANNELS, 64, 64)
    assert 5 in ds._sustituidos, "la sustitucion debe quedar registrada"


def test_demasiados_ilegibles_paran_el_entrenamiento(tmp_path):
    """Sustituir sin limite daria un dataset de tamanyo efectivo desconocido.
    Pasado el umbral hay que enterarse, no seguir. [R60]"""
    ds = _dataset_falso(tmp_path, n=20)
    for i in range(10):
        (tmp_path / f"patch_{i}.pt").write_bytes(b"basura")

    with pytest.raises(RuntimeError, match="degradando"):
        for i in range(20):
            ds[i]
