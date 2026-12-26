"""La busqueda de la ConvLSTM elige en validacion y no repite lo hecho."""
import json

import pytest
import torch

from scripts.buscar_convlstm import (CONFIGURACIONES, argumentos, finalistas,
                                     ganadora, leer_resultados, pendientes,
                                     preparar_parches)
from src.data.data_ignition_improved import precompute_patches
from src.data.empaquetar_parches import empaquetar_mes


def _guardar(carpeta, nombre, semilla, auprc, **mas):
    (carpeta / f"metricas_{nombre}_s{semilla}.json").write_text(
        json.dumps({"auprc": auprc, "epoca_elegida": 2, **mas}))


def _ronda1(carpeta, **auprcs):
    for i, nombre in enumerate(CONFIGURACIONES):
        _guardar(carpeta, nombre, 42, auprcs.get(nombre, 0.5 + i / 1000))


def test_la_base_es_la_configuracion_de_la_memoria():
    a = argumentos("base", 42)
    pares = dict(zip(a[::2], a[1::2]))
    assert pares["--epochs"] == "30" and pares["--paciencia"] == "5"
    assert pares["--lr"] == "0.001" and pares["--weight-decay"] == "0.01"
    assert pares["--hidden"] == "64,128" and pares["--dropout"] == "0.2"
    assert pares["--calentamiento"] == "0" and pares["--batch-size"] == "16"


def test_ronda_1_es_una_semilla_por_configuracion(tmp_path):
    assert pendientes(1, tmp_path) == [(n, 42) for n in CONFIGURACIONES]


def test_no_repite_lo_que_ya_tiene_resultado(tmp_path):
    _guardar(tmp_path, "base", 42, 0.72)
    assert ("base", 42) not in pendientes(1, tmp_path)
    assert len(pendientes(1, tmp_path)) == len(CONFIGURACIONES) - 1


def test_ronda_2_pide_terminar_la_1(tmp_path):
    _guardar(tmp_path, "base", 42, 0.72)
    with pytest.raises(SystemExit, match="ronda 1"):
        pendientes(2, tmp_path)


def test_ronda_2_son_las_dos_mejores_y_la_base(tmp_path):
    _ronda1(tmp_path, pequena=0.75, lenta=0.74, base=0.60)
    assert finalistas(leer_resultados(tmp_path)) == ["base", "pequena", "lenta"]
    assert pendientes(2, tmp_path) == [(n, s) for s in (1, 2)
                                       for n in ("base", "pequena", "lenta")]


def test_gana_la_media_y_no_la_mejor_semilla(tmp_path):
    _ronda1(tmp_path, pequena=0.76, lenta=0.74, base=0.70)
    for n, vals in {"base": (0.70, 0.70), "pequena": (0.70, 0.70), "lenta": (0.74, 0.74)}.items():
        for s, v in zip((1, 2), vals):
            _guardar(tmp_path, n, s, v)
    assert ganadora(leer_resultados(tmp_path)) == "lenta"


def test_si_nada_supera_a_la_base_gana_la_base(tmp_path):
    _ronda1(tmp_path, pequena=0.76, lenta=0.74, base=0.73)
    for n, v in {"base": 0.75, "pequena": 0.70, "lenta": 0.70}.items():
        for s in (1, 2):
            _guardar(tmp_path, n, s, v)
    assert ganadora(leer_resultados(tmp_path)) == "base"


def test_sin_tres_semillas_no_hay_ganadora(tmp_path):
    _ronda1(tmp_path, pequena=0.76, lenta=0.74)
    with pytest.raises(SystemExit, match="ronda 2"):
        ganadora(leer_resultados(tmp_path))


class _Muestras:
    samples = [{"time_index": i, "y": i, "x": i} for i in range(3)]

    def __len__(self):
        return 3

    def __getitem__(self, i):
        return torch.ones(3, 2, 4, 4), torch.tensor([0.0])


@pytest.fixture
def tars(tmp_path):
    t = tmp_path / "tars"
    for anyo, split, ini in ((2020, "train", 0), (2021, "val", 0), (2023, "test", 0)):
        precompute_patches(_Muestras(), tmp_path / "out" / split, start_index=ini)
        empaquetar_mes(tmp_path / "out", t, anyo, 1, {split: (ini, ini + 3)})
    (t / "estado.json").write_text(json.dumps({"relleno": "media"}))
    return t


REF = {"meses": {"2020-01": {"train": [0, 3]}, "2021-01": {"val": [0, 3]},
                 "2023-01": {"test": [0, 3]}}, "parches": {}}


def test_preparar_extrae_solo_los_splits_pedidos(tars, tmp_path):
    d = tmp_path / "parches"
    preparar_parches(tars, REF, d, ("train", "val"))
    assert len(list((d / "train").glob("*.pt"))) == len(list((d / "val").glob("*.pt"))) == 3
    assert not (d / "test").exists()
    assert (d / "estado.json").exists()


def test_preparar_avisa_si_la_generacion_no_ha_terminado(tars, tmp_path):
    (tars / "2021-01.tar").unlink()
    with pytest.raises(SystemExit, match="faltan 1 de 2"):
        preparar_parches(tars, REF, tmp_path / "parches", ("train", "val"))


def test_preparar_detecta_un_mes_incompleto(tars, tmp_path):
    ref = {"meses": {"2020-01": {"train": [0, 4]}}, "parches": {}}
    with pytest.raises(SystemExit, match="2020-01"):
        preparar_parches(tars, ref, tmp_path / "parches", ("train",))


def test_preparar_se_puede_repetir(tars, tmp_path):
    d = tmp_path / "parches"
    preparar_parches(tars, REF, d, ("train",))
    preparar_parches(tars, REF, d, ("train", "val"))
    assert len(list((d / "val").glob("*.pt"))) == 3
