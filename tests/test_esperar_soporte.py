"""El disco externo se desmonta cada pocos minutos (20/21-11) y vuelve solo.

Durante el corte, `/Volumes/Erick /...` deja de existir y TODAS las lecturas
fallan. Contarlas como parches ilegibles hace que cualquier lector supere el 1 %
en segundos y aborte: un entrenamiento de 10 h no llegaria nunca al final. Un
fichero que falla con su carpeta presente es un bloque danyado (se cuenta); con
la carpeta ausente es un desmontaje (se espera y se reintenta el MISMO fichero).
"""
import threading
import time

import pytest
import torch

from src.paths import esperar_soporte
from src.data.data_ignition_improved import PrecomputedIgnitionDataset


def _volver_tras(segundos, origen, destino):
    def mover():
        time.sleep(segundos)
        origen.rename(destino)
    t = threading.Thread(target=mover)
    t.start()
    return t


def test_con_la_carpeta_presente_no_espera(tmp_path):
    assert esperar_soporte(tmp_path, intervalo=0.01) is False


def test_espera_a_que_la_carpeta_vuelva(tmp_path):
    d = tmp_path / "disco"
    fuera = tmp_path / "fuera"
    fuera.mkdir()
    t = _volver_tras(0.2, fuera, d)
    assert esperar_soporte(d, intervalo=0.02, asentar=0) is True
    t.join()
    assert d.exists()


def test_si_no_vuelve_falla_en_vez_de_esperar_para_siempre(tmp_path):
    with pytest.raises(RuntimeError, match="no ha vuelto"):
        esperar_soporte(tmp_path / "nunca", max_espera_s=0.1, intervalo=0.02)


def test_un_desmontaje_no_cuenta_como_parches_ilegibles(tmp_path):
    split = tmp_path / "train"
    split.mkdir()
    for i in range(3):
        torch.save({"x": torch.full((3, 2, 4, 4), float(i)), "y": torch.tensor([0.0]),
                    "time_index": 0, "cy": 0, "cx": 0}, split / f"patch_{i}.pt")
    ds = PrecomputedIgnitionDataset(split, indices=[0, 1, 2])
    ds.ESPERA_SOPORTE = {"intervalo": 0.02, "asentar": 0}

    fuera = tmp_path / "fuera"
    split.rename(fuera)                    # el disco se desmonta
    t = _volver_tras(0.2, fuera, split)    # y vuelve
    datos, real_idx = ds._cargar_con_reintento(1)
    t.join()

    assert real_idx == 1, "debe leer el MISMO parche, no sustituirlo por un vecino"
    assert float(datos["x"][0, 0, 0, 0]) == 1.0
    assert ds._sustituidos == set()
