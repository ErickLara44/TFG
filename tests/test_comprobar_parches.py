"""La comprobacion de los parches de Colab detecta lo que tiene que detectar."""
import pytest
import torch

from scripts.comprobar_parches import comprobar
from src.data.data_ignition_improved import precompute_patches
from src.data.empaquetar_parches import empaquetar_mes


class _Muestras:
    def __init__(self, desvio=0.0):
        self.samples = [{"time_index": i, "y": i + 1, "x": i + 2} for i in range(3)]
        self.desvio = desvio

    def __len__(self):
        return 3

    def __getitem__(self, i):
        return torch.full((3, 2, 4, 4), 5.0 + i + self.desvio), torch.tensor([float(i == 0)])


def _generar(tmp_path, nombre, desvio=0.0):
    out, tars = tmp_path / nombre, tmp_path / f"{nombre}_tars"
    precompute_patches(_Muestras(desvio), out / "train", comprimir_x=True)
    empaquetar_mes(out, tars, 2012, 2, {"train": (0, 3)})
    return tars


def _referencia(**cambios):
    m = _Muestras()
    ref = {"meses": {"2012-02": {"train": [0, 3]}},
           "parches": {"2012-02": {"train/patch_1.pt": {
               "x": m[1][0], "y": m[1][1], "time_index": 1, "cy": 2, "cx": 3}}}}
    ref.update(cambios)
    return ref


def test_iguales_no_da_fallos(tmp_path):
    fallos, resumen = comprobar(_generar(tmp_path, "a"), _referencia())
    assert fallos == []
    assert resumen["parches_comparados"] == 1 and resumen["identicos"] == 1


def test_una_diferencia_de_redondeo_se_acepta_y_se_cuenta(tmp_path):
    fallos, resumen = comprobar(_generar(tmp_path, "a", desvio=1e-6), _referencia())
    assert fallos == [] and resumen["identicos"] == 0
    assert 0 < resumen["diferencia_maxima"] < 1e-5


def test_valores_distintos_son_un_fallo(tmp_path):
    fallos, _ = comprobar(_generar(tmp_path, "a", desvio=0.1), _referencia())
    assert len(fallos) == 1 and "patch_1.pt" in fallos[0]


def test_falta_un_mes(tmp_path):
    ref = _referencia(meses={"2012-02": {"train": [0, 3]}, "2012-03": {"train": [3, 9]}})
    fallos, _ = comprobar(_generar(tmp_path, "a"), ref)
    assert fallos == ["2012-03: falta el .tar"]


def test_recuento_distinto(tmp_path):
    ref = _referencia(meses={"2012-02": {"train": [0, 4]}})
    fallos, _ = comprobar(_generar(tmp_path, "a"), ref)
    assert len(fallos) == 1 and "3 parches" in fallos[0] and "4" in fallos[0]


@pytest.mark.parametrize("clave,valor", [("time_index", 9), ("cy", 9), ("cx", 9)])
def test_otra_muestra_en_el_mismo_numero(tmp_path, clave, valor):
    ref = _referencia()
    ref["parches"]["2012-02"]["train/patch_1.pt"][clave] = valor
    fallos, _ = comprobar(_generar(tmp_path, "a"), ref)
    assert len(fallos) == 1 and clave in fallos[0]
