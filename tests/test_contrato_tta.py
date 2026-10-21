"""El contrato de `tta`: quien pueda aplicarlo tiene que declararlo.

Un checkpoint cuyo umbral se congelo promediando las ocho transformaciones y que
luego se sirve sin promediarlas tiene el umbral desplazado, y no lo dice nadie.
Es el mismo defecto que cerro la auditoria del 2026-09-23, pero mudo.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from src.models.spread_checkpoint import cargar_checkpoint, guardar_checkpoint

BASE = dict(model_state_dict={"w": torch.zeros(1)}, canales=["a", "fire_state"],
            umbral=0.5, temporal_context=3, hidden_dims=[32, 64], radio=16,
            arquitectura="convlstm")


def test_guardar_exige_declarar_tta():
    """Todo checkpoint NUEVO dice si su umbral se congelo con TTA o sin el."""
    with pytest.raises(ValueError, match="tta"):
        guardar_checkpoint(Path("/tmp/no_deberia_escribirse.pth"), **BASE)


def test_un_checkpoint_con_tta_carga_y_lo_declara(tmp_path):
    ruta = tmp_path / "con.pth"
    guardar_checkpoint(ruta, **BASE, tta=True)
    assert cargar_checkpoint(ruta)["tta"] is True


def test_un_checkpoint_legado_carga_y_NO_se_le_inventa_el_valor(tmp_path):
    """El v1 es anterior a esta clave y lo lee `explicar_propagacion_shap.py`,
    que hizo las figuras de la memoria. Tiene que seguir cargando -- pero sin
    que nadie le ponga un `tta=False` plausible: la clave queda AUSENTE, y quien
    pueda aplicar TTA se encarga de negarse."""
    ruta = tmp_path / "legado.pth"
    torch.save(dict(BASE, n_channels=2), ruta)
    ck = cargar_checkpoint(ruta)
    assert ck["umbral"] == 0.5
    assert "tta" not in ck


def test_pedir_tta_a_un_checkpoint_que_no_lo_declara_falla():
    from evaluate_spread import comprobar_tta
    with pytest.raises(RuntimeError, match="no declara"):
        comprobar_tta({"umbral": 0.5}, True)


def test_evaluar_sin_tta_un_checkpoint_legado_es_legitimo():
    """No declarar la clave y no pedir TTA es el caso del v1: no hay conflicto."""
    from evaluate_spread import comprobar_tta
    assert comprobar_tta({"umbral": 0.5}, False) is False


def test_el_valor_pedido_tiene_que_coincidir_con_el_declarado():
    from evaluate_spread import comprobar_tta
    with pytest.raises(RuntimeError, match="congelo"):
        comprobar_tta({"tta": True}, False)
    with pytest.raises(RuntimeError, match="congelo"):
        comprobar_tta({"tta": False}, True)
    assert comprobar_tta({"tta": True}, True) is True


def test_el_tta_deshace_cada_transformacion_antes_de_promediar():
    """Con un modelo que devuelve un canal invariante, promediar las ocho vistas
    tiene que recuperarlo: si una no se deshace, el promedio la emborrona."""
    from evaluate_spread import predecir_con_tta
    from train_spread import CANALES

    class Identidad(torch.nn.Module):
        def forward(self, x):
            return {"spread_probability": torch.logit(x[:, -1, :1].clamp(1e-6, 1 - 1e-6))}

    x = torch.rand(2, 3, len(CANALES), 8, 8)
    salida = predecir_con_tta(Identidad(), x, torch.device("cpu"))
    assert torch.allclose(salida, x[:, -1, :1], atol=1e-4)
