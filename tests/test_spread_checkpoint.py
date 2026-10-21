"""El checkpoint de propagacion debe declarar que es.

Defecto raiz de la auditoria: los cinco .pth heredados son OrderedDict de 50
claves con CERO claves no-tensor. Ni umbral, ni canales, ni arquitectura. Por eso
src/api/inference.py tiene que fijar input_channels=12 a mano, y por eso el orden
de canales del modelo servido solo existe escrito a mano en tres ficheros.
"""
import pytest
import torch

from src.models.spread_checkpoint import cargar_checkpoint, guardar_checkpoint

CANALES = ["elevation_mean", "FWI", "fire_state"]


def _completo(**cambios):
    d = dict(model_state_dict={"w": torch.zeros(1)}, canales=CANALES, umbral=0.31,
             temporal_context=3, hidden_dims=[32, 64], radio=16,
             prevalencia_entrenamiento=0.00227, calibracion=None,
             # Obligatoria al guardar desde el v2: un checkpoint dice si su
             # umbral se congelo promediando las ocho vistas diedricas.
             tta=False,
             # Obligatoria al guardar desde las ablaciones: el servicio y la
             # evaluacion construyen el modelo por ella.
             arquitectura="convlstm")
    d.update(cambios)
    return d


def test_un_checkpoint_completo_va_y_vuelve(tmp_path):
    """Lo que se guarda es lo que se lee, sin que nadie tenga que saberlo aparte."""
    p = tmp_path / "m.pth"
    guardar_checkpoint(p, **_completo())

    ck = cargar_checkpoint(p)

    assert ck["canales"] == CANALES
    assert ck["umbral"] == pytest.approx(0.31)
    assert ck["n_channels"] == 3, "se deriva de la lista, no se declara aparte"


@pytest.mark.parametrize("falta", ["canales", "umbral", "temporal_context",
                                   "hidden_dims", "radio"])
def test_un_checkpoint_al_que_le_falta_algo_no_se_carga(tmp_path, falta):
    """Reconstruir con un valor por defecto plausible es el defecto que R15 cerro.

    `ck.get("hidden_dims", [64, 128])` devuelve justo la arquitectura por defecto
    del entrenador, asi que un checkpoint de otra version monta el modelo
    equivocado y nada falla.
    """
    p = tmp_path / "m.pth"
    datos = _completo()
    del datos[falta]
    torch.save(datos, p)

    with pytest.raises(RuntimeError, match=falta):
        cargar_checkpoint(p)


def test_el_numero_de_canales_no_puede_contradecir_a_la_lista(tmp_path):
    """Dos fuentes de verdad para el mismo numero es como se desincronizan."""
    p = tmp_path / "m.pth"
    datos = _completo()
    datos["n_channels"] = 12          # miente: la lista tiene 3
    torch.save(datos, p)

    with pytest.raises(RuntimeError, match="n_channels"):
        cargar_checkpoint(p)


def test_el_checkpoint_guarda_su_propia_huella(tmp_path):
    """El .pth no viaja en git: la huella es lo que ata un numero a un fichero."""
    p = tmp_path / "m.pth"
    guardar_checkpoint(p, **_completo())

    ck = cargar_checkpoint(p)

    assert len(ck["sha256"]) == 64
