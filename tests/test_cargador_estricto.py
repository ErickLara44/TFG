"""El cargador de parches: reintenta el mismo fichero, cuenta bien y avisa.

Hallazgos de la auditoria del 21-11 (C4 y M5 del informe del 22-09, abiertos):
- un fallo transitorio con la carpeta presente se sustituia por el vecino al
  primer intento; el 25-09 hubo tormentas de 5.187 y 7.433 fallos de 13.059;
- el tope del 1 % se contaba por worker sobre el split entero: con 4 workers
  toleraba el 4 %;
- nadie leia `_sustituidos`: «se cuenta y se avisa» no avisaba;
- la evaluacion de test sustituia en silencio y reportaba n como si nada.
"""
import pytest
import torch

import src.data.data_ignition_improved as dii
from src.features import N_IGNITION_CHANNELS


def _ds(tmp_path, n=20, **kw):
    for i in range(n):
        torch.save({"x": torch.full((3, N_IGNITION_CHANNELS, 4, 4), float(i)),
                    "y": torch.tensor([0.0])}, tmp_path / f"patch_{i}.pt")
    ds = dii.PrecomputedIgnitionDataset(tmp_path, list(range(n)), stats=None, **kw)
    ds.ESPERAS_REINTENTO = (0.0, 0.0, 0.0)
    return ds


def test_un_fallo_transitorio_relee_el_mismo_parche(tmp_path, monkeypatch):
    ds = _ds(tmp_path)
    real, fallos = torch.load, {"n": 0}

    def load_inestable(ruta, *a, **k):
        if str(ruta).endswith("patch_3.pt") and fallos["n"] < 2:
            fallos["n"] += 1
            raise OSError("el disco no entrega el bloque ahora")
        return real(ruta, *a, **k)

    monkeypatch.setattr(torch, "load", load_inestable)
    datos, real_idx = ds._cargar_con_reintento(3)
    assert real_idx == 3 and float(datos["x"].flatten()[0]) == 3.0
    assert ds._sustituidos == set()


def test_el_tope_se_reparte_entre_los_workers(tmp_path, monkeypatch):
    """400 parches, 1 % = 4. Con 4 workers, cada uno solo puede sustituir 1."""
    ds = _ds(tmp_path, n=400)
    for i in (10, 20):
        (tmp_path / f"patch_{i}.pt").write_bytes(b"basura")

    class Info:
        num_workers = 4
    monkeypatch.setattr(dii, "get_worker_info", lambda: Info())
    ds._cargar_con_reintento(10)
    with pytest.raises(RuntimeError, match="degradando"):
        ds._cargar_con_reintento(20)


def test_cada_sustitucion_se_avisa(tmp_path, capsys):
    ds = _ds(tmp_path)
    (tmp_path / "patch_5.pt").write_bytes(b"basura")
    ds._cargar_con_reintento(5)
    assert "patch_5" in capsys.readouterr().err


def test_en_modo_estricto_no_se_sustituye(tmp_path):
    """La evaluacion de test: una muestra duplicada en el sitio de una perdida
    cambia la cifra de la memoria. Ahi se para."""
    ds = _ds(tmp_path, sustituir=False)
    (tmp_path / "patch_5.pt").write_bytes(b"basura")
    with pytest.raises(RuntimeError, match="patch_5"):
        ds._cargar_con_reintento(5)
