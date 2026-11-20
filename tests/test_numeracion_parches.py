"""Un parche que no se puede guardar no puede corromper la numeracion.

Defecto que fija este test: `precompute_patches` escribia en
`start_index + i` pero devolvia `saved_count`, que NO se incrementa cuando el
guardado falla. El llamante avanzaba el contador global por `saved_count`, asi
que tras un fallo el mes siguiente empezaba en un indice ya ocupado. El guardia
`if save_path.exists(): continue` lo saltaba en silencio y lo contaba como
guardado: se perdian muestras del mes nuevo y se duplicaban las del anterior.

No llego a dispararse en la corrida de 2026-09-22 (cero errores en el log, y
94.365/24.309/13.059 cuadran exactos con el disco), pero queda armado para
cualquier re-ejecucion sobre un disco que ya ha perdido bloques antes.
"""
import pytest
import torch

from src.data.data_ignition_improved import precompute_patches, SoporteDegradado


class _DatasetFalso:
    """Minimo que precompute_patches necesita: __len__, __getitem__ y .samples."""

    def __init__(self, n):
        self.n = n
        self.samples = [{"time_index": i, "y": i, "x": i} for i in range(n)]

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return torch.zeros(3, 2, 4, 4), torch.tensor([float(i % 2)])


def test_sin_fallos_consume_lo_que_guarda(tmp_path):
    res = precompute_patches(_DatasetFalso(5), tmp_path, start_index=0)
    assert res["consumidos"] == 5
    assert res["guardados"] == 5
    assert res["fallidos"] == []


def test_un_fallo_no_desplaza_la_numeracion(tmp_path, monkeypatch):
    real = torch.save

    def save_que_falla(obj, path, *a, **k):
        if "patch_2.pt" in str(path):
            raise OSError("el disco no entrega el bloque")
        return real(obj, path, *a, **k)

    monkeypatch.setattr(torch, "save", save_que_falla)
    res = precompute_patches(_DatasetFalso(5), tmp_path, start_index=0)

    assert res["guardados"] == 4
    assert len(res["fallidos"]) == 1
    assert res["consumidos"] == 5, (
        "el siguiente bloque debe empezar en 5, no en 4: arrancar en 4 pisaria "
        "patch_4.pt, que ya existe, y se saltaria en silencio"
    )


def test_mas_del_1_porciento_de_fallos_aborta(tmp_path, monkeypatch):
    """Si mas del 1% de los parches fallan, la generacion se detiene.

    Defecto que fija este test: sin la excepcion SoporteDegradado, el fallo
    del umbral se capturaba silenciosamente en el bucle mensual de
    scripts/precompute_data.py, que envuelve todo en `except Exception`.
    El mes se saltaba, el estado NO se escribia, y la proxima ejecucion
    repetiria el intento en vano sobre un disco con bloques malos.
    """
    real = torch.save

    def save_que_falla_mucho(obj, path, *a, **k):
        # Para dataset de 5 items: tope = max(1, int(0.01*5)) = 1
        # Entonces 2+ fallos disparan el error (>1)
        if any(n in str(path) for n in ("patch_1.pt", "patch_3.pt")):
            raise OSError("el disco se esta degradando")
        return real(obj, path, *a, **k)

    monkeypatch.setattr(torch, "save", save_que_falla_mucho)
    with pytest.raises(SoporteDegradado):
        precompute_patches(_DatasetFalso(5), tmp_path, start_index=0)


def test_un_guardado_cortado_no_deja_un_parche_que_parezca_valido(tmp_path, monkeypatch):
    """El disco externo se desconecta (dos veces el 20-11). Si el corte cae a mitad
    de un torch.save, quedaba un patch_k.pt truncado, y al reanudar el guardia
    `if save_path.exists()` lo daba por bueno. Se escribe a un temporal y se
    renombra: o el parche esta entero o no existe."""
    real = torch.save

    def save_cortado(obj, path, *a, **k):
        if "patch_2.pt" in str(path):
            with open(path, "wb") as f:
                f.write(b"medio fich")
            raise OSError("el disco ha desaparecido")
        return real(obj, path, *a, **k)

    monkeypatch.setattr(torch, "save", save_cortado)
    res = precompute_patches(_DatasetFalso(5), tmp_path, start_index=0)

    assert not (tmp_path / "patch_2.pt").exists()
    assert sorted(p.name for p in tmp_path.glob("patch_*.pt")) == [
        "patch_0.pt", "patch_1.pt", "patch_3.pt", "patch_4.pt"]
    assert res["fallidos"][0]["indice"] == 2
