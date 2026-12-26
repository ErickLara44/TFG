"""Cada mes de parches acaba en un .tar, y la generacion se reanuda desde ahi."""
import json
import tarfile

from src.data.empaquetar_parches import empaquetar_mes, recuperar_estado


def _parches(base, split, indices):
    (base / split).mkdir(parents=True, exist_ok=True)
    for i in indices:
        (base / split / f"patch_{i}.pt").write_bytes(f"{split}{i}".encode())


def test_empaquetar_mueve_los_parches_del_mes_al_tar(tmp_path):
    out, tars = tmp_path / "out", tmp_path / "tars"
    _parches(out, "train", range(5, 8))
    empaquetar_mes(out, tars, 2012, 2, {"train": (5, 8)})
    with tarfile.open(tars / "2012-02.tar") as t:
        assert sorted(t.getnames()) == [f"train/patch_{i}.pt" for i in (5, 6, 7)]
        assert t.extractfile("train/patch_6.pt").read() == b"train6"
    assert not list((out / "train").glob("patch_*.pt"))
    assert [p.name for p in tars.iterdir()] == ["2012-02.tar"]


def test_empaquetar_no_se_lleva_parches_de_otro_mes(tmp_path):
    out, tars = tmp_path / "out", tmp_path / "tars"
    _parches(out, "train", range(0, 4))
    empaquetar_mes(out, tars, 2012, 3, {"train": (2, 4)})
    assert sorted(p.name for p in (out / "train").iterdir()) == ["patch_0.pt", "patch_1.pt"]


def test_recuperar_estado_lo_trae_de_los_tar(tmp_path):
    out, tars = tmp_path / "out", tmp_path / "tars"
    tars.mkdir()
    (tars / "estado.json").write_text(json.dumps({"meses_hechos": [[2012, 2]]}))
    assert recuperar_estado(out, tars)
    assert json.loads((out / "estado.json").read_text())["meses_hechos"] == [[2012, 2]]


def test_recuperar_estado_sin_nada_guardado(tmp_path):
    assert not recuperar_estado(tmp_path / "out", tmp_path / "tars")
    assert not (tmp_path / "out" / "estado.json").exists()
