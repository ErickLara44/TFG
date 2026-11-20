"""Protocolo de pixeles disjuntos (docs/diagnostico_negativos_ignicion.md).

Lo que estos tests fijan es lo unico que hace valida la comparacion: que ningun
negativo evaluado este en un pixel visto al ajustar, y que las redes filtren los
parches con la misma asignacion que las lineas base.
"""
import numpy as np
import pytest

from src.data.pliegues_pixel import (ESTATICOS, asignar_pliegues, clave_de_pixel,
                                     columnas)
from src.train import indices_del_pliegue

K = 5


def _conjunto(n_por_split=(600, 300, 300), n_pixeles_negativos=40, semilla=0):
    """Cache sintetica: los negativos repiten unos pocos pixeles, como el real."""
    rng = np.random.default_rng(semilla)
    estaticas_neg = rng.normal(size=(n_pixeles_negativos, len(ESTATICOS))).astype(np.float32)
    X, y = {}, {}
    for split, n in zip(("train", "val", "test"), n_por_split):
        x = rng.normal(size=(n, 444)).astype(np.float32)
        positivo = rng.random(n) < 1 / 3
        cual = rng.integers(0, n_pixeles_negativos, size=n)
        x[np.ix_(np.where(~positivo)[0], columnas(ESTATICOS))] = estaticas_neg[cual[~positivo]]
        X[split], y[split] = x, positivo
    return X, y


def test_la_clave_de_pixel_solo_mira_las_estaticas_del_centro():
    X, _ = _conjunto()
    otra = X["train"].copy()
    resto = [c for c in range(444) if c not in columnas(ESTATICOS)]
    otra[:, resto] += 1.0
    juntas = clave_de_pixel(np.concatenate([X["train"], otra]))
    assert (juntas[:len(otra)] == juntas[len(otra):]).all()


def test_todos_los_negativos_de_un_pixel_comparten_pliegue():
    X, y = _conjunto()
    pixel, pliegue, _ = asignar_pliegues(X, y, K)
    de_pixel = {}
    for s in X:
        for px, f in zip(pixel[s][~y[s]], pliegue[s][~y[s]]):
            assert de_pixel.setdefault(int(px), int(f)) == int(f)


def test_ningun_negativo_evaluado_esta_en_un_pixel_visto_al_ajustar():
    X, y = _conjunto()
    pixel, pliegue, _ = asignar_pliegues(X, y, K)
    for k in range(K):
        ajuste = set(pixel["train"][~y["train"] & (pliegue["train"] != k)].tolist())
        for s in ("val", "test"):
            evaluados = set(pixel[s][~y[s] & (pliegue[s] == k)].tolist())
            assert evaluados and not (evaluados & ajuste)


def test_la_asignacion_es_determinista():
    X, y = _conjunto()
    _, a, _ = asignar_pliegues(X, y, K)
    _, b, _ = asignar_pliegues(X, y, K)
    assert all((a[s] == b[s]).all() for s in a)


@pytest.fixture
def fichero_de_pliegues(tmp_path):
    ruta = tmp_path / "pliegues.npz"
    #        parche:  10      11      12      13      14      15
    np.savez(ruta,
             train_parche=np.array([10, 11, 12, 13, 14, 15]),
             train_pliegue=np.array([0, 0, 1, 1, 2, 0]),
             train_y=np.array([True, False, False, True, False, False]),
             val_parche=np.array([20, 21, 22, 23]),
             val_pliegue=np.array([0, 1, 0, 2]),
             val_y=np.array([True, True, False, False]))
    return ruta


def test_train_pierde_solo_los_negativos_del_pliegue(fichero_de_pliegues):
    # Pliegue 0: se van los negativos 11 y 15. El positivo 10, tambien del
    # pliegue 0, se queda: los positivos no se memorizan por pixel.
    assert indices_del_pliegue([10, 11, 12, 13, 14, 15], "train",
                               fichero_de_pliegues, 0) == [10, 12, 13, 14]


def test_val_se_queda_solo_con_el_pliegue(fichero_de_pliegues):
    assert indices_del_pliegue([20, 21, 22, 23], "val", fichero_de_pliegues, 0) == [20, 22]


def test_un_parche_sin_pliegue_no_se_adivina(fichero_de_pliegues):
    with pytest.raises(SystemExit, match="no tienen pliegue"):
        indices_del_pliegue([10, 99], "train", fichero_de_pliegues, 0)
