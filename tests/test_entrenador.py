"""Contratos del entrenador unico.

Defectos que fijan estos tests:

  1. El modelo se elegia por F1 con el umbral reajustado sobre validacion en
     cada epoca. Umbral y modelo salian de los mismos datos con los que se
     reportaba, asi que el F1 no era un estimador insesgado. Medido sobre el
     historial real: la val_loss minima estaba en la epoca 3 (0,4181) y el
     checkpoint guardado es el de la epoca 20 (0,6110), un 46% peor.

  2. `precision_recall_curve` devuelve `thresholds` con longitud n-1 y
     `precision`/`recall` con longitud n. RULING R12: el IndexError que el
     recorte `f1[:-1]` parecia evitar resulto ser inalcanzable con datos
     reales -- el punto final sintetico de la curva tiene F1=0 siempre, y el
     primer umbral real tiene F1>0 en cuanto hay al menos un positivo, asi
     que el argmax nunca cae al final. Lo que
     test_precision_recall_curve_devuelve_un_umbral_menos fija de verdad es
     el contrato de longitudes de sklearn del que depende el recorte: si una
     version futura de scikit-learn lo cambia, el recorte deja de significar
     lo que dice significar.

  3. `np.random.default_rng(42)` se creaba en el constructor del dataset, antes
     del fork. Los cuatro workers heredaban el mismo estado y producian la
     misma secuencia de augmentaciones. RULING R9: el guardia perezoso del
     dataset no basta porque `main()` toca datasets["train"] en el proceso
     padre (sonda x0, muestreo de pos_weight) antes de que exista ningun
     worker, asi que `self._rng` ya esta materializado cuando el worker nace.
     `reiniciar_rng_del_worker` reasigna el RNG DENTRO del worker sin
     condiciones, vía `worker_init_fn`.

  4. Nada probaba las claves exactas del checkpoint, y las tareas 5, 6 y 12
     dependen de ellas. En particular `cuantiles` debe usar las claves
     literales "q90"/"q99": `str(0.90)` da "0.9", que es la ambiguedad que
     haria caer al consumidor (la API) a un valor por defecto sin avisar.

  5. El mejor estado vivia solo en RAM hasta salir del bucle de epocas. La
     corrida unica son ~25 h y un fallo en la penultima epoca no dejaba nada
     recuperable en disco. RULING R31.
"""
import sys

import numpy as np
import pytest
import torch
from sklearn.metrics import precision_recall_curve

from src.data.data_ignition_improved import semilla_de_worker
from src.models.ignition import RobustFireIgnitionModel
from src.features import N_IGNITION_CHANNELS
from src.train import (cargar_checkpoint, elegir_umbral, guardar_checkpoint,
                       reiniciar_rng_del_worker)


class _Info:
    def __init__(self, id, dataset=None):
        self.id = id
        self.dataset = dataset


class _DatasetFalso:
    """Sustituto minimo: solo necesita un atributo `_rng` que sea sustituible."""
    def __init__(self, rng_inicial):
        self._rng = rng_inicial


def test_sin_workers_la_semilla_es_la_base(monkeypatch):
    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: None)
    assert semilla_de_worker(42) == 42


def test_cada_worker_recibe_una_semilla_distinta(monkeypatch):
    vistas = set()
    for wid in range(4):
        monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda w=wid: _Info(w))
        vistas.add(semilla_de_worker(42))
    assert len(vistas) == 4, f"los workers comparten semilla: {vistas}"


def test_reiniciar_rng_del_worker_sustituye_un_rng_ya_materializado(monkeypatch):
    """Este es el caso que estaba roto: el padre ya habia creado `_rng`
    (heredando `default_rng(42)`) antes de que el worker arrancara, y el
    guardia `if self._rng is None` de la dataset nunca volvia a dispararse.
    `reiniciar_rng_del_worker` debe pisar ese RNG sin mirar si ya existia."""
    # worker_id=2 (no 0): con id 0, semilla_de_worker(42) da 42, la misma
    # semilla que el padre heredado, y el test no distinguiria "se reasigno"
    # de "no se reasigno nunca".
    rng_del_padre = np.random.default_rng(42)
    flujo_heredado = rng_del_padre.random(5)  # lo que saldria si NO se reasigna

    ds = _DatasetFalso(np.random.default_rng(42))  # simula la herencia por fork
    monkeypatch.setattr(torch.utils.data, "get_worker_info",
                        lambda: _Info(2, dataset=ds))

    reiniciar_rng_del_worker(2)

    assert ds._rng is not None
    flujo_tras_reinicio = ds._rng.random(5)
    assert not np.allclose(flujo_tras_reinicio, flujo_heredado), (
        "el worker sigue emitiendo la secuencia heredada del padre"
    )


def test_workers_distintos_producen_primeros_valores_distintos(monkeypatch):
    """La consecuencia observable del defecto: los cuatro workers emitian
    identica secuencia de augmentaciones. Tras el arreglo, dos ids de worker
    distintos deben divergir desde el primer valor."""
    primeros = []
    for wid in (0, 1):
        ds = _DatasetFalso(np.random.default_rng(42))  # mismo estado heredado
        monkeypatch.setattr(torch.utils.data, "get_worker_info",
                            lambda w=wid: _Info(w, dataset=ds))
        reiniciar_rng_del_worker(wid)
        primeros.append(ds._rng.random())

    assert primeros[0] != primeros[1], (
        f"dos workers distintos dieron el mismo primer valor: {primeros}"
    )


def test_el_umbral_sale_del_mejor_f1():
    """Caso separable: el umbral debe caer entre las dos nubes."""
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=float)
    p = np.array([0.05, 0.1, 0.15, 0.2, 0.8, 0.85, 0.9, 0.95])
    umbral, f1 = elegir_umbral(y, p)
    assert 0.2 < umbral <= 0.8, umbral
    assert f1 == pytest.approx(1.0)


def test_precision_recall_curve_devuelve_un_umbral_menos():
    """RULING R12, sustituye a R10: el `IndexError` que `f1[:-1]` parece
    evitar en `elegir_umbral` es inalcanzable con datos reales. El punto
    final que anyade `precision_recall_curve` es siempre (precision=1,
    recall=0), asi que su F1 es exactamente 0; y en el primer umbral real
    (el mas bajo) todo se predice positivo, con lo que recall=1 y
    precision=prevalencia>0 en cuanto existe algun positivo, asi que F1 ahi
    es siempre mayor que 0. El indice 0 le gana al ultimo siempre. Medido
    sobre 17.980 casos aleatorios mas uno adversarial construido a mano:
    el argmax nunca cae en el ultimo indice.

    Lo que este test fija no es esa entrada imposible, sino el contrato de
    longitudes de sklearn del que depende el recorte `f1[:-1]`: si una
    version futura de scikit-learn deja de devolver `thresholds` un elemento
    mas corto que `precision`/`recall`, el recorte deja de alinear el argmax
    con `thresholds` y este test debe fallar primero.
    """
    rng = np.random.default_rng(42)
    casos = [
        (np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=float),
         np.array([0.05, 0.1, 0.15, 0.2, 0.8, 0.85, 0.9, 0.95])),
        ((rng.random(50) > 0.5).astype(float), rng.random(50)),
        (np.array([1.0]), np.array([0.5])),
    ]
    for y, p in casos:
        precision, recall, thresholds = precision_recall_curve(y, p)
        assert len(thresholds) == len(precision) - 1 == len(recall) - 1, (
            f"contrato de longitudes roto: thresholds={len(thresholds)}, "
            f"precision={len(precision)}, recall={len(recall)}"
        )


def test_guardar_checkpoint_conserva_las_claves_exactas(tmp_path):
    """RULING R11: las tareas 5, 6 y 12 leen el checkpoint por estas claves
    exactas. `cuantiles` debe usar las claves literales "q90"/"q99": si en
    algun momento se escribieran como `str(0.90)`/`str(0.99)` ("0.9"/"0.99"),
    el consumidor (la API) no encontraria la clave que busca y caeria a un
    valor por defecto sin que nada avisara del desajuste."""
    # hidden_dims=4: con menos, SpatialAttention hace channels // 4 == 0 y
    # construye un Conv2d de tamanyo cero (ruido, no error, pero evitable).
    model = RobustFireIgnitionModel(num_input_channels=2, temporal_context=1,
                                    hidden_dims=[4, 4])

    path = tmp_path / "checkpoint.pth"
    guardar_checkpoint(path, model, umbral=0.37, auprc=0.5123, epoch=3,
                       cuantiles={"q90": 0.61, "q99": 0.94})

    checkpoint = torch.load(path, weights_only=False)

    claves_esperadas = {
        "model_state_dict", "umbral", "auprc", "epoch", "cuantiles",
        "n_channels", "temporal_context", "hidden_dims", "canales",
        "arquitectura", "relleno", "clc", "retardo_vegetacion", "radio_fuego_activo",
    }
    assert set(checkpoint) == claves_esperadas, set(checkpoint)
    assert set(checkpoint["cuantiles"]) == {"q90", "q99"}, checkpoint["cuantiles"]


def test_el_checkpoint_se_relee_con_su_propia_arquitectura(tmp_path):
    """El lector y el escritor del contrato viven en el mismo fichero para que
    no diverjan. Este test es la prueba de esa union: lo escrito por
    `guardar_checkpoint` se relee con `cargar_checkpoint` y reconstruye el
    modelo con la arquitectura que el propio checkpoint declara, sin que el
    consumidor tenga que adivinar canales ni hidden_dims. La divergencia que
    esto previene no falla ruidosamente: construye una arquitectura distinta y
    carga en ella los pesos que encajen."""
    model = RobustFireIgnitionModel(num_input_channels=N_IGNITION_CHANNELS,
                                    temporal_context=2, hidden_dims=[4, 8])
    path = tmp_path / "checkpoint.pth"
    guardar_checkpoint(path, model, umbral=0.42, auprc=0.31, epoch=5,
                       cuantiles={"q90": 0.6, "q99": 0.9})

    releido, ck = cargar_checkpoint(path, torch.device("cpu"))

    assert releido.num_input_channels == N_IGNITION_CHANNELS
    assert releido.temporal_context == 2
    assert list(releido.multi_scale_lstm.hidden_dims) == [4, 8]
    assert ck["umbral"] == 0.42
    for (n1, p1), (n2, p2) in zip(model.state_dict().items(),
                                  releido.state_dict().items()):
        assert n1 == n2
        assert torch.equal(p1, p2), n1


def test_cargar_checkpoint_rechaza_un_formato_anterior(tmp_path):
    """Un .pth que es solo un state_dict -- el formato de antes del contrato --
    no se puede situar: no dice cuantos canales espera. Cargarlo 'a ver si
    cuela' es como se entrenaron modelos de 35 canales y se evaluaron como si
    fueran de 37."""
    path = tmp_path / "viejo.pth"
    torch.save({"conv.weight": torch.zeros(1)}, path)
    with pytest.raises(SystemExit):
        cargar_checkpoint(path, torch.device("cpu"))


def test_el_mejor_estado_sobrevive_a_un_fallo_antes_del_guardado_final(tmp_path, monkeypatch):
    """RULING R31: `mejor_estado` vivia SOLO en RAM y el .pth no se escribia
    hasta salir del bucle de epocas. La corrida unica son ~25 h: un fallo en la
    epoca 14 de 15 (OOM, cierre, disco) tiraba todo el computo sin dejar nada
    recuperable en disco. Ahora cada mejora de AUPRC se persiste en un fichero
    parcial. Este test simula ese fallo: rompe el guardado final y comprueba
    que el mejor estado sigue en disco y se puede CARGAR en el modelo real."""
    from src import config, train as mod_train
    from src.features import IGNITION_CHANNELS, N_IGNITION_CHANNELS

    # Parches sinteticos con el formato real: x (T, C, H, W), y (1,)
    raiz = tmp_path / "parches"
    rng = np.random.default_rng(42)
    for split, n in (("train", 8), ("val", 8)):
        d = raiz / split
        d.mkdir(parents=True)
        for i in range(n):
            x = rng.normal(size=(3, N_IGNITION_CHANNELS, 64, 64)).astype("float32")
            torch.save({"x": torch.from_numpy(x),
                        "y": torch.tensor([float(i % 2)]),
                        "time_index": i, "cy": 100, "cx": 100},
                       d / f"patch_{i}.pt")

    modelos = tmp_path / "modelos"
    salidas = tmp_path / "salidas"
    modelos.mkdir()
    salidas.mkdir()
    monkeypatch.setattr(config, "MODELS_DIR", modelos)
    monkeypatch.setattr(config, "OUTPUTS_DIR", salidas)
    monkeypatch.setattr(mod_train, "cargar_stats",
                        lambda: {c: {"mean": 0.0, "std": 1.0}
                                 for c in IGNITION_CHANNELS})

    # El fallo: el guardado final revienta, como reventaria un OOM o un corte.
    def revienta(*a, **k):
        raise RuntimeError("fallo simulado antes del guardado final")
    monkeypatch.setattr(mod_train, "guardar_checkpoint", revienta)

    monkeypatch.setattr(sys, "argv",
                        ["src.train", "--patches", str(raiz), "--epochs", "1",
                         "--batch-size", "2", "--workers", "0"])

    with pytest.raises(RuntimeError, match="fallo simulado"):
        mod_train.main()

    parcial = modelos / "ignition_convlstm_v2_parcial.pth"
    assert parcial.exists(), (
        "sin fichero parcial, un fallo antes del guardado final pierde "
        "todo el entrenamiento")

    ck = torch.load(parcial, map_location="cpu", weights_only=False)
    assert set(ck) == {"model_state_dict", "auprc", "epoch", "historial",
                      "arquitectura"}, set(ck)
    # Y que de verdad se reconstruye el modelo, no solo que el fichero exista.
    m = RobustFireIgnitionModel(num_input_channels=N_IGNITION_CHANNELS,
                                temporal_context=3, hidden_dims=[64, 128])
    m.load_state_dict(ck["model_state_dict"])


def _parches_sinteticos(raiz, n=8):
    """Parches con el formato real: x (T, C, 64, 64), y (1,)."""
    from src.features import N_IGNITION_CHANNELS
    rng = np.random.default_rng(42)
    for split in ("train", "val"):
        d = raiz / split
        d.mkdir(parents=True)
        for i in range(n):
            x = rng.normal(size=(3, N_IGNITION_CHANNELS, 64, 64)).astype("float32")
            torch.save({"x": torch.from_numpy(x), "y": torch.tensor([float(i % 2)]),
                        "time_index": i, "cy": 100, "cx": 100},
                       d / f"patch_{i}.pt")


def test_finalizar_desde_parcial_produce_un_checkpoint_con_umbral(tmp_path, monkeypatch):
    """RULING R32: el disco externo se desconecto en la epoca 7 y dejo el mejor
    estado en el parcial, pero SIN umbral: el umbral se elige al cerrar la
    corrida y ese cierre no llego. Un parcial no lo puede consumir
    evaluate_ignition.py, que exige umbral, n_channels, temporal_context y
    hidden_dims. `--finalizar-desde` cierra la corrida por el MISMO camino que
    una completa (la funcion `finalizar`), para que el criterio del umbral no
    tenga dos implementaciones divergentes. Este test comprueba que el
    checkpoint resultante cumple el contrato entero y que el historial real de
    la corrida sobrevive al cierre."""
    import json as _json
    from src import config, train as mod_train
    from src.features import IGNITION_CHANNELS, N_IGNITION_CHANNELS

    raiz = tmp_path / "parches"
    _parches_sinteticos(raiz)

    modelos = tmp_path / "modelos"
    salidas = tmp_path / "salidas"
    modelos.mkdir()
    salidas.mkdir()
    monkeypatch.setattr(config, "MODELS_DIR", modelos)
    monkeypatch.setattr(config, "OUTPUTS_DIR", salidas)
    monkeypatch.setattr(mod_train, "cargar_stats",
                        lambda: {c: {"mean": 0.0, "std": 1.0}
                                 for c in IGNITION_CHANNELS})

    # Un parcial como el que deja una corrida cortada a mitad.
    modelo = RobustFireIgnitionModel(num_input_channels=N_IGNITION_CHANNELS,
                                     temporal_context=3, hidden_dims=[64, 128])
    parcial = tmp_path / "parcial.pth"
    torch.save({"model_state_dict": modelo.state_dict(), "auprc": 0.725,
                "epoch": 0, "historial": {"auprc": [0.725]}}, parcial)

    # El historial real, que el parcial no tiene: murio en la epoca 7 y el
    # parcial solo guardo hasta la 1, que fue la ultima que mejoro.
    hist = {"train_loss": [0.69, 0.62, 0.59], "val_loss": [0.74, 0.79, 0.81],
            "auprc": [0.725, 0.7044, 0.6928], "lr": [1e-3, 9.6e-4, 9.1e-4]}
    fh = tmp_path / "hist.json"
    fh.write_text(_json.dumps(hist))

    monkeypatch.setattr(sys, "argv",
                        ["src.train", "--patches", str(raiz), "--epochs", "15",
                         "--batch-size", "2", "--workers", "0",
                         "--finalizar-desde", str(parcial),
                         "--historial", str(fh)])
    mod_train.main()

    ck = torch.load(modelos / "ignition_convlstm_v2.pth", weights_only=False)
    assert set(ck) == {"model_state_dict", "umbral", "auprc", "epoch", "cuantiles",
                       "n_channels", "temporal_context", "hidden_dims", "canales",
                       "arquitectura", "relleno", "clc", "retardo_vegetacion", "radio_fuego_activo"}
    assert np.isfinite(ck["umbral"]), ck["umbral"]
    assert set(ck["cuantiles"]) == {"q90", "q99"}
    assert ck["n_channels"] == N_IGNITION_CHANNELS

    met = _json.loads((salidas / "ignition_metrics_v2.json").read_text())
    # El historial REAL de la corrida, no el del parcial.
    assert met["historial"]["auprc"] == hist["auprc"]
    # Y queda constancia de que la corrida no llego a su final previsto.
    assert met["interrumpida"] is True
    assert met["epocas_completadas"] == 3
    assert met["epocas_previstas"] == 15
