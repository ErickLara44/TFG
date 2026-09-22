# Modelo y protocolo de ignición — Plan de Implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Dejar el camino de ignición (modelo, entrenamiento, evaluación y API) corregido y verificado por contratos ejecutables, para poder gastar **una sola corrida de entrenamiento** y reportar números defendibles.

**Architecture:** Un único entrenador en `src/train.py` que separa tres decisiones hoy fundidas — elegir el modelo (AUPRC en validación), elegir el umbral (una vez, en validación, congelado en el checkpoint) y reportar (test, leyendo ese umbral). El checkpoint pasa a llevar su propia arquitectura, así que la API deja de adivinar el número de canales. El modelo se corrige en tres puntos: la atención temporal deja de ser una constante, el pooling se centra en el píxel etiquetado, y las cabezas sin entrenar desaparecen.

**Tech Stack:** PyTorch (MPS), xarray, scikit-learn, pytest.

**Spec:** [docs/superpowers/specs/2026-09-22-modelo-y-protocolo-ignicion-design.md](../specs/2026-09-22-modelo-y-protocolo-ignicion-design.md)

## Global Constraints

Heredadas del plan [2026-08-26-correccion-iberfire](2026-08-26-correccion-iberfire.md), vinculantes también aquí:

- `DATACUBE_PATH` por entorno, nunca rutas absolutas en el código.
- Solo MPS. Nada de CUDA ni `torch.cuda.amp`.
- Split temporal: train ≤ 2020, val 2021-2022, test 2023-2024.
- Prohibido `try/except` que devuelva un valor por defecto plausible.
- `np.random.default_rng(42)`, nunca la API global `np.random.*`.
- Un commit por tarea como mínimo, mensajes en inglés con prefijo convencional.

Añadidas por esta spec:

- **Una sola corrida de entrenamiento.** Ninguna tarea que gaste cómputo de entrenamiento se ejecuta antes de la Task 12.
- **Ningún cambio puede invalidar los 131.733 parches ya generados.** Si una tarea lo exigiera, se para y se consulta.
- Los tests nuevos llevan docstring explicando **qué defecto fijan**, siguiendo el estilo de `tests/test_spread_outputs.py`.

## Estructura de archivos

| Archivo | Responsabilidad | Tarea |
|---|---|---|
| `src/models/ignition.py` | Solo la arquitectura. Se le quita el entrenador. | 1, 3, 4 |
| `src/train.py` | Único entrenador: bucle, selección por AUPRC, umbral congelado. | 2 |
| `src/grid.py` (nuevo) | Fuente única de "¿en qué celda cae este punto?". | 8 |
| `src/data/data_ignition_improved.py` | Semilla por worker; offset del píxel etiquetado. | 2, 4 |
| `scripts/evaluate_ignition.py` | Evalúa en test **leyendo** el umbral. | 5 |
| `src/api/inference.py` | Construye el modelo desde el checkpoint. Bandas desde cuantiles. | 6 |
| `scripts/precompute_data.py` | Numeración de parches a prueba de fallos; `lst_units` explícito. | 7, 8 |
| `src/api/data_fetcher.py` | Sin `nan_to_num` sobre el tensor normalizado. | 8 |
| `scripts/baselines_ignicion.py` (nuevo) | FWI-solo y regresión logística. | 9 |
| `src/metrics.py` (nuevo) | Precisión reponderada por prevalencia. | 10 |
| `scripts/baseline_persistence.py` (nuevo) | Persistencia para propagación. | 11 |

---

### Task 1: La atención temporal vuelve a ponderar

**Files:**
- Modify: `src/models/ignition.py:126-144`
- Test: `tests/test_temporal_attention.py` (crear)

**Interfaces:**
- Consumes: nada.
- Produces: `TemporalAttention.forward(x) -> (attended, weights)` con `weights` de forma `(B, T, 1)` y **suma 1 a lo largo de T**. Las tareas 3, 4 y 12 dependen de esta forma.

El defecto: `nn.Softmax(dim=1)` se aplica a un tensor `(B*T, 1)`. La dimensión 1 tiene tamaño 1, así que devuelve 1.0 siempre, y `(x * 1).sum(dim=1)` es una suma, no una media ponderada.

- [ ] **Step 1: Escribir el test que falla**

Crear `tests/test_temporal_attention.py`:

```python
"""La atencion temporal debe ponderar los dias, no devolver una constante.

Defecto que fija este test: `nn.Softmax(dim=1)` se aplicaba a un tensor de
forma (B*T, 1). La dimension 1 tiene tamanyo 1, asi que el softmax devolvia
exactamente 1.0 para cada dia. Consecuencias: no habia ponderacion temporal
que aprender, `(x * w).sum(dim=1)` calculaba una SUMA en vez de una media
ponderada, y los ~3,6 M de parametros de este modulo entrenaban para producir
una constante. La "distribucion de atencion temporal" que el README ofrecia
como interpretabilidad era un vector de unos.
"""
import torch

from src.models.ignition import TemporalAttention


def test_los_pesos_suman_uno_a_lo_largo_del_tiempo():
    """Con el defecto la suma daba T (3), no 1."""
    torch.manual_seed(0)
    att = TemporalAttention(8)
    _, w = att(torch.randn(4, 3, 8))

    assert w.shape == (4, 3, 1), w.shape
    assert torch.allclose(w.sum(dim=1), torch.ones(4, 1), atol=1e-6), (
        f"los pesos suman {w.sum(dim=1).flatten().tolist()}, no 1: "
        "el softmax no esta sobre el eje temporal"
    )


def test_los_pesos_no_son_todos_iguales():
    """Un modulo que devuelve la misma constante para todo dia no pondera."""
    torch.manual_seed(0)
    att = TemporalAttention(8)
    _, w = att(torch.randn(4, 3, 8))

    assert w.std(dim=1).max().item() > 1e-6, (
        "todos los dias reciben el mismo peso: la atencion no discrimina"
    )


def test_un_solo_dia_recibe_todo_el_peso():
    """Caso degenerado T=1: el unico dia debe llevarse el 1.0 entero."""
    att = TemporalAttention(8)
    _, w = att(torch.randn(2, 1, 8))

    assert torch.allclose(w, torch.ones(2, 1, 1), atol=1e-6)
```

- [ ] **Step 2: Ejecutar y confirmar que falla**

Run: `.venv/bin/python -m pytest tests/test_temporal_attention.py -v`
Expected: `test_los_pesos_suman_uno_a_lo_largo_del_tiempo` FALLA con los pesos sumando 3,0. `test_los_pesos_no_son_todos_iguales` FALLA con std 0.

- [ ] **Step 3: Corregir el módulo**

En `src/models/ignition.py`, sustituir la clase `TemporalAttention` entera por:

```python
class TemporalAttention(nn.Module):
    """Pondera los timesteps y devuelve su media ponderada.

    El softmax va sobre el eje T, que es donde estan los dias a comparar. Antes
    se aplicaba dentro del Sequential, sobre un tensor (B*T, 1) cuya dimension 1
    tiene tamanyo 1: devolvia 1.0 siempre. Se saca del Sequential y se aplica
    despues de reconstruir la forma (B, T, 1).

    El nombre `self.attention` se conserva a proposito: quitar la capa Softmax
    (que no tiene parametros) no cambia las claves del state_dict.
    """
    def __init__(self, input_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Linear(input_dim // 2, 1),
        )

    def forward(self, x):
        # x: (B, T, features)
        B, T, features = x.size()
        scores = self.attention(x.reshape(B * T, features)).view(B, T, 1)
        attention_weights = torch.softmax(scores, dim=1)
        attended = (x * attention_weights).sum(dim=1)
        return attended, attention_weights
```

- [ ] **Step 4: Ejecutar y confirmar que pasa**

Run: `.venv/bin/python -m pytest tests/test_temporal_attention.py -v`
Expected: 3 passed.

- [ ] **Step 5: Comprobar que no rompe la suite**

Run: `.venv/bin/python -m pytest tests/ -q`
Expected: los 106 anteriores siguen pasando, más los 3 nuevos.

- [ ] **Step 6: Commit**

```bash
git add src/models/ignition.py tests/test_temporal_attention.py
git commit -m "fix(model): temporal attention softmax runs over the time axis"
```

---

### Task 2: Un solo entrenador, con el umbral congelado

**Files:**
- Rewrite: `src/train.py`
- Modify: `src/models/ignition.py` (borrar `train_robust_ignition_model`, líneas 283-511)
- Delete: `scripts/train_ignition.py`
- Modify: `src/data/data_ignition_improved.py` (semilla por worker)
- Test: `tests/test_entrenador.py` (crear)

**Interfaces:**
- Consumes: `PrecomputedIgnitionDataset`, `build_channel_stats_arrays`, `RobustFireIgnitionModel`.
- Produces:
  - `src.train.elegir_umbral(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]` → `(umbral, f1)`.
  - `src.train.guardar_checkpoint(path, model, umbral, auprc, epoch, cuantiles) -> None`, que escribe un dict con las claves `model_state_dict`, `umbral`, `auprc`, `epoch`, `cuantiles`, `n_channels`, `temporal_context`, `hidden_dims`.
  - `src.data.data_ignition_improved.semilla_de_worker(base: int = 42) -> int`.
  - Las tareas 5, 6 y 12 dependen de esas claves exactas.

Tres defectos en una tarea porque comparten el mismo bucle: la selección por F1 reajustado (H2), los dos schedulers peleando (H3) y el RNG compartido entre workers.

- [ ] **Step 1: Escribir el test de la semilla por worker**

Crear `tests/test_entrenador.py`:

```python
"""Contratos del entrenador unico.

Defectos que fijan estos tests:

  1. El modelo se elegia por F1 con el umbral reajustado sobre validacion en
     cada epoca. Umbral y modelo salian de los mismos datos con los que se
     reportaba, asi que el F1 no era un estimador insesgado. Medido sobre el
     historial real: la val_loss minima estaba en la epoca 3 (0,4181) y el
     checkpoint guardado es el de la epoca 20 (0,6110), un 46% peor.

  2. `precision_recall_curve` devuelve `thresholds` con longitud n-1 y
     `precision`/`recall` con longitud n. Indexar `thresholds` con el argmax
     sobre el array largo da IndexError cuando el maximo cae en el ultimo
     punto.

  3. `np.random.default_rng(42)` se creaba en el constructor del dataset, antes
     del fork. Los cuatro workers heredaban el mismo estado y producian la
     misma secuencia de augmentaciones.
"""
import numpy as np
import pytest
import torch

from src.data.data_ignition_improved import semilla_de_worker
from src.train import elegir_umbral


class _Info:
    def __init__(self, id):
        self.id = id


def test_sin_workers_la_semilla_es_la_base(monkeypatch):
    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: None)
    assert semilla_de_worker(42) == 42


def test_cada_worker_recibe_una_semilla_distinta(monkeypatch):
    vistas = set()
    for wid in range(4):
        monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda w=wid: _Info(w))
        vistas.add(semilla_de_worker(42))
    assert len(vistas) == 4, f"los workers comparten semilla: {vistas}"
```

- [ ] **Step 2: Ejecutar y confirmar que falla**

Run: `.venv/bin/python -m pytest tests/test_entrenador.py -v`
Expected: FALLA con `ImportError: cannot import name 'semilla_de_worker'`.

- [ ] **Step 3: Añadir la semilla por worker al dataset**

En `src/data/data_ignition_improved.py`, justo antes de `class PrecomputedIgnitionDataset`:

```python
def semilla_de_worker(base: int = 42) -> int:
    """Semilla distinta por proceso lector, derivada de la base.

    `np.random.default_rng(42)` en el constructor se copia al hacer fork, asi
    que los cuatro workers producian la MISMA secuencia de augmentaciones. La
    semilla se resuelve dentro del worker, no antes.
    """
    info = torch.utils.data.get_worker_info()
    return base if info is None else base + info.id
```

En `PrecomputedIgnitionDataset.__init__`, sustituir `self._rng = np.random.default_rng(42)` por:

```python
        # Se resuelve en el primer uso, ya dentro del worker. Ver semilla_de_worker.
        self._rng = None
```

En `PrecomputedIgnitionDataset.__getitem__`, dentro del bloque `if self.augment:`, sustituir `rng = self._rng` por:

```python
            if self._rng is None:
                self._rng = np.random.default_rng(semilla_de_worker())
            rng = self._rng
```

- [ ] **Step 4: Ejecutar y confirmar que pasan los dos primeros**

Run: `.venv/bin/python -m pytest tests/test_entrenador.py -v`
Expected: los 2 tests de semilla PASAN; la importación de `elegir_umbral` sigue fallando.

- [ ] **Step 5: Añadir el test de elección de umbral**

Añadir a `tests/test_entrenador.py`:

```python
def test_el_umbral_sale_del_mejor_f1():
    """Caso separable: el umbral debe caer entre las dos nubes."""
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=float)
    p = np.array([0.05, 0.1, 0.15, 0.2, 0.8, 0.85, 0.9, 0.95])
    umbral, f1 = elegir_umbral(y, p)
    assert 0.2 < umbral <= 0.8, umbral
    assert f1 == pytest.approx(1.0)


def test_no_revienta_cuando_el_maximo_cae_al_final():
    """`thresholds` tiene longitud n-1: indexarlo con el argmax del array
    largo daba IndexError. Con todo negativo, el F1 es 0 en todas partes y el
    argmax se va al ultimo indice."""
    y = np.zeros(6, dtype=float)
    y[0] = 1.0
    p = np.linspace(0.1, 0.9, 6)
    umbral, f1 = elegir_umbral(y, p)
    assert np.isfinite(umbral)
    assert 0.0 <= umbral <= 1.0
```

- [ ] **Step 6: Reescribir `src/train.py`**

Sustituir el contenido completo de `src/train.py` por:

```python
"""Entrenador unico de la ConvLSTM de ignicion.

Sustituye a `train_robust_ignition_model` (que vivia en src/models/ignition.py)
y a scripts/train_ignition.py. Habia tres entrenadores divergentes en scheduler,
metricas y criterio de guardado.

Separa tres decisiones que estaban fundidas en una:

  elegir el modelo   -> AUPRC en validacion, que no depende de ningun umbral
  elegir el umbral   -> UNA vez, en validacion, sobre el modelo ya elegido
  reportar           -> en test, LEYENDO ese umbral (ver scripts/evaluate_ignition.py)

Antes, el umbral se reajustaba sobre validacion en cada epoca y el modelo se
elegia por el F1 resultante. Eso enmascaro un sobreajuste evidente: la val_loss
minima estaba en la epoca 3 y el checkpoint guardado fue el de la epoca 20, un
46% peor, con el F1 plano porque el umbral se movia para sostenerlo.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src import config
from src.data.data_ignition_improved import (DEFAULT_STATS_PATH,
                                             PrecomputedIgnitionDataset,
                                             build_channel_stats_arrays,
                                             semilla_de_worker)
from src.features import (IGNITION_CHANNELS, IGNITION_FEATURES,
                          N_IGNITION_CHANNELS)
from src.models.ignition import RobustFireIgnitionModel

FICHERO_EXCLUSIONES = "parches_ilegibles.json"
SEMILLA = 42


def sembrar(semilla: int = SEMILLA) -> None:
    """Semilla global. Sin esto el entrenamiento no es reproducible, que para
    un TFG es un problema de defensa, no de ingenieria."""
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)


def elegir_umbral(y_true, probs):
    """Umbral que maximiza F1, y su F1. En unidades de probabilidad.

    `precision_recall_curve` devuelve `thresholds` con longitud n-1 y
    `precision`/`recall` con longitud n: el ultimo punto de la curva es
    (precision=1, recall=0) y no tiene umbral asociado. Se recorta el F1 a n-1
    antes del argmax, que es lo que evita el IndexError cuando el maximo cae al
    final.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, probs)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    f1 = f1[:-1]
    if len(f1) == 0:
        return 0.5, 0.0
    i = int(np.argmax(f1))
    return float(thresholds[i]), float(f1[i])


def guardar_checkpoint(path, model, umbral, auprc, epoch, cuantiles):
    """El checkpoint lleva su propia arquitectura.

    La API construia el modelo con un numero de canales hardcodeado (18) que no
    tenia por que coincidir con el del checkpoint ni con el del registro (37).
    Guardandolo aqui, el consumidor no tiene que adivinarlo.
    """
    torch.save({
        "model_state_dict": model.state_dict(),
        "umbral": float(umbral),
        "auprc": float(auprc),
        "epoch": int(epoch),
        "cuantiles": {k: float(v) for k, v in cuantiles.items()},
        "n_channels": int(model.num_input_channels),
        "temporal_context": int(model.temporal_context),
        "hidden_dims": list(model.multi_scale_lstm.hidden_dims),
        "canales": list(IGNITION_CHANNELS),
    }, path)


def indices_existentes(split_dir, verbose=True):
    """Numeros de los parches utilizables. Ni supuestos, ni danyados.

    La generacion deja huecos en la numeracion, asi que no se puede asumir
    `range(len(ficheros))`. Y el disco externo pierde bloques: los parches ya
    conocidos como ilegibles se leen de la lista que escribe
    scripts/verify_patches.py y se descartan explicitamente, informando del
    recuento. [R57, R58]
    """
    excl = set()
    f_excl = split_dir.parent / FICHERO_EXCLUSIONES
    if f_excl.exists():
        excl = set(json.loads(f_excl.read_text()).get(split_dir.name, []))

    idx, ilegibles = [], 0
    for f in split_dir.glob("patch_*.pt"):
        try:
            n = int(f.stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        if n in excl:
            ilegibles += 1
            continue
        try:
            f.stat()
        except OSError:
            ilegibles += 1
            continue
        idx.append(n)

    if ilegibles and verbose:
        print(f"   ⚠️  {split_dir.name}: {ilegibles} parches ilegibles descartados")
    return sorted(idx)


def cargar_stats():
    """Estadisticas por canal. Falla si faltan, en vez de seguir sin normalizar."""
    if not DEFAULT_STATS_PATH.exists():
        raise SystemExit(
            f"No estan las estadisticas en {DEFAULT_STATS_PATH}.\n"
            f"Generalas con: python scripts/compute_ignition_stats.py"
        )
    with open(DEFAULT_STATS_PATH) as f:
        stats = json.load(f)
    faltan = sorted(set(IGNITION_CHANNELS) - set(stats))
    if faltan:
        raise SystemExit(
            f"Las estadisticas no cubren {len(faltan)} canales: {faltan[:5]}...\n"
            f"Recalculalas: python scripts/compute_ignition_stats.py"
        )
    return stats


def entrenar_una_epoca(model, loader, criterion, optimizer, device, T):
    model.train()
    total, n_batches = 0.0, 0
    pbar = tqdm(loader, desc="Train")
    for x, y in pbar:
        x, y = x.to(device), y.to(device)
        if T is not None:
            x = x[:, -T:]
        if torch.isnan(x).any() or torch.isnan(y).any():
            raise RuntimeError(
                "NaN en el batch. El relleno por canal deberia haberlos quitado "
                "antes de normalizar: saltarlos en silencio dejaria el tamanyo "
                "efectivo del dataset sin conocer."
            )
        optimizer.zero_grad()
        loss = criterion(model(x)["ignition"], y.squeeze(1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item()
        n_batches += 1
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
    return total / max(1, n_batches)


def validar(model, loader, criterion, device, T):
    """Devuelve (loss, auprc, y_true, probs). NO elige umbral: ese es el punto."""
    model.eval()
    total, n_batches = 0.0, 0
    ys, ps = [], []
    with torch.no_grad():
        for x, y in tqdm(loader, desc="Val"):
            x, y = x.to(device), y.to(device)
            if T is not None:
                x = x[:, -T:]
            logits = model(x)["ignition"]
            total += criterion(logits, y.squeeze(1)).item()
            n_batches += 1
            ys.append(y.squeeze(1).cpu().numpy())
            ps.append(torch.sigmoid(logits).cpu().numpy())
    y_true = np.concatenate(ys)
    probs = np.concatenate(ps)
    return total / max(1, n_batches), float(average_precision_score(y_true, probs)), y_true, probs


def main():
    ap = argparse.ArgumentParser(description="Entrena el modelo de ignición.")
    ap.add_argument("--patches",
                    default=str(config.PROCESSED_DIR / "patches_temporal_strict_FULL"))
    ap.add_argument("--temporal-context", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--etiqueta", default="")
    args = ap.parse_args()

    sembrar()
    DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"🚀 Device: {DEVICE}")

    PATCHES_DIR = Path(args.patches)
    if not PATCHES_DIR.exists():
        raise SystemExit(f"No se encontraron parches en {PATCHES_DIR}")

    stats = build_channel_stats_arrays(IGNITION_FEATURES, cargar_stats())

    datasets = {}
    for split in ("train", "val"):
        split_dir = PATCHES_DIR / split
        if not split_dir.is_dir():
            raise SystemExit(f"Falta {split_dir}: no se puede entrenar sin {split}")
        idx = indices_existentes(split_dir)
        if not idx:
            raise SystemExit(f"No hay parches utilizables en {split_dir}")
        datasets[split] = PrecomputedIgnitionDataset(
            patches_dir=split_dir, indices=idx, mode="convlstm",
            stats=stats, augment=(split == "train"),
        )
        print(f"   {split}: {len(idx):,} muestras")

    bs = args.batch_size or config.TRAINING_CONFIG["batch_size"]
    nw = args.workers if args.workers is not None else config.TRAINING_CONFIG["num_workers"]

    # drop_last: BatchNorm1d lanza si el ultimo batch trae una sola muestra.
    train_loader = DataLoader(datasets["train"], batch_size=bs, shuffle=True,
                              num_workers=nw, persistent_workers=nw > 0,
                              pin_memory=config.TRAINING_CONFIG["pin_memory"],
                              drop_last=True)
    val_loader = DataLoader(datasets["val"], batch_size=bs, shuffle=False,
                            num_workers=nw, persistent_workers=nw > 0,
                            pin_memory=config.TRAINING_CONFIG["pin_memory"])

    x0, _ = datasets["train"][0]
    c_real, t_real = x0.shape[1], x0.shape[0]
    if c_real != N_IGNITION_CHANNELS:
        raise SystemExit(
            f"El parche trae {c_real} canales y el registro declara "
            f"{N_IGNITION_CHANNELS}. Los parches son de otra version: regenera."
        )
    T = args.temporal_context or t_real
    if T > t_real:
        raise SystemExit(f"Se piden {T} dias y el parche trae {t_real}.")

    model = RobustFireIgnitionModel(num_input_channels=c_real,
                                    temporal_context=T,
                                    hidden_dims=[64, 128]).to(DEVICE)

    # pos_weight desde los ficheros, sin cargar los tensores: `torch.load` de
    # 4.000 parches completos para leer un escalar cuesta minutos de disco.
    ys = []
    for i in np.linspace(0, len(datasets["train"]) - 1,
                         min(4000, len(datasets["train"]))).astype(int):
        ys.append(float(datasets["train"][int(i)][1]))
    ys = np.array(ys)
    n_pos = max(1, int(ys.sum()))
    pos_weight = float((len(ys) - n_pos) / n_pos)
    print(f"⚖️  neg/pos medido: {pos_weight:.2f}")

    optimizer = optim.AdamW(model.parameters(),
                            lr=config.TRAINING_CONFIG["learning_rate"],
                            weight_decay=config.TRAINING_CONFIG["weight_decay"])
    epochs = args.epochs or config.TRAINING_CONFIG["epochs"]
    # UN solo scheduler. CosineAnnealingWarmRestarts recalculaba el lr desde
    # base_lrs y borraba cada reduccion de ReduceLROnPlateau: el lr volvia a
    # 1,0e-03 en las epocas 10 y 30. El plateau era decorativo.
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=DEVICE))

    mejor_auprc, mejor_estado, mejor_epoca = -1.0, None, -1
    historial = {"train_loss": [], "val_loss": [], "auprc": [], "lr": []}
    save_path = config.MODELS_DIR / f"ignition_convlstm_v2{args.etiqueta}.pth"

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        tr = entrenar_una_epoca(model, train_loader, criterion, optimizer, DEVICE, T)
        vl, auprc, y_true, probs = validar(model, val_loader, criterion, DEVICE, T)
        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        print(f"   train {tr:.4f} | val {vl:.4f} | AUPRC {auprc:.4f} | lr {lr:.2e}")

        historial["train_loss"].append(tr)
        historial["val_loss"].append(vl)
        historial["auprc"].append(auprc)
        historial["lr"].append(lr)

        # Seleccion por AUPRC: no depende de ningun umbral, asi que no se puede
        # sostener moviendo el punto de corte.
        if auprc > mejor_auprc:
            mejor_auprc, mejor_epoca = auprc, epoch
            mejor_estado = {k: v.detach().cpu().clone()
                            for k, v in model.state_dict().items()}
            print(f"   💾 mejor AUPRC hasta ahora (epoca {epoch + 1})")

    if mejor_estado is None:
        raise SystemExit("Ninguna epoca produjo un modelo: revisa los datos.")

    # El umbral se elige UNA vez, sobre el modelo ya elegido.
    model.load_state_dict(mejor_estado)
    _, auprc_final, y_true, probs = validar(model, val_loader, criterion, DEVICE, T)
    umbral, f1 = elegir_umbral(y_true, probs)
    # Claves explicitas: `str(0.90)` da "0.9", que es justo el tipo de
    # ambiguedad que rompe al consumidor (src/api/inference.py).
    cuantiles = {"q90": float(np.quantile(probs, 0.90)),
                 "q99": float(np.quantile(probs, 0.99))}
    print(f"\n🎯 Epoca {mejor_epoca + 1} | AUPRC {auprc_final:.4f} | "
          f"umbral {umbral:.4f} (F1 val {f1:.4f})")

    guardar_checkpoint(save_path, model, umbral, auprc_final, mejor_epoca, cuantiles)
    print(f"💾 {save_path}")
    with open(config.OUTPUTS_DIR / f"ignition_metrics_v2{args.etiqueta}.json", "w") as f:
        json.dump({"historial": historial, "umbral": umbral,
                   "auprc": auprc_final, "f1_val": f1,
                   "epoca_elegida": mejor_epoca}, f, indent=2)


if __name__ == "__main__":
    main()
```

- [ ] **Step 7: Ejecutar los tests**

Run: `.venv/bin/python -m pytest tests/test_entrenador.py -v`
Expected: 4 passed.

- [ ] **Step 8: Borrar los entrenadores duplicados**

En `src/models/ignition.py`, borrar la función `train_robust_ignition_model` completa (desde `def train_robust_ignition_model(` hasta justo antes de `def analyze_ignition_shap(`). Borrar la línea duplicada de `import shap` / `import matplotlib.pyplot as plt` (están dos veces, líneas 7-10). Para los demás imports, **verificar antes de borrar** en lugar de suponer:

```bash
for m in roc_auc_score precision_recall_curve f1_score json tqdm; do
  echo -n "$m: "; grep -c "$m" src/models/ignition.py
done
```
Un conteo de 1 significa que solo queda la línea del import: se puede borrar. `analyze_ignition_shap` sigue usando `os`, `np`, `plt` y `shap`, así que esos se quedan.

```bash
git rm scripts/train_ignition.py
```

- [ ] **Step 9: Verificar que nada importaba lo borrado**

Run: `grep -rn "train_robust_ignition_model\|scripts/train_ignition" --include="*.py" --include="*.md" src scripts tests docs main.py`
Expected: solo apariciones en documentos históricos (`docs/superpowers/plans/2026-08-26-*`, `RETOMAR.md`). Si aparece en código, corregirlo.

- [ ] **Step 10: Suite completa**

Run: `.venv/bin/python -m pytest tests/ -q`
Expected: sin regresiones.

- [ ] **Step 11: Commit**

```bash
git add -A src/train.py src/models/ignition.py src/data/data_ignition_improved.py tests/test_entrenador.py scripts/train_ignition.py
git commit -m "refactor(train): single trainer, AUPRC selection, frozen threshold"
```

---

### Task 3: Fuera las cabezas que nadie entrena

**Files:**
- Modify: `src/models/ignition.py:199-201` (definición de cabezas) y `:257-261` (dict de salida)
- Test: `tests/test_ignition_outputs.py` (crear)

**Interfaces:**
- Consumes: nada.
- Produces: `RobustFireIgnitionModel.forward()` devuelve un dict con la clave `ignition` y, si `return_attention=True`, `spatial_attention` y `temporal_attention`. **No** devuelve `confidence` ni `risk_distribution`. Las tareas 6 y 12 dependen de ello.

`confidence` se entrenaba con MSE contra un tensor de unos: aprendía a decir siempre 1,0. `risk_head` no recibía gradiente de ninguna pérdida. La regla contra esto ya existe en el repositorio (`tests/test_spread_outputs.py:46`), aplicada a propagación; esta tarea la cruza a ignición.

- [ ] **Step 1: Escribir el test que falla**

Crear `tests/test_ignition_outputs.py`:

```python
"""Las salidas que el modelo de ignicion anuncia deben ser las que entrena.

Es el mismo contrato que tests/test_spread_outputs.py fija para `fire_intensity`
en propagacion, que estaba escrito desde hace tiempo y nunca se cruzo a
ignicion:

  - `confidence` se entrenaba con MSE contra torch.ones_like(...), es decir,
    contra una constante. Aprende a devolver 1,0 pase lo que pase.
  - `risk_distribution` salia de `risk_head`, que no recibe gradiente de
    ninguna perdida en ningun script del repositorio. Es el ruido de su
    inicializacion.

Devolverlas en el dict invita a servirlas, y la API las tenia a mano.
"""
import torch

from src.features import N_IGNITION_CHANNELS
from src.models.ignition import RobustFireIgnitionModel

CANALES = 6
T = 2


def _salidas(**kw):
    m = RobustFireIgnitionModel(num_input_channels=CANALES, temporal_context=T)
    m.eval()
    with torch.no_grad():
        return m(torch.randn(2, T, CANALES, 32, 32), **kw)


def test_no_expone_la_confianza_entrenada_contra_una_constante():
    assert "confidence" not in _salidas(), (
        "confidence se entrenaba contra torch.ones_like: devolverla es servir "
        "una constante disfrazada de medida de incertidumbre."
    )


def test_no_expone_la_distribucion_de_riesgo_sin_entrenar():
    assert "risk_distribution" not in _salidas(), (
        "risk_head no tiene perdida en ningun script: es ruido de inicializacion."
    )


def test_sigue_exponiendo_la_salida_que_si_se_entrena():
    out = _salidas()
    assert "ignition" in out
    assert out["ignition"].shape == (2,)


def test_la_atencion_sigue_disponible_bajo_peticion():
    """Se usa para interpretabilidad; no es una cabeza sin entrenar."""
    out = _salidas(return_attention=True)
    assert out["temporal_attention"].shape == (2, T, 1)
```

- [ ] **Step 2: Ejecutar y confirmar que falla**

Run: `.venv/bin/python -m pytest tests/test_ignition_outputs.py -v`
Expected: los dos primeros FALLAN (las claves están presentes).

- [ ] **Step 3: Quitar las cabezas**

En `src/models/ignition.py`, dentro de `RobustFireIgnitionModel.__init__`, sustituir el bloque de cabezas por:

```python
        # 7. Cabeza de prediccion. Habia tres; dos no se entrenaban:
        #    `confidence` contra torch.ones_like (una constante) y `risk_head`
        #    sin ninguna perdida. Ver tests/test_ignition_outputs.py.
        self.ignition_head = nn.Linear(256, 1)
```

En `forward`, sustituir el bloque de predicciones y el dict por:

```python
        # 5. Prediccion
        ignition_logit = self.ignition_head(robust_features)

        outputs = {'ignition': ignition_logit.squeeze(1)}
```

- [ ] **Step 4: Ejecutar y confirmar que pasa**

Run: `.venv/bin/python -m pytest tests/test_ignition_outputs.py -v`
Expected: 4 passed.

- [ ] **Step 5: Comprobar que no queda nadie leyéndolas**

Run: `grep -rn "risk_distribution\|\['confidence'\]\|\"confidence\"" --include="*.py" src scripts tests`
Expected: sin resultados en código vivo.

- [ ] **Step 6: Suite completa y commit**

```bash
.venv/bin/python -m pytest tests/ -q
git add src/models/ignition.py tests/test_ignition_outputs.py
git commit -m "fix(model): drop ignition heads that no loss ever trains"
```

---

### Task 4: La cabeza mira al píxel etiquetado

**Files:**
- Modify: `src/models/ignition.py` (`__init__` y `forward` de `RobustFireIgnitionModel`)
- Modify: `src/data/data_ignition_improved.py` (helpers de ventana)
- Test: `tests/test_cabeza_centrada.py` (crear)

**Interfaces:**
- Consumes: nada.
- Produces:
  - `src.data.data_ignition_improved.ventana_del_parche(c: int, n: int, patch: int = 64) -> int`
  - `src.data.data_ignition_improved.offset_en_parche(cy, cx, alto, ancho, patch=64) -> tuple[int, int]`
  - `RobustFireIgnitionModel.pool_centrado(feat: Tensor) -> Tensor` de forma `(B, 6 * hidden_dims[-1])`.

La etiqueta es fuego en el **píxel central** en t+1, pero el pooling era `AdaptiveAvgPool2d((1,1))` sobre el parche entero de 64×64 km: el modelo no podía saber qué píxel era el centro. Medido sobre 150 parches, el 99,3 % tiene el píxel etiquetado en (32,32).

- [ ] **Step 1: Escribir los tests de la ventana**

Crear `tests/test_cabeza_centrada.py`:

```python
"""La cabeza debe leer el pixel etiquetado, no el promedio de 64x64 km.

Defecto que fijan estos tests: la etiqueta es "fuego en el pixel CENTRAL en
t+1", pero el pooling era AdaptiveAvgPool2d((1,1)) sobre el parche entero. Con
promedio global el modelo no puede localizar nada, y un parche etiquetado 0
puede contener un incendio a 30 km del centro (el rechazo de negativos solo
comprueba el pixel central).

`ventana_del_parche` reproduce el desplazamiento que IgnitionDataset aplica en
los bordes. Medido sobre 150 parches reales: 99,3% caen en (32,32) y el unico
de borde sale en (37,32).
"""
import torch

from src.data.data_ignition_improved import offset_en_parche, ventana_del_parche
from src.models.ignition import RobustFireIgnitionModel

ALTO, ANCHO, PATCH = 920, 1188, 64


def test_en_el_interior_el_pixel_queda_centrado():
    assert offset_en_parche(556, 444, ALTO, ANCHO, PATCH) == (32, 32)


def test_en_el_borde_superior_la_ventana_se_desplaza():
    # cy=5 esta a menos de 32 del borde: la ventana arranca en 0.
    assert ventana_del_parche(5, ALTO, PATCH) == 0
    assert offset_en_parche(5, 444, ALTO, ANCHO, PATCH) == (5, 32)


def test_en_el_borde_inferior_la_ventana_se_pega_al_final():
    cy = ALTO - 3
    assert ventana_del_parche(cy, ALTO, PATCH) == ALTO - PATCH
    assert offset_en_parche(cy, 444, ALTO, ANCHO, PATCH) == (PATCH - 3, 32)


def test_la_ventana_siempre_cabe():
    for c in (0, 1, 31, 32, 500, ALTO - 32, ALTO - 1):
        s = ventana_del_parche(c, ALTO, PATCH)
        assert 0 <= s <= ALTO - PATCH, (c, s)
```

- [ ] **Step 2: Ejecutar y confirmar que falla**

Run: `.venv/bin/python -m pytest tests/test_cabeza_centrada.py -v`
Expected: `ImportError: cannot import name 'ventana_del_parche'`.

- [ ] **Step 3: Añadir los helpers al dataset**

En `src/data/data_ignition_improved.py`, justo antes de `class IgnitionDataset`:

```python
def ventana_del_parche(c: int, n: int, patch: int = 64) -> int:
    """Indice de inicio de la ventana que IgnitionDataset recorta alrededor de `c`.

    Reproduce exactamente el desplazamiento de `__getitem__`: cuando el centro
    esta a menos de patch/2 de un borde, la ventana se mueve para seguir midiendo
    `patch` pixeles, y el pixel etiquetado deja de estar en el centro. Se necesita
    fuera del dataset para que la cabeza del modelo sepa donde mirar.
    """
    s, e = max(0, c - patch // 2), min(n, c + patch // 2)
    if e - s < patch:
        if s == 0:
            e = min(n, patch)
        if e == n:
            s = max(0, n - patch)
    return s


def offset_en_parche(cy: int, cx: int, alto: int, ancho: int,
                     patch: int = 64) -> tuple[int, int]:
    """Posicion (fila, columna) del pixel etiquetado DENTRO del parche."""
    return (cy - ventana_del_parche(cy, alto, patch),
            cx - ventana_del_parche(cx, ancho, patch))
```

- [ ] **Step 4: Ejecutar y confirmar que pasan**

Run: `.venv/bin/python -m pytest tests/test_cabeza_centrada.py -v`
Expected: 4 passed.

- [ ] **Step 5: Añadir el test del pooling centrado**

Añadir a `tests/test_cabeza_centrada.py`:

```python
def _modelo():
    return RobustFireIgnitionModel(num_input_channels=4, temporal_context=2,
                                   hidden_dims=[8, 16])


def test_el_pooling_devuelve_seis_bloques_por_canal():
    m = _modelo()
    out = m.pool_centrado(torch.randn(3, 16, 32, 32))
    assert out.shape == (3, 16 * 6), out.shape


def test_el_primer_bloque_es_el_valor_exacto_del_centro():
    m = _modelo()
    feat = torch.zeros(1, 16, 32, 32)
    feat[0, :, 16, 16] = 7.0
    out = m.pool_centrado(feat)
    assert torch.allclose(out[0, :16], torch.full((16,), 7.0))


def test_una_senyal_en_el_centro_pesa_mas_que_en_la_esquina():
    """Con pooling global las dos daban exactamente lo mismo."""
    m = _modelo()
    centro = torch.zeros(1, 16, 32, 32); centro[0, :, 16, 16] = 5.0
    esquina = torch.zeros(1, 16, 32, 32); esquina[0, :, 0, 0] = 5.0
    assert m.pool_centrado(centro).abs().sum() > m.pool_centrado(esquina).abs().sum()
```

- [ ] **Step 6: Implementar el pooling centrado**

En `src/models/ignition.py`, dentro de `RobustFireIgnitionModel.__init__`, sustituir el bloque de `self.adaptive_pools` y `total_pool_features` por:

```python
        # 3. Pooling CENTRADO en el pixel etiquetado.
        #
        # Antes eran tres AdaptiveAvgPool globales sobre el parche entero. La
        # etiqueta, sin embargo, es "fuego en el pixel CENTRAL en t+1": con
        # promedio global el modelo no puede localizarlo, y un negativo puede
        # contener un incendio a 30 km del centro sin que nada lo distinga.
        #
        # Tres bloques, de lo exacto a lo regional:
        #   - el valor del pixel central                     -> C
        #   - su vecindad local (ventana 2*radio), a 2x2     -> 4C
        #   - el contexto regional del parche, a 1x1         -> C
        # El contexto regional se conserva porque la meteorologia de incendio
        # es regional: quitarlo perderia senyal legitima.
        self.radio_local = 4
        total_pool_features = hidden_dims[-1] * 6
```

Añadir el método, justo después de `_initialize_weights`:

```python
    def pool_centrado(self, feat):
        """(B, C, H, W) -> (B, 6C): centro exacto, vecindad local y regional."""
        B, C, H, W = feat.shape
        cy, cx = H // 2, W // 2

        exacto = feat[:, :, cy, cx]

        r = self.radio_local
        y0, y1 = max(0, cy - r), min(H, cy + r)
        x0, x1 = max(0, cx - r), min(W, cx + r)
        local = F.adaptive_avg_pool2d(feat[:, :, y0:y1, x0:x1], (2, 2)).flatten(1)

        regional = F.adaptive_avg_pool2d(feat, (1, 1)).flatten(1)

        return torch.cat([exacto, local, regional], dim=1)
```

En `forward`, sustituir el bloque de pooling multi-escala por:

```python
            # Pooling centrado en el pixel etiquetado
            combined_features = self.pool_centrado(attended_feat)
            attended_features.append(combined_features)
```

(borrando el bucle `for pool in self.adaptive_pools:` y el `torch.cat` que lo seguía).

- [ ] **Step 7: Ejecutar y confirmar que pasan**

Run: `.venv/bin/python -m pytest tests/test_cabeza_centrada.py tests/test_ignition_outputs.py tests/test_temporal_attention.py -v`
Expected: todos pasan.

- [ ] **Step 8: Verificar el offset contra el datacubo real (contrato C6)**

Crear `tests/test_offset_contra_datacubo.py`:

```python
"""El offset recalculado debe coincidir con el contenido real del parche.

`offset_en_parche` reconstruye desde `cy`/`cx` donde cae el pixel etiquetado.
Si esa reconstruccion no coincide con como se recorto el parche, la cabeza
centrada mira al sitio equivocado y NADA falla ruidosamente: el modelo
simplemente aprende peor. Este test compara el canal de elevacion del parche
guardado contra la ventana del datacubo.

Se compara elevacion porque es estatica: no depende del indice temporal, asi
que un desajuste solo puede venir de la ventana espacial.
"""
import glob

import numpy as np
import pytest
import torch
import xarray as xr

from src import config
from src.data.data_ignition_improved import ventana_del_parche
from src.features import IGNITION_CHANNELS

PATCHES = config.PROCESSED_DIR / "patches_temporal_strict_FULL" / "train"


@pytest.mark.datacube
def test_la_ventana_reconstruida_coincide_con_el_parche():
    ficheros = sorted(glob.glob(str(PATCHES / "patch_*.pt")))
    if not ficheros:
        pytest.skip(f"no hay parches en {PATCHES}")

    ds = xr.open_dataset(config.DATACUBE_PATH)
    alto, ancho = ds.sizes["y"], ds.sizes["x"]
    canal = IGNITION_CHANNELS.index("elevation_mean")

    revisados = 0
    for f in [ficheros[i] for i in np.linspace(0, len(ficheros) - 1, 25).astype(int)]:
        d = torch.load(f, weights_only=False)
        ys = ventana_del_parche(int(d["cy"]), alto)
        xs = ventana_del_parche(int(d["cx"]), ancho)

        esperado = ds["elevation_mean"].isel(
            y=slice(ys, ys + 64), x=slice(xs, xs + 64)).values.astype(np.float32)
        obtenido = d["x"][0, canal].numpy()

        assert np.allclose(np.nan_to_num(obtenido), np.nan_to_num(esperado), atol=1e-3), (
            f"{f}: la ventana reconstruida (y={ys}, x={xs}) no coincide con el "
            f"parche guardado. La cabeza centrada miraria al sitio equivocado."
        )
        revisados += 1

    ds.close()
    assert revisados == 25
```

- [ ] **Step 9: Ejecutar el contrato C6**

Run: `DATACUBE_PATH="$DATACUBE_PATH" .venv/bin/python -m pytest tests/test_offset_contra_datacubo.py -v -m datacube`
Expected: PASS sobre 25 parches. **Si falla, parar**: la cabeza centrada no es segura y hay que replantearla antes de seguir.

- [ ] **Step 10: Commit**

```bash
git add src/models/ignition.py src/data/data_ignition_improved.py tests/test_cabeza_centrada.py tests/test_offset_contra_datacubo.py
git commit -m "fix(model): pool around the labelled pixel instead of the whole patch"
```

---

### Task 5: La evaluación de test no elige umbral

**Files:**
- Rewrite: `scripts/evaluate_ignition.py`
- Test: `tests/test_evaluacion_test.py` (crear)

**Interfaces:**
- Consumes: el checkpoint de la Task 2 (claves `umbral`, `n_channels`, `temporal_context`, `hidden_dims`).
- Produces: `outputs/test_results_v2.json` con `auprc`, `auroc`, `precision`, `recall`, `f1`, `umbral`, `tpr`, `fpr`. La Task 10 lee `tpr` y `fpr`.

`scripts/evaluate_ignition.py:126-129` llamaba a `precision_recall_curve` sobre test y elegía el mejor umbral ahí. Es el mismo sesgo que la Task 2 quita de validación, aplicado al conjunto que se supone intocado.

- [ ] **Step 1: Escribir el test que falla**

Crear `tests/test_evaluacion_test.py`:

```python
"""El umbral no se elige en test. Se lee.

Defecto que fija este test: scripts/evaluate_ignition.py llamaba a
`precision_recall_curve(all_targets, all_probs)` sobre el conjunto de TEST y
tomaba el umbral que maximizaba el F1 ahi. El conjunto de test existe para
estimar el rendimiento sobre datos no vistos; ajustarle un hiperparametro lo
convierte en un segundo conjunto de validacion, y el numero reportado deja de
ser insesgado.

El test inspecciona el fuente porque el contrato es sobre el CAMINO, no sobre
un valor de retorno: cualquier reintroduccion de la busqueda de umbral en este
script vuelve a romperlo, se llame como se llame la variable.
"""
from pathlib import Path

FUENTE = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_ignition.py"


def test_no_busca_umbral_en_test():
    texto = FUENTE.read_text()
    assert "precision_recall_curve" not in texto, (
        "evaluate_ignition.py vuelve a barrer umbrales sobre test. El umbral "
        "sale de validacion y viaja en el checkpoint (clave 'umbral')."
    )


def test_lee_el_umbral_del_checkpoint():
    texto = FUENTE.read_text()
    assert '"umbral"' in texto or "'umbral'" in texto, (
        "el script debe leer la clave 'umbral' del checkpoint"
    )
```

- [ ] **Step 2: Ejecutar y confirmar que falla**

Run: `.venv/bin/python -m pytest tests/test_evaluacion_test.py -v`
Expected: `test_no_busca_umbral_en_test` FALLA.

- [ ] **Step 3: Reescribir el script**

Sustituir el contenido de `scripts/evaluate_ignition.py` por:

```python
#!/usr/bin/env python3
"""Evalua la ConvLSTM de ignicion en TEST, con el umbral que trae el checkpoint.

El umbral se elige en VALIDACION (src/train.py, `elegir_umbral`) y viaja dentro
del checkpoint. Aqui solo se lee. La version anterior barria umbrales sobre el
propio test, lo que convertia el conjunto reservado en un segundo validacion.

Reporta tambien TPR y FPR, que son condicionales a la clase verdadera y por
tanto NO dependen de la prevalencia: src/metrics.py los usa para dar la
precision a prevalencia de despliegue sin generar un split gigante.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data.data_ignition_improved import (PrecomputedIgnitionDataset,
                                             build_channel_stats_arrays)
from src.features import IGNITION_FEATURES, N_IGNITION_CHANNELS
from src.models.ignition import RobustFireIgnitionModel
from src.train import cargar_stats, indices_existentes


def cargar_modelo(path, device):
    """Construye el modelo con la arquitectura que declara el propio checkpoint."""
    ck = torch.load(path, map_location=device, weights_only=False)
    # `hidden_dims` es obligatoria: un `.get` con [64, 128] por defecto seria la
    # arquitectura del entrenador disfrazada de dato del checkpoint. [R15]
    for clave in ("model_state_dict", "umbral", "n_channels", "temporal_context",
                  "hidden_dims"):
        if clave not in ck:
            raise SystemExit(
                f"{path} no trae la clave '{clave}'. Es un checkpoint anterior al "
                f"contrato de src/train.py: reentrena con el entrenador actual."
            )
    if ck["n_channels"] != N_IGNITION_CHANNELS:
        raise SystemExit(
            f"El checkpoint declara {ck['n_channels']} canales y el registro "
            f"{N_IGNITION_CHANNELS}. No son el mismo modelo."
        )
    model = RobustFireIgnitionModel(
        num_input_channels=ck["n_channels"],
        temporal_context=ck["temporal_context"],
        hidden_dims=ck["hidden_dims"],
    )
    model.load_state_dict(ck["model_state_dict"])
    model.to(device).eval()
    return model, ck


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data_dir",
                    default=str(config.PROCESSED_DIR / "patches_temporal_strict_FULL"))
    ap.add_argument("--model_path",
                    default=str(config.MODELS_DIR / "ignition_convlstm_v2.pth"))
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--out", default=str(config.OUTPUTS_DIR / "test_results_v2.json"))
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, ck = cargar_modelo(args.model_path, device)
    umbral = float(ck["umbral"])
    print(f"📐 Umbral leido del checkpoint (elegido en validacion): {umbral:.4f}")

    test_dir = Path(args.data_dir) / "test"
    idx = indices_existentes(test_dir)
    if not idx:
        raise SystemExit(f"No hay parches de test en {test_dir}")

    stats = build_channel_stats_arrays(IGNITION_FEATURES, cargar_stats())
    ds = PrecomputedIgnitionDataset(test_dir, indices=idx, stats=stats, augment=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    print(f"📂 {len(idx):,} muestras de test")

    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))["ignition"]
            ys.append(y.squeeze(1).numpy())
            ps.append(torch.sigmoid(logits).cpu().numpy())
    y_true = np.concatenate(ys)
    probs = np.concatenate(ps)

    pred = (probs >= umbral).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    tpr = recall
    fpr = fp / (fp + tn) if fp + tn else 0.0

    res = {
        "n": int(len(y_true)), "positivos": int(y_true.sum()),
        "umbral": umbral,
        "auprc": float(average_precision_score(y_true, probs)),
        "auroc": float(roc_auc_score(y_true, probs)),
        "precision": precision, "recall": recall, "f1": f1,
        "tpr": tpr, "fpr": fpr,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "prevalencia_del_conjunto": float(y_true.mean()),
    }
    for k, v in res.items():
        print(f"   {k:26s} {v}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n✅ {args.out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Ejecutar y confirmar que pasa**

Run: `.venv/bin/python -m pytest tests/test_evaluacion_test.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add scripts/evaluate_ignition.py tests/test_evaluacion_test.py
git commit -m "fix(eval): read the threshold from the checkpoint instead of tuning it on test"
```

---

### Task 6: La API carga, ejecuta y respeta el umbral

**Files:**
- Modify: `src/api/inference.py:12-99`
- Modify: `src/config.py:40`
- Modify: `tests/test_inference_loading.py`
- Modify: `tests/test_train_serve_parity.py` (punto de borde, contrato C5)
- Test: `tests/test_api_ignicion.py` (crear)

**Interfaces:**
- Consumes: el checkpoint de la Task 2.
- Produces: `src.api.inference.nivel_de_riesgo(prob: float, meta: dict) -> str`, con valores `"Bajo" | "Moderado" | "Alto" | "Extremo"`.

Dos defectos. El endpoint **no puede ejecutarse**: el modelo se construye con 18 canales y el fetcher entrega 37. Y el checkpoint guarda `threshold: 0.0987` mientras la API aplica bandas fijas 0,25/0,50/0,75, así que **todo lo que el modelo llama ignición se reporta como "Low"**.

- [ ] **Step 1: Escribir el test que falla**

Crear `tests/test_api_ignicion.py`:

```python
"""La API debe poder EJECUTAR el modelo, y usar el umbral que este trae.

Dos defectos que fijan estos tests:

  1. `inference.py` construia el modelo con IGNITION_NUM_CHANNELS = 18 mientras
     `data_fetcher.py` construia el tensor con N_IGNITION_CHANNELS = 37. El
     forward reventaba con "expected input[1, 101, 64, 64] to have 82 channels".
     Los 106 tests de la suite pasaban igualmente, porque el test de paridad
     comparaba FORMAS de tensor sin llamar nunca al modelo.

  2. El checkpoint guardaba su umbral optimo (0,0987 en el modelo servido) y la
     API lo ignoraba, aplicando bandas fijas 0,25 / 0,50 / 0,75. El punto de
     operacion del modelo caia por debajo de la primera banda: todo lo que el
     modelo clasificaba como ignicion se reportaba al usuario como "Low".
"""
import pytest
import torch

from src.api import inference as inf
from src.features import N_IGNITION_CHANNELS
from src.models.ignition import RobustFireIgnitionModel

META = {"umbral": 0.10, "cuantiles": {"q90": 0.30, "q99": 0.70}}


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    """Checkpoint sintetico con el contrato que escribe src/train.py."""
    model = RobustFireIgnitionModel(num_input_channels=N_IGNITION_CHANNELS,
                                    temporal_context=3, hidden_dims=[64, 128])
    p = tmp_path / "ignition_convlstm_v2.pth"
    torch.save({
        "model_state_dict": model.state_dict(),
        "umbral": META["umbral"],
        "cuantiles": META["cuantiles"],
        "auprc": 0.5, "epoch": 3,
        "n_channels": N_IGNITION_CHANNELS,
        "temporal_context": 3,
        "hidden_dims": [64, 128],
    }, p)
    monkeypatch.setattr(inf, "MODEL_SAVE_PATH", p)
    monkeypatch.setattr(inf, "_ignition_model", None)
    monkeypatch.setattr(inf, "_ignition_meta", None)
    return p


def test_el_modelo_cargado_traga_el_tensor_del_fetcher(checkpoint):
    """Este es el test que faltaba: hacer el forward, no comparar formas."""
    model = inf.get_ignition_model()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, N_IGNITION_CHANNELS, 64, 64))
    assert out["ignition"].shape == (1,)


def test_un_checkpoint_de_otro_numero_de_canales_falla_ruidosamente(tmp_path, monkeypatch):
    model = RobustFireIgnitionModel(num_input_channels=18, temporal_context=3)
    p = tmp_path / "viejo.pth"
    torch.save({"model_state_dict": model.state_dict(), "umbral": 0.1,
                "n_channels": 18, "temporal_context": 3}, p)
    monkeypatch.setattr(inf, "MODEL_SAVE_PATH", p)
    monkeypatch.setattr(inf, "_ignition_model", None)
    with pytest.raises(RuntimeError, match="canales"):
        inf.get_ignition_model()


def test_un_checkpoint_sin_umbral_falla_en_vez_de_inventarselo(tmp_path, monkeypatch):
    model = RobustFireIgnitionModel(num_input_channels=N_IGNITION_CHANNELS,
                                    temporal_context=3)
    p = tmp_path / "sin_umbral.pth"
    torch.save({"model_state_dict": model.state_dict(),
                "n_channels": N_IGNITION_CHANNELS, "temporal_context": 3}, p)
    monkeypatch.setattr(inf, "MODEL_SAVE_PATH", p)
    monkeypatch.setattr(inf, "_ignition_model", None)
    with pytest.raises(RuntimeError, match="umbral"):
        inf.get_ignition_model()


@pytest.mark.parametrize("prob,esperado", [
    (0.01, "Bajo"), (0.09, "Bajo"),
    (0.10, "Moderado"), (0.29, "Moderado"),
    (0.30, "Alto"), (0.69, "Alto"),
    (0.70, "Extremo"), (0.99, "Extremo"),
])
def test_las_bandas_salen_del_checkpoint_no_de_constantes(prob, esperado):
    assert inf.nivel_de_riesgo(prob, META) == esperado


def test_por_debajo_del_umbral_nunca_es_alto():
    """Con las bandas fijas, una probabilidad de 0,20 sobre un umbral de 0,0987
    se reportaba como "Low" pese a estar por ENCIMA del punto de operacion."""
    assert inf.nivel_de_riesgo(0.20, META) != "Bajo"
```

- [ ] **Step 2: Ejecutar y confirmar que falla**

Run: `.venv/bin/python -m pytest tests/test_api_ignicion.py -v`
Expected: FALLA (`nivel_de_riesgo` no existe; el modelo se construye con 18 canales).

- [ ] **Step 3: Reescribir la carga y la predicción**

En `src/api/inference.py`, sustituir el bloque desde `_ignition_model = None` hasta el final de `predict_ignition` por:

```python
_ignition_model = None
_ignition_meta = None
__spread_model = None

# El numero de canales, el contexto temporal y el umbral los declara el propio
# checkpoint (ver src/train.py::guardar_checkpoint). Antes vivian aqui como
# constantes: IGNITION_NUM_CHANNELS = 18 mientras el fetcher construia 37, y el
# forward reventaba. Una constante que hay que mantener sincronizada con otro
# fichero es una constante que se desincroniza.


def get_ignition_model():
    """Carga el modelo con la arquitectura que declara el checkpoint."""
    global _ignition_model, _ignition_meta
    if _ignition_model is not None:
        return _ignition_model

    if not MODEL_SAVE_PATH.exists():
        raise RuntimeError(
            f"No se encuentra el checkpoint de ignición en {MODEL_SAVE_PATH}. "
            "Genéralo con: python -m src.train"
        )

    from src.models.ignition import RobustFireIgnitionModel

    ck = torch.load(MODEL_SAVE_PATH, map_location="cpu", weights_only=False)
    # `hidden_dims` entra en la lista de obligatorias: leerlo con
    # `ck.get("hidden_dims", [64, 128])` seria un valor por defecto plausible --
    # justo la arquitectura por defecto del entrenador -- y un checkpoint de otra
    # version reconstruiria el modelo equivocado sin que nada fallase. [R15]
    faltan = [k for k in ("model_state_dict", "umbral", "n_channels",
                          "temporal_context", "hidden_dims") if k not in ck]
    if faltan:
        raise RuntimeError(
            f"{MODEL_SAVE_PATH} no trae {faltan}. Es un checkpoint anterior al "
            f"contrato de src/train.py. Servirlo exigiría inventarse el umbral "
            f"y el número de canales, que es justo el defecto que esto corrige."
        )
    if ck["n_channels"] != N_IGNITION_CHANNELS:
        raise RuntimeError(
            f"El checkpoint declara {ck['n_channels']} canales y el registro "
            f"{N_IGNITION_CHANNELS}. El fetcher construye {N_IGNITION_CHANNELS}: "
            f"el forward fallaría. Reentrena."
        )

    model = RobustFireIgnitionModel(
        num_input_channels=ck["n_channels"],
        temporal_context=ck["temporal_context"],
        hidden_dims=ck["hidden_dims"],
        dropout=0.2,
    )
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    _ignition_model = model
    _ignition_meta = {"umbral": float(ck["umbral"]),
                      "cuantiles": dict(ck.get("cuantiles", {}))}
    return _ignition_model


def nivel_de_riesgo(prob: float, meta: dict) -> str:
    """Bandas derivadas de validación, no de 0,25/0,50/0,75 inventados.

    `umbral` es el punto de operación que maximiza el F1 en validación; por
    debajo, el modelo dice que no. Los cuantiles q90 y q99 son los de la
    distribución de probabilidad sobre validación, así que "Extremo" significa
    "entre el 1% más alto que el modelo ha visto", no un número redondo.
    """
    umbral = float(meta["umbral"])
    q = meta.get("cuantiles", {})
    q90, q99 = q.get("q90"), q.get("q99")

    if prob < umbral:
        return "Bajo"
    if q90 is not None and prob < q90:
        return "Moderado"
    if q99 is not None and prob < q99:
        return "Alto"
    return "Extremo"


async def predict_ignition(tensor_np: np.ndarray, features: dict) -> dict:
    """Ejecuta el modelo de ignición sobre el tensor del fetcher."""
    if "error" in features:
        return {"error": features["error"]}

    model = get_ignition_model()
    device = next(model.parameters()).device
    input_tensor = torch.from_numpy(tensor_np).to(device)

    with torch.no_grad():
        logit = model(input_tensor)["ignition"].item()
    prob = float(torch.sigmoid(torch.tensor(logit)).item())

    return {
        "probability": prob,
        "risk_level": nivel_de_riesgo(prob, _ignition_meta),
        "umbral": float(_ignition_meta["umbral"]),
    }
```

Añadir el import que falta en la cabecera del fichero:

```python
from src.features import SPREAD_CHANNELS, N_IGNITION_CHANNELS
```

- [ ] **Step 4: Apuntar config al modelo nuevo**

En `src/config.py`, sustituir la línea de `MODEL_SAVE_PATH` por:

```python
MODEL_SAVE_PATH = Path(os.getenv("IGNITION_MODEL_PATH",
                                 MODELS_DIR / "ignition_convlstm_v2.pth"))
```

- [ ] **Step 5: Actualizar el test que fijaba el defecto**

`tests/test_inference_loading.py::test_get_ignition_model_raises_on_channel_mismatch` afirmaba que el checkpoint debe encajar con `IGNITION_NUM_CHANNELS = 18`, es decir, **fijaba el defecto en su sitio**. Sustituir ese fichero por un reenvío al nuevo:

```python
"""La carga del modelo de ignicion se prueba en tests/test_api_ignicion.py.

Este fichero contenia `test_get_ignition_model_raises_on_channel_mismatch`, que
afirmaba que el checkpoint debe encajar con IGNITION_NUM_CHANNELS = 18. Esa
constante ERA el defecto: el fetcher construia 37 canales y el forward
reventaba. El test verde daba cobertura aparente a un endpoint roto.
"""
import pytest

from src.api import inference as inf


def test_sin_checkpoint_falla_ruidosamente(monkeypatch, tmp_path):
    monkeypatch.setattr(inf, "MODEL_SAVE_PATH", tmp_path / "no_existe.pth")
    monkeypatch.setattr(inf, "_ignition_model", None)
    with pytest.raises(RuntimeError, match="No se encuentra"):
        inf.get_ignition_model()
```

- [ ] **Step 6: Añadir el punto de borde a la paridad (contrato C5)**

Al final de `tests/test_train_serve_parity.py`:

```python
# Tarifa. Medido: cae en la celda (fil=910, col=236) de una rejilla de 920x1188,
# es decir a 9 celdas del borde sur -- dentro de las 32 que obligan a desplazar la
# ventana. El primer candidato fue Cabo de Gata y NO servia: sale a distancia 32
# EXACTA, la ventana [cy-32, cy+32] cabe justo, no hay desplazamiento y el test
# habria pasado sin pisar el camino de borde. [R16]
TARIFA = (36.01, -5.61)


@pytest.mark.datacube
def test_un_punto_de_borde_no_rompe_la_paridad(real_datacube_path):
    """El entrenamiento DESPLAZA la ventana en los bordes; la API RELLENA con
    ceros en unidades crudas y luego normaliza, lo que convierte el relleno en
    un z-score muy negativo. El test de paridad usaba un punto interior (Unya de
    Quintana) y nunca pisaba ese camino.

    El test comprueba PRIMERO que el punto esta de verdad en el borde. Sin esa
    comprobacion, un cambio futuro en la extension de la rejilla lo convertiria
    en un punto interior y el test seguiria verde sin verificar nada. [R16]
    """
    import asyncio

    import xarray as xr
    from pyproj import Transformer

    from src.api.data_fetcher import get_ignition_tensor
    from src.features import N_IGNITION_CHANNELS

    # Precondicion: el punto debe estar a menos de 32 celdas de algun borde.
    with xr.open_dataset(real_datacube_path) as ds:
        alto, ancho = ds.sizes["y"], ds.sizes["x"]
        tr = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
        x_3035, y_3035 = tr.transform(TARIFA[1], TARIFA[0])
        cx = int(np.abs(ds.x.values - x_3035).argmin())
        cy = int(np.abs(ds.y.values - y_3035).argmin())

    distancia = min(cy, alto - 1 - cy, cx, ancho - 1 - cx)
    assert distancia < 32, (
        f"el punto de prueba esta a {distancia} celdas del borde, asi que la "
        f"ventana de 64x64 cabe sin desplazarse y este test no ejercita el "
        f"camino de borde. Elige otro punto."
    )

    tensor, _ = asyncio.run(get_ignition_tensor(TARIFA[0], TARIFA[1], "2024-08-10"))
    assert tensor.shape == (1, 3, N_IGNITION_CHANNELS, 64, 64)
    assert not np.isnan(tensor).any(), "el borde deja NaN en el tensor servido"
```

- [ ] **Step 7: Ejecutar todo**

```bash
.venv/bin/python -m pytest tests/test_api_ignicion.py tests/test_inference_loading.py -v
.venv/bin/python -m pytest tests/ -q
```
Expected: verde. Los tests marcados `datacube` se saltan si `DATACUBE_PATH` no está definido.

- [ ] **Step 8: Commit**

```bash
git add src/api/inference.py src/config.py tests/test_api_ignicion.py tests/test_inference_loading.py tests/test_train_serve_parity.py
git commit -m "fix(api): build the model from the checkpoint and serve its own threshold"
```

---

### Task 7: Un fallo de guardado no desplaza la numeración

**Files:**
- Modify: `src/data/data_ignition_improved.py` (`precompute_patches`)
- Modify: `scripts/precompute_data.py:313-314`
- Test: `tests/test_numeracion_parches.py` (crear)

**Interfaces:**
- Consumes: nada.
- Produces: `precompute_patches(dataset, output_dir, start_index=0) -> dict` con las claves `guardados`, `consumidos`, `fallidos`. `scripts/precompute_data.py` avanza por `consumidos`.

`global_indices[split] += saved_count`, pero `saved_count` no se incrementa cuando un guardado falla, mientras los ficheros se escriben en `start_index + i`. Un solo fallo desplaza la numeración y el mes siguiente pisa índices existentes, que el guardia `if save_path.exists()` salta en silencio.

- [ ] **Step 1: Escribir el test que falla**

Crear `tests/test_numeracion_parches.py`:

```python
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
import torch

from src.data.data_ignition_improved import precompute_patches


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
        if str(path).endswith("patch_2.pt"):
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
```

- [ ] **Step 2: Ejecutar y confirmar que falla**

Run: `.venv/bin/python -m pytest tests/test_numeracion_parches.py -v`
Expected: FALLA — `precompute_patches` devuelve un `int`, no un dict.

- [ ] **Step 3: Corregir `precompute_patches`**

En `src/data/data_ignition_improved.py`, sustituir el cuerpo de `precompute_patches` desde `saved_count = 0` hasta el `return` por:

```python
    saved_count = 0
    fallidos = []

    for i in tqdm(range(len(dataset))):
        global_idx = start_index + i
        save_path = output_path / f"patch_{global_idx}.pt"

        if save_path.exists():
            saved_count += 1
            continue

        try:
            x, y = dataset[i]
            meta = dataset.samples[i]
            torch.save({
                'x': x.clone(),
                'y': y.clone(),
                'time_index': int(meta['time_index']),
                'cy': int(meta['y']),
                'cx': int(meta['x']),
            }, save_path)
            saved_count += 1
        except Exception as e:
            # Se registra y se sigue, pero el indice `i` queda CONSUMIDO: el
            # llamante debe avanzar por `consumidos`, no por `guardados`. Si
            # avanzara por `guardados`, el siguiente bloque empezaria en un
            # indice ya ocupado y lo saltaria en silencio. [H9]
            fallidos.append({"indice": global_idx, "error": repr(e)})

    if fallidos:
        print(f"⚠️  {len(fallidos)} parches no se pudieron guardar. "
              f"Primeros: {[f['indice'] for f in fallidos[:5]]}")
        tope = max(1, int(0.01 * len(dataset)))
        if len(fallidos) > tope:
            raise RuntimeError(
                f"{len(fallidos)} fallos de {len(dataset)} en {output_dir}: mas "
                f"del 1%. El soporte se esta degradando demasiado deprisa para "
                f"que la generacion sea reproducible."
            )

    print("✅ Pre-computación completada.")
    return {"guardados": saved_count,
            "consumidos": len(dataset),
            "fallidos": fallidos}
```

- [ ] **Step 4: Actualizar el llamante**

En `scripts/precompute_data.py`, sustituir:

```python
                    saved_count = precompute_patches(dataset, split_dir, start_index=start_idx)
                    global_indices[split_name] += saved_count
```

por:

```python
                    res = precompute_patches(dataset, split_dir, start_index=start_idx)
                    # Se avanza por los indices CONSUMIDOS, no por los guardados:
                    # un fallo deja un hueco en la numeracion, y avanzar por
                    # `guardados` haria que el mes siguiente pisara ficheros que
                    # ya existen. [H9]
                    global_indices[split_name] += res["consumidos"]
```

- [ ] **Step 5: Ejecutar y confirmar que pasa**

Run: `.venv/bin/python -m pytest tests/test_numeracion_parches.py -v`
Expected: 2 passed.

- [ ] **Step 6: Commit**

```bash
git add src/data/data_ignition_improved.py scripts/precompute_data.py tests/test_numeracion_parches.py
git commit -m "fix(data): advance patch numbering by indices consumed, not saved"
```

---

### Task 8: Higiene medida

**Files:**
- Create: `src/grid.py`
- Modify: `src/firms.py:72-95`
- Modify: `src/api/data_fetcher.py` (celda y `nan_to_num`)
- Modify: `scripts/precompute_data.py` (`lst_units`)
- Test: `tests/test_grid.py` (crear), `tests/test_higiene_fetcher.py` (crear)

**Interfaces:**
- Produces: `src.grid.celdas_desde_xy(ds, x, y) -> tuple[np.ndarray, np.ndarray]` (fil, col) y `src.grid.celda_desde_xy(ds, x, y) -> tuple[int, int]`.

Tres defectos independientes pero pequeños, agrupados porque ninguno merece su propio ciclo de revisión.

**Importante:** `src/grid.py` implementa la convención de **borde** (`floor`), que es la que usó `firms.py` para construir la etiqueta ya generada. Cambiarla a centro movería las etiquetas media celda e **invalidaría los 131.733 parches**, lo que las Global Constraints prohíben. `data_fetcher` es el que se alinea.

- [ ] **Step 1: Escribir los tests de la rejilla**

Crear `tests/test_grid.py`:

```python
"""Una sola respuesta a "en que celda cae este punto".

Defecto que fija este test: habia dos implementaciones distintas.
`src/firms.py` usaba `floor((x - x0) / res)` (convencion de BORDE) y
`src/api/data_fetcher.py` usaba `argmin(|x - ds.x|)` (convencion de CENTRO).
Difieren en media celda.

Medido por correlacion cruzada de is_fire_firms contra el is_fire del datacubo
sobre los 12 dias mas activos, el pico esta en (0,0): no hay desplazamiento de
celda ENTERA. Pero tener dos respuestas para la misma pregunta es exactamente
lo que src/features.py evita para las variables.

Se adopta la convencion de BORDE porque es la que construyo la etiqueta ya
generada: cambiarla invalidaria los 131.733 parches.
"""
import numpy as np
import pytest
import xarray as xr

from src.grid import celda_desde_xy, celdas_desde_xy


@pytest.fixture
def rejilla():
    """5x4 celdas de 1000 m. y decrece, como en el datacubo real."""
    return xr.Dataset(coords={
        "y": np.array([2000.0, 1000.0, 0.0, -1000.0, -2000.0]),
        "x": np.array([0.0, 1000.0, 2000.0, 3000.0]),
    })


def test_el_origen_cae_en_la_celda_cero(rejilla):
    assert celda_desde_xy(rejilla, 0.0, 2000.0) == (0, 0)


def test_dentro_de_la_celda_no_salta(rejilla):
    """999 m a la derecha del origen sigue siendo la celda 0."""
    assert celda_desde_xy(rejilla, 999.0, 2000.0) == (0, 0)


def test_al_cruzar_el_borde_salta_una_celda(rejilla):
    assert celda_desde_xy(rejilla, 1000.0, 2000.0) == (0, 1)


def test_el_eje_y_decrece(rejilla):
    assert celda_desde_xy(rejilla, 0.0, 1000.0) == (1, 0)
    assert celda_desde_xy(rejilla, 0.0, -1500.0) == (3, 0)


def test_la_version_vectorizada_coincide_con_la_escalar(rejilla):
    xs = np.array([0.0, 999.0, 1000.0, 2500.0])
    ys = np.array([2000.0, 2000.0, 2000.0, -1500.0])
    fil, col = celdas_desde_xy(rejilla, xs, ys)
    for i in range(len(xs)):
        assert (int(fil[i]), int(col[i])) == celda_desde_xy(rejilla, xs[i], ys[i])
```

- [ ] **Step 2: Ejecutar y confirmar que falla**

Run: `.venv/bin/python -m pytest tests/test_grid.py -v`
Expected: `ModuleNotFoundError: No module named 'src.grid'`.

- [ ] **Step 3: Crear `src/grid.py`**

```python
"""Fuente unica de la georreferenciacion: de coordenadas EPSG:3035 a celda.

Existe por la misma razon que src/features.py: habia dos implementaciones de la
misma pregunta, y diferian en media celda.

    src/firms.py            floor((x - x0) / res)      convencion de BORDE
    src/api/data_fetcher.py argmin(|x - ds.x|)         convencion de CENTRO

Se adopta la de BORDE. No porque este demostrado que ds.x son bordes -- los
atributos del datacubo no lo dicen: geospatial_x_min coincide con x[0], asi que
se escribieron desde las coordenadas -- sino porque es la que construyo la
etiqueta is_fire_firms y, con ella, los 131.733 parches. Cambiarla los
invalidaria.

Medida que acota el riesgo: la correlacion cruzada de is_fire_firms contra el
is_fire del datacubo sobre los 12 dias mas activos tiene el pico en (0,0), con
3.161 celdas coincidentes frente a 2.675-2.875 en los ocho vecinos. No hay
desplazamiento de celda entera. Un sesgo sub-celda no es resoluble asi y queda
declarado como limitacion en la memoria.
"""
from __future__ import annotations

import numpy as np


def _resolucion(ds) -> float:
    return float(abs(float(ds.x[1]) - float(ds.x[0])))


def celdas_desde_xy(ds, x, y):
    """(fil, col) para arrays de coordenadas EPSG:3035. No recorta al dominio."""
    res = _resolucion(ds)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    col = np.floor((x - float(ds.x[0])) / res).astype(np.int64)
    fil = np.floor((float(ds.y[0]) - y) / res).astype(np.int64)  # el eje y decrece
    return fil, col


def celda_desde_xy(ds, x: float, y: float) -> tuple[int, int]:
    """(fil, col) para un punto. Misma convencion que la version vectorizada."""
    fil, col = celdas_desde_xy(ds, np.array([x]), np.array([y]))
    return int(fil[0]), int(col[0])
```

- [ ] **Step 4: Ejecutar y confirmar que pasa**

Run: `.venv/bin/python -m pytest tests/test_grid.py -v`
Expected: 5 passed.

- [ ] **Step 5: Hacer que `firms.py` use el módulo**

En `src/firms.py`, dentro de `a_rejilla`, sustituir el cálculo de `col` y `fil` por:

```python
    from src.grid import celdas_desde_xy

    tr = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    x, y = tr.transform(df["longitude"].values, df["latitude"].values)
    fil, col = celdas_desde_xy(ds, x, y)
```

(borrando las líneas de `res`, `col` y `fil` que había).

- [ ] **Step 6: Verificar que la etiqueta no cambia**

Run:
```bash
.venv/bin/python -c "
import xarray as xr, numpy as np
from pathlib import Path
from src import config
from src.firms import cargar, a_rejilla
ds = xr.open_dataset(config.DATACUBE_PATH)
d = a_rejilla(cargar(Path(config.PROCESSED_DIR)/'firms', verbose=False), ds, verbose=False)
print('detecciones en rejilla:', len(d))
print('hash de celdas:', int((d['fil'].values*100000+d['col'].values).sum()))
"
```
Expected: `detecciones en rejilla: 170811` — **el mismo número** que antes del cambio. Si difiere, la convención cambió y hay que parar: invalidaría los parches.

- [ ] **Step 7: Alinear `data_fetcher` y quitar el `nan_to_num`**

Crear `tests/test_higiene_fetcher.py`:

```python
"""El fetcher no puede tapar NaN despues de normalizar.

Defecto que fija este test: `get_ignition_tensor` dedica quince lineas a
explicar por que los NaN se rellenan POR CANAL y en unidades CRUDAS, ANTES de
normalizar (contrato F-07)... y luego termina con
`np.nan_to_num(raw[np.newaxis, ...], nan=0.0)` sobre el tensor YA NORMALIZADO,
que es exactamente lo que el comentario dice que esta mal. Si el relleno por
canal se deja algo, ese `nan_to_num` lo tapa y nadie se entera.

Las Global Constraints del proyecto prohiben el valor por defecto plausible.
"""
from pathlib import Path

FUENTE = Path(__file__).resolve().parents[1] / "src" / "api" / "data_fetcher.py"


def test_no_hay_nan_to_num_sobre_el_tensor_normalizado():
    texto = FUENTE.read_text()
    assert "nan_to_num" not in texto, (
        "nan_to_num sobre el tensor normalizado convierte un hueco en la media "
        "del canal y lo hace en silencio. El relleno va antes de normalizar."
    )


def test_usa_la_rejilla_unica():
    texto = FUENTE.read_text()
    assert "from src.grid import" in texto, (
        "data_fetcher debe usar src.grid, no su propio argmin"
    )
```

En `src/api/data_fetcher.py`, sustituir la línea de `cx`/`cy` por:

```python
    from src.grid import celda_desde_xy

    cy, cx = celda_desde_xy(ds, x_3035, y_3035)
```

Y sustituir el `return` final de `get_ignition_tensor` por:

```python
    if np.isnan(raw).any():
        canales_con_nan = sorted({IGNITION_CHANNELS[c]
                                  for c in np.unique(np.where(np.isnan(raw))[1])})
        raise ValueError(
            f"Quedan NaN tras el relleno por canal en: {canales_con_nan}. "
            f"Antes esto se tapaba con np.nan_to_num sobre el tensor ya "
            f"normalizado, que convierte el hueco en la media del canal sin "
            f"avisar. Revisa nan_fill_values y las estadisticas."
        )

    return raw[np.newaxis, ...], {
        "features": ext_feat,
        "x_3035": float(x_3035),
        "y_3035": float(y_3035),
        "cell_bounds": cell_bounds
    }
```

- [ ] **Step 8: `lst_units` explícito en el generador**

En `scripts/precompute_data.py`, sustituir:

```python
                ds_chunk = compute_derived_features(ds_chunk)
```

por:

```python
                # lst_units explicito: con "auto" la unidad se infiere del maximo
                # del CHUNK, asi que meses distintos salian en convenciones
                # distintas, con ~280 unidades de diferencia en el mismo canal.
                # El arreglo vive en preprocessing.py desde V-05 y este llamante
                # no lo honraba. LST esta en K segun src/features.py.
                ds_chunk = compute_derived_features(ds_chunk, lst_units="K")
```

- [ ] **Step 9: Ejecutar todo**

```bash
.venv/bin/python -m pytest tests/test_grid.py tests/test_higiene_fetcher.py -v
.venv/bin/python -m pytest tests/ -q
DATACUBE_PATH="$DATACUBE_PATH" .venv/bin/python -m pytest tests/test_train_serve_parity.py -v -m datacube
```
Expected: verde.

**Si `test_static_channels_are_identical` falla**, es informacion, no una regresion:
significa que para ese punto concreto las dos convenciones caian en celdas
DISTINTAS, y la paridad que el test declaraba verde nunca fue tal. En ese caso:
anotar el punto y el desplazamiento en el ledger, dejar el test en verde
adoptando la celda de `src.grid` como la correcta (es la que construyo la
etiqueta), y llevarlo a las limitaciones de la Task 13. **No** revertir a
`argmin`: eso restauraria las dos convenciones.

- [ ] **Step 10: Commit**

```bash
git add src/grid.py src/firms.py src/api/data_fetcher.py scripts/precompute_data.py tests/test_grid.py tests/test_higiene_fetcher.py
git commit -m "fix: single grid convention, explicit lst_units, no silent NaN fill"
```

---

### Task 9: Precisión a prevalencia de despliegue

**Files:**
- Create: `src/metrics.py`
- Test: `tests/test_metrics.py` (crear)

**Interfaces:**
- Consumes: `tpr` y `fpr` de `outputs/test_results_v2.json` (Task 5).
- Produces: `src.metrics.precision_a_prevalencia(tpr: float, fpr: float, pi: float) -> float` y `src.metrics.curva_de_precision(tpr, fpr, pis) -> list[tuple[float, float]]`.

El diseño inicial pedía generar un split `test_deployment` con ratio 100:1. Medido: con 4.353 positivos en test son **439.653 parches ≈ 773 GB**, 3,3 veces el dataset entero, y no caben en los 658 GB libres. No hace falta: TPR y FPR son condicionales a la clase verdadera, así que no dependen de la prevalencia.

- [ ] **Step 1: Escribir el test (contrato C9)**

Crear `tests/test_metrics.py`:

```python
"""La precision reponderada debe coincidir con la medida directa.

Por que existe: evaluar a prevalencia de despliegue exigiria un conjunto de
test con ~100 negativos por positivo. Medido, son 439.653 parches (~773 GB),
3,3 veces el dataset entero, y no caben en el disco.

No hace falta. TPR y FPR son CONDICIONALES a la clase verdadera --
TPR = P(pred=1 | y=1), FPR = P(pred=1 | y=0) -- asi que no cambian con la
proporcion de clases. La precision si:

    Precision(pi) = TPR*pi / (TPR*pi + FPR*(1-pi))

Este test construye una poblacion sintetica de prevalencia conocida, mide la
precision contando, y comprueba que la formula da lo mismo. Si la formula
estuviera mal, los numeros de despliegue del TFG serian inventados.
"""
import numpy as np
import pytest

from src.metrics import curva_de_precision, precision_a_prevalencia


def test_coincide_con_la_medida_directa():
    """Poblacion de 1.000.000 con prevalencia 0,001, TPR 0,9 y FPR 0,05."""
    n, pi, tpr, fpr = 1_000_000, 0.001, 0.9, 0.05
    n_pos = int(n * pi)
    n_neg = n - n_pos

    tp = n_pos * tpr
    fp = n_neg * fpr
    precision_contada = tp / (tp + fp)

    assert precision_a_prevalencia(tpr, fpr, pi) == pytest.approx(precision_contada)


def test_a_prevalencia_un_medio_no_cambia_nada():
    """Con clases equilibradas, precision = TPR / (TPR + FPR)."""
    assert precision_a_prevalencia(0.8, 0.2, 0.5) == pytest.approx(0.8 / (0.8 + 0.2))


def test_la_precision_cae_al_bajar_la_prevalencia():
    """Es el punto del ejercicio: un modelo bueno en un test 2:1 puede ser
    inutil a 1 entre 35.000."""
    alta = precision_a_prevalencia(0.9, 0.05, 0.33)
    baja = precision_a_prevalencia(0.9, 0.05, 2.8e-5)
    assert baja < alta
    assert baja < 0.01


def test_sin_falsos_positivos_la_precision_es_uno():
    assert precision_a_prevalencia(0.9, 0.0, 1e-5) == pytest.approx(1.0)


def test_un_modelo_que_no_detecta_nada_da_cero():
    assert precision_a_prevalencia(0.0, 0.1, 0.5) == pytest.approx(0.0)


def test_la_curva_devuelve_un_punto_por_prevalencia():
    pis = [1e-5, 1e-4, 1e-3]
    curva = curva_de_precision(0.9, 0.05, pis)
    assert [p for p, _ in curva] == pis
    assert all(0.0 <= v <= 1.0 for _, v in curva)


@pytest.mark.parametrize("pi", [-0.1, 1.5])
def test_una_prevalencia_imposible_falla(pi):
    with pytest.raises(ValueError):
        precision_a_prevalencia(0.9, 0.05, pi)
```

- [ ] **Step 2: Ejecutar y confirmar que falla**

Run: `.venv/bin/python -m pytest tests/test_metrics.py -v`
Expected: `ModuleNotFoundError: No module named 'src.metrics'`.

- [ ] **Step 3: Crear `src/metrics.py`**

```python
"""Metricas que corrigen por prevalencia.

El conjunto de test esta construido 2:1 neg/pos, que es una proporcion de
banco de pruebas, no la del mundo: FIRMS marca 55.913 celdas-dia de
2.003.093.540 en el periodo, es decir una prevalencia de ~2,8e-5. Una precision
medida sobre el test equilibrado NO es la que veria un usuario.

Reponderar es exacto y gratis porque TPR y FPR son condicionales a la clase
verdadera y por tanto invariantes a la proporcion de clases. Generar un
conjunto con la prevalencia real habria costado ~773 GB.
"""
from __future__ import annotations

# Prevalencia medida de arranque por celda-dia sobre el dominio y el periodo de
# estudio: 55.913 celdas-dia marcadas de 2.003.093.540. Ver el ledger SDD, R53.
PREVALENCIA_MEDIDA = 55_913 / 2_003_093_540


def precision_a_prevalencia(tpr: float, fpr: float, pi: float) -> float:
    """Precision que tendria el modelo si la prevalencia fuese `pi`.

        Precision = TP / (TP + FP) = TPR*pi / (TPR*pi + FPR*(1-pi))

    Devuelve 0.0 cuando el modelo no marca nada (denominador nulo): no hay
    positivos predichos, asi que no hay precision que medir.
    """
    if not 0.0 <= pi <= 1.0:
        raise ValueError(f"la prevalencia debe estar en [0, 1], no {pi}")
    if not 0.0 <= tpr <= 1.0:
        raise ValueError(f"TPR fuera de [0, 1]: {tpr}")
    if not 0.0 <= fpr <= 1.0:
        raise ValueError(f"FPR fuera de [0, 1]: {fpr}")

    positivos_predichos = tpr * pi + fpr * (1.0 - pi)
    if positivos_predichos == 0.0:
        return 0.0
    return (tpr * pi) / positivos_predichos


def curva_de_precision(tpr: float, fpr: float, pis) -> list[tuple[float, float]]:
    """[(prevalencia, precision)] para declarar el supuesto en vez de esconderlo."""
    return [(float(p), precision_a_prevalencia(tpr, fpr, float(p))) for p in pis]
```

- [ ] **Step 4: Ejecutar y confirmar que pasa**

Run: `.venv/bin/python -m pytest tests/test_metrics.py -v`
Expected: 8 passed.

- [ ] **Step 5: Commit**

```bash
git add src/metrics.py tests/test_metrics.py
git commit -m "feat(metrics): precision reweighted to deployment prevalence"
```

---

### Task 10: Líneas base de ignición

**Files:**
- Create: `scripts/baselines_ignicion.py`
- Test: `tests/test_baselines_ignicion.py` (crear)

**Interfaces:**
- Consumes: los parches de val y test, `src.train.indices_existentes`, `src.train.elegir_umbral`.
- Produces: `outputs/baselines_ignicion.json` con una entrada por línea base: `{"auprc", "auroc", "precision", "recall", "f1", "umbral", "tpr", "fpr"}`.

Sin esto, ningún número de la ConvLSTM significa nada: un AUROC de 0,93 sólo es defendible frente a lo que cuesta menos. **Contrato C10: las líneas base usan el mismo test y el mismo protocolo de umbral que la ConvLSTM** — umbral elegido en validación, aplicado en test.

- [ ] **Step 1: Escribir el test que falla**

Crear `tests/test_baselines_ignicion.py`:

```python
"""Las lineas base deben jugar con las mismas reglas que la ConvLSTM.

Si la linea base eligiera su umbral en test y la ConvLSTM en validacion, la
comparacion favoreceria a la linea base y el TFG concluiria lo contrario de lo
que los datos dicen. El contrato es: mismo conjunto, mismo protocolo.

`puntuacion_fwi` se prueba aparte porque es la parte que puede equivocarse en
silencio: coger el canal equivocado del tensor da una linea base artificialmente
mala, y eso hace que la ConvLSTM parezca mejor de lo que es.
"""
import numpy as np
import torch

from scripts.baselines_ignicion import puntuacion_fwi
from src.features import IGNITION_CHANNELS


def test_la_puntuacion_fwi_lee_el_canal_y_el_pixel_correctos():
    c = IGNITION_CHANNELS.index("FWI")
    x = torch.zeros(3, len(IGNITION_CHANNELS), 64, 64)
    x[-1, c, 32, 32] = 4.2          # ultimo dia, canal FWI, pixel central
    x[0, c, 32, 32] = -99.0         # dia anterior: no debe leerse
    x[-1, c, 0, 0] = 99.0           # esquina: no debe leerse

    assert puntuacion_fwi(x) == np.float32(4.2)


def test_la_puntuacion_fwi_no_depende_del_resto_de_canales():
    c = IGNITION_CHANNELS.index("FWI")
    x = torch.randn(3, len(IGNITION_CHANNELS), 64, 64)
    x[-1, c, 32, 32] = 7.0
    assert puntuacion_fwi(x) == np.float32(7.0)
```

- [ ] **Step 2: Ejecutar y confirmar que falla**

Run: `.venv/bin/python -m pytest tests/test_baselines_ignicion.py -v`
Expected: `ModuleNotFoundError: No module named 'scripts.baselines_ignicion'`.

- [ ] **Step 3: Crear el script**

```python
#!/usr/bin/env python3
"""Lineas base de ignicion, para que las metricas de la ConvLSTM signifiquen algo.

Dos, ambas sobre los mismos parches y con el mismo protocolo que la ConvLSTM:
umbral elegido en VALIDACION, aplicado en TEST.

  FWI solo          El indice meteorologico de peligro en el pixel y el dia de
                    la prediccion. Es la referencia operativa que usan los
                    servicios de emergencias y la primera pregunta de un
                    tribunal. Ojo al interpretarla: PHYSICS_RULES ya exige
                    FWI >= 1.0 a positivos y negativos, asi que el margen que le
                    queda dentro del conjunto filtrado es estrecho POR
                    CONSTRUCCION. Se declara junto al numero.

  Logistica         Regresion logistica sobre los 37 canales del pixel central
                    del ultimo dia, sin estructura espacial ni temporal. Aisla
                    la pregunta que importa: aporta algo la maquinaria ConvLSTM,
                    o el trabajo lo hacen las variables?

Si la ConvLSTM no bate claramente a ambas, ESE es el resultado.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.features import IGNITION_CHANNELS
from src.train import elegir_umbral, indices_existentes

CANAL_FWI = IGNITION_CHANNELS.index("FWI")
CENTRO = 32


def puntuacion_fwi(x: torch.Tensor) -> np.float32:
    """FWI en el pixel etiquetado, el ultimo dia del contexto.

    El ultimo dia porque es el de la prediccion: el parche trae t-2..t y la
    etiqueta es t+1. El pixel central porque la etiqueta es puntual.
    """
    return np.float32(x[-1, CANAL_FWI, CENTRO, CENTRO].item())


def vector_central(x: torch.Tensor) -> np.ndarray:
    """Los 37 canales del pixel etiquetado, el ultimo dia. Sin espacio ni tiempo."""
    return x[-1, :, CENTRO, CENTRO].numpy().astype(np.float32)


def _cargar(split_dir, extractor, limite=None):
    idx = indices_existentes(split_dir, verbose=False)
    if limite is not None and len(idx) > limite:
        idx = [idx[i] for i in np.linspace(0, len(idx) - 1, limite).astype(int)]
    X, y = [], []
    for n in idx:
        try:
            d = torch.load(split_dir / f"patch_{n}.pt", weights_only=False)
        except Exception:
            continue   # parche ilegible: el disco pierde bloques. Se cuenta abajo.
        X.append(extractor(d["x"]))
        y.append(float(d["y"]))
    if not X:
        raise SystemExit(f"no se pudo leer ni un parche de {split_dir}")
    return np.array(X), np.array(y)


def _metricas(y_true, scores, umbral):
    pred = (scores >= umbral).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "umbral": float(umbral),
        "auprc": float(average_precision_score(y_true, scores)),
        "auroc": float(roc_auc_score(y_true, scores)),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "tpr": recall,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data_dir",
                    default=str(config.PROCESSED_DIR / "patches_temporal_strict_FULL"))
    ap.add_argument("--limite_train", type=int, default=20000,
                    help="submuestra de train para la logistica; leer 94.365 "
                         "parches del disco externo cuesta mucho mas de lo que "
                         "anyade a un modelo de 37 parametros")
    ap.add_argument("--out", default=str(config.OUTPUTS_DIR / "baselines_ignicion.json"))
    args = ap.parse_args()

    base = Path(args.data_dir)
    resultados = {}

    # --- FWI solo ---
    print("📐 FWI solo...")
    fwi_val_X, fwi_val_y = _cargar(base / "val", puntuacion_fwi)
    fwi_test_X, fwi_test_y = _cargar(base / "test", puntuacion_fwi)
    umbral_fwi, _ = elegir_umbral(fwi_val_y, fwi_val_X)
    resultados["fwi_solo"] = _metricas(fwi_test_y, fwi_test_X, umbral_fwi)
    resultados["fwi_solo"]["nota"] = (
        "PHYSICS_RULES ya exige FWI >= 1.0 a positivos y negativos, asi que el "
        "margen de esta linea base dentro del conjunto filtrado es estrecho por "
        "construccion."
    )

    # --- Regresion logistica sobre el pixel central ---
    print(f"📐 Logistica (hasta {args.limite_train:,} de train)...")
    tr_X, tr_y = _cargar(base / "train", vector_central, limite=args.limite_train)
    va_X, va_y = _cargar(base / "val", vector_central)
    te_X, te_y = _cargar(base / "test", vector_central)

    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
    clf.fit(tr_X, tr_y)
    umbral_log, _ = elegir_umbral(va_y, clf.predict_proba(va_X)[:, 1])
    resultados["logistica_pixel_central"] = _metricas(
        te_y, clf.predict_proba(te_X)[:, 1], umbral_log)
    resultados["logistica_pixel_central"]["n_train"] = int(len(tr_y))

    for nombre, m in resultados.items():
        print(f"\n{nombre}")
        for k, v in m.items():
            print(f"   {k:12s} {v}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(resultados, f, indent=2)
    print(f"\n✅ {args.out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Asegurar que `scripts` es importable**

Run: `ls scripts/__init__.py`
Expected: existe. Si no, `touch scripts/__init__.py`.

- [ ] **Step 5: Ejecutar y confirmar que pasa**

Run: `.venv/bin/python -m pytest tests/test_baselines_ignicion.py -v`
Expected: 2 passed.

- [ ] **Step 6: Commit**

```bash
git add scripts/baselines_ignicion.py tests/test_baselines_ignicion.py
git commit -m "feat(eval): FWI-only and centre-pixel logistic baselines for ignition"
```

---

### Task 11: Línea base de persistencia para propagación

**Files:**
- Create: `scripts/baseline_persistence.py`
- Test: `tests/test_baseline_persistence.py` (crear)

**Interfaces:**
- Produces: `outputs/baseline_persistence.json` con `{"iou", "dice", "precision", "recall", "n_dias"}`.

Cumple la Task 15 del plan 2026-08-26. El modelo de propagación recibe `fire_state(t)` y predice `fire(t+1)`: copiar la entrada resuelve gran parte del problema. **Decisión del usuario: medir antes de tocar las pérdidas.** Si la persistencia gana, arreglar FSS y BCE es maquillaje.

- [ ] **Step 1: Escribir el test que falla**

Crear `tests/test_baseline_persistence.py`:

```python
"""La persistencia es el listón que el modelo de propagacion debe superar.

Predecir fire(t+1) = fire(t) no requiere aprender nada, y en un fenomeno que
persiste dias acierta mucho. Un IoU del modelo que no se compare contra este
numero no dice si el modelo aporta algo.

Estos tests fijan la aritmetica de las metricas de segmentacion, que es donde
un signo o un eje equivocado pasa desapercibido.
"""
import numpy as np

from scripts.baseline_persistence import metricas_binarias


def test_prediccion_perfecta():
    a = np.array([[1, 0], [0, 1]], dtype=bool)
    m = metricas_binarias(a, a)
    assert m["iou"] == 1.0
    assert m["dice"] == 1.0
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0


def test_sin_solape():
    pred = np.array([[1, 0], [0, 0]], dtype=bool)
    real = np.array([[0, 1], [0, 0]], dtype=bool)
    m = metricas_binarias(pred, real)
    assert m["iou"] == 0.0
    assert m["dice"] == 0.0


def test_solape_parcial():
    """2 de 3: IoU = 2/3, Dice = 2*2/(2+3)."""
    pred = np.array([[1, 1, 0]], dtype=bool)
    real = np.array([[1, 1, 1]], dtype=bool)
    m = metricas_binarias(pred, real)
    assert m["iou"] == 2 / 3
    assert m["dice"] == 2 * 2 / (2 + 3)
    assert m["precision"] == 1.0
    assert m["recall"] == 2 / 3


def test_todo_vacio_no_divide_por_cero():
    z = np.zeros((2, 2), dtype=bool)
    m = metricas_binarias(z, z)
    assert all(np.isfinite(v) for v in m.values())
```

- [ ] **Step 2: Ejecutar y confirmar que falla**

Run: `.venv/bin/python -m pytest tests/test_baseline_persistence.py -v`
Expected: `ModuleNotFoundError`.

- [ ] **Step 3: Crear el script**

```python
#!/usr/bin/env python3
"""Linea base de persistencia para propagacion: fire(t+1) = fire(t).

El modelo de propagacion recibe el estado de fuego en t y predice t+1. Copiar la
entrada no exige aprender nada y, en un fenomeno que persiste dias, acierta
mucho. Cualquier IoU del modelo que no se compare contra este numero es un
numero sin escala.

Se mide sobre los anyos de TEST (2023-2024) y sobre la etiqueta de FIRMS, que es
la misma que usa el resto del pipeline.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.firms import abrir_con_etiqueta


def metricas_binarias(pred: np.ndarray, real: np.ndarray) -> dict:
    """IoU, Dice, precision y recall sobre dos mascaras booleanas."""
    pred = pred.astype(bool)
    real = real.astype(bool)
    tp = int((pred & real).sum())
    fp = int((pred & ~real).sum())
    fn = int((~pred & real).sum())

    union = tp + fp + fn
    return {
        "iou": tp / union if union else 1.0,
        "dice": (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0,
        "precision": tp / (tp + fp) if tp + fp else 1.0,
        "recall": tp / (tp + fn) if tp + fn else 1.0,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--desde", default="2023-01-01")
    ap.add_argument("--hasta", default="2024-12-31")
    ap.add_argument("--out", default=str(config.OUTPUTS_DIR / "baseline_persistence.json"))
    args = ap.parse_args()

    ds = abrir_con_etiqueta(config.DATACUBE_PATH,
                            config.PROCESSED_DIR / "is_fire_firms.nc")
    fuego = ds["is_fire_firms"].sel(time=slice(args.desde, args.hasta))
    spain = ds["is_spain"].values > 0.5
    n = fuego.sizes["time"]
    print(f"📅 {n} dias entre {args.desde} y {args.hasta}")

    acumulado = {"iou": [], "dice": [], "precision": [], "recall": []}
    dias_con_fuego = 0

    for i in range(n - 1):
        hoy = (fuego.isel(time=i).values > 0) & spain
        manyana = (fuego.isel(time=i + 1).values > 0) & spain
        if not manyana.any() and not hoy.any():
            continue   # dia sin fuego en ninguno de los dos: no informa
        dias_con_fuego += 1
        for k, v in metricas_binarias(hoy, manyana).items():
            acumulado[k].append(v)

    ds.close()

    res = {k: float(np.mean(v)) for k, v in acumulado.items()}
    res["n_dias"] = int(dias_con_fuego)
    print("\n🔥 Persistencia (fire(t+1) = fire(t)):")
    for k, v in res.items():
        print(f"   {k:10s} {v}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n✅ {args.out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Ejecutar y confirmar que pasa**

Run: `.venv/bin/python -m pytest tests/test_baseline_persistence.py -v`
Expected: 4 passed.

- [ ] **Step 5: Ejecutar la línea base de verdad**

Run: `DATACUBE_PATH="$DATACUBE_PATH" .venv/bin/python scripts/baseline_persistence.py`
Expected: un IoU. **Anotarlo**: es el número que el modelo de propagación tiene que batir. Si el IoU de `resultados_spread_v1.md` no lo supera, la Task 13 lo declara y propagación pasa a replanteamiento.

- [ ] **Step 6: Commit**

```bash
git add scripts/baseline_persistence.py tests/test_baseline_persistence.py outputs/baseline_persistence.json
git commit -m "feat(eval): persistence baseline for spread [T15]"
```

---

### Task 12: La corrida única

**Files:**
- Produces: `models/ignition_convlstm_v2.pth`, `outputs/ignition_metrics_v2.json`, `outputs/test_results_v2.json`, `outputs/baselines_ignicion.json`

**Ninguna tarea anterior puede quedar pendiente.** Esta es la que gasta el cómputo.

- [ ] **Step 1: Verificar que todos los contratos están en verde**

```bash
.venv/bin/python -m pytest tests/ -q
DATACUBE_PATH="$DATACUBE_PATH" .venv/bin/python -m pytest tests/ -q -m datacube
```
Expected: todo verde, incluidos C1-C10. **Si algo falla, parar.**

- [ ] **Step 2: Prueba de humo con 2 épocas**

```bash
DATACUBE_PATH="$DATACUBE_PATH" .venv/bin/python -m src.train \
    --epochs 2 --batch-size 16 --workers 4 --etiqueta _humo
```
Expected: termina sin excepciones; imprime AUPRC por época; escribe `models/ignition_convlstm_v2_humo.pth`. Comprobar que el checkpoint trae las claves del contrato:

```bash
.venv/bin/python -c "
import torch
ck = torch.load('models/ignition_convlstm_v2_humo.pth', map_location='cpu', weights_only=False)
print({k: ck[k] for k in ('umbral','auprc','epoch','n_channels','temporal_context','hidden_dims','cuantiles')})
"
```
Expected: `n_channels` = 37, `cuantiles` con las claves `q90` y `q99`, `umbral` finito.

- [ ] **Step 3: Borrar el checkpoint de humo**

```bash
rm models/ignition_convlstm_v2_humo.pth outputs/ignition_metrics_v2_humo.json
```

- [ ] **Step 4: La corrida completa**

```bash
mkdir -p logs
DATACUBE_PATH="$DATACUBE_PATH" nohup caffeinate -dims .venv/bin/python -u -m src.train \
    --epochs 30 --batch-size 16 --workers 4 \
    > logs/train_ignition_v2.log 2>&1 &
```

Vigilar con `tail -f logs/train_ignition_v2.log`. Señales de que algo va mal:
- el AUPRC de validación no sube en las primeras 3 épocas → revisar normalización
- `RuntimeError` por NaN → el relleno por canal no está cubriendo algún canal
- `RuntimeError` de parches ilegibles por encima del 1 % → el disco se degrada

- [ ] **Step 5: Evaluar en test**

```bash
DATACUBE_PATH="$DATACUBE_PATH" .venv/bin/python scripts/evaluate_ignition.py
```
Expected: `outputs/test_results_v2.json` con el umbral **leído**, no recalculado.

- [ ] **Step 6: Ejecutar las líneas base**

```bash
DATACUBE_PATH="$DATACUBE_PATH" .venv/bin/python scripts/baselines_ignicion.py
```

- [ ] **Step 7: Commit**

**El checkpoint NO se commitea.** `/models/` esta ignorado a proposito: son 458 MB
de pesos, y el `.pth` nuevo ronda los 55-75 MB. Un binario de ese tamanyo en git
no se puede revisar, no se puede diferenciar y lastra el clon para siempre. En su
lugar se registra su huella, que es lo que hace falta para saber que un resultado
salio de ESE fichero:

```bash
shasum -a 256 models/ignition_convlstm_v2.pth | tee outputs/checkpoint_sha256.txt
ls -lh models/ignition_convlstm_v2.pth
```

```bash
git add outputs/ignition_metrics_v2.json outputs/test_results_v2.json \
        outputs/baselines_ignicion.json outputs/checkpoint_sha256.txt \
        logs/train_ignition_v2.log
git commit -m "feat(train): retrain ignition ConvLSTM under the corrected protocol"
```

---

### Task 13: Los resultados, honestos

**Files:**
- Create: `docs/resultados_v2.md`
- Modify: `README.md` (quitar lo que ya no es cierto)

**Interfaces:**
- Consumes: `outputs/test_results_v2.json`, `outputs/baselines_ignicion.json`, `outputs/baseline_persistence.json`, `src.metrics.curva_de_precision`.

- [ ] **Step 1: Generar la tabla de precisión reponderada**

```bash
.venv/bin/python -c "
import json
from src.metrics import curva_de_precision, PREVALENCIA_MEDIDA
r = json.load(open('outputs/test_results_v2.json'))
pis = [PREVALENCIA_MEDIDA, 1e-4, 1e-3, 1e-2, 0.33]
for pi, p in curva_de_precision(r['tpr'], r['fpr'], pis):
    print(f'{pi:.2e}  {p:.4f}')
"
```

- [ ] **Step 2: Escribir `docs/resultados_v2.md`**

Estructura obligatoria (rellenar con los números reales, **sin redondear a favor**):

1. **Qué cambió y por qué**: la selección por AUPRC, el umbral congelado, la atención temporal, la cabeza centrada. Una frase por cambio.
2. **Tabla antes/después** sobre test, con la advertencia de que el "antes" (F1 0,8863) se midió con el umbral reajustado sobre el propio conjunto y con un conjunto de negativos distinto, así que **no son comparables directamente**. Decirlo, no esconderlo.
3. **Tabla de líneas base**: ConvLSTM, FWI solo y logística de píxel central, en las mismas columnas. Si la ConvLSTM no bate a la logística, escribirlo en una frase clara.
4. **Precisión a prevalencia de despliegue**, con la curva del Step 1 y el supuesto declarado (π ≈ 2,8e-5).
   Incluir el sha256 y el tamanyo del checkpoint (`outputs/checkpoint_sha256.txt`): el
   `.pth` no viaja en git, asi que la huella es lo unico que ata estos numeros al
   fichero que los produjo.
5. **Propagación**: el IoU de persistencia frente al del modelo — **con una advertencia
   obligatoria sobre el dominio**. Los dos numeros NO son directamente comparables tal
   y como estan: [R28]

   | | dominio de evaluacion |
   |---|---|
   | persistencia (Task 11) | raster de toda España, TODOS los dias de 2023-2024 |
   | `resultados_spread_v1.md` (IoU 0,2884) | parches de 32x32 CENTRADOS en fuego, solo muestras con `y_sum > 0` |

   El segundo excluye los dias de extincion, que son justo los que la persistencia
   puntua con 0,0. Ponerlos en la misma celda de una tabla sobreestima al modelo.
   O se recalcula la persistencia sobre el mismo dominio de parches, o la tabla
   declara los dos dominios en su propia fila. Lo que NO vale es yuxtaponerlos sin
   decir nada: es la clase de comparacion que un tribunal desmonta en una pregunta.
6. **Limitaciones**, con sus números medidos:
   - criterio de sitio fijo no causal: 22 celdas, 189 de 111.876 detecciones de train (0,169 %)
   - LST de tres fuentes, con el cambio v1.0→v2.0 en la frontera train/val, y resolución real de 5 km remuestreada a 1 km
   - etiqueta puntual frente a modelo regional: la cabeza centrada lo mitiga, pero los negativos siguen comprobando sólo el píxel central
   - el 3 % de días perdidos por el corte mensual del generador
   - las ~3.800 líneas sin auditar (tabular, SwinV2, `SpreadDataset`), nombradas

- [ ] **Step 3: Corregir el README**

Quitar o corregir lo que ya no es cierto:
- "Cabezas múltiples (probabilidad, confianza, riesgo)" → sólo probabilidad
- "Distribución de atención espacial/temporal para interpretabilidad" → ahora es cierto; antes los pesos temporales eran constantes
- "mixed precision" → no se usa (MPS)
- "F1 optimizado mediante barrido del umbral" → el umbral sale de validación y se congela

- [ ] **Step 4: Commit**

```bash
git add docs/resultados_v2.md README.md
git commit -m "docs: honest v2 results with baselines and measured limitations"
```

---

## Autorrevisión

**Cobertura de la spec:**

| Pieza de la spec | Tarea |
|---|---|
| D1 entrenador unificado | 2 |
| D2.1 atención temporal | 1 |
| D2.2 cabeza centrada | 4 |
| D2.3 cabezas muertas fuera | 3 |
| D3.4 API canales | 6 |
| D3.5 umbral y bandas | 6 |
| D3.6 evaluación sin reajuste | 5 |
| D3.7 precisión reponderada | 9 |
| D3.8 persistencia | 11 |
| D3.9 líneas base ignición | 10 |
| D4.9 colisión de índices | 7 |
| D4.10 `lst_units` | 8 |
| D4.11 `nan_to_num` | 8 |
| D4.12 georreferenciación única | 8 |
| D4.13 días perdidos | 13 (documentado) |
| D4.14 limitaciones a la memoria | 13 |
| C1 → 1 · C2 → 3 · C3 → 5 · C4 → 6 · C5 → 6 | |
| C6 → 4 · C7 → 2 · C8 → 7 · C9 → 9 · C10 → 10 | |

**Sin huecos.** D4.13 se resuelve documentando, que es una de las dos opciones que la spec dejaba abiertas: corregirlo obligaría a regenerar y las Global Constraints lo prohíben.

## Orden de ejecución

Tareas 1 → 8 en orden (la 2 borra los entrenadores que la 3 dejaría rotos; la 4 depende de los helpers de la 2).
Tareas 9, 10 y 11 pueden ir en paralelo a partir de la 5.
Tarea 12 exige TODAS las anteriores en verde.
Tarea 13 cierra.
