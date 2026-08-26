# Corrección de IberFire — Plan de Implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Dejar IberFire en un estado en el que las métricas del TFG midan lo que la memoria afirma y la demo web funcione, eliminando de raíz la duplicación de definiciones de variables que causa la mayoría de los fallos.

**Architecture:** Se introduce `src/features.py` como única fuente de verdad de las variables (nombre, tipo, unidades, rango, transformación). Todo lo demás —los dos datasets, el fetcher de la API, la inferencia y los scripts de estadísticas— pasa a importar de ahí. Sobre esa base se corrigen los errores de física del preprocesado, se regeneran los datasets con máscara territorial y filtros simétricos, se reentrena, y se evalúa contra líneas base explícitas. Se introduce `pytest` con un datacubo sintético para poder hacer TDD sin depender del NetCDF de 30 GB.

**Tech Stack:** Python 3.13 (venv en `.venv`), xarray + netCDF4, PyTorch 2.8 sobre MPS, scikit-learn, XGBoost, FastAPI, pytest.

**Spec:** Auditoría técnica en `https://claude.ai/code/artifact/c67c0ab3-5213-455b-bda1-bf29e0c13a23` — hallazgos F-01…F-12 y V-01…V-08. Los identificadores entre corchetes en cada tarea remiten a esa auditoría.

## Global Constraints

- **Datacubo:** `IberFire.nc` está en local, fuera del repo. Toda referencia va por `os.getenv("DATACUBE_PATH")`, nunca por ruta absoluta. Los tests que lo necesiten se marcan `@pytest.mark.datacube` y se saltan si no está.
- **Dispositivo:** solo Apple Silicon / MPS. Ningún entrenamiento del plan debe requerir CUDA. `torch.cuda.amp` no se usa.
- **Split temporal:** train ≤ 2020, val 2021–2022, test 2023–2024. Idéntico en el pipeline tabular y en los dos de CNN. No se cambia.
- **Nada de rutas absolutas** en código versionado. `PROJECT_ROOT` de `src/config.py` o variables de entorno.
- **Todo lo que hoy falla en silencio pasa a lanzar excepción.** Prohibido añadir `try/except` que devuelva un valor por defecto plausible.
- **Un commit por tarea como mínimo.** Mensajes en inglés, prefijo convencional (`fix:`, `feat:`, `test:`, `refactor:`, `docs:`).
- **Reproducibilidad:** cualquier muestreo aleatorio usa `np.random.default_rng(42)`. Nada de `np.random.*` global.

---

## Estructura de archivos

**Se crean:**

| Archivo | Responsabilidad |
|---|---|
| `src/features.py` | Registro único de variables: tipo, unidades, rango, transformación. Conjuntos `IGNITION_FEATURES` y `SPREAD_FEATURES`. Expansión de ángulos a sin/cos. |
| `tests/conftest.py` | Fixture `synthetic_datacube`: NetCDF pequeño con todas las variables del registro. Marca `datacube`. |
| `tests/test_features.py` | Contrato del registro. |
| `tests/test_preprocessing_physics.py` | Unidades de `hydric_stress`, signo de `wind_u/v`, media angular. |
| `tests/test_sampling.py` | Máscara territorial y simetría de filtros en el muestreo. |
| `tests/test_normalization.py` | Que una variable sin stats lance excepción. |
| `tests/test_train_serve_parity.py` | El tensor de entrenamiento y el de la API coinciden canal a canal. |
| `scripts/validate_datacube.py` | Comprueba rangos y unidades de cada variable contra el registro. |
| `scripts/baseline_persistence.py` | Línea base de persistencia para propagación. |
| `scripts/eval_effis.py` | Evaluación EFFIS con negativos. |
| `requirements.txt` | Dependencias mínimas reales. |
| `pytest.ini` | Configuración y registro de marcas. |

**Se modifican:** `src/config.py`, `src/data/data_ignition_improved.py`, `src/data/data_prop_improved.py`, `src/data/preprocessing.py`, `src/api/data_fetcher.py`, `src/api/inference.py`, `scripts/precompute_data.py`, `scripts/compute_ignition_stats.py`, `scripts/compute_spread_stats.py`, `scripts/xgboost_stats.py`, `scripts/train_spread_v4.py`, `src/models/prop_swinv2.py`, `LICENSE`, `pyproject.toml`, `README.md`.

**Se borran:** `src/data/preprocessing_backup.py`, los 22 scripts sueltos de la raíz (se mueven a `scripts/dev/`).

---

## FASE 0 — Recuperar la demo (día 1)

Parche mínimo y explícitamente temporal. La Fase 1 lo sustituye por la solución real.

### Task 0: Asegurar el estado actual del repositorio

**Files:**
- Modify: ninguno (operación de git)

**Interfaces:**
- Consumes: nada
- Produces: una rama `fix/audit-corrections` con el trabajo actual commiteado, y `best_robust_ignition_model_18ch.pth` en disco.

- [ ] **Step 1: Ver qué hay sin commitear**

```bash
git status --short | head -60
```

Expected: ~40 archivos modificados y ~15 sin trackear.

- [ ] **Step 2: Commitear el estado actual en una rama nueva**

El working tree tiene meses de trabajo sin commitear. Se preserva antes de tocar nada.

```bash
git checkout -b fix/audit-corrections
git add -A
git commit -m "chore: snapshot working tree before audit corrections"
```

- [ ] **Step 3: Recuperar el checkpoint de 18 canales**

El `.pth` del working tree quedó en epoch 0 (F1 0,72) al interrumpirse el reentrenamiento. El bueno está en el commit anterior.

```bash
git show c60c032:best_robust_ignition_model.pth > best_robust_ignition_model_18ch.pth
```

- [ ] **Step 4: Verificar que el recuperado es el correcto**

```bash
.venv/bin/python -c "
import torch
ck = torch.load('best_robust_ignition_model_18ch.pth', map_location='cpu', weights_only=False)
w = ck['model_state_dict']['multi_scale_lstm.layers.0.conv.weight']
print('in_channels:', w.shape[1] - 64)
print('epoch:', ck['epoch'], '| f1:', round(ck['f1_score'], 4), '| threshold:', round(float(ck['threshold']), 4))
assert w.shape[1] - 64 == 18, 'no es el checkpoint de 18 canales'
assert ck['epoch'] == 19, 'no es el checkpoint de epoch 19'
print('OK')
"
```

Expected: `in_channels: 18`, `epoch: 19`, `f1: 0.8863`, `OK`.

- [ ] **Step 5: Commit**

```bash
git add best_robust_ignition_model_18ch.pth
git commit -m "chore: restore 18-channel ignition checkpoint (epoch 19, F1 0.886)"
```

---

### Task 1: Hacer que la API cargue el modelo o falle ruidosamente

**Files:**
- Modify: `src/api/inference.py:14-52` (función `get_ignition_model`)
- Modify: `src/config.py:37`

**Interfaces:**
- Consumes: `best_robust_ignition_model_18ch.pth` de la Task 0.
- Produces: `get_ignition_model()` que devuelve un `RobustFireIgnitionModel` o lanza `RuntimeError`. Nunca devuelve el string `"DUMMY"`.

- [ ] **Step 1: Escribir el test que falla**

Crear `tests/test_inference_loading.py`:

```python
import pytest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_get_ignition_model_raises_when_checkpoint_missing(monkeypatch):
    """Un checkpoint ausente debe ser un error, no un modelo silencioso que devuelve 0.0."""
    import src.api.inference as inf

    monkeypatch.setattr(inf, "MODEL_SAVE_PATH", PROJECT_ROOT / "no_existe.pth")
    monkeypatch.setattr(inf, "_ignition_model", None)

    with pytest.raises(RuntimeError, match="checkpoint"):
        inf.get_ignition_model()


def test_get_ignition_model_raises_on_channel_mismatch(monkeypatch, tmp_path):
    """Si el checkpoint no encaja con la arquitectura, debe explotar, no degradarse."""
    import torch
    import src.api.inference as inf

    bad = tmp_path / "bad.pth"
    torch.save({"model_state_dict": {"nada": torch.zeros(1)}}, bad)
    monkeypatch.setattr(inf, "MODEL_SAVE_PATH", bad)
    monkeypatch.setattr(inf, "_ignition_model", None)

    with pytest.raises(RuntimeError):
        inf.get_ignition_model()
```

- [ ] **Step 2: Instalar pytest y ejecutar para ver el fallo**

```bash
.venv/bin/pip install pytest
.venv/bin/python -m pytest tests/test_inference_loading.py -v
```

Expected: FAIL — `AttributeError` sobre `_ignition_model` (hoy la global se llama `__ignition_model`, con name mangling a nivel de módulo no aplica pero el nombre es distinto) y ninguna excepción `RuntimeError`.

- [ ] **Step 3: Reescribir `get_ignition_model`**

Sustituir el cuerpo completo de la función en `src/api/inference.py` (líneas 11–52):

```python
_ignition_model = None
IGNITION_NUM_CHANNELS = 18  # TEMPORAL: lo fija src/features.py a partir de la Task 3
IGNITION_TEMPORAL_CONTEXT = 3


def get_ignition_model():
    """Carga perezosa del modelo de ignición. Lanza RuntimeError si no se puede cargar."""
    global _ignition_model
    if _ignition_model is not None:
        return _ignition_model

    if not MODEL_SAVE_PATH.exists():
        raise RuntimeError(
            f"No se encuentra el checkpoint de ignición en {MODEL_SAVE_PATH}. "
            "Define MODEL_SAVE_PATH en src/config.py o la variable de entorno correspondiente."
        )

    from src.models.ignition import RobustFireIgnitionModel

    model = RobustFireIgnitionModel(
        num_input_channels=IGNITION_NUM_CHANNELS,
        temporal_context=IGNITION_TEMPORAL_CONTEXT,
        hidden_dims=[64, 128],
        dropout=0.2,
    )

    checkpoint = torch.load(MODEL_SAVE_PATH, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)

    try:
        model.load_state_dict(state_dict)
    except RuntimeError as exc:
        raise RuntimeError(
            f"El checkpoint {MODEL_SAVE_PATH} no encaja con RobustFireIgnitionModel"
            f"(num_input_channels={IGNITION_NUM_CHANNELS}). Detalle: {exc}"
        ) from exc

    model.eval()
    _ignition_model = model
    return _ignition_model
```

- [ ] **Step 4: Apuntar `MODEL_SAVE_PATH` al checkpoint recuperado**

En `src/config.py:37`:

```python
MODEL_SAVE_PATH = PROJECT_ROOT / 'best_robust_ignition_model_18ch.pth'
```

- [ ] **Step 5: Quitar el fallback silencioso de `predict_ignition`**

En `src/api/inference.py`, sustituir `if hasattr(model, "forward"):` y su `prob = 0.0` inicial por una llamada directa. La función pasa a empezar así:

```python
async def predict_ignition(tensor_np: np.ndarray, features: dict) -> dict:
    if "error" in features:
        return {"error": features["error"]}

    model = get_ignition_model()
    device = next(model.parameters()).device
    input_tensor = torch.from_numpy(tensor_np).to(device)

    with torch.no_grad():
        out = model(input_tensor)
        val = out["ignition"].item()
    prob = float(torch.sigmoid(torch.tensor(val)).item())
```

Borrar el bloque `try/except Exception as e: return {"error": str(e)}` que lo envolvía: un fallo de inferencia debe propagarse y devolver un 500, no un 200 con un error dentro.

- [ ] **Step 6: Ejecutar los tests**

```bash
.venv/bin/python -m pytest tests/test_inference_loading.py -v
```

Expected: 2 passed.

- [ ] **Step 7: Comprobar a mano que la API responde**

```bash
DATACUBE_PATH=/ruta/a/IberFire.nc .venv/bin/python -m uvicorn src.api.main:app --port 8000 &
sleep 8
curl -s -X POST http://127.0.0.1:8000/predict/ignition \
  -H 'Content-Type: application/json' \
  -d '{"lat": 42.09, "lon": -6.14, "date": "2024-08-10"}' | head -20
kill %1
```

Expected: un JSON con `probability` distinto de `0.0` y `risk_level` distinto de `"Unknown"`.

- [ ] **Step 8: Commit**

```bash
git add src/api/inference.py src/config.py tests/test_inference_loading.py
git commit -m "fix: fail loudly on ignition checkpoint load instead of silent DUMMY fallback [F-03]"
```

---

## FASE 1 — Fuente única de verdad de las variables

### Task 2: Infraestructura de tests con datacubo sintético

**Files:**
- Create: `pytest.ini`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`

**Interfaces:**
- Consumes: nada.
- Produces: fixture `synthetic_datacube` → `xarray.Dataset` en memoria con eje `time` de 40 días, `y`/`x` de 80×80, y todas las variables que usan los dos pipelines. Fixture `synthetic_datacube_path` → `pathlib.Path` a un `.nc` temporal. Marca `datacube` para tests que requieren el NetCDF real.

- [ ] **Step 1: Crear `pytest.ini`**

```ini
[pytest]
testpaths = tests
python_files = test_*.py
markers =
    datacube: requiere el IberFire.nc real (se salta si DATACUBE_PATH no está definido)
filterwarnings =
    ignore::DeprecationWarning
```

- [ ] **Step 2: Crear `tests/__init__.py` vacío**

```bash
touch tests/__init__.py
```

- [ ] **Step 3: Escribir `tests/conftest.py`**

```python
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

PROJECT_ROOT = Path(__file__).resolve().parents[1]

N_TIME, N_Y, N_X = 40, 80, 80

STATIC_VARS = [
    "elevation_mean", "slope_mean",
    "CLC_2018_forest_proportion", "CLC_2018_scrub_proportion",
    "CLC_2018_agricultural_proportion", "CLC_2018_urban_fabric_proportion",
    "CLC_2018_artificial_proportion", "CLC_2018_industrial_proportion",
    "CLC_2018_mine_proportion",
    "CLC_2006_forest_proportion", "CLC_2006_scrub_proportion",
    "CLC_2006_agricultural_proportion", "CLC_2006_urban_fabric_proportion",
    "CLC_2006_waterbody_proportion",
    "CLC_2012_forest_proportion", "CLC_2012_scrub_proportion",
    "CLC_2012_agricultural_proportion", "CLC_2012_urban_fabric_proportion",
    "CLC_2012_waterbody_proportion",
    "CLC_2018_waterbody_proportion",
    "dist_to_roads_mean", "dist_to_railways_mean", "dist_to_waterways_mean",
    "popdens_2018", "popdens_2020", "is_waterbody", "is_natura2000",
    "is_spain", "is_sea", "AutonomousCommunities",
    "aspect_4", "aspect_5", "aspect_6",
]

DYNAMIC_VARS = [
    "t2m_mean", "t2m_max", "t2m_range",
    "RH_min", "RH_max", "RH_range",
    "wind_speed_mean", "wind_speed_max",
    "wind_direction_mean", "wind_direction_at_max_speed",
    "surface_pressure_mean", "surface_pressure_range",
    "total_precipitation_mean",
    "NDVI", "FAPAR", "LAI",
    "SWI_001", "SWI_005", "SWI_010", "SWI_020",
    "FWI", "LST", "is_holiday", "is_fire", "is_near_fire",
]

# Rangos plausibles para que el datacubo sintético pase validate_datacube.
_RANGES = {
    "elevation_mean": (0.0, 3000.0), "slope_mean": (0.0, 44.0),
    "dist_to_roads_mean": (0.01, 50.0), "dist_to_railways_mean": (0.0, 50.0),
    "dist_to_waterways_mean": (0.01, 50.0),
    "popdens_2018": (0.0, 5000.0), "popdens_2020": (0.0, 5000.0),
    "t2m_mean": (-5.0, 40.0), "t2m_max": (0.0, 48.0), "t2m_range": (0.0, 25.0),
    "RH_min": (5.0, 100.0), "RH_max": (20.0, 100.0), "RH_range": (0.0, 80.0),
    "wind_speed_mean": (0.0, 20.0), "wind_speed_max": (0.0, 35.0),
    "wind_direction_mean": (0.0, 360.0), "wind_direction_at_max_speed": (0.0, 360.0),
    "surface_pressure_mean": (95000.0, 104000.0), "surface_pressure_range": (0.0, 3000.0),
    "total_precipitation_mean": (0.0, 60.0),
    "NDVI": (-0.2, 1.0), "FAPAR": (0.0, 1.0), "LAI": (0.0, 7.0),
    "SWI_001": (0.0, 100.0), "SWI_005": (0.0, 100.0),
    "SWI_010": (0.0, 100.0), "SWI_020": (0.0, 100.0),
    "FWI": (0.0, 100.0), "LST": (250.0, 330.0),
}


def _fill(rng, name, shape):
    if name.endswith("_proportion"):
        return rng.uniform(0.0, 1.0, shape).astype(np.float32)
    if name in ("is_waterbody", "is_natura2000", "is_holiday", "is_fire",
                "is_near_fire", "is_spain", "is_sea"):
        return (rng.random(shape) < 0.1).astype(np.float32)
    if name == "AutonomousCommunities":
        return rng.integers(1, 20, shape).astype(np.float32)
    if name.startswith("aspect_"):
        return rng.uniform(0.0, 0.4, shape).astype(np.float32)
    lo, hi = _RANGES.get(name, (0.0, 1.0))
    return rng.uniform(lo, hi, shape).astype(np.float32)


@pytest.fixture
def synthetic_datacube():
    """Datacubo pequeño y coherente. 40 días, 80x80, todas las variables del proyecto."""
    rng = np.random.default_rng(42)
    times = pd.date_range("2020-06-01", periods=N_TIME, freq="D")

    data = {}
    for name in STATIC_VARS:
        data[name] = (("y", "x"), _fill(rng, name, (N_Y, N_X)))
    for name in DYNAMIC_VARS:
        data[name] = (("time", "y", "x"), _fill(rng, name, (N_TIME, N_Y, N_X)))

    ds = xr.Dataset(
        data,
        coords={
            "time": times,
            "y": np.arange(N_Y, dtype=np.float64) * 1000.0 + 2_000_000.0,
            "x": np.arange(N_X, dtype=np.float64) * 1000.0 + 3_000_000.0,
        },
    )

    # Coherencia mínima que los tests asumen.
    ds["is_sea"] = ds["is_sea"] * (1 - ds["is_spain"])
    ds["RH_range"] = ds["RH_max"] - ds["RH_min"]
    ds["is_fire"] = ds["is_fire"] * ds["is_spain"]
    return ds


@pytest.fixture
def synthetic_datacube_path(synthetic_datacube, tmp_path):
    path = tmp_path / "synthetic.nc"
    synthetic_datacube.to_netcdf(path)
    return path


@pytest.fixture
def real_datacube_path():
    """Path al IberFire.nc real. Salta el test si no está disponible."""
    raw = os.getenv("DATACUBE_PATH")
    if not raw or not Path(raw).exists():
        pytest.skip("DATACUBE_PATH no definido o inexistente")
    return Path(raw)
```

- [ ] **Step 4: Comprobar que el fixture construye**

Crear `tests/test_conftest_smoke.py`:

```python
def test_synthetic_datacube_has_expected_shape(synthetic_datacube):
    ds = synthetic_datacube
    assert ds.sizes["time"] == 40
    assert ds.sizes["y"] == 80 and ds.sizes["x"] == 80
    assert "is_fire" in ds.data_vars
    assert "time" in ds["t2m_mean"].dims
    assert "time" not in ds["elevation_mean"].dims


def test_synthetic_datacube_writes_to_netcdf(synthetic_datacube_path):
    assert synthetic_datacube_path.exists()
    assert synthetic_datacube_path.stat().st_size > 0
```

- [ ] **Step 5: Ejecutar**

```bash
.venv/bin/python -m pytest tests/ -v
```

Expected: 4 passed (2 de la Task 1 + 2 nuevos).

- [ ] **Step 6: Commit**

```bash
git add pytest.ini tests/
git commit -m "test: add pytest infrastructure with synthetic datacube fixture"
```

---

### Task 3: El registro único de variables

**Files:**
- Create: `src/features.py`
- Create: `tests/test_features.py`

**Interfaces:**
- Consumes: nada.
- Produces:
  - `Kind` (`STATIC`, `DYNAMIC`, `CALENDAR`, `DERIVED`), `Transform` (`NONE`, `LOG1P`, `CIRCULAR_DEG`) — enums de `str`.
  - `Feature(name: str, kind: Kind, units: str, vmin: float, vmax: float, transform: Transform)` — dataclass congelada.
  - `REGISTRY: dict[str, Feature]`.
  - `IGNITION_FEATURES: list[str]`, `SPREAD_FEATURES: list[str]` — nombres lógicos.
  - `channel_names(features: list[str]) -> list[str]` — expande cada `CIRCULAR_DEG` en `<name>_sin` y `<name>_cos`.
  - `n_channels(features: list[str]) -> int`.
  - `apply_transform(name: str, arr: np.ndarray) -> np.ndarray | tuple[np.ndarray, np.ndarray]`.
  - `IGNITION_CHANNELS: list[str]`, `SPREAD_CHANNELS: list[str]` — resultado de `channel_names` sobre cada conjunto, en el orden exacto del tensor.

- [ ] **Step 1: Escribir el test que falla**

Crear `tests/test_features.py`:

```python
import numpy as np
import pytest

from src import features as F


def test_registry_covers_every_declared_feature():
    for name in F.IGNITION_FEATURES + F.SPREAD_FEATURES:
        assert name in F.REGISTRY, f"{name} no está en REGISTRY"


def test_no_duplicate_features_within_a_set():
    assert len(F.IGNITION_FEATURES) == len(set(F.IGNITION_FEATURES))
    assert len(F.SPREAD_FEATURES) == len(set(F.SPREAD_FEATURES))


def test_circular_features_expand_to_sin_and_cos():
    """Un ángulo en grados ocupa dos canales, no uno. [V-04]"""
    chans = F.channel_names(["wind_direction_mean", "t2m_mean"])
    assert chans == ["wind_direction_mean_sin", "wind_direction_mean_cos", "t2m_mean"]


def test_n_channels_matches_channel_names():
    assert F.n_channels(F.IGNITION_FEATURES) == len(F.IGNITION_CHANNELS)
    assert F.n_channels(F.SPREAD_FEATURES) == len(F.SPREAD_CHANNELS)


def test_ignition_has_no_exact_linear_dependencies():
    """RH_range = RH_max - RH_min. No pueden estar los tres. [V-03]"""
    s = set(F.IGNITION_FEATURES)
    assert not {"RH_min", "RH_max", "RH_range"} <= s
    assert not {"surface_pressure_mean", "surface_pressure_range"} <= s or \
        "surface_pressure_min" not in s


def test_circular_transform_is_continuous_across_north():
    """359 grados y 1 grado deben quedar próximos tras la transformación. [V-04]"""
    a = np.array([359.0], dtype=np.float32)
    b = np.array([1.0], dtype=np.float32)
    sin_a, cos_a = F.apply_transform("wind_direction_mean", a)
    sin_b, cos_b = F.apply_transform("wind_direction_mean", b)
    dist = np.hypot(sin_a - sin_b, cos_a - cos_b)[0]
    assert dist < 0.05, f"discontinuidad en el norte: {dist}"


def test_log1p_transform_compresses_heavy_tail():
    """popdens llega a 29768 con mediana 4.5. [V-04]"""
    assert F.REGISTRY["popdens_2020"].transform is F.Transform.LOG1P
    out = F.apply_transform("popdens_2020", np.array([0.0, 29767.0], dtype=np.float32))
    assert out.max() < 11.0


def test_static_and_dynamic_kinds_are_correct():
    assert F.REGISTRY["elevation_mean"].kind is F.Kind.STATIC
    assert F.REGISTRY["t2m_mean"].kind is F.Kind.DYNAMIC
    assert F.REGISTRY["day_of_year_sin"].kind is F.Kind.CALENDAR
    assert F.REGISTRY["wind_u"].kind is F.Kind.DERIVED


def test_unknown_feature_raises():
    with pytest.raises(KeyError):
        F.apply_transform("no_existe", np.zeros(3, dtype=np.float32))
```

- [ ] **Step 2: Ejecutar para ver el fallo**

```bash
.venv/bin/python -m pytest tests/test_features.py -v
```

Expected: FAIL con `ModuleNotFoundError: No module named 'src.features'`.

- [ ] **Step 3: Escribir `src/features.py`**

```python
"""
Registro único de variables de IberFire.

Toda lista de features del proyecto —datasets de entrenamiento, fetcher de la API,
scripts de estadísticas y de validación— importa de aquí. No se declaran variables
en ningún otro sitio.

Cambios respecto a las listas anteriores, con su motivo:
  - Las direcciones de viento pasan a sin/cos: un ángulo crudo en grados tiene una
    discontinuidad artificial en el norte (359 y 1 distan 358 numéricamente). [V-04]
  - popdens y las distancias llevan log1p: asimetría de hasta 17,2 y máximos a más
    de 40 sigma tras el z-score. [V-04]
  - Se eliminan RH_range y surface_pressure_range: son diferencias exactas de otros
    dos canales presentes en la lista. [V-03]
  - Se reduce SWI a dos capas y la vegetación a NDVI: el resto son casi colineales. [V-03]
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


class Kind(str, Enum):
    STATIC = "static"       # sin eje temporal en el datacubo
    DYNAMIC = "dynamic"     # con eje temporal en el datacubo
    CALENDAR = "calendar"   # derivada del eje time, constante espacialmente
    DERIVED = "derived"     # la calcula compute_derived_features


class Transform(str, Enum):
    NONE = "none"
    LOG1P = "log1p"
    CIRCULAR_DEG = "circular_deg"   # ángulo 0-360 -> (sin, cos)


@dataclass(frozen=True)
class Feature:
    name: str
    kind: Kind
    units: str
    vmin: float
    vmax: float
    transform: Transform = Transform.NONE


def _f(name, kind, units, vmin, vmax, transform=Transform.NONE):
    return Feature(name, kind, units, vmin, vmax, transform)


_ALL: list[Feature] = [
    # --- Topografía ---
    _f("elevation_mean", Kind.STATIC, "m", -10.0, 3500.0),
    _f("slope_mean", Kind.STATIC, "deg", 0.0, 90.0),
    _f("aspect_4", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("aspect_5", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("aspect_6", Kind.STATIC, "fraction", 0.0, 1.0),

    # --- Cobertura del suelo (CORINE 2018) ---
    _f("CLC_2018_forest_proportion", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("CLC_2018_scrub_proportion", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("CLC_2018_agricultural_proportion", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("CLC_2018_urban_fabric_proportion", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("CLC_2018_artificial_proportion", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("CLC_2018_industrial_proportion", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("CLC_2018_mine_proportion", Kind.STATIC, "fraction", 0.0, 1.0),

    # --- Contexto antrópico y barreras ---
    _f("dist_to_roads_mean", Kind.STATIC, "km", 0.0, 60.0, Transform.LOG1P),
    _f("dist_to_railways_mean", Kind.STATIC, "km", 0.0, 60.0, Transform.LOG1P),
    _f("dist_to_waterways_mean", Kind.STATIC, "km", 0.0, 60.0, Transform.LOG1P),
    _f("popdens_2020", Kind.STATIC, "hab/km2", 0.0, 35000.0, Transform.LOG1P),
    _f("is_waterbody", Kind.STATIC, "bool", 0.0, 1.0),
    _f("is_natura2000", Kind.STATIC, "bool", 0.0, 1.0),

    # --- Meteorología ---
    _f("t2m_mean", Kind.DYNAMIC, "degC", -30.0, 55.0),
    _f("t2m_max", Kind.DYNAMIC, "degC", -25.0, 55.0),
    _f("t2m_range", Kind.DYNAMIC, "degC", 0.0, 40.0),
    _f("RH_min", Kind.DYNAMIC, "percent", 0.0, 100.0),
    _f("RH_max", Kind.DYNAMIC, "percent", 0.0, 100.0),
    _f("wind_speed_mean", Kind.DYNAMIC, "m/s", 0.0, 45.0),
    _f("wind_speed_max", Kind.DYNAMIC, "m/s", 0.0, 70.0),
    _f("wind_direction_mean", Kind.DYNAMIC, "deg", 0.0, 360.0, Transform.CIRCULAR_DEG),
    _f("wind_direction_at_max_speed", Kind.DYNAMIC, "deg", 0.0, 360.0, Transform.CIRCULAR_DEG),
    _f("surface_pressure_mean", Kind.DYNAMIC, "Pa", 85000.0, 108000.0),
    _f("total_precipitation_mean", Kind.DYNAMIC, "mm", 0.0, 400.0),

    # --- Vegetación y suelo ---
    _f("NDVI", Kind.DYNAMIC, "index", -1.0, 1.0),
    _f("SWI_001", Kind.DYNAMIC, "percent", 0.0, 100.0),
    _f("SWI_020", Kind.DYNAMIC, "percent", 0.0, 100.0),
    _f("FWI", Kind.DYNAMIC, "index", 0.0, 200.0),
    _f("LST", Kind.DYNAMIC, "K", 220.0, 340.0),

    # --- Cobertura dinámica y física derivada ---
    _f("CLC_current_forest_proportion", Kind.DERIVED, "fraction", 0.0, 1.0),
    _f("CLC_current_scrub_proportion", Kind.DERIVED, "fraction", 0.0, 1.0),
    _f("CLC_current_agricultural_proportion", Kind.DERIVED, "fraction", 0.0, 1.0),
    _f("wind_u", Kind.DERIVED, "m/s", -70.0, 70.0),
    _f("wind_v", Kind.DERIVED, "m/s", -70.0, 70.0),

    # --- Calendario ---
    _f("is_holiday", Kind.DYNAMIC, "bool", 0.0, 1.0),
    _f("is_weekend", Kind.CALENDAR, "bool", 0.0, 1.0),
    _f("day_of_year_sin", Kind.CALENDAR, "unit", -1.0, 1.0),
    _f("day_of_year_cos", Kind.CALENDAR, "unit", -1.0, 1.0),
]

REGISTRY: dict[str, Feature] = {f.name: f for f in _ALL}

# Variables que no existen en el NetCDF: se calculan desde el eje time.
CALENDAR_FEATURES = frozenset(
    f.name for f in _ALL if f.kind is Kind.CALENDAR
)

# Conjuntos por modelo. Este es el contrato: si cambian, hay que reentrenar.
IGNITION_FEATURES: list[str] = [
    "elevation_mean", "slope_mean",
    "CLC_2018_forest_proportion", "CLC_2018_scrub_proportion",
    "CLC_2018_agricultural_proportion", "CLC_2018_urban_fabric_proportion",
    "CLC_2018_artificial_proportion", "CLC_2018_industrial_proportion",
    "CLC_2018_mine_proportion",
    "dist_to_roads_mean", "dist_to_railways_mean", "dist_to_waterways_mean",
    "popdens_2020", "is_natura2000",
    "t2m_mean", "t2m_max", "t2m_range",
    "RH_min", "RH_max",
    "wind_speed_mean", "wind_speed_max",
    "wind_direction_mean", "wind_direction_at_max_speed",
    "surface_pressure_mean", "total_precipitation_mean",
    "NDVI", "SWI_001", "SWI_020", "FWI", "LST",
    "is_holiday", "is_weekend", "day_of_year_sin", "day_of_year_cos",
]

SPREAD_FEATURES: list[str] = [
    "elevation_mean", "slope_mean",
    "aspect_4", "aspect_5", "aspect_6",
    "CLC_current_forest_proportion", "CLC_current_scrub_proportion",
    "CLC_current_agricultural_proportion",
    "dist_to_waterways_mean", "is_waterbody",
    "t2m_mean", "t2m_max", "RH_min",
    "wind_speed_mean", "wind_speed_max", "wind_u", "wind_v",
    "total_precipitation_mean", "FWI", "NDVI",
    "SWI_001", "SWI_020", "LST",
]


def channel_names(features: list[str]) -> list[str]:
    """Nombres de los canales del tensor, en orden. Los ángulos ocupan dos."""
    out: list[str] = []
    for name in features:
        feat = REGISTRY[name]
        if feat.transform is Transform.CIRCULAR_DEG:
            out.append(f"{name}_sin")
            out.append(f"{name}_cos")
        else:
            out.append(name)
    return out


def n_channels(features: list[str]) -> int:
    return len(channel_names(features))


def apply_transform(name: str, arr: np.ndarray):
    """Aplica la transformación declarada. CIRCULAR_DEG devuelve la tupla (sin, cos)."""
    feat = REGISTRY[name]           # KeyError si la variable no está registrada
    if feat.transform is Transform.LOG1P:
        return np.log1p(np.clip(arr, 0.0, None)).astype(np.float32)
    if feat.transform is Transform.CIRCULAR_DEG:
        rad = np.deg2rad(arr.astype(np.float32))
        return np.sin(rad).astype(np.float32), np.cos(rad).astype(np.float32)
    return arr.astype(np.float32)


IGNITION_CHANNELS: list[str] = channel_names(IGNITION_FEATURES)
SPREAD_CHANNELS: list[str] = channel_names(SPREAD_FEATURES)

N_IGNITION_CHANNELS: int = len(IGNITION_CHANNELS)
N_SPREAD_CHANNELS: int = len(SPREAD_CHANNELS)
```

- [ ] **Step 4: Ejecutar los tests**

```bash
.venv/bin/python -m pytest tests/test_features.py -v
```

Expected: 9 passed.

- [ ] **Step 5: Anotar el nuevo número de canales**

```bash
.venv/bin/python -c "
from src import features as F
print('ignición: ', len(F.IGNITION_FEATURES), 'features ->', F.N_IGNITION_CHANNELS, 'canales')
print('propagac.:', len(F.SPREAD_FEATURES), 'features ->', F.N_SPREAD_CHANNELS, 'canales (+1 fire_state)')
"
```

Anotar ambos números: son los que hay que pasar a `RobustFireIgnitionModel(num_input_channels=...)` y a `RobustFireSpreadModel(input_channels=...)` a partir de aquí.

- [ ] **Step 6: Commit**

```bash
git add src/features.py tests/test_features.py
git commit -m "feat: add src/features.py as single source of truth for variables [V-01..V-04]"
```

---

### Task 4: Migrar los datasets de entrenamiento al registro

**Files:**
- Modify: `src/data/data_ignition_improved.py:78-105` (borrar `DEFAULT_FEATURE_VARS` y `VIRTUAL_TIME_VARS`)
- Modify: `src/data/data_prop_improved.py:78-108` (borrar su `DEFAULT_FEATURE_VARS`)
- Modify: `src/config.py:84-112` (borrar `DEFAULT_VARIABLES`)
- Create: `tests/test_no_duplicate_feature_lists.py`

**Interfaces:**
- Consumes: `src.features.IGNITION_FEATURES`, `SPREAD_FEATURES`, `CALENDAR_FEATURES` de la Task 3.
- Produces: `data_ignition_improved.DEFAULT_FEATURE_VARS` y `data_prop_improved.DEFAULT_FEATURE_VARS` pasan a ser alias de importación, para no romper los 13 scripts que ya los importan.

- [ ] **Step 1: Escribir el test que falla**

Crear `tests/test_no_duplicate_feature_lists.py`:

```python
import ast
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# El único archivo autorizado a declarar listas de variables.
CANONICAL = PROJECT_ROOT / "src" / "features.py"

FORBIDDEN_NAMES = {
    "DEFAULT_VARIABLES",
    "IGNITION_CHANNELS",
    "SPREAD_CHANNELS",
}


def _assigned_list_names(path: Path) -> set[str]:
    """Nombres asignados a un literal de lista o dict en el módulo."""
    tree = ast.parse(path.read_text())
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, (ast.List, ast.Dict)):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
    return names


@pytest.mark.parametrize("relpath", [
    "src/config.py",
    "src/data/data_ignition_improved.py",
    "src/data/data_prop_improved.py",
    "src/api/data_fetcher.py",
    "src/api/inference.py",
])
def test_module_declares_no_own_feature_list(relpath):
    """Solo src/features.py declara variables. El resto importa. [V-01]"""
    declared = _assigned_list_names(PROJECT_ROOT / relpath)
    offenders = declared & FORBIDDEN_NAMES
    assert not offenders, (
        f"{relpath} declara {offenders}. Debe importarlo de src.features."
    )


def test_dataset_defaults_are_the_registry_sets():
    from src.data.data_ignition_improved import DEFAULT_FEATURE_VARS as IGN
    from src.data.data_prop_improved import DEFAULT_FEATURE_VARS as SPR
    from src import features as F

    assert IGN is F.IGNITION_FEATURES
    assert SPR is F.SPREAD_FEATURES
```

- [ ] **Step 2: Ejecutar para ver el fallo**

```bash
.venv/bin/python -m pytest tests/test_no_duplicate_feature_lists.py -v
```

Expected: FAIL — `src/config.py` declara `DEFAULT_VARIABLES`, `data_fetcher.py` declara `IGNITION_CHANNELS` y `SPREAD_CHANNELS`, y los `DEFAULT_FEATURE_VARS` no son los del registro.

- [ ] **Step 3: Borrar `DEFAULT_VARIABLES` de `src/config.py`**

Eliminar el bloque completo de las líneas 83–112 (desde el comentario `# === VARIABLES DEL MODELO ===` duplicado hasta el cierre del dict). Es código muerto: `grep -rn DEFAULT_VARIABLES src scripts` no devuelve ningún uso.

- [ ] **Step 4: Sustituir la lista de ignición por un alias**

En `src/data/data_ignition_improved.py`, borrar el bloque `DEFAULT_FEATURE_VARS = [...]` (líneas 78–105) y la definición de `VIRTUAL_TIME_VARS` (línea 11), y añadir arriba del todo, tras los imports:

```python
from src.features import (
    IGNITION_FEATURES as DEFAULT_FEATURE_VARS,
    CALENDAR_FEATURES as VIRTUAL_TIME_VARS,
)
```

- [ ] **Step 5: Sustituir la lista de propagación por un alias**

En `src/data/data_prop_improved.py`, borrar su `DEFAULT_FEATURE_VARS = [...]` y añadir:

```python
from src.features import SPREAD_FEATURES as DEFAULT_FEATURE_VARS
```

- [ ] **Step 6: Ejecutar los tests**

```bash
.venv/bin/python -m pytest tests/ -v
```

Expected: los tests de `test_no_duplicate_feature_lists.py` referentes a `config.py`, `data_ignition_improved.py` y `data_prop_improved.py` pasan. Los dos de `data_fetcher.py` e `inference.py` siguen fallando — los arregla la Task 7.

- [ ] **Step 7: Comprobar que los 13 scripts que importaban siguen importando**

```bash
for m in src.train src.data.data_tab scripts.compute_ignition_stats; do
  .venv/bin/python -c "import $m" 2>&1 | tail -2
done
```

Expected: sin `ImportError`.

- [ ] **Step 8: Commit**

```bash
git add src/config.py src/data/data_ignition_improved.py src/data/data_prop_improved.py tests/
git commit -m "refactor: datasets import features from src.features, drop dead DEFAULT_VARIABLES [V-01]"
```

---

## FASE 2 — Corregir la física y el preprocesado

### Task 5: Unidades de `hydric_stress` y signo de los vectores de viento

**Files:**
- Modify: `src/data/preprocessing.py:66-104`
- Delete: `src/data/preprocessing_backup.py`
- Create: `tests/test_preprocessing_physics.py`

**Interfaces:**
- Consumes: fixture `synthetic_datacube` de la Task 2.
- Produces: `compute_derived_features(ds, lst_units: str = "auto")` — el parámetro nuevo permite fijar las unidades explícitamente. `wind_u` y `wind_v` con el signo de la convención meteorológica.

- [ ] **Step 1: Escribir los tests que fallan**

Crear `tests/test_preprocessing_physics.py`:

```python
import numpy as np
import pytest

from src.data.preprocessing import compute_derived_features


def test_wind_vectors_point_downwind(synthetic_datacube):
    """Viento del norte (0 grados) sopla HACIA el sur: v debe ser negativa. [V-06]"""
    ds = synthetic_datacube.copy(deep=True)
    ds["wind_direction_mean"][:] = 0.0     # viene del norte
    ds["wind_speed_mean"][:] = 10.0

    out = compute_derived_features(ds)

    assert out["wind_v"].values.mean() == pytest.approx(-10.0, abs=0.01), \
        "wind_v debe ser negativa con viento del norte"
    assert abs(out["wind_u"].values.mean()) < 0.01


def test_wind_vectors_east_wind(synthetic_datacube):
    """Viento del este (90 grados) sopla HACIA el oeste: u debe ser negativa. [V-06]"""
    ds = synthetic_datacube.copy(deep=True)
    ds["wind_direction_mean"][:] = 90.0
    ds["wind_speed_mean"][:] = 10.0

    out = compute_derived_features(ds)

    assert out["wind_u"].values.mean() == pytest.approx(-10.0, abs=0.01)
    assert abs(out["wind_v"].values.mean()) < 0.01


def test_hydric_stress_units_are_explicit_not_inferred(synthetic_datacube):
    """Con lst_units fijado, el resultado no depende de la media del chunk. [V-05]"""
    ds = synthetic_datacube.copy(deep=True)
    ds["LST"][:] = 305.0        # kelvin
    ds["t2m_mean"][:] = 25.0    # celsius

    out = compute_derived_features(ds, lst_units="K")
    # 305 K = 31.85 C -> estrés = 31.85 - 25 = 6.85
    assert out["hydric_stress"].values.mean() == pytest.approx(6.85, abs=0.1)


def test_hydric_stress_same_result_for_partial_chunk(synthetic_datacube):
    """Un subconjunto temporal debe dar el mismo estrés que el completo. [V-05]"""
    ds = synthetic_datacube.copy(deep=True)
    ds["LST"][:] = 305.0
    ds["t2m_mean"][:] = 25.0

    full = compute_derived_features(ds.copy(deep=True), lst_units="K")
    part = compute_derived_features(ds.isel(time=slice(0, 5)).copy(deep=True), lst_units="K")

    assert full["hydric_stress"].values[:5].mean() == pytest.approx(
        part["hydric_stress"].values.mean(), abs=1e-4
    )


def test_derived_features_raise_on_missing_input(synthetic_datacube):
    """Un fallo debe propagarse, no devolver el dataset intacto. [V-07]"""
    ds = synthetic_datacube.drop_vars("LST")
    with pytest.raises(KeyError):
        compute_derived_features(ds, lst_units="K", require=["hydric_stress"])
```

- [ ] **Step 2: Ejecutar para ver el fallo**

```bash
.venv/bin/python -m pytest tests/test_preprocessing_physics.py -v
```

Expected: FAIL — `wind_v` sale +10 en vez de −10, `compute_derived_features` no acepta `lst_units` ni `require`.

- [ ] **Step 3: Corregir la firma y el bloque de estrés hídrico**

En `src/data/preprocessing.py`, cambiar la firma:

```python
def compute_derived_features(
    ds: xr.Dataset,
    lst_units: str = "auto",
    require: list[str] | None = None,
) -> xr.Dataset:
```

y sustituir el bloque `# 2. Hydric Stress` por:

```python
        # 2. Hydric Stress (LST vs temperatura del aire)
        # lst_units se fija explícitamente: inferirlo por chunk hacía que meses
        # distintos salieran en convenciones distintas, con ~280 unidades de
        # diferencia en el mismo canal. [V-05]
        if "LST" in ds and "t2m_mean" in ds:
            if lst_units == "auto":
                lst_units = "K" if float(ds["LST"].max()) > 200.0 else "C"
            if lst_units not in ("K", "C"):
                raise ValueError(f"lst_units debe ser 'K' o 'C', no {lst_units!r}")

            lst_celsius = ds["LST"] - 273.15 if lst_units == "K" else ds["LST"]
            ds["hydric_stress"] = (lst_celsius - ds["t2m_mean"]).astype(np.float32)
```

- [ ] **Step 4: Corregir el signo de los vectores de viento**

Sustituir el bloque `# Wind Vectors` por:

```python
        # Vectores de viento en convención meteorológica.
        # wind_direction indica de DÓNDE viene el viento, así que el vector de
        # desplazamiento lleva signo negativo. Sin él, la propagación avanzaba
        # 180 grados girada. [V-06]
        if "wind_speed_mean" in ds and "wind_direction_mean" in ds:
            wd_rad = np.deg2rad(ds["wind_direction_mean"].values)
            ws = ds["wind_speed_mean"].values
            ds["wind_u"] = (("time", "y", "x"), (-ws * np.sin(wd_rad)).astype(np.float32))
            ds["wind_v"] = (("time", "y", "x"), (-ws * np.cos(wd_rad)).astype(np.float32))
            del wd_rad, ws
            gc.collect()
```

- [ ] **Step 5: Quitar el try/except que traga los errores**

Sustituir el `except Exception as e: logger.error(...); return ds` del final por una comprobación de lo pedido:

```python
    if require:
        missing = [v for v in require if v not in ds.data_vars]
        if missing:
            raise KeyError(f"No se pudieron derivar: {missing}")

    logger.success("✅ Datacube enriquecido.")
    return ds
```

y borrar la línea `try:` que abría el bloque, desindentando su cuerpo.

- [ ] **Step 6: Borrar el duplicado byte a byte**

```bash
git rm src/data/preprocessing_backup.py
```

- [ ] **Step 7: Ejecutar los tests**

```bash
.venv/bin/python -m pytest tests/test_preprocessing_physics.py -v
```

Expected: 5 passed.

- [ ] **Step 8: Commit**

```bash
git add src/data/preprocessing.py tests/test_preprocessing_physics.py
git commit -m "fix: explicit LST units and meteorological sign for wind vectors [V-05, V-06]"
```

---

### Task 6: Validador del datacubo

**Files:**
- Create: `scripts/validate_datacube.py`
- Create: `tests/test_validate_datacube.py`

**Interfaces:**
- Consumes: `src.features.REGISTRY`.
- Produces: `validate(ds) -> list[str]` — lista de mensajes de problema, vacía si todo está bien. CLI que sale con código 1 si hay problemas.

- [ ] **Step 1: Escribir el test que falla**

Crear `tests/test_validate_datacube.py`:

```python
import pytest

from scripts.validate_datacube import validate


def test_clean_datacube_reports_no_problems(synthetic_datacube):
    problems = validate(synthetic_datacube)
    assert problems == [], problems


def test_out_of_range_variable_is_reported(synthetic_datacube):
    ds = synthetic_datacube.copy(deep=True)
    ds["elevation_mean"][0, 0] = 99999.0
    problems = validate(ds)
    assert any("elevation_mean" in p for p in problems)


def test_missing_variable_is_reported(synthetic_datacube):
    ds = synthetic_datacube.drop_vars("FWI")
    problems = validate(ds)
    assert any("FWI" in p and "ausente" in p for p in problems)


def test_all_nan_variable_is_reported(synthetic_datacube):
    import numpy as np
    ds = synthetic_datacube.copy(deep=True)
    ds["NDVI"][:] = np.nan
    problems = validate(ds)
    assert any("NDVI" in p for p in problems)
```

- [ ] **Step 2: Ejecutar para ver el fallo**

```bash
.venv/bin/python -m pytest tests/test_validate_datacube.py -v
```

Expected: FAIL con `ModuleNotFoundError: No module named 'scripts.validate_datacube'`.

- [ ] **Step 3: Crear `scripts/__init__.py`**

```bash
touch scripts/__init__.py
```

- [ ] **Step 4: Escribir `scripts/validate_datacube.py`**

```python
#!/usr/bin/env python3
"""
Comprueba que cada variable del registro existe en el datacubo, está dentro de su
rango declarado y no es enteramente NaN.

Detecta cosas como dist_to_railways_mean con un máximo de 1,42 km frente a los
51 km de dist_to_roads_mean, que apunta a unidades distintas en el origen. [V-04]

Uso:
    python scripts/validate_datacube.py
    python scripts/validate_datacube.py --datacube /ruta/IberFire.nc --sample 200
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features import REGISTRY, Kind  # noqa: E402

NAN_TOLERANCE = 0.98  # más de un 98 % de NaN se considera variable rota


def validate(ds: xr.Dataset, sample_times: int = 50) -> list[str]:
    problems: list[str] = []

    for name, feat in REGISTRY.items():
        if feat.kind in (Kind.CALENDAR, Kind.DERIVED):
            continue
        if name not in ds.data_vars:
            problems.append(f"{name}: ausente del datacubo")
            continue

        da = ds[name]
        if "time" in da.dims:
            n_time = da.sizes["time"]
            stride = max(1, n_time // max(1, sample_times))
            da = da.isel(time=slice(0, n_time, stride))

        values = da.values
        nan_frac = float(np.isnan(values).mean())
        if nan_frac > NAN_TOLERANCE:
            problems.append(f"{name}: {nan_frac:.1%} de NaN")
            continue

        vmin = float(np.nanmin(values))
        vmax = float(np.nanmax(values))
        if vmin < feat.vmin or vmax > feat.vmax:
            problems.append(
                f"{name}: rango observado [{vmin:.3f}, {vmax:.3f}] fuera del "
                f"declarado [{feat.vmin}, {feat.vmax}] ({feat.units})"
            )

    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datacube", default=os.getenv("DATACUBE_PATH"))
    parser.add_argument("--sample", type=int, default=50,
                        help="timesteps a muestrear por variable dinámica")
    args = parser.parse_args()

    if not args.datacube:
        print("Define DATACUBE_PATH o pasa --datacube", file=sys.stderr)
        return 2

    print(f"Validando {args.datacube}")
    ds = xr.open_dataset(args.datacube)
    problems = validate(ds, sample_times=args.sample)

    if not problems:
        print(f"OK: {len(REGISTRY)} variables dentro de sus rangos declarados")
        return 0

    print(f"\n{len(problems)} problema(s):\n")
    for p in problems:
        print(f"  - {p}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 5: Ejecutar los tests**

```bash
.venv/bin/python -m pytest tests/test_validate_datacube.py -v
```

Expected: 4 passed.

- [ ] **Step 6: Pasarlo al datacubo real**

```bash
DATACUBE_PATH=/ruta/a/IberFire.nc .venv/bin/python scripts/validate_datacube.py
```

Anotar cada problema que salga. Se espera al menos el de `dist_to_railways_mean`. Para cada uno, decidir si es un error del rango declarado en `src/features.py` (ajústalo) o del dato de origen (documéntalo en la memoria como limitación del datacubo).

- [ ] **Step 7: Commit**

```bash
git add scripts/__init__.py scripts/validate_datacube.py tests/test_validate_datacube.py
git commit -m "feat: add datacube range and unit validator [V-04]"
```

---

## FASE 3 — Corregir el muestreo y la normalización

### Task 7: Máscara territorial y filtros simétricos en el muestreo de ignición

**Files:**
- Modify: `src/data/data_ignition_improved.py:230-345` (`_generate_spatial_samples`)
- Modify: `scripts/precompute_data.py:200-215`
- Create: `tests/test_sampling.py`

**Interfaces:**
- Consumes: fixture `synthetic_datacube`.
- Produces: `IgnitionDataset(..., spatial_mask=<array 2D bool>, apply_physics_filter: bool = True)`. El filtro físico se aplica a positivos **y** negativos. `spatial_mask` pasa a ser obligatorio: si es `None`, lanza `ValueError`.

- [ ] **Step 1: Escribir los tests que fallan**

Crear `tests/test_sampling.py`:

```python
import numpy as np
import pytest

from src.data.data_ignition_improved import IgnitionDataset


def _indices(ds, n=30):
    return [{"time_index": i, "split": "train"} for i in range(3, 3 + n)]


def test_spatial_mask_is_required(synthetic_datacube):
    """Sin máscara territorial, el 54 % de los negativos caían en el mar. [F-01]"""
    with pytest.raises(ValueError, match="spatial_mask"):
        IgnitionDataset(
            synthetic_datacube,
            _indices(synthetic_datacube),
            spatial_mask=None,
        )


def test_all_samples_fall_inside_the_mask(synthetic_datacube):
    ds = synthetic_datacube
    mask = ds["is_spain"].values > 0.5

    dataset = IgnitionDataset(
        ds, _indices(ds), spatial_mask=mask, samples_per_epoch=0
    )

    assert len(dataset.samples) > 0
    for s in dataset.samples:
        assert mask[s["y"], s["x"]], f"muestra en ({s['y']},{s['x']}) fuera de la máscara"


def test_physics_filter_applies_to_negatives_too(synthetic_datacube):
    """Filtrar solo los positivos deja al modelo aprender la frontera del filtro. [F-02]"""
    ds = synthetic_datacube.copy(deep=True)
    mask = ds["is_spain"].values > 0.5

    dataset = IgnitionDataset(
        ds, _indices(ds), spatial_mask=mask,
        samples_per_epoch=0, apply_physics_filter=True,
    )

    fwi = ds["FWI"].values
    swi = ds["SWI_001"].values
    rh = ds["RH_min"].values

    for s in dataset.samples:
        t_label = s["time_index"] + 1
        y, x = s["y"], s["x"]
        assert fwi[t_label, y, x] >= 1.0
        assert swi[t_label, y, x] <= 80.0
        assert rh[t_label, y, x] <= 90.0


def test_negatives_never_coincide_with_fire(synthetic_datacube):
    ds = synthetic_datacube
    mask = ds["is_spain"].values > 0.5
    fire = ds["is_fire"].values > 0

    dataset = IgnitionDataset(ds, _indices(ds), spatial_mask=mask, samples_per_epoch=0)

    for s in dataset.samples:
        if s["label"] == 0.0:
            assert not fire[s["time_index"] + 1, s["y"], s["x"]]
```

- [ ] **Step 2: Ejecutar para ver el fallo**

```bash
.venv/bin/python -m pytest tests/test_sampling.py -v
```

Expected: FAIL — no se lanza `ValueError`, y los negativos no cumplen el filtro físico.

- [ ] **Step 3: Exigir la máscara en el constructor**

En `src/data/data_ignition_improved.py`, en `IgnitionDataset.__init__`, sustituir `self.spatial_mask = spatial_mask` por:

```python
        if spatial_mask is None:
            raise ValueError(
                "spatial_mask es obligatorio. Sin él, los negativos se muestrean sobre "
                "toda la rejilla y el 54 % cae en mar o fuera de España, lo que hace "
                "la clase negativa trivialmente separable. [F-01] "
                "Usa: ds['is_spain'].values > 0.5"
            )
        expected = (datacube.sizes["y"], datacube.sizes["x"])
        if spatial_mask.shape != expected:
            raise ValueError(f"spatial_mask debe tener forma {expected}, no {spatial_mask.shape}")
        self.spatial_mask = spatial_mask
        self.apply_physics_filter = apply_physics_filter
```

y añadir `apply_physics_filter=True` a la lista de parámetros de `__init__`.

- [ ] **Step 4: Extraer el filtro físico a un método reutilizable**

Añadir a la clase:

```python
    PHYSICS_RULES = (("FWI", "ge", 1.0), ("SWI_001", "le", 80.0), ("RH_min", "le", 90.0))

    def _physics_mask(self, chunks: dict, local_idx: int, shape) -> np.ndarray:
        """Máscara booleana de píxeles físicamente compatibles con ignición.

        Se aplica por igual a positivos y negativos. Aplicarla solo a los positivos
        introducía un sesgo de selección condicionado a la etiqueta: la clase
        positiva vivía dentro de la región del filtro y la negativa no, así que el
        modelo podía separar aprendiendo la frontera del propio filtro. [F-02]
        """
        if not self.apply_physics_filter:
            return np.ones(shape, dtype=bool)

        mask = np.ones(shape, dtype=bool)
        for var, op, threshold in self.PHYSICS_RULES:
            arr = chunks.get(var)
            if arr is None:
                continue
            frame = arr[local_idx]
            mask &= (frame >= threshold) if op == "ge" else (frame <= threshold)
        return mask
```

- [ ] **Step 5: Usarlo en las dos ramas del muestreo**

En el bucle de positivos, sustituir el bloque que construye `physics_mask` inline por:

```python
                    physics_ok = self._physics_mask(
                        chunks, local_idx, fire_mask.shape
                    )
                    valid_fire_mask = fire_mask & physics_ok & self.spatial_mask
```

donde `chunks` es el dict `{"FWI": fwi_chunk, "SWI_001": swi_chunk, "RH_min": rh_chunk}` que ya se carga más arriba.

En el bucle de negativos, sustituir el `valid_map = np.ones((H, W), dtype=bool)` y el bucle de rechazo por:

```python
        # Los negativos se someten al MISMO filtro físico que los positivos. [F-02]
        rng = np.random.default_rng(42)
        no_fire_samples = []
        attempts = 0
        max_attempts = n_neg * 50

        while len(no_fire_samples) < n_neg and attempts < max_attempts:
            attempts += 1
            t = int(rng.choice(self.valid_time_indices))
            t_target = t + 1
            if t_target >= len(self.datacube.time):
                continue

            idx_pixel = int(rng.integers(0, n_valid))
            y, x = int(valid_y[idx_pixel]), int(valid_x[idx_pixel])

            if (t_target, y, x) in raw_fire_coords:
                continue
            if not self._point_passes_physics(t_target, y, x):
                continue

            no_fire_samples.append(
                {"time_index": t, "y": y, "x": x, "label": 0.0}
            )

        if len(no_fire_samples) < n_neg:
            print(f"   ⚠️ Solo {len(no_fire_samples)}/{n_neg} negativos tras {attempts} intentos")
```

con `valid_y, valid_x = np.where(self.spatial_mask)` y el método puntual:

```python
    def _point_passes_physics(self, t: int, y: int, x: int) -> bool:
        if not self.apply_physics_filter:
            return True
        for var, op, threshold in self.PHYSICS_RULES:
            if var not in self.datacube:
                continue
            v = float(self.datacube[var].isel(time=t, y=y, x=x).values)
            if np.isnan(v):
                return False
            if op == "ge" and v < threshold:
                return False
            if op == "le" and v > threshold:
                return False
        return True
```

- [ ] **Step 6: Pasar la máscara desde `precompute_data.py`**

En `scripts/precompute_data.py`, antes del bucle de meses, cargar la máscara una vez:

```python
    spain_mask = ds_meta["is_spain"].values > 0.5
    print(f"   Máscara territorial: {spain_mask.sum():,} celdas de {spain_mask.size:,}")
```

(mover el `ds_meta.close()` a después de esta línea) y en la llamada a `create_ignition_datasets` sustituir `spatial_masks=None` por:

```python
                    spatial_masks={k: spain_mask for k in current_splits},
```

- [ ] **Step 7: Ejecutar los tests**

```bash
.venv/bin/python -m pytest tests/test_sampling.py -v
```

Expected: 4 passed.

- [ ] **Step 8: Commit**

```bash
git add src/data/data_ignition_improved.py scripts/precompute_data.py tests/test_sampling.py
git commit -m "fix: require territorial mask and apply physics filter symmetrically [F-01, F-02]"
```

---

### Task 8: Normalización que falla ruidosamente y respeta el split

**Files:**
- Modify: `src/data/data_ignition_improved.py:30-80` (`build_normalization_tensors`, `build_channel_stats_arrays`)
- Modify: `scripts/compute_ignition_stats.py`
- Modify: `scripts/compute_spread_stats.py`
- Create: `tests/test_normalization.py`

**Interfaces:**
- Consumes: `src.features.REGISTRY`, `channel_names`.
- Produces: `build_channel_stats_arrays(features, stats)` lanza `KeyError` si falta alguna. `compute_ignition_stats.py` acepta `--end-year` (por defecto 2020) y `--strict`.

- [ ] **Step 1: Escribir los tests que fallan**

Crear `tests/test_normalization.py`:

```python
import numpy as np
import pytest

from src.data.data_ignition_improved import build_channel_stats_arrays
from src import features as F


def test_missing_stats_raise_instead_of_silently_skipping_normalization():
    """mean=0/std=1 deja popdens (hasta 29768) sin normalizar y solo lo avisa un print. [V-08]"""
    stats = {name: {"mean": 0.0, "std": 1.0} for name in F.IGNITION_CHANNELS}
    del stats["popdens_2020"]

    with pytest.raises(KeyError, match="popdens_2020"):
        build_channel_stats_arrays(F.IGNITION_FEATURES, stats)


def test_zero_std_raises():
    stats = {name: {"mean": 0.0, "std": 1.0} for name in F.IGNITION_CHANNELS}
    stats["FWI"] = {"mean": 3.0, "std": 0.0}

    with pytest.raises(ValueError, match="FWI"):
        build_channel_stats_arrays(F.IGNITION_FEATURES, stats)


def test_stats_arrays_have_one_entry_per_channel():
    stats = {name: {"mean": 1.0, "std": 2.0} for name in F.IGNITION_CHANNELS}
    out = build_channel_stats_arrays(F.IGNITION_FEATURES, stats)
    assert out["mean"].shape == (F.N_IGNITION_CHANNELS,)
    assert out["std"].shape == (F.N_IGNITION_CHANNELS,)
```

- [ ] **Step 2: Ejecutar para ver el fallo**

```bash
.venv/bin/python -m pytest tests/test_normalization.py -v
```

Expected: FAIL — hoy rellena con 0/1 y solo imprime un aviso.

- [ ] **Step 3: Reescribir `build_channel_stats_arrays`**

Sustituir la función completa en `src/data/data_ignition_improved.py`:

```python
def build_channel_stats_arrays(feature_vars, stats):
    """Arrays (C,) de mean/std por canal, en el orden de channel_names().

    Antes rellenaba las variables sin estadísticas con mean=0, std=1 y seguía
    adelante. Con popdens (hasta 29768) o surface_pressure (~101325 Pa) eso mete
    un canal tres órdenes de magnitud por encima del resto y domina la primera
    convolución sin que nada falle. [V-08]
    """
    from src.features import channel_names

    names = channel_names(feature_vars)
    missing = [n for n in names if n not in stats]
    if missing:
        raise KeyError(
            f"Faltan estadísticas de normalización para {len(missing)} canales: {missing}. "
            "Regenera con: python scripts/compute_ignition_stats.py --end-year 2020"
        )

    means, stds = [], []
    for n in names:
        s = stats[n]
        std_val = float(s["std"])
        if std_val <= 0.0:
            raise ValueError(f"std no positiva para el canal {n}: {std_val}")
        means.append(float(s["mean"]))
        stds.append(std_val)

    return {
        "mean": torch.tensor(means, dtype=torch.float32),
        "std": torch.tensor(stds, dtype=torch.float32),
    }
```

Aplicar el mismo cambio a `build_normalization_tensors` en el mismo archivo y en `src/data/data_prop_improved.py`.

- [ ] **Step 4: Limitar las estadísticas a los años de train**

En `scripts/compute_ignition_stats.py`, añadir el argumento y el recorte. Tras `ds = xr.open_dataset(args.datacube)`:

```python
    # Las estadísticas se calculan SOLO con años de train. Usar el datacubo entero
    # metía momentos de primer y segundo orden de 2023-2024 en la normalización
    # del conjunto de test. [F-08]
    ds = ds.sel(time=slice(None, f"{args.end_year}-12-31"))
    print(f"   Recorte temporal: hasta {args.end_year} inclusive "
          f"({ds.sizes['time']} timesteps)")
```

y en el parser:

```python
    parser.add_argument("--end-year", type=int, default=2020,
                        help="último año incluido (debe coincidir con el fin de train)")
    parser.add_argument("--strict", action="store_true", default=True,
                        help="falla si alguna variable del registro no se puede calcular")
```

- [ ] **Step 5: Hacer que el script calcule por canal, no por variable**

Sustituir el bucle de `compute_stats` para que use `channel_names` y `apply_transform`, de modo que `wind_direction_mean_sin` y `wind_direction_mean_cos` tengan sus propias estadísticas:

```python
    from src.features import REGISTRY, Transform, apply_transform

    stats = {}
    for var in feature_vars:
        feat = REGISTRY[var]
        vals = _read_values(ds, var, t_slice, sp)   # helper existente
        if vals is None:
            if strict:
                raise KeyError(f"{var} no disponible en el datacubo")
            continue

        transformed = apply_transform(var, vals)
        if feat.transform is Transform.CIRCULAR_DEG:
            for suffix, arr in zip(("sin", "cos"), transformed):
                stats[f"{var}_{suffix}"] = {
                    "mean": float(np.nanmean(arr)), "std": float(np.nanstd(arr))
                }
        else:
            stats[var] = {
                "mean": float(np.nanmean(transformed)),
                "std": float(np.nanstd(transformed)),
            }
    return stats
```

- [ ] **Step 6: Ejecutar los tests**

```bash
.venv/bin/python -m pytest tests/test_normalization.py -v
```

Expected: 3 passed.

- [ ] **Step 7: Regenerar las estadísticas reales**

```bash
DATACUBE_PATH=/ruta/a/IberFire.nc .venv/bin/python scripts/compute_ignition_stats.py \
    --end-year 2020 --samples 300 --spatial-stride 4
DATACUBE_PATH=/ruta/a/IberFire.nc .venv/bin/python scripts/compute_spread_stats.py \
    --end-year 2020
```

Expected: `data/processed/ignition_stats.json` con exactamente `N_IGNITION_CHANNELS` entradas. Verificar:

```bash
.venv/bin/python -c "
import json
from src import features as F
s = json.load(open('data/processed/ignition_stats.json'))
print(len(s), 'de', F.N_IGNITION_CHANNELS)
assert set(s) == set(F.IGNITION_CHANNELS)
print('OK')
"
```

- [ ] **Step 8: Commit**

```bash
git add src/data/ scripts/compute_ignition_stats.py scripts/compute_spread_stats.py tests/test_normalization.py data/processed/ignition_stats.json
git commit -m "fix: normalization stats fail loudly, computed on train years only [F-08, V-08]"
```

---

### Task 9: Augmentación consistente con la física

**Files:**
- Modify: `src/data/data_ignition_improved.py:580-600` (bloque de augmentación de `PrecomputedIgnitionDataset`)
- Create: `tests/test_augmentation.py`

**Interfaces:**
- Consumes: `src.features.IGNITION_CHANNELS`.
- Produces: `PrecomputedIgnitionDataset` transforma los canales `*_sin` / `*_cos` de forma coherente con el flip o la rotación aplicada al parche.

- [ ] **Step 1: Escribir el test que falla**

Crear `tests/test_augmentation.py`:

```python
import numpy as np
import torch

from src.data.data_ignition_improved import augment_patch
from src import features as F


def _patch_with_direction(deg: float):
    """Parche (T=3, C, H=8, W=8) con la dirección de viento fijada."""
    c = F.N_IGNITION_CHANNELS
    x = torch.zeros(3, c, 8, 8)
    i_sin = F.IGNITION_CHANNELS.index("wind_direction_mean_sin")
    i_cos = F.IGNITION_CHANNELS.index("wind_direction_mean_cos")
    rad = np.deg2rad(deg)
    x[:, i_sin] = float(np.sin(rad))
    x[:, i_cos] = float(np.cos(rad))
    return x, i_sin, i_cos


def test_horizontal_flip_mirrors_wind_east_west():
    """Un flip en el eje x convierte viento del este en viento del oeste. [V-04/F-09]"""
    x, i_sin, i_cos = _patch_with_direction(90.0)   # este: sin=1, cos=0
    out = augment_patch(x, flip_x=True, flip_y=False, k_rot=0)

    assert out[0, i_sin, 0, 0].item() == -1.0
    assert abs(out[0, i_cos, 0, 0].item()) < 1e-6


def test_vertical_flip_mirrors_wind_north_south():
    x, i_sin, i_cos = _patch_with_direction(0.0)    # norte: sin=0, cos=1
    out = augment_patch(x, flip_x=False, flip_y=True, k_rot=0)

    assert out[0, i_cos, 0, 0].item() == -1.0


def test_rotation_by_90_rotates_wind_vector():
    """Rotar el parche 90 grados rota también la dirección del viento."""
    x, i_sin, i_cos = _patch_with_direction(0.0)    # sin=0, cos=1
    out = augment_patch(x, flip_x=False, flip_y=False, k_rot=1)

    assert abs(out[0, i_sin, 0, 0].item() - (-1.0)) < 1e-6
    assert abs(out[0, i_cos, 0, 0].item()) < 1e-6


def test_identity_augmentation_is_a_noop():
    x, _, _ = _patch_with_direction(37.0)
    out = augment_patch(x, flip_x=False, flip_y=False, k_rot=0)
    assert torch.equal(out, x)
```

- [ ] **Step 2: Ejecutar para ver el fallo**

```bash
.venv/bin/python -m pytest tests/test_augmentation.py -v
```

Expected: FAIL — `ImportError: cannot import name 'augment_patch'`.

- [ ] **Step 3: Escribir `augment_patch`**

Añadir a `src/data/data_ignition_improved.py`, a nivel de módulo:

```python
from src.features import IGNITION_CHANNELS, REGISTRY, Transform

# Índices de los pares (sin, cos) que hay que transformar junto con el parche.
_ANGLE_PAIRS = tuple(
    (IGNITION_CHANNELS.index(f"{name}_sin"), IGNITION_CHANNELS.index(f"{name}_cos"))
    for name, feat in REGISTRY.items()
    if feat.transform is Transform.CIRCULAR_DEG
    and f"{name}_sin" in IGNITION_CHANNELS
)


def augment_patch(x: torch.Tensor, flip_x: bool, flip_y: bool, k_rot: int) -> torch.Tensor:
    """Flip y rotación del parche, transformando también los canales direccionales.

    Girar la geometría sin girar el ángulo del viento produce muestras físicamente
    imposibles. El pipeline de propagación ya lo hacía bien; el de ignición no. [F-09]

    Convención de canales: sin -> componente x (este), cos -> componente y (norte).
    """
    out = x
    if flip_x:
        out = torch.flip(out, dims=[-1])
    if flip_y:
        out = torch.flip(out, dims=[-2])
    if k_rot:
        out = torch.rot90(out, k_rot, dims=[-2, -1])

    if not _ANGLE_PAIRS:
        return out

    out = out.clone()
    for i_sin, i_cos in _ANGLE_PAIRS:
        s = out[:, i_sin].clone()
        c = out[:, i_cos].clone()

        if flip_x:
            s = -s
        if flip_y:
            c = -c
        for _ in range(k_rot % 4):
            # rot90 en (y, x) con y hacia abajo: (s, c) -> (-c, s)
            s, c = -c, s

        out[:, i_sin] = s
        out[:, i_cos] = c

    return out
```

- [ ] **Step 4: Usarla en `PrecomputedIgnitionDataset.__getitem__`**

Sustituir el bloque `# 3. Data Augmentation` por:

```python
        if self.augment:
            rng = self._rng
            x = augment_patch(
                x,
                flip_x=bool(rng.random() > 0.5),
                flip_y=bool(rng.random() > 0.5),
                k_rot=int(rng.integers(0, 4)),
            )
```

y en `__init__` añadir `self._rng = np.random.default_rng(42)`.

- [ ] **Step 5: Ejecutar los tests**

```bash
.venv/bin/python -m pytest tests/test_augmentation.py -v
```

Expected: 4 passed.

- [ ] **Step 6: Commit**

```bash
git add src/data/data_ignition_improved.py tests/test_augmentation.py
git commit -m "fix: rotate wind direction channels along with the patch [F-09]"
```

---

## FASE 4 — Alinear producción con entrenamiento

### Task 10: Reescribir el fetcher de la API sobre el registro

**Files:**
- Modify: `src/api/data_fetcher.py` (completo, ~338 líneas)
- Modify: `src/api/inference.py:70-90, :160-170` (borrar los `var_names` duplicados)
- Create: `tests/test_data_fetcher.py`

**Interfaces:**
- Consumes: `src.features.IGNITION_FEATURES`, `IGNITION_CHANNELS`, `apply_transform`; `data/processed/ignition_stats.json` de la Task 8.
- Produces: `get_ignition_tensor(lat, lon, date) -> tuple[np.ndarray, dict]` con forma `(1, 3, N_IGNITION_CHANNELS, 64, 64)`. `fetch_climate_window` devuelve `RH_min` real y trata el `0.0` correctamente.

- [ ] **Step 1: Escribir los tests que fallan**

Crear `tests/test_data_fetcher.py`:

```python
import pytest

from src.api.data_fetcher import _coalesce, _circular_mean_deg


def test_coalesce_keeps_a_real_zero():
    """`x or default` convierte 0.0 grados en 20 grados. [V-D]"""
    assert _coalesce(0.0, 20.0) == 0.0
    assert _coalesce(None, 20.0) == 20.0
    assert _coalesce(13.5, 20.0) == 13.5


def test_circular_mean_of_350_and_10_is_zero_not_180():
    """La media aritmética de ángulos da el sentido opuesto. [V-06]"""
    assert _circular_mean_deg([350.0, 10.0]) == pytest.approx(0.0, abs=0.01)


def test_circular_mean_of_north_and_east_is_northeast():
    assert _circular_mean_deg([0.0, 90.0]) == pytest.approx(45.0, abs=0.01)


def test_circular_mean_empty_returns_none():
    assert _circular_mean_deg([]) is None


def test_ignition_channel_count_matches_registry():
    from src.api import data_fetcher as df
    from src import features as F
    assert df.IGNITION_CHANNELS is F.IGNITION_CHANNELS
```

- [ ] **Step 2: Ejecutar para ver el fallo**

```bash
.venv/bin/python -m pytest tests/test_data_fetcher.py -v
```

Expected: FAIL — `_coalesce` y `_circular_mean_deg` no existen.

- [ ] **Step 3: Añadir los helpers y borrar las listas locales**

Al principio de `src/api/data_fetcher.py`, sustituir los bloques `IGNITION_CHANNELS = [...]`, `SPREAD_CHANNELS = [...]` y `SPREAD_STATS = {...}` por:

```python
from src.features import (
    IGNITION_FEATURES, IGNITION_CHANNELS,
    SPREAD_FEATURES, SPREAD_CHANNELS,
    REGISTRY, Transform, apply_transform,
)

IGNITION_STATS_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "ignition_stats.json"
SPREAD_STATS_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "spread_stats.json"


def _coalesce(value, default):
    """Devuelve `default` solo si `value` es None. Un 0.0 real se conserva.

    `value or default` trataba 0.0 grados como falso y lo sustituía por 20. [V-D]
    """
    return default if value is None else value


def _circular_mean_deg(angles_deg):
    """Media de ángulos vía componentes. La aritmética de 350 y 10 daba 180. [V-06]"""
    if not angles_deg:
        return None
    rad = np.deg2rad(np.asarray(angles_deg, dtype=np.float64))
    mean = np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean()))
    return float(mean % 360.0)
```

- [ ] **Step 4: Pedir a Open-Meteo la humedad mínima real**

En `fetch_climate_window`, cambiar la lista `daily` y el mapeo:

```python
        "daily": [
            "temperature_2m_mean", "temperature_2m_max", "temperature_2m_min",
            "relative_humidity_2m_min", "relative_humidity_2m_max",
            "precipitation_sum", "surface_pressure_mean",
        ],
```

y el bloque de construcción de registros:

```python
        rh_min = daily.get("relative_humidity_2m_min", [])
        rh_max = daily.get("relative_humidity_2m_max", [])
        t_min = daily.get("temperature_2m_min", [])
        press = daily.get("surface_pressure_mean", [])

        records = []
        for i, d in enumerate(dates):
            spd = [v for v in h_spd[i * 24:(i + 1) * 24] if v is not None]
            dirs = [v for v in h_dir[i * 24:(i + 1) * 24] if v is not None]
            tmax = _coalesce(t_max[i], 25.0)
            tmin = _coalesce(t_min[i], 15.0)
            records.append({
                "date": d,
                "t2m_mean": _coalesce(t_mean[i], 20.0),
                "t2m_max": tmax,
                "t2m_range": tmax - tmin,
                "RH_min": _coalesce(rh_min[i], 40.0),
                "RH_max": _coalesce(rh_max[i], 80.0),
                "wind_speed_mean": float(np.mean(spd)) if spd else 5.0,
                "wind_speed_max": float(np.max(spd)) if spd else 8.0,
                "wind_direction_mean": _coalesce(_circular_mean_deg(dirs), 0.0),
                "wind_direction_at_max_speed": (
                    float(dirs[int(np.argmax(spd))]) if spd and dirs else 0.0
                ),
                "surface_pressure_mean": _coalesce(press[i] if press else None, 101325.0) * 100.0,
                "total_precipitation_mean": _coalesce(precip[i], 0.0),
            })
```

Nota: Open-Meteo devuelve `surface_pressure` en hPa y el datacubo lo tiene en Pa; de ahí el `* 100.0`. Confírmalo con `scripts/validate_datacube.py` (rango declarado 85000–108000 Pa).

- [ ] **Step 5: Construir el tensor recorriendo el registro**

Sustituir el bucle `for c, var in enumerate(IGNITION_CHANNELS)` por uno que recorra `IGNITION_FEATURES`, aplique `apply_transform` y escriba uno o dos canales según el tipo. Eliminar el `/100.0` condicional: el registro ya declara las proporciones como `fraction` en `[0, 1]` y `validate_datacube.py` lo garantiza. Eliminar también el parche de LST congelado: si LST viene mal, es un problema del datacubo y lo reporta el validador.

```python
    T = 3
    n_ch = len(IGNITION_CHANNELS)
    raw = np.zeros((T, n_ch, H, W), dtype=np.float32)
    last_3 = climate_window[-3:]

    c = 0
    for var in IGNITION_FEATURES:
        feat = REGISTRY[var]
        block = _read_feature_block(ds, var, feat, t_idx, y_s, y_e, x_s, x_e, last_3, T)
        transformed = apply_transform(var, block)
        if feat.transform is Transform.CIRCULAR_DEG:
            raw[:, c] = transformed[0]
            raw[:, c + 1] = transformed[1]
            c += 2
        else:
            raw[:, c] = transformed
            c += 1

    assert c == n_ch, f"se escribieron {c} canales, se esperaban {n_ch}"
```

`_read_feature_block` devuelve un array `(T, H, W)` y decide la fuente según `feat.kind`: `STATIC` lee del datacubo y replica en T; `DYNAMIC` lee del datacubo si la variable no viene de Open-Meteo, y de `last_3` si viene; `CALENDAR` calcula desde la fecha.

- [ ] **Step 6: Normalizar con el mismo archivo que el entrenamiento**

Sustituir el bloque de normalización por:

```python
    stats = _load_ignition_stats()   # lanza si el JSON no está
    means = np.array([stats[n]["mean"] for n in IGNITION_CHANNELS], dtype=np.float32)
    stds = np.array([stats[n]["std"] for n in IGNITION_CHANNELS], dtype=np.float32)
    raw = (raw - means.reshape(1, -1, 1, 1)) / stds.reshape(1, -1, 1, 1)
```

con:

```python
def _load_ignition_stats() -> dict:
    """Las mismas estadísticas que usó el entrenamiento. Si faltan, es un error."""
    if not IGNITION_STATS_PATH.exists():
        raise RuntimeError(
            f"No están las estadísticas de normalización en {IGNITION_STATS_PATH}. "
            "Sin ellas el modelo recibe valores crudos (elevación ~1000, presión "
            "~101325) y satura a p≈0,99 para cualquier punto. [F-07] "
            "Genera con: python scripts/compute_ignition_stats.py --end-year 2020"
        )
    with open(IGNITION_STATS_PATH) as fh:
        return json.load(fh)
```

- [ ] **Step 7: Quitar el remapeo silencioso a 2021**

Sustituir el bloque `# --- TEMPORAL MAPPING FIX ---` por un rechazo explícito:

```python
    target_dt = np.datetime64(date)
    if target_dt > ds.time.values[-1]:
        raise ValueError(
            f"La fecha {date} está fuera del datacubo (último día: "
            f"{str(ds.time.values[-1])[:10]}). Antes se remapeaba en silencio al "
            "mismo día de 2021, lo que servía predicciones con topografía y NDVI "
            "de otro año sin avisar. [F-07]"
        )
    t_idx = int(np.abs(ds.time.values - target_dt).argmin())
```

y capturar el `ValueError` en `src/api/main.py` para devolver un `{"error": ...}` legible al frontend.

- [ ] **Step 8: Borrar los `var_names` duplicados de `inference.py`**

En `src/api/inference.py`, eliminar las dos listas `var_names = [...]` (líneas ~70 y ~161) y sustituir su uso en los logs de debug por `from src.features import IGNITION_CHANNELS, SPREAD_CHANNELS`. Actualizar `IGNITION_NUM_CHANNELS` de la Task 1:

```python
from src.features import N_IGNITION_CHANNELS as IGNITION_NUM_CHANNELS
```

- [ ] **Step 9: Ejecutar los tests**

```bash
.venv/bin/python -m pytest tests/ -v
```

Expected: todo pasa, incluidos los dos de `test_no_duplicate_feature_lists.py` sobre `data_fetcher.py` e `inference.py` que quedaron rojos en la Task 4.

- [ ] **Step 10: Commit**

```bash
git add src/api/ tests/test_data_fetcher.py
git commit -m "refactor: build API tensors from src.features, fix RH_min, angular mean and falsy zero [F-07, V-06, V-D]"
```

---

### Task 11: El test de paridad entrenamiento/producción

**Files:**
- Create: `tests/test_train_serve_parity.py`

**Interfaces:**
- Consumes: `IgnitionDataset` (camino de entrenamiento) y `get_ignition_tensor` (camino de producción); fixture `real_datacube_path`.
- Produces: nada nuevo. Es la red de seguridad que impide que F-07 vuelva.

- [ ] **Step 1: Escribir el test**

Crear `tests/test_train_serve_parity.py`:

```python
"""
El mismo punto y la misma fecha por los dos caminos deben dar el mismo tensor.

Los siete desfases documentados en F-07 (RH media en vez de mínima, proporciones
divididas por 100, popdens de 2018 vs 2020, solar_risk constante, LST parcheada,
FWI escalar, estadísticas distintas) habrían saltado aquí el primer día.
"""
import asyncio

import numpy as np
import pytest
import xarray as xr

from src import features as F

# Punto y fecha con datos reales: Uña de Quintana, 10 de agosto de 2024.
LAT, LON, DATE = 42.0874, -6.1428, "2024-08-10"

# Canales que legítimamente difieren: la API los toma de Open-Meteo en vivo y el
# entrenamiento del reanálisis del datacubo. Se comprueban por separado, con tolerancia.
LIVE_WEATHER_CHANNELS = {
    "t2m_mean", "t2m_max", "t2m_range", "RH_min", "RH_max",
    "wind_speed_mean", "wind_speed_max",
    "wind_direction_mean_sin", "wind_direction_mean_cos",
    "wind_direction_at_max_speed_sin", "wind_direction_at_max_speed_cos",
    "surface_pressure_mean", "total_precipitation_mean", "FWI",
}


@pytest.mark.datacube
def test_static_channels_are_identical(real_datacube_path, monkeypatch):
    monkeypatch.setenv("DATACUBE_PATH", str(real_datacube_path))

    from src.api.data_fetcher import get_ignition_tensor
    api_tensor, _ = asyncio.run(get_ignition_tensor(LAT, LON, DATE))

    assert api_tensor.shape == (1, 3, F.N_IGNITION_CHANNELS, 64, 64), api_tensor.shape

    train_tensor = _training_tensor(real_datacube_path)

    mismatches = []
    for i, name in enumerate(F.IGNITION_CHANNELS):
        if name in LIVE_WEATHER_CHANNELS:
            continue
        a = api_tensor[0, :, i]
        b = train_tensor[:, i]
        if not np.allclose(a, b, atol=1e-3, equal_nan=True):
            mismatches.append(
                f"{name}: API media={a.mean():.4f} vs train media={b.mean():.4f}"
            )

    assert not mismatches, "Canales que difieren:\n  " + "\n  ".join(mismatches)


@pytest.mark.datacube
def test_live_weather_channels_are_plausible(real_datacube_path, monkeypatch):
    """No tienen por qué coincidir, pero sí estar en el mismo orden de magnitud."""
    monkeypatch.setenv("DATACUBE_PATH", str(real_datacube_path))

    from src.api.data_fetcher import get_ignition_tensor
    api_tensor, _ = asyncio.run(get_ignition_tensor(LAT, LON, DATE))
    train_tensor = _training_tensor(real_datacube_path)

    for name in sorted(LIVE_WEATHER_CHANNELS):
        i = F.IGNITION_CHANNELS.index(name)
        a = float(api_tensor[0, :, i].mean())
        b = float(train_tensor[:, i].mean())
        assert abs(a - b) < 3.0, (
            f"{name} difiere en {abs(a - b):.2f} sigma entre API ({a:.2f}) "
            f"y entrenamiento ({b:.2f})"
        )


def _training_tensor(datacube_path):
    """Tensor (3, C, 64, 64) por el camino del entrenamiento, ya normalizado."""
    import json
    import pyproj
    import torch
    from src.data.data_ignition_improved import IgnitionDataset, build_channel_stats_arrays

    ds = xr.open_dataset(datacube_path)
    to_3035 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    x3035, y3035 = to_3035.transform(LON, LAT)
    cx = int(np.abs(ds.x.values - x3035).argmin())
    cy = int(np.abs(ds.y.values - y3035).argmin())
    t_idx = int(np.abs(ds.time.values - np.datetime64(DATE)).argmin())

    mask = ds["is_spain"].values > 0.5
    dataset = IgnitionDataset(
        ds, [{"time_index": t_idx, "split": "test"}],
        spatial_mask=mask, patch_size=64, samples_per_epoch=0,
    )
    dataset.samples = [{"time_index": t_idx, "y": cy, "x": cx, "label": 0.0}]

    x, _ = dataset[0]
    with open("data/processed/ignition_stats.json") as fh:
        stats = build_channel_stats_arrays(F.IGNITION_FEATURES, json.load(fh))
    x = (x - stats["mean"].view(1, -1, 1, 1)) / stats["std"].view(1, -1, 1, 1)
    return x.numpy()
```

- [ ] **Step 2: Ejecutarlo contra el datacubo real**

```bash
DATACUBE_PATH=/ruta/a/IberFire.nc .venv/bin/python -m pytest tests/test_train_serve_parity.py -v
```

Expected: la primera vez probablemente FAIL con una lista de canales que difieren. Cada línea es un desfase real que hay que corregir en `_read_feature_block` de la Task 10.

- [ ] **Step 3: Corregir hasta que pase**

Iterar sobre `src/api/data_fetcher.py` hasta que la lista de `mismatches` quede vacía. No relajar las tolerancias para que pase: cada diferencia es un bug.

- [ ] **Step 4: Comprobar que se salta limpiamente sin datacubo**

```bash
.venv/bin/python -m pytest tests/test_train_serve_parity.py -v
```

Expected: 2 skipped.

- [ ] **Step 5: Commit**

```bash
git add tests/test_train_serve_parity.py
git commit -m "test: assert training and serving tensors match channel by channel [F-07]"
```

---

## FASE 5 — Regenerar datos y reentrenar

Aviso de coste en MPS: la precomputación de parches sobre 2009–2024 tarda del orden de 10–14 horas, y el entrenamiento de la ConvLSTM de ignición unas 6–10 horas por 30 épocas. Planifica cada tarea de esta fase como una ejecución de un día.

### Task 12: Regenerar los parches de ignición

**Files:**
- Modify: ninguno (ejecución)
- Create: `data/processed/patches_temporal_strict_v2/` (no se versiona)

**Interfaces:**
- Consumes: `precompute_data.py` con la máscara de la Task 7 y el registro de la Task 3.
- Produces: parches `.pt` con `N_IGNITION_CHANNELS` canales, en `train/`, `val/`, `test/` y `test_deployment/`.

- [ ] **Step 1: Prueba en corto sobre un solo año**

```bash
DATACUBE_PATH=/ruta/a/IberFire.nc .venv/bin/python scripts/precompute_data.py \
    --split temporal_strict --start_year 2019 --end_year 2019 --all_fires
```

Expected: termina sin excepciones y anuncia la máscara territorial con ~498 530 celdas.

- [ ] **Step 2: Verificar la forma y el balance de un parche**

```bash
.venv/bin/python -c "
import torch, glob
from src import features as F
files = sorted(glob.glob('data/processed/patches_temporal_strict_FULL/train/patch_*.pt'))
print('parches:', len(files))
d = torch.load(files[0])
print('x:', tuple(d['x'].shape), '| esperado C =', F.N_IGNITION_CHANNELS)
assert d['x'].shape[1] == F.N_IGNITION_CHANNELS
labels = [float(torch.load(f)['y']) for f in files[:500]]
print('positivos en las primeras 500:', sum(labels))
"
```

- [ ] **Step 3: Comprobar que ningún parche cae fuera de España**

```bash
DATACUBE_PATH=/ruta/a/IberFire.nc .venv/bin/python -c "
import torch, glob, xarray as xr, numpy as np, os
ds = xr.open_dataset(os.environ['DATACUBE_PATH'])
mask = ds['is_spain'].values > 0.5
bad = 0
for f in sorted(glob.glob('data/processed/patches_temporal_strict_FULL/train/patch_*.pt'))[:2000]:
    d = torch.load(f)
    if not mask[int(d['cy']), int(d['cx'])]:
        bad += 1
print('parches fuera de España:', bad)
assert bad == 0
print('OK')
"
```

Expected: `0`, `OK`. Este es el cierre de F-01.

- [ ] **Step 4: Lanzar la generación completa**

```bash
DATACUBE_PATH=/ruta/a/IberFire.nc nohup .venv/bin/python scripts/precompute_data.py \
    --split temporal_strict --start_year 2009 --end_year 2024 \
    --test_deployment_ratio 100.0 --all_fires > logs/precompute_v2.log 2>&1 &
```

- [ ] **Step 5: Anotar los recuentos finales**

Al terminar, del final del log: número de parches en train, val, test y test_deployment. Van a la memoria como tabla de dataset.

- [ ] **Step 6: Commit del log**

```bash
mkdir -p logs && git add logs/precompute_v2.log
git commit -m "chore: regenerate ignition patches with territorial mask and symmetric filters [F-01, F-02]"
```

---

### Task 13: Reentrenar la ConvLSTM de ignición

**Files:**
- Modify: `scripts/train_ignition.py` (argumentos de CLI)
- Create: `outputs/ignition_metrics_v2.json`

**Interfaces:**
- Consumes: los parches de la Task 12 y `ignition_stats.json` de la Task 8.
- Produces: `models/ignition_convlstm_v2.pth` con `N_IGNITION_CHANNELS` canales de entrada.

- [ ] **Step 1: Alinear la CLI con lo que documenta `hacer nuevo.md`**

`hacer nuevo.md` invoca `train_ignition.py --data_dir ... --epochs 30 --augment`, argumentos que el script no define. Añadir el parser:

```python
def parse_args():
    p = argparse.ArgumentParser(description="Entrena la ConvLSTM de ignición")
    p.add_argument("--data_dir", default="data/processed/patches_temporal_strict_FULL")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--augment", action="store_true")
    p.add_argument("--pos_weight", type=float, default=2.0)
    p.add_argument("--out", default="models/ignition_convlstm_v2.pth")
    return p.parse_args()
```

y usar `n_channels = F.N_IGNITION_CHANNELS` en la construcción del modelo, no `len(DEFAULT_FEATURE_VARS)` (que ahora cuenta features, no canales).

- [ ] **Step 2: Prueba de humo con 2 épocas**

```bash
.venv/bin/python scripts/train_ignition.py --epochs 2 --augment
```

Expected: termina sin excepciones, imprime la forma del primer batch como `(16, 3, N, 64, 64)` con N igual a `N_IGNITION_CHANNELS`.

- [ ] **Step 3: Entrenamiento completo**

```bash
nohup .venv/bin/python scripts/train_ignition.py --epochs 30 --augment \
    > logs/train_ignition_v2.log 2>&1 &
```

- [ ] **Step 4: Evaluar en test**

```bash
.venv/bin/python scripts/evaluate_ignition.py \
    --data_dir data/processed/patches_temporal_strict_FULL \
    --model_path models/ignition_convlstm_v2.pth
```

- [ ] **Step 5: Registrar la comparación honesta**

Crear `docs/resultados_v2.md` con una tabla de dos columnas: métricas antes (con negativos sin máscara y filtro asimétrico) y después. Se espera una caída del AUROC. **Esa caída es el resultado**, y es lo que se defiende: la primera cifra medía la separabilidad mar/tierra.

- [ ] **Step 6: Commit**

```bash
git add scripts/train_ignition.py outputs/ignition_metrics_v2.json docs/resultados_v2.md logs/train_ignition_v2.log
git commit -m "feat: retrain ignition ConvLSTM on corrected sampling [F-01, F-02]"
```

---

### Task 14: Actualizar la API al modelo nuevo

**Files:**
- Modify: `src/config.py:37`
- Modify: `src/api/inference.py` (borrar `IGNITION_NUM_CHANNELS` hardcodeado)

**Interfaces:**
- Consumes: `models/ignition_convlstm_v2.pth` de la Task 13.
- Produces: la API sirviendo el modelo corregido, con el test de paridad de la Task 11 en verde.

- [ ] **Step 1: Apuntar al modelo nuevo**

En `src/config.py`:

```python
MODEL_SAVE_PATH = Path(os.getenv("IGNITION_MODEL_PATH", MODELS_DIR / "ignition_convlstm_v2.pth"))
```

- [ ] **Step 2: Borrar el checkpoint de 18 canales del parche temporal**

```bash
git rm --cached best_robust_ignition_model_18ch.pth
echo "best_robust_ignition_model*.pth" >> .gitignore
```

- [ ] **Step 3: Ejecutar toda la batería**

```bash
DATACUBE_PATH=/ruta/a/IberFire.nc .venv/bin/python -m pytest tests/ -v
```

Expected: todo verde, incluida la paridad.

- [ ] **Step 4: Comprobar la API a mano en dos puntos de contraste**

```bash
DATACUBE_PATH=/ruta/a/IberFire.nc .venv/bin/python -m uvicorn src.api.main:app --port 8000 &
sleep 8
echo "--- Zamora, 10 agosto 2024 (debe ser alto) ---"
curl -s -X POST localhost:8000/predict/ignition -H 'Content-Type: application/json' \
  -d '{"lat":42.09,"lon":-6.14,"date":"2024-08-10"}' | python3 -m json.tool | head -5
echo "--- Galicia, 15 enero 2024 (debe ser bajo) ---"
curl -s -X POST localhost:8000/predict/ignition -H 'Content-Type: application/json' \
  -d '{"lat":42.88,"lon":-8.54,"date":"2024-01-15"}' | python3 -m json.tool | head -5
kill %1
```

Expected: el de agosto claramente por encima del de enero. Si ambos siguen cerca de 0,99, la saturación no estaba solo en la normalización y hay que volver a la Task 13.

- [ ] **Step 5: Commit**

```bash
git add src/config.py src/api/inference.py .gitignore
git commit -m "feat: serve corrected ignition model from the API [F-03, F-07]"
```

---

## FASE 6 — Evaluación honesta

### Task 15: Línea base de persistencia para propagación

**Files:**
- Create: `scripts/baseline_persistence.py`
- Create: `tests/test_baseline_persistence.py`
- Modify: `scripts/train_spread_v4.py:225-228`

**Interfaces:**
- Consumes: `PatchDataset` de `src/data/dataset_patch.py`.
- Produces: `persistence_iou(loader, fire_state_channel: int) -> dict` con `iou`, `f1`, `precision`, `recall`.

- [ ] **Step 1: Escribir el test que falla**

Crear `tests/test_baseline_persistence.py`:

```python
import torch

from scripts.baseline_persistence import persistence_iou


class _FakeLoader:
    def __init__(self, pairs):
        self._pairs = pairs

    def __iter__(self):
        return iter(self._pairs)

    def __len__(self):
        return len(self._pairs)


def _sample(fire_t, fire_t1, n_channels=24):
    x = torch.zeros(1, 3, n_channels, 8, 8)
    x[:, :, -1] = fire_t          # fire_state es el último canal
    y = fire_t1.unsqueeze(0)
    return x, y


def test_perfect_persistence_gives_iou_one():
    mask = torch.zeros(8, 8)
    mask[2:5, 2:5] = 1.0
    loader = _FakeLoader([_sample(mask, mask)])
    out = persistence_iou(loader, fire_state_channel=-1)
    assert out["iou"] > 0.99


def test_no_overlap_gives_iou_zero():
    a = torch.zeros(8, 8); a[0:2, 0:2] = 1.0
    b = torch.zeros(8, 8); b[6:8, 6:8] = 1.0
    loader = _FakeLoader([_sample(a, b)])
    out = persistence_iou(loader, fire_state_channel=-1)
    assert out["iou"] < 0.01


def test_partial_growth_gives_intermediate_iou():
    a = torch.zeros(8, 8); a[2:4, 2:4] = 1.0        # 4 px
    b = torch.zeros(8, 8); b[2:6, 2:4] = 1.0        # 8 px, incluye los 4
    loader = _FakeLoader([_sample(a, b)])
    out = persistence_iou(loader, fire_state_channel=-1)
    assert 0.45 < out["iou"] < 0.55                 # 4 / 8
```

- [ ] **Step 2: Ejecutar para ver el fallo**

```bash
.venv/bin/python -m pytest tests/test_baseline_persistence.py -v
```

Expected: FAIL con `ModuleNotFoundError`.

- [ ] **Step 3: Escribir `scripts/baseline_persistence.py`**

```python
#!/usr/bin/env python3
"""
Línea base de persistencia para el modelo de propagación.

El canal fire_state(t) entra al modelo y el objetivo es is_fire(t+1) sobre un
recorte centrado en el propio fuego. Copiar la máscara de entrada ya puntúa. Sin
esta cifra, el 56,62 % de IoU del ConvLSTM no es interpretable. [F-05]

Uso:
    python scripts/baseline_persistence.py --data_dir data/processed/patches/spread_224/test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.transforms import CenterCrop

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset_patch import PatchDataset  # noqa: E402


def persistence_iou(loader, fire_state_channel: int = -1) -> dict:
    """Predice is_fire(t+1) copiando fire_state del último timestep."""
    tp = fp = fn = 0.0

    for x, y in loader:
        pred = (x[:, -1, fire_state_channel] > 0.5).float()
        if pred.shape != y.shape:
            pred = pred.view_as(y)
        target = (y > 0.5).float()

        tp += float((pred * target).sum())
        fp += float((pred * (1 - target)).sum())
        fn += float(((1 - pred) * target).sum())

    eps = 1e-9
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    return {
        "iou": tp / (tp + fp + fn + eps),
        "f1": 2 * precision * recall / (precision + recall + eps),
        "precision": precision,
        "recall": recall,
        "tp": tp, "fp": fp, "fn": fn,
    }


class _PairedCenterCrop:
    def __init__(self, size):
        self.crop = CenterCrop(size)

    def __call__(self, x, y):
        return self.crop(x), self.crop(y)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", default="data/processed/patches/spread_224/test")
    parser.add_argument("--crop", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    ds = PatchDataset(args.data_dir, transform=_PairedCenterCrop(args.crop))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    print(f"Muestras: {len(ds)} | crop {args.crop}x{args.crop}")

    out = persistence_iou(loader)
    print("\n--- LÍNEA BASE DE PERSISTENCIA ---")
    for k in ("iou", "f1", "precision", "recall"):
        print(f"  {k:10s} {out[k]:.4f}")
    print("\nCualquier modelo de propagación tiene que superar estas cifras "
          "para estar aportando algo.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Ejecutar los tests**

```bash
.venv/bin/python -m pytest tests/test_baseline_persistence.py -v
```

Expected: 3 passed.

- [ ] **Step 5: Calcular la línea base real**

```bash
.venv/bin/python scripts/baseline_persistence.py \
    --data_dir data/processed/patches/spread_224/test --crop 32
```

Anotar el IoU. Compararlo con el 0,5662 del ConvLSTM v4.

- [ ] **Step 6: Corregir el filtrado de validación de v4**

En `scripts/train_spread_v4.py`, el comentario dice que se mantienen todos los parches y el código filtra. Hacerlo coincidir con el comentario:

```python
    # Val SIN filtrar: incluye los días en que el fuego no se propagó, que son
    # parte del problema real. Filtrarlo inflaba el IoU de validación. [F-05]
    val_ds = PatchDataset(
        "data/processed/patches/spread_224/val",
        transform=PairedCenterCrop(32),
    )
```

- [ ] **Step 7: Commit**

```bash
git add scripts/baseline_persistence.py scripts/train_spread_v4.py tests/test_baseline_persistence.py
git commit -m "feat: add persistence baseline, stop filtering the spread val set [F-05]"
```

---

### Task 16: EFFIS 2025 con negativos

**Files:**
- Create: `scripts/eval_effis.py`
- Create: `tests/test_eval_effis.py`
- Modify: `resultados_test_effis_2025.md`

**Interfaces:**
- Consumes: `all_2025_effis_results.csv` (1 137 positivos) y `get_ignition_tensor`.
- Produces: `build_negative_samples(positives, n_per_positive, rng) -> pd.DataFrame` y un CSV con positivos y negativos etiquetados.

- [ ] **Step 1: Escribir el test que falla**

Crear `tests/test_eval_effis.py`:

```python
import numpy as np
import pandas as pd
import pytest

from scripts.eval_effis import build_negative_samples


@pytest.fixture
def positives():
    return pd.DataFrame({
        "municipality": ["A", "B"],
        "lat": [42.0, 41.0],
        "lon": [-6.0, -5.0],
        "date": ["2025-08-10", "2025-08-14"],
        "area_ha": [100.0, 200.0],
    })


def test_generates_the_requested_number_of_negatives(positives):
    neg = build_negative_samples(positives, n_per_positive=3, rng=np.random.default_rng(0))
    assert len(neg) == 6
    assert (neg["label"] == 0).all()


def test_negatives_reuse_positive_locations(positives):
    """Mismo sitio, fecha sin incendio: aísla la señal meteorológica."""
    neg = build_negative_samples(positives, n_per_positive=2, rng=np.random.default_rng(0))
    assert set(neg["municipality"]) <= set(positives["municipality"])


def test_negative_dates_differ_from_the_positive_date(positives):
    neg = build_negative_samples(positives, n_per_positive=5, rng=np.random.default_rng(0))
    merged = neg.merge(positives[["municipality", "date"]],
                       on="municipality", suffixes=("_neg", "_pos"))
    assert (merged["date_neg"] != merged["date_pos"]).all()


def test_negative_dates_stay_within_2025(positives):
    neg = build_negative_samples(positives, n_per_positive=5, rng=np.random.default_rng(0))
    years = pd.to_datetime(neg["date"]).dt.year
    assert (years == 2025).all()
```

- [ ] **Step 2: Ejecutar para ver el fallo**

```bash
.venv/bin/python -m pytest tests/test_eval_effis.py -v
```

Expected: FAIL con `ModuleNotFoundError`.

- [ ] **Step 3: Escribir `scripts/eval_effis.py`**

```python
#!/usr/bin/env python3
"""
Evaluación EFFIS 2025 con negativos.

El experimento original solo tenía positivos, así que la única métrica calculable
era la sensibilidad; llamarla "accuracy del 95 %" no es correcto, y además esa
cifra salía de los 40 incendios mayores y no de los 1 137 del run completo. [F-04]

Aquí se generan negativos en las mismas localizaciones y en fechas de 2025 sin
incendio registrado, y se reportan sensibilidad, especificidad, AUROC y PR-AUC.

Uso:
    python scripts/eval_effis.py --positives all_2025_effis_results.csv --neg-ratio 3
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SEASON_START = pd.Timestamp("2025-01-01")
SEASON_END = pd.Timestamp("2025-12-31")


def build_negative_samples(positives: pd.DataFrame, n_per_positive: int,
                           rng: np.random.Generator) -> pd.DataFrame:
    """Mismas localizaciones, fechas de 2025 sin incendio registrado allí.

    Reutilizar la localización controla la topografía y la cobertura del suelo,
    de modo que lo que se mide es si el modelo distingue la meteorología de un
    día de incendio de la de un día normal en el mismo sitio.
    """
    fire_dates = {
        (row.municipality, pd.Timestamp(row.date).date())
        for row in positives.itertuples()
    }
    n_days = (SEASON_END - SEASON_START).days

    rows = []
    for row in positives.itertuples():
        picked = 0
        attempts = 0
        while picked < n_per_positive and attempts < n_per_positive * 50:
            attempts += 1
            candidate = (SEASON_START + pd.Timedelta(days=int(rng.integers(0, n_days)))).date()
            if (row.municipality, candidate) in fire_dates:
                continue
            rows.append({
                "municipality": row.municipality,
                "lat": row.lat,
                "lon": row.lon,
                "date": candidate.isoformat(),
                "area_ha": 0.0,
                "label": 0,
            })
            picked += 1

    return pd.DataFrame(rows)


async def _score(df: pd.DataFrame) -> list[float]:
    from src.api.data_fetcher import get_ignition_tensor
    from src.api.inference import predict_ignition

    probs = []
    for i, row in enumerate(df.itertuples()):
        try:
            tensor, feats = await get_ignition_tensor(row.lat, row.lon, row.date)
            result = await predict_ignition(tensor, feats)
            probs.append(float(result["probability"]))
        except Exception as exc:      # se registra, no se enmascara
            print(f"  [{i}] {row.municipality} {row.date}: {exc}")
            probs.append(np.nan)
        if i % 50 == 0:
            print(f"  {i}/{len(df)}")
    return probs


def main() -> int:
    from sklearn.metrics import (average_precision_score, confusion_matrix,
                                 roc_auc_score)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positives", default="all_2025_effis_results.csv")
    parser.add_argument("--neg-ratio", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--out", default="outputs/effis_2025_with_negatives.csv")
    args = parser.parse_args()

    pos = pd.read_csv(args.positives, engine="python", on_bad_lines="skip")
    pos = pos[["municipality", "lat", "lon", "date", "area_ha"]].copy()
    pos["label"] = 1
    print(f"Positivos: {len(pos)}")

    neg = build_negative_samples(pos, args.neg_ratio, np.random.default_rng(42))
    print(f"Negativos: {len(neg)}")

    df = pd.concat([pos, neg], ignore_index=True)
    df["p_fuego"] = asyncio.run(_score(df))
    df = df.dropna(subset=["p_fuego"])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    y, p = df["label"].values, df["p_fuego"].values
    pred = (p > args.threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()

    print(f"\n--- EFFIS 2025, {len(df)} eventos ({y.sum()} positivos) ---")
    print(f"  Sensibilidad   {tp / (tp + fn):.4f}")
    print(f"  Especificidad  {tn / (tn + fp):.4f}")
    print(f"  Precisión      {tp / (tp + fp + 1e-9):.4f}")
    print(f"  AUROC          {roc_auc_score(y, p):.4f}")
    print(f"  PR-AUC         {average_precision_score(y, p):.4f}")
    print(f"  Matriz         TN={tn} FP={fp} FN={fn} TP={tp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Ejecutar los tests**

```bash
.venv/bin/python -m pytest tests/test_eval_effis.py -v
```

Expected: 4 passed.

- [ ] **Step 5: Ejecutar la evaluación real**

```bash
DATACUBE_PATH=/ruta/a/IberFire.nc .venv/bin/python scripts/eval_effis.py --neg-ratio 3
```

Nota: son ~4 500 peticiones a Open-Meteo. Tarda horas y conviene lanzarlo con `nohup`.

- [ ] **Step 6: Reescribir el documento de resultados**

Reescribir `resultados_test_effis_2025.md` con: los 1 137 positivos (no 40), los negativos generados, y sensibilidad / especificidad / AUROC / PR-AUC. Sustituir toda mención de «Precisión Global (Accuracy): 95,00 %» por la sensibilidad real. Mantener el análisis de los dos fallos, que es bueno.

- [ ] **Step 7: Commit**

```bash
git add scripts/eval_effis.py tests/test_eval_effis.py resultados_test_effis_2025.md outputs/effis_2025_with_negatives.csv
git commit -m "feat: evaluate EFFIS 2025 with negatives, report sensitivity not accuracy [F-04]"
```

---

### Task 17: Umbral de los modelos tabulares elegido en validación

**Files:**
- Modify: `scripts/xgboost_stats.py:265-300, :329`

**Interfaces:**
- Consumes: los splits de `SpainCubeFireDataset`.
- Produces: `metrics_summary.csv` con una columna `threshold_source` (`default` / `val_optimized`).

- [ ] **Step 1: Escribir el test que falla**

Añadir a `tests/test_thresholds.py`:

```python
import numpy as np

from scripts.xgboost_stats import find_optimal_threshold


def test_optimal_threshold_is_found_on_the_given_split():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.01, 0.02, 0.03, 0.20, 0.30, 0.40])
    t, f1 = find_optimal_threshold(y, p)
    assert 0.03 < t <= 0.20
    assert f1 > 0.99


def test_evaluate_applies_a_supplied_threshold_verbatim():
    """El umbral de test debe venir de val, no recalcularse en test. [F-06]"""
    from scripts.xgboost_stats import evaluate_at_threshold
    y = np.array([0, 1, 1, 0])
    p = np.array([0.1, 0.9, 0.4, 0.2])
    out = evaluate_at_threshold(y, p, threshold=0.3)
    assert out["threshold"] == 0.3
    assert out["sensitivity"] == 1.0
```

- [ ] **Step 2: Ejecutar para ver el fallo**

```bash
.venv/bin/python -m pytest tests/test_thresholds.py -v
```

Expected: FAIL — `evaluate_at_threshold` no existe.

- [ ] **Step 3: Añadir `evaluate_at_threshold` y cambiar el flujo**

En `scripts/xgboost_stats.py`:

```python
def evaluate_at_threshold(y_true, y_prob, threshold: float) -> dict:
    """Métricas a un umbral dado. No lo recalcula."""
    from sklearn.metrics import confusion_matrix, roc_auc_score

    pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn + 1e-9)
    prec = tp / (tp + fp + 1e-9)
    return {
        "threshold": threshold,
        "sensitivity": sens,
        "specificity": tn / (tn + fp + 1e-9),
        "precision": prec,
        "recall": sens,
        "f1": 2 * prec * sens / (prec + sens + 1e-9),
        "auroc": roc_auc_score(y_true, y_prob),
    }
```

y sustituir el bucle de la tabla resumen:

```python
    for name, model in models.items():
        p_val = model.predict_proba(X_val)[:, 1]
        p_test = model.predict_proba(X_test)[:, 1]

        # El umbral se fija en VALIDACIÓN y se aplica tal cual a test.
        # Recalcularlo en test inflaba el F1 reportado. [F-06]
        val_threshold, _ = find_optimal_threshold(y_val, p_val)

        for split, y, p in (("Val", y_val, p_val), ("Test", y_test, p_test)):
            rows.append({"Modelo": name, "Split": split, "threshold_source": "default",
                         **evaluate_at_threshold(y, p, 0.5)})
            rows.append({"Modelo": name, "Split": split, "threshold_source": "val_optimized",
                         **evaluate_at_threshold(y, p, val_threshold)})
```

- [ ] **Step 4: Cambiar el análisis de umbral a validación**

En la línea 329, sustituir `plot_threshold_analysis(models, X_test, y_test)` por `plot_threshold_analysis(models, X_val, y_val)` y actualizar el título del gráfico a «Validación».

- [ ] **Step 5: Ejecutar los tests y regenerar**

```bash
.venv/bin/python -m pytest tests/test_thresholds.py -v
.venv/bin/python scripts/xgboost_stats.py
cat outputs/tabular_stats/metrics_summary.csv
```

Expected: 2 passed, y el CSV con el mismo umbral en las filas Val y Test de cada modelo.

- [ ] **Step 6: Commit**

```bash
git add scripts/xgboost_stats.py tests/test_thresholds.py outputs/tabular_stats/
git commit -m "fix: select tabular threshold on validation, apply verbatim to test [F-06]"
```

---

## FASE 7 — Reproducibilidad, atribución y documentación

### Task 18: Reconciliar el Swin V2 con lo que dice su documento

**Files:**
- Modify: `src/models/prop_swinv2.py:506-507`
- Modify: `swinv2_plot_twists.md`
- Modify: `conclusiones_modelos.md`

**Interfaces:**
- Consumes: nada nuevo.
- Produces: `CrossAttention3D(..., residual: bool = True)` — el parámetro hace explícita la decisión en lugar de dejarla implícita en el código.

- [ ] **Step 1: Hacer el residual configurable**

En `src/models/prop_swinv2.py`, añadir `residual: bool = True` al `__init__` de `CrossAttention3D`, guardarlo en `self.residual`, y cambiar el retorno:

```python
        # Con residual, la red puede desconectar la atención cruzada y llevar toda
        # la información por x_env: el SHAP daba importancia 0,000000 a la máscara
        # de fuego. Sin residual, la propagación tiene que pasar por la atención. [F-10]
        return x_env + x if self.residual else x
```

Propagar el parámetro hasta `SwinV2_3D_FirePrediction.__init__` como `cross_attention_residual: bool = True`.

- [ ] **Step 2: Entrenar la variante sin residual y medirla**

```bash
.venv/bin/python scripts/train_swinv2_spread.py --epochs 10 --no-cross-attention-residual \
    > logs/swinv2_no_residual.log 2>&1
```

(añadir el flag al parser de ese script si no existe).

- [ ] **Step 3: Confirmar con SHAP que la máscara de fuego ya importa**

```bash
.venv/bin/python scripts/explain_swinv2_shap.py --model models/best_swinv2_no_residual.pth
```

Expected: la importancia de `fire_state` deja de ser 0,000000. Ese es el resultado que el documento afirma y que hay que poder enseñar.

- [ ] **Step 4: Reescribir los dos documentos**

En `swinv2_plot_twists.md`, marcar cada cifra con la configuración que la produjo: arquitectura, si lleva residual, y el commit. En `conclusiones_modelos.md`, aclarar que el 56,39 % y el 83,56 % son configuraciones distintas y decir cuál es cuál. Añadir a ambos la línea base de persistencia de la Task 15.

- [ ] **Step 5: Commit**

```bash
git add src/models/prop_swinv2.py swinv2_plot_twists.md conclusiones_modelos.md logs/swinv2_no_residual.log
git commit -m "fix: make Swin cross-attention residual explicit, reconcile docs with code [F-10]"
```

---

### Task 19: Entorno, limpieza y atribución

**Files:**
- Create: `requirements.txt`
- Create: `Makefile`
- Modify: `pyproject.toml`, `LICENSE`, `README.md`
- Modify: `src/FWI_baseline.py`
- Move: los 22 scripts sueltos de la raíz a `scripts/dev/`

**Interfaces:**
- Consumes: nada.
- Produces: `make test`, `make validate`, `make stats`, `make patches`, `make train-ignition`.

- [ ] **Step 1: Congelar las dependencias reales**

```bash
.venv/bin/pip freeze | grep -iE "^(torch|torchvision|xarray|netCDF4|h5netcdf|numpy|pandas|scikit-learn|scipy|xgboost|lightgbm|catboost|shap|matplotlib|seaborn|fastapi|uvicorn|httpx|pyproj|geopandas|shapely|rioxarray|tqdm|loguru|python-dotenv|pytest|timm)==" | sort > requirements.txt
cat requirements.txt
```

- [ ] **Step 2: Alinear la versión de Python**

En `pyproject.toml`, `requires-python = "~=3.12.0"` no coincide con el venv (3.13.0). Cambiar a:

```toml
requires-python = ">=3.12,<3.14"
```

- [ ] **Step 3: Corregir la atribución**

`LICENSE` y `pyproject.toml` acreditan a Julen Ercibengoa, autor del datacubo IberFire, no de este TFG. En `pyproject.toml`:

```toml
name = "iberfire-tfg"
description = "Modelado predictivo de ignición y propagación de incendios sobre el datacubo IberFire"
authors = [
  { name = "Erick Mollinedo Lara" },
]
```

En `LICENSE`, mantener el copyright original de Ercibengoa para el código heredado y añadir encima:

```
Este repositorio parte del proyecto IberFire (Julen Ercibengoa), que aporta el
datacubo y su código de generación y validación: notebooks/, reports/ y
src/DatacubeValidation/. El resto —modelado, API y aplicación web— es obra de
Erick Mollinedo Lara, TFG 2026, y se publica bajo la misma licencia MIT.

Copyright (c) 2025, Julen Ercibengoa (IberFire datacube)
Copyright (c) 2026, Erick Mollinedo Lara (modelado y despliegue)
```

- [ ] **Step 4: Quitar la ruta absoluta que queda**

En `src/FWI_baseline.py:5`, sustituir la ruta al Mac del autor:

```python
import os
ds = xr.open_dataset(os.environ["DATACUBE_PATH"])
```

- [ ] **Step 5: Mover los scripts sueltos**

```bash
mkdir -p scripts/dev
git mv debug_api_point.py debug_files.py debug_ign_fix.py debug_ign_shap.py \
       debug_ignition_values.py debug_propagation.py inspect_model.py inspect_model2.py \
       inspect_order.py inspect_scaler.py inspect_stats_script.py inspect_stats_script2.py \
       inspect_thresholds.py test_historical_benchmark.py test_ig_features.py \
       test_refactor.py test_spread.py verify_final_v3.py verify_fix.py \
       verify_fix_ign.py check_leakage.py scripts/dev/
```

(`main.py` se queda en la raíz.)

- [ ] **Step 6: Escribir el `Makefile`**

```makefile
.PHONY: install test validate stats patches train-ignition baseline api web

install:
	.venv/bin/pip install -r requirements.txt

test:
	.venv/bin/python -m pytest tests/ -v

validate:
	.venv/bin/python scripts/validate_datacube.py

stats:
	.venv/bin/python scripts/compute_ignition_stats.py --end-year 2020 --samples 300
	.venv/bin/python scripts/compute_spread_stats.py --end-year 2020

patches:
	.venv/bin/python scripts/precompute_data.py --split temporal_strict \
		--start_year 2009 --end_year 2024 --test_deployment_ratio 100.0 --all_fires

train-ignition:
	.venv/bin/python scripts/train_ignition.py --epochs 30 --augment

baseline:
	.venv/bin/python scripts/baseline_persistence.py

api:
	.venv/bin/python -m uvicorn src.api.main:app --reload --port 8000

web:
	cd src/web && npm run dev
```

- [ ] **Step 7: Reescribir el README**

Secciones a corregir: la estructura del repositorio (hoy describe `data/data_tab.py` y `models/XGBoost.py`, que están en `src/`); el origen del datacubo y cómo obtenerlo; la sección de variables, que debe remitir a `src/features.py` como única fuente; y la tabla de resultados, con las cifras nuevas y la línea base de persistencia. Borrar la mención a que las opciones 7–9 del menú «están pendientes de conectar» si ya no es cierto.

- [ ] **Step 8: Comprobar que todo sigue en pie**

```bash
make test
.venv/bin/python -c "import main"
```

Expected: toda la batería verde y `main.py` importable tras el movimiento de archivos.

- [ ] **Step 9: Commit**

```bash
git add -A
git commit -m "chore: pin deps, add Makefile, fix attribution, move dev scripts [F-11, F-12]"
```

---

## Autorrevisión

**Cobertura de la auditoría:**

| Hallazgo | Tarea |
|---|---|
| F-01 negativos fuera de España | 7, 12 |
| F-02 filtro solo en positivos | 7, 12 |
| F-03 API con 41 vs 18 canales | 0, 1, 14 |
| F-04 EFFIS sin negativos | 16 |
| F-05 sin línea base de persistencia | 15 |
| F-06 umbral fijado en test | 17 |
| F-07 desfase entrenamiento/producción | 10, 11, 14 |
| F-08 stats sobre todo el datacubo | 8 |
| F-09 augmentación rompe el viento | 9 |
| F-10 documentos vs código | 18 |
| F-11 reproducibilidad | 2, 19 |
| F-12 atribución | 19 |
| V-01 seis listas de variables | 3, 4, 10 |
| V-02 18 de 41 canales estacionarios | 3 (documentado); la separación arquitectónica queda como trabajo futuro |
| V-03 dependencias lineales | 3 |
| V-04 ángulos y colas | 3, 6, 9 |
| V-05 unidades de hydric_stress | 5 |
| V-06 signo de wind_u/v | 5, 10 |
| V-07 derivadas que se tiran | 5 (try/except y duplicado); el salto de `compute_derived_features` en el pipeline de ignición se resuelve en la Task 12 al no pedir ninguna derivada |
| V-08 stats faltantes en silencio | 8 |

**Hueco conocido:** V-02 (separar la rama estática de la recurrente) es un cambio de arquitectura que requiere su propio ciclo de diseño y entrenamiento. Queda documentado en la memoria como línea de trabajo futuro, con el dato medido (18 de 41 canales) como justificación.

**Consistencia de nombres entre tareas:** `IGNITION_FEATURES` / `IGNITION_CHANNELS` / `N_IGNITION_CHANNELS` se definen en la Task 3 y se usan con esos nombres exactos en las tareas 4, 8, 9, 10, 11, 13 y 14. `augment_patch` (Task 9), `persistence_iou` (Task 15), `build_negative_samples` (Task 16), `evaluate_at_threshold` (Task 17) y `validate` (Task 6) se definen una vez y se referencian con la misma firma.

---

## Orden de ejecución sugerido

| Fase | Tareas | Coste |
|---|---|---|
| 0 · Demo de vuelta | 0–1 | medio día |
| 1 · Variables | 2–4 | 2 días |
| 2 · Física | 5–6 | 1 día |
| 3 · Muestreo y normalización | 7–9 | 2 días |
| 4 · Paridad producción | 10–11 | 2 días |
| 5 · Regenerar y reentrenar | 12–14 | 3 días de reloj, la mayoría desatendidos |
| 6 · Evaluación honesta | 15–17 | 2 días + una noche de peticiones a Open-Meteo |
| 7 · Cierre | 18–19 | 2 días |

Total: unas tres semanas de trabajo efectivo, holgado dentro de los dos meses disponibles. Las fases 5 y 6 son las que tienen tiempos de espera largos: conviene lanzarlas por la noche y avanzar la fase siguiente en paralelo.
