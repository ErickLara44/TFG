# CNN y LSTM como ablaciones de la ConvLSTM — plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Entrenar y evaluar una CNN y una LSTM, en ignición y en propagación, como ablaciones de la ConvLSTM de cada tarea, para que el objetivo de la memoria (cinco modelos) sea cierto.

**Architecture:** La CNN es la ConvLSTM sin recurrencia (solo el último día) y la LSTM es la ConvLSTM con kernel 1×1 (un píxel, sin convolución aprendida). Comparten con la ConvLSTM de su tarea la cabeza, el entrenador, la pérdida, la selección por AUPRC y el umbral congelado en validación. En propagación, las tres se entrenan en las condiciones del modelo entregado (v1), que hoy no son reproducibles desde HEAD y se recuperan primero.

**Tech Stack:** Python 3, PyTorch (MPS/CPU), scikit-learn, scipy.ndimage, pytest.

**Spec:** `docs/superpowers/specs/2026-10-21-cnn-lstm-ablaciones-design.md` (commits `ef3cb09`, `078493f`).

## Global Constraints

- Las firmas de `cargar_checkpoint(path, device)`, `cargar_stats()` e `indices_existentes(split_dir, verbose=True)` de `src/train.py`, y los nombres `vector_completo`, `VISTAS` y `ESPERAS_REINTENTO` de `scripts/baselines_ignicion.py`, **no cambian**: los importa otra sesión.
- `docs/memoria/resultados.tex` y `docs/memoria/desarrollo.tex` **no se tocan** hasta la Task 14, y solo después de sincronizar con la sesión que los edita.
- La ConvLSTM de ignición **no se reentrena ni se modifica** (decisión del usuario, spec §1.6).
- Se trabaja en la rama actual (`feat/ingesta-2025-2026`), sin worktree: `models/` y `data/processed/` son locales e ignorados por git y las corridas los necesitan. **Cada commit añade solo los ficheros de su task** (`git add <rutas>`), nunca `git add -A`: hay otras sesiones con cambios sin commitear en el árbol.
- Comentarios y docstrings en español sin tildes, como el resto del código. Mensajes de commit en español, `feat:`/`fix:`/`docs:`, terminando en `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- La suite completa se corre con el disco montado (`DATACUBE_PATH` definido) antes de cada commit que toque código compartido (`src/train.py`, `src/models/*`, `scripts/train_spread.py`, `scripts/evaluate_*.py`). Referencia del 30-09: 459 passed, 1 xfailed; la Task 1 registra la de hoy.
- Antes de cualquier corrida larga en el disco externo: `ListAgents` y, si hay una sesión `iberfire*` alcanzable, avisarla con `SendMessage`. El disco se desconecta bajo carga.
- σ entre semillas = desviación típica muestral (`ddof=1`), que es la que da el 0,01346 publicado.

## Review Focus

1. **Un checkpoint cuya `arquitectura` no casa con sus pesos** (fichero renombrado, parcial cerrado con otra `--arquitectura`) debe fallar al cargar nombrando la arquitectura, no cargar pesos parciales. Tests en Task 2 y Task 7.
2. **`--series` mal usado**: con una arquitectura que no es `lstm`, o con una caché cuyos `canales` no son `IGNITION_CHANNELS`, se rechaza antes de entrenar. Tests en Task 3.
3. **Combinaciones de variables y augmentación que no existen**: `v1` con `espejo`/`diedrico` (no hay `aspect_1`), `v2` con `espejo_v1`. Se rechazan con un mensaje claro. Test en Task 5.
4. **Una muestra de propagación sin fuego en t0**: `ndimage.distance_transform_edt` con `return_indices` devuelve distancias finitas sin sentido. Medido el 21-10: 0 de 3.496 muestras. `rasgos_por_pixel` lanza `ValueError` en vez de devolver basura. Test en Task 4.
5. **Los checkpoints entregados ni se rompen ni se pisan.** Tienen que seguir cargando tras las refactorizaciones (`models/ignition_convlstm_v2.pth` con `src.train.cargar_checkpoint`, `models/spread_effis_v1.pth` con `evaluate_spread`). Además, una corrida sin `--salida`/`--etiqueta` apuntaría a esos mismos ficheros, y `models/` no está en git: los dos entrenadores se niegan a escribir sobre un fichero que ya existe salvo con `--sobrescribir`. Tests en Task 2 y Task 7; los de carga llevan `skipif` si el fichero no está.

---

### Task 1: Modelos de ignición: `IgnitionCNN`, `IgnitionLSTM` y la fábrica

**Files:**
- Modify: `src/models/ignition.py`
- Test: `tests/test_ablaciones_ignicion.py` (nuevo)

**Interfaces:**
- Produces:
  - `pool_centrado(feat: Tensor, radio: int = 4) -> Tensor`, función de módulo: `(B, C, H, W) -> (B, 6C)`. `RobustFireIgnitionModel.pool_centrado(self, feat)` delega en ella con `self.radio_local`.
  - `ARQUITECTURAS_IGNICION = ("convlstm", "cnn", "lstm")`
  - `construir_modelo_ignicion(arquitectura: str, num_input_channels: int, temporal_context: int, hidden_dims: list[int], dropout: float = 0.2) -> nn.Module`. `ValueError` si la arquitectura no está en la tupla.
  - Los tres modelos tienen los atributos `arquitectura: str`, `hidden_dims: list[int]`, `num_input_channels: int` y `temporal_context: int`. Aceptan `(B, T, C, H, W)` y devuelven `{"ignition": (B,)}`.

- [ ] **Step 1: Registrar la suite de referencia de hoy**

Run: `pytest -q 2>&1 | tail -3`
Expected: `N passed, 1 xfailed` sin fallos. Apuntar N en el informe de la task; es la referencia de todas las demás.

- [ ] **Step 2: Escribir los tests que fallan**

En `tests/test_ablaciones_ignicion.py`, con `C = N_IGNITION_CHANNELS`, `hidden_dims=[8, 16]` y `torch.manual_seed(0)`:

```python
def test_los_tres_modelos_dan_un_logit_por_muestra():
    for arq in ARQUITECTURAS_IGNICION:
        m = construir_modelo_ignicion(arq, C, 3, [8, 16]).eval()
        assert m(torch.randn(2, 3, C, 64, 64))["ignition"].shape == (2,)
        assert m.arquitectura == arq and m.hidden_dims == [8, 16]

def test_una_arquitectura_desconocida_se_rechaza():
    with pytest.raises(ValueError, match="transformer"):
        construir_modelo_ignicion("transformer", C, 3, [8, 16])

def test_la_cnn_no_ve_los_dias_anteriores():
    m = construir_modelo_ignicion("cnn", C, 3, [8, 16]).eval()
    x = torch.randn(2, 3, C, 64, 64); x2 = x.clone(); x2[:, :-1] = torch.randn(2, 2, C, 64, 64)
    assert torch.equal(m(x)["ignition"], m(x2)["ignition"])

def test_la_lstm_solo_ve_el_pixel_etiquetado():
    m = construir_modelo_ignicion("lstm", C, 3, [8, 16]).eval()
    x = torch.randn(2, 3, C, 64, 64); x2 = torch.randn(2, 3, C, 64, 64)
    x2[..., 32, 32] = x[..., 32, 32]
    assert torch.equal(m(x)["ignition"], m(x2)["ignition"])

def test_la_lstm_da_lo_mismo_sobre_el_parche_que_sobre_su_centro():
    m = construir_modelo_ignicion("lstm", C, 3, [8, 16]).eval()
    x = torch.randn(2, 3, C, 64, 64)
    centro = x[..., 32:33, 32:33]                       # (2, 3, C, 1, 1)
    assert torch.allclose(m(x)["ignition"], m(centro)["ignition"], atol=0, rtol=0)

def test_el_pixel_de_la_lstm_es_el_de_vector_central():
    # vector_central lee x[-1, :, CENTRO, CENTRO] con CENTRO = 32
    from baselines_ignicion import CENTRO   # sys.path a scripts/, como test_swa_y_umbral
    assert CENTRO == 64 // 2

def test_la_cnn_no_tiene_atencion_temporal():
    m = construir_modelo_ignicion("cnn", C, 3, [8, 16])
    assert not any("temporal_attention" in k for k in m.state_dict())

def test_pool_centrado_de_modulo_es_el_del_modelo():
    m = RobustFireIgnitionModel(C, 3, hidden_dims=[8, 16])
    f = torch.randn(2, 16, 32, 32)
    assert torch.equal(pool_centrado(f, 4), m.pool_centrado(f))
```

- [ ] **Step 3: Ejecutar y ver que fallan**

Run: `pytest tests/test_ablaciones_ignicion.py -v`
Expected: FAIL por `ImportError` (`ARQUITECTURAS_IGNICION`, `construir_modelo_ignicion` o `pool_centrado` no existen).

- [ ] **Step 4: Implementar en `src/models/ignition.py`**

- `pool_centrado` pasa a función de módulo con el cuerpo actual del método. El método delega en ella. Las claves del `state_dict` de `RobustFireIgnitionModel` **no cambian**.
- `RobustFireIgnitionModel` gana `self.arquitectura = "convlstm"` y `self.hidden_dims = list(hidden_dims)`.
- `IgnitionCNN(num_input_channels, temporal_context, hidden_dims=[64, 128], dropout=0.2)`. Hay un bloque por ancho: `Conv2d(3×3, padding=1, bias=False) → GroupNorm(4, h) → ReLU → Dropout2d(dropout)`, con `AvgPool2d(2, 2)` antes de cada bloque salvo el primero, igual que `MultiScaleConvLSTM`. Después vienen `SpatialAttention(hidden_dims[-1])`, `pool_centrado`, el mismo `feature_extractor` (`6·h → 512 → 256`, con BatchNorm1d y Dropout como el original) e `ignition_head = Linear(256, 1)`. `forward` usa solo `x[:, -1]`.
- `IgnitionLSTM(num_input_channels, temporal_context, hidden_dims=[64, 128], dropout=0.2)`. `forward` toma `x[:, :, :, H // 2, W // 2]` → `(B, T, C)`. Lleva `nn.LSTM(C, hidden_dims[0], batch_first=True)`, `Dropout(dropout)` y `nn.LSTM(hidden_dims[0], hidden_dims[1], batch_first=True)`. Después, `TemporalAttention(hidden_dims[-1])`, `feature_extractor` (`h → 512 → 256`, mismo patrón) e `ignition_head`.
- Los dos nuevos aplican la misma inicialización que `RobustFireIgnitionModel._initialize_weights` sobre sus `Conv2d` y `Linear`.
- `construir_modelo_ignicion` despacha por nombre.

- [ ] **Step 5: Ejecutar los tests nuevos y los de la ConvLSTM**

Run: `pytest tests/test_ablaciones_ignicion.py tests/test_cabeza_centrada.py tests/test_ignition_outputs.py tests/test_temporal_attention.py -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/models/ignition.py tests/test_ablaciones_ignicion.py
git commit -m "feat: la CNN y la LSTM de ignicion, como recortes de la ConvLSTM"
```

---

### Task 2: El entrenador de ignición elige arquitectura, semilla y paciencia

**Files:**
- Modify: `src/train.py`
- Test: `tests/test_entrenador.py` (actualizar `test_guardar_checkpoint_conserva_las_claves_exactas`), `tests/test_ablaciones_ignicion.py` (añadir)

**Interfaces:**
- Consumes: `construir_modelo_ignicion`, `ARQUITECTURAS_IGNICION` (Task 1).
- Produces:
  - `guardar_checkpoint(path, model, umbral, auprc, epoch, cuantiles)`: firma igual. Escribe además `"arquitectura": model.arquitectura` y toma `hidden_dims` de `model.hidden_dims`.
  - `cargar_checkpoint(path, device)`: firma igual. Construye con `construir_modelo_ignicion(ck.get("arquitectura", "convlstm"), …)`. Si `load_state_dict` falla, lanza `SystemExit` con la arquitectura declarada y el error de claves.
  - `parar_por_paciencia(auprcs: list[float], paciencia: int | None) -> bool`
  - `ruta_checkpoint(arquitectura: str, etiqueta: str, base: Path | None = None) -> Path`, que da `(base or MODELS_DIR) / f"ignition_{arquitectura}_v2{etiqueta}.pth"`. CLI `--modelos-dir RUTA`, por defecto `config.MODELS_DIR`, se pasa como `base` (Ruling R5: los checkpoints nuevos van al disco externo).
  - `ruta_metricas(arquitectura: str, etiqueta: str) -> Path`: para `convlstm` es `OUTPUTS_DIR / f"ignition_metrics_v2{etiqueta}.json"`; para las demás, `OUTPUTS_DIR / f"ignition_metrics_{arquitectura}{etiqueta}.json"`.
  - `reiniciar_rng_del_worker(worker_id, semilla: int = SEMILLA)`
  - CLI: `--arquitectura {convlstm,cnn,lstm}` (por defecto `convlstm`), `--semilla INT` (por defecto 42), `--paciencia INT` (por defecto ninguna).
  - El `_parcial.pth` guarda también `"arquitectura"`. `comprobar_parcial(parcial: dict, arquitectura: str) -> None` lanza `SystemExit` si no coincide (un parcial sin la clave es `convlstm`). `--finalizar-desde` la llama antes de cargar.
  - `--sobrescribir`: sin esta opción, `main()` lanza `SystemExit` si `save_path` ya existe. Así una corrida `convlstm` sin `--etiqueta` no pisa `models/ignition_convlstm_v2.pth`.

- [ ] **Step 1: Escribir los tests que fallan**

- En `test_guardar_checkpoint_conserva_las_claves_exactas`, `claves_esperadas` añade `"arquitectura"`. Es un cambio deliberado del contrato.
- En `tests/test_ablaciones_ignicion.py`:

```python
@pytest.mark.parametrize("arq", ARQUITECTURAS_IGNICION)
def test_cada_arquitectura_va_y_vuelve(tmp_path, arq):
    m = construir_modelo_ignicion(arq, C, 3, [8, 16])
    guardar_checkpoint(tmp_path / "c.pth", m, 0.4, 0.5, 1, {"q90": .6, "q99": .9})
    r, ck = cargar_checkpoint(tmp_path / "c.pth", torch.device("cpu"))
    assert ck["arquitectura"] == arq and type(r) is type(m)
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), r.state_dict().values()))

def test_un_checkpoint_sin_arquitectura_es_una_convlstm(tmp_path): ...
    # guardar una ConvLSTM, borrar la clave con torch.load/torch.save, recargar -> RobustFireIgnitionModel

def test_una_arquitectura_que_no_casa_con_los_pesos_falla_nombrandola(tmp_path):
    # guardar una CNN, poner ck["arquitectura"] = "lstm", recargar
    with pytest.raises(SystemExit, match="lstm"): ...

@pytest.mark.parametrize("auprcs,paciencia,esperado", [
    ([.72, .70, .69, .69], 3, True), ([.72, .70, .73, .71], 3, False),
    ([.72, .70], 3, False), ([.72, .70, .69, .69, .60], None, False)])
def test_parar_por_paciencia(auprcs, paciencia, esperado):
    assert parar_por_paciencia(auprcs, paciencia) is esperado

def test_misma_semilla_mismos_pesos_y_distinta_distintos():
    # sembrar(7); m1 = construir_modelo_ignicion("lstm", ...); sembrar(7); m2 = ...; sembrar(8); m3 = ...
    # pesos m1 == m2, m1 != m3

def test_un_parcial_de_otra_arquitectura_se_niega():
    with pytest.raises(SystemExit, match="cnn"):
        comprobar_parcial({"arquitectura": "cnn", "model_state_dict": {}}, "convlstm")
    comprobar_parcial({"model_state_dict": {}}, "convlstm")      # sin clave: convlstm, no lanza

def test_no_se_pisa_un_checkpoint_existente(tmp_path, monkeypatch):
    # monkeypatch de config.MODELS_DIR a tmp_path, crear ignition_convlstm_v2.pth vacio,
    # main() con argv ["--arquitectura", "convlstm"] -> SystemExit nombrando la ruta y --sobrescribir

def test_las_rutas_de_la_convlstm_no_cambian():
    assert ruta_checkpoint("convlstm", "").name == "ignition_convlstm_v2.pth"
    assert ruta_metricas("convlstm", "").name == "ignition_metrics_v2.json"
    assert ruta_metricas("lstm", "_s1").name == "ignition_metrics_lstm_s1.json"

@pytest.mark.skipif(not (config.MODELS_DIR / "ignition_convlstm_v2.pth").exists(), reason="sin checkpoint local")
def test_el_checkpoint_entregado_sigue_cargando():
    m, ck = cargar_checkpoint(config.MODELS_DIR / "ignition_convlstm_v2.pth", torch.device("cpu"))
    assert isinstance(m, RobustFireIgnitionModel)
```

- [ ] **Step 2: Ejecutar y ver que fallan**

Run: `pytest tests/test_ablaciones_ignicion.py tests/test_entrenador.py -v`
Expected: FAIL por `ImportError` (`parar_por_paciencia`, `ruta_checkpoint`, `ruta_metricas`) y por la clave `arquitectura` que falta.

- [ ] **Step 3: Implementar en `src/train.py`**

- `main()` construye el modelo con `construir_modelo_ignicion(args.arquitectura, c_real, T, [64, 128])`.
- Llama a `sembrar(args.semilla)` y pasa `worker_init_fn=functools.partial(reiniciar_rng_del_worker, semilla=args.semilla)`.
- `save_path` sale de `ruta_checkpoint`, y `finalizar` escribe en `ruta_metricas(model.arquitectura, etiqueta)`. Ni la firma de `finalizar` ni su llamada desde `--finalizar-desde` cambian.
- Después de guardar el parcial en cada época: `if parar_por_paciencia(historial["auprc"], args.paciencia): break`, con un print que diga cuántas épocas lleva sin mejorar.
- `parar_por_paciencia` da `True` cuando las `paciencia` últimas épocas no superan el máximo de las anteriores. Con `None`, o con menos de `paciencia + 1` épocas, da `False`.

- [ ] **Step 4: Ejecutar los tests**

Run: `pytest tests/test_ablaciones_ignicion.py tests/test_entrenador.py tests/test_train_setup.py tests/test_evaluacion_test.py -v`
Expected: PASS.

- [ ] **Step 5: Suite completa con el disco montado**

Run: `pytest -q 2>&1 | tail -3`
Expected: la N de la Task 1 más los tests nuevos, 1 xfailed, 0 failed.

- [ ] **Step 6: Commit**

```bash
git add src/train.py tests/test_entrenador.py tests/test_ablaciones_ignicion.py
git commit -m "feat: el entrenador de ignicion elige arquitectura, semilla y paciencia"
```

---

### Task 3: La caché de series centrales y el entrenamiento de la LSTM desde ella

**Files:**
- Create: `src/data/series_ignicion.py`, `scripts/extraer_series_ignicion.py`
- Modify: `src/train.py` (opción `--series`), `scripts/evaluate_ignition.py` (opción `--split`)
- Test: `tests/test_series_ignicion.py` (nuevo)

**Interfaces:**
- Consumes: `indices_existentes`, `cargar_stats` (src/train.py); `build_channel_stats_arrays`, `augment_patch`, `PrecomputedIgnitionDataset` (src/data/data_ignition_improved.py); `ESPERAS_REINTENTO` (scripts/baselines_ignicion.py, importado como hace la otra sesión).
- Produces:
  - `scripts/extraer_series_ignicion.py`: `extraer_split(split_dir: Path, fill: torch.Tensor, max_fraccion: float = 0.01) -> dict` con las claves `"x"` (N, T, C) float32, `"y"` (N,) float32, `"parche"` (N,) int64 e `"ilegibles"` list[int]. Si los ilegibles superan `max_fraccion` de los intentados, lanza `RuntimeError`. `main()` escribe `config.PROCESSED_DIR / "series_ignicion.npz"` (disco externo, Ruling R5; opcion `--salida` para cambiarlo) con `{split}_x`, `{split}_y` y `{split}_parche` para train, val y test, más `canales` (= `IGNITION_CHANNELS`).
  - `src/data/series_ignicion.py`: `class SeriesCentrales(Dataset)`, con `__init__(self, ruta_npz, split: str, stats: dict, augment: bool)`. `__getitem__` devuelve `(x, y)`, con `x` de forma `(T, C, 1, 1)` y normalizado, e `y` con la misma forma y dtype que da `PrecomputedIgnitionDataset`. Tiene un atributo `_rng` (para `reiniciar_rng_del_worker`) y `etiquetas() -> np.ndarray`.
  - `src/train.py`: `validar_series(arquitectura: str, ruta_npz: str | None) -> None`, que lanza `SystemExit` si hay caché con una arquitectura que no es `lstm`, o si los `canales` del npz no son `IGNITION_CHANNELS`. Con `--series`, train y val salen de `SeriesCentrales`, y `pos_weight` sale de `etiquetas()` del split de train completo, no de 2.000 lecturas.
  - `scripts/evaluate_ignition.py`: `--split {val,test}`, por defecto `test`.

- [ ] **Step 1: Escribir los tests que fallan**

Con parches sintéticos `{"x": (3, C, 64, 64), "y": …}` escritos en `tmp_path/"val"` con el formato de `patch_{n}.pt`, y estadísticas de `build_channel_stats_arrays` sobre un JSON sintético (como en `tests/test_train_setup.py`):

```python
def test_la_serie_es_el_centro_del_parche_ya_rellenado():
    # un NaN en x[1, 5, 32, 32]: la serie extraida lleva ahi fill[5], como PrecomputedIgnitionDataset

def test_sin_augmentar_la_caché_da_lo_mismo_que_el_dataset_de_parches():
    # SeriesCentrales(npz, "val", stats, augment=False)[i][0][..., 0, 0]
    #   == PrecomputedIgnitionDataset(..., stats=stats, augment=False)[i][0][..., 32, 32]   (torch.equal)
    # y las etiquetas con la misma forma y dtype

def test_un_ilegible_no_se_sustituye_por_un_vecino(monkeypatch):
    # torch.load falla siempre para patch_3: "parche" no contiene 3, "ilegibles" == [3], N = total - 1

def test_mas_del_uno_por_ciento_de_ilegibles_aborta(monkeypatch):
    with pytest.raises(RuntimeError, match="ilegibles"): ...

def test_la_augmentacion_gira_el_viento_igual_que_en_el_parche():
    # con el rng fijado, augment_patch sobre (T, C, 1, 1) transforma los pares sin/cos
    # igual que sobre el parche entero leido en su pixel transformado

def test_series_solo_con_la_lstm():
    with pytest.raises(SystemExit, match="lstm"):
        validar_series("cnn", str(npz))

def test_una_caché_de_otro_registro_de_canales_se_rechaza(tmp_path):
    # npz con canales = IGNITION_CHANNELS[:-1] -> SystemExit
```

- [ ] **Step 2: Ejecutar y ver que fallan**

Run: `pytest tests/test_series_ignicion.py -v`
Expected: FAIL por `ModuleNotFoundError: src.data.series_ignicion`.

- [ ] **Step 3: Implementar**

- La lectura de cada fichero se reintenta sobre **el mismo** fichero con `ESPERAS_REINTENTO`, como `_cargar` de `scripts/baselines_ignicion.py`.
- El relleno de NaN es `torch.where(torch.isnan(x), fill.view(1, -1, 1, 1), x)` sobre el parche entero, antes de cortar el centro. Así es idéntico al del dataset.
- `SeriesCentrales.__getitem__` hace, en este orden: tensor `(T, C, 1, 1)` crudo → `augment_patch` (con el mismo sorteo `flip_x`, `flip_y`, `k_rot` que `PrecomputedIgnitionDataset`) → `(x - mean) / std`.
- En `evaluate_ignition.py`, `--split` sustituye a `"test"` en `test_dir`. El fichero de salida sigue saliendo de `--out`.

- [ ] **Step 4: Ejecutar los tests**

Run: `pytest tests/test_series_ignicion.py tests/test_ablaciones_ignicion.py tests/test_train_setup.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/data/series_ignicion.py scripts/extraer_series_ignicion.py src/train.py scripts/evaluate_ignition.py tests/test_series_ignicion.py
git commit -m "feat: la LSTM de ignicion entrena desde una cache del pixel central"
```

---

### Task 4: Los rasgos del frente, por nombre de canal

**Files:**
- Modify: `src/features.py` (añadir `SPREAD_FEATURES_V1`), `src/models/spread_baselines.py`, `scripts/baselines_spread.py`
- Test: `tests/test_spread_baselines.py` (añadir)

**Interfaces:**
- Produces:
  - `SPREAD_FEATURES_V1: list[str]`: las 23 de `ece38f7:src/features.py`, en su orden (`git show ece38f7:src/features.py`, líneas 169-194).
  - `RASGOS_FRENTE = ("distancia", "alineacion_viento", "vecinos_3x3", "vecinos_5x5", "vecinos_7x7")`
  - `rasgos_por_pixel(x: np.ndarray, fuego: np.ndarray, canales: list[str]) -> np.ndarray`: devuelve `(H, W, 10)` float32, con las columnas en el orden del `rasgos` actual. Busca `slope_mean`, `CLC_current_forest_proportion`, `CLC_current_scrub_proportion`, `wind_speed_max`, `wind_u`, `wind_v`, `FWI` y `NDVI` **por nombre**. Lanza `ValueError` si falta alguno o si `not fuego.any()`.
  - `scripts/baselines_spread.py`: `rasgos`, `rasgos_ricos`, `N_NOFUEGO` y `nombres_ricos` leen la lista de canales de cada muestra (`d["canales"]`). Desaparecen los índices fijos de la línea 52.

- [ ] **Step 1: Escribir los tests que fallan**

```python
def _rasgos_antiguos(x, fuego):
    # copia literal de scripts/baselines_spread.py:rasgos en ef3cb09, con
    # SLOPE, CLC_FOREST, CLC_SCRUB, WS_MAX, WIND_U, WIND_V, FWI, NDVI = 1, 5, 6, 14, 15, 16, 18, 19

def test_con_la_lista_v1_da_exactamente_lo_mismo_que_antes():
    canales = list(SPREAD_FEATURES_V1) + ["fire_state"]
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 24, 32, 32)).astype(np.float32); fuego = np.zeros((32, 32), bool); fuego[10:13, 14:16] = True
    np.testing.assert_array_equal(rasgos_por_pixel(x, fuego, canales), _rasgos_antiguos(x, fuego))

def test_con_la_lista_v2_lee_el_viento_de_verdad():
    canales = list(SPREAD_FEATURES) + ["fire_state"]
    # x a ceros salvo wind_u = 1 en el ultimo instante; la columna 1 (alineacion) no es toda cero
    # y no depende del valor de dist_to_waterways_mean (que es lo que leia WIND_U = 15)

def test_sin_fuego_en_t0_falla_en_vez_de_inventar_distancias():
    with pytest.raises(ValueError, match="fuego"): rasgos_por_pixel(x, np.zeros((32, 32), bool), canales)

def test_un_canal_que_falta_se_nombra():
    with pytest.raises(ValueError, match="wind_u"): rasgos_por_pixel(x, fuego, [c for c in canales if c != "wind_u"])

def test_la_lista_v1_tiene_las_23_del_modelo_entregado():
    assert len(SPREAD_FEATURES_V1) == 23 and SPREAD_FEATURES_V1[2:5] == ["aspect_4", "aspect_5", "aspect_6"]
```

- [ ] **Step 2: Ejecutar y ver que fallan**

Run: `pytest tests/test_spread_baselines.py -v`
Expected: FAIL por `ImportError` (`rasgos_por_pixel`, `SPREAD_FEATURES_V1`).

- [ ] **Step 3: Implementar**

`rasgos_por_pixel` mueve el cuerpo de `rasgos` a `src/` cambiando los índices por `canales.index(nombre)`. `scripts/baselines_spread.py` pasa los canales de cada muestra a esa función y a `rasgos_ricos`, y `N_NOFUEGO` se calcula como `len(canales) - 1`.

- [ ] **Step 4: Ejecutar los tests y el chequeo de duplicados**

Run: `pytest tests/test_spread_baselines.py tests/test_no_duplicate_feature_lists.py tests/test_features.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/features.py src/models/spread_baselines.py scripts/baselines_spread.py tests/test_spread_baselines.py
git commit -m "fix: los rasgos del frente buscan los canales por nombre, no por indice"
```

---

### Task 5: Las condiciones del v1, reproducibles desde HEAD

**Files:**
- Modify: `scripts/train_spread.py`
- Test: `tests/test_condiciones_v1.py` (nuevo)

**Interfaces:**
- Consumes: `SPREAD_FEATURES_V1` (Task 4).
- Produces (en `scripts/train_spread.py`). `CANALES`, `IDX_U`, `IDX_V` e `IDX_ASPECTO_0` de módulo **se mantienen** (v2), porque los importa `tests/test_diedrico.py`.
  - `CANALES_V1 = list(SPREAD_FEATURES_V1) + ["fire_state"]`
  - `canales_de(rasgos: str) -> list[str]`, para `"v1"` y `"v2"`.
  - `ESPEJO_V1 = 8`, y `AUGMENTACIONES["espejo_v1"] = (0, ESPEJO_V1)`.
  - `espejo_v1(x: Tensor, y: Tensor, m: Tensor, canales: list[str]) -> tuple[Tensor, Tensor, Tensor]`
  - `validar_combinacion(rasgos: str, augmentacion: str) -> None`: `v1` admite `ninguna` y `espejo_v1`; `v2` admite `ninguna`, `espejo` y `diedrico`. Cualquier otra combinación lanza `SystemExit`.
  - `MuestrasSpread(directorio, media, desv, transformaciones=(0,), canales=CANALES)`: compara `d["canales"]` con `canales`, y despacha `t == ESPEJO_V1` a `espejo_v1`.
  - `tensores_de_normalizacion(stats, rasgos=SPREAD_FEATURES)`
  - CLI: `--rasgos {v1,v2}`, por defecto `v2`, y `espejo_v1` entre las opciones de `--augmentacion`.

- [ ] **Step 1: Escribir los tests que fallan**

```python
def _getitem_ece38f7(x, y, m):
    # copia literal de las lineas 61-71 de `git show ece38f7:scripts/train_spread.py`
    # (flip en x, wind_u negado, aspect_4 <-> aspect_6), con CANALES_V1

def test_espejo_v1_reproduce_bit_a_bit_el_del_modelo_entregado():
    x = torch.randn(3, 24, 32, 32); y = (torch.rand(1, 32, 32) > .9).float(); m = torch.ones(1, 32, 32)
    for a, b in zip(espejo_v1(x, y, m, CANALES_V1), _getitem_ece38f7(x, y, m)):
        assert torch.equal(a, b)

@pytest.mark.parametrize("rasgos,aug", [("v1", "espejo"), ("v1", "diedrico"), ("v2", "espejo_v1")])
def test_las_combinaciones_que_no_existen_se_rechazan(rasgos, aug):
    with pytest.raises(SystemExit, match=aug): validar_combinacion(rasgos, aug)

def test_muestras_v1_rechaza_parches_v2(tmp_path):
    # un fuego_0.pt con canales = CANALES (v2) leido con canales=CANALES_V1 -> RuntimeError

def test_la_normalizacion_v1_tiene_24_canales():
    # stats sintetico con las 29; tensores_de_normalizacion(stats, SPREAD_FEATURES_V1)[0].shape == (1, 24, 1, 1)

@pytest.mark.datacube
def test_los_parches_v1_del_disco_traen_la_lista_v1():
    # el primer fuego_*.pt de PROCESSED_DIR/patches/spread_effis/train: d["canales"] == CANALES_V1
```

- [ ] **Step 2: Ejecutar y ver que fallan**

Run: `pytest tests/test_condiciones_v1.py -v`
Expected: FAIL por `ImportError` (`espejo_v1`, `CANALES_V1`, `validar_combinacion`).

- [ ] **Step 3: Implementar en `scripts/train_spread.py`**

`main()` llama a `validar_combinacion(args.rasgos, args.augmentacion)` antes de cargar nada, y pasa `canales=canales_de(args.rasgos)` a los dos `MuestrasSpread` y `rasgos=canales[:-1]` a `tensores_de_normalizacion`. El checkpoint guarda `canales=canales_de(args.rasgos)`. El comentario de `espejo_v1` dice que la permutación es errónea a sabiendas y remite a la spec, §2.1.

- [ ] **Step 4: Ejecutar los tests de propagación**

Run: `pytest tests/test_condiciones_v1.py tests/test_diedrico.py tests/test_contrato_tta.py tests/test_swa_y_umbral.py tests/test_spread_outputs.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/train_spread.py tests/test_condiciones_v1.py
git commit -m "feat: las condiciones del modelo de propagacion entregado vuelven a HEAD"
```

---

### Task 6: Modelos de propagación: `SpreadCNN`, `SpreadLSTM` y la fábrica

**Files:**
- Modify: `src/models/prop.py`
- Test: `tests/test_ablaciones_propagacion.py` (nuevo)

**Interfaces:**
- Produces:
  - `ARQUITECTURAS_PROPAGACION = ("convlstm", "cnn", "lstm")`
  - `construir_modelo_propagacion(arquitectura: str, input_channels: int, hidden_dims: list[int], dropout: float = 0.15, n_rasgos: int = 5) -> nn.Module`. Con `convlstm` construye `RobustFireSpreadModel(input_channels, hidden_dims, dropout)`, igual que ahora.
  - `CodificadorConvMultiescala(input_channels, hidden_dims, dropout)`: `forward(x: (B, T, C, H, W))` devuelve `[[h_0, …, h_k]]`, una sola lista de escalas, que es el formato de `MultiScaleFireConvLSTM`.
  - `SpreadCNN(RobustFireSpreadModel)`: igual que el padre, pero con `self.multiscale_lstm = CodificadorConvMultiescala(...)`. `forward` heredado sin cambios.
  - `SpreadLSTM(input_channels: int, hidden_dims=[32, 64], dropout=0.15, n_rasgos=5)`: `forward(x: (B, T, input_channels + n_rasgos, H, W))` devuelve `{"spread_probability": (B, 1, H, W)}`.
  - Los tres tienen el atributo `arquitectura`.

- [ ] **Step 1: Escribir los tests que fallan**

```python
def test_los_tres_dan_un_mapa_de_logits():
    x = torch.randn(2, 3, 24, 32, 32)
    for arq in ARQUITECTURAS_PROPAGACION:
        m = construir_modelo_propagacion(arq, 24, [8, 16]).eval()
        entrada = torch.cat([x, torch.randn(2, 3, 5, 32, 32)], 2) if arq == "lstm" else x
        assert m(entrada)["spread_probability"].shape == (2, 1, 32, 32)

def test_la_cnn_no_ve_los_dias_anteriores(): ...   # como en ignicion, cambiando x[:, :-1]

def test_la_cnn_comparte_todo_salvo_el_codificador_con_la_convlstm():
    a = set(construir_modelo_propagacion("convlstm", 24, [8, 16]).state_dict())
    b = set(construir_modelo_propagacion("cnn", 24, [8, 16]).state_dict())
    assert {k for k in a if not k.startswith("multiscale_lstm.")} == {k for k in b if not k.startswith("multiscale_lstm.")}

def test_la_lstm_es_estrictamente_por_pixel():
    m = construir_modelo_propagacion("lstm", 24, [8, 16]).eval()
    x = torch.randn(1, 3, 29, 32, 32); x2 = x.clone(); x2[0, :, :24, 5, 7] += 1.0
    d = (m(x)["spread_probability"] - m(x2)["spread_probability"]).abs()[0, 0]
    assert d[5, 7] > 0 and d.sum() == d[5, 7]

def test_la_lstm_lee_los_rasgos_del_ultimo_instante():
    # cambiar x[:, :-1, 24:] no cambia la salida; cambiar x[:, -1, 24:] si
```

- [ ] **Step 2: Ejecutar y ver que fallan**

Run: `pytest tests/test_ablaciones_propagacion.py -v`
Expected: FAIL por `ImportError`.

- [ ] **Step 3: Implementar en `src/models/prop.py`**

- Cada escala de `CodificadorConvMultiescala` hace `h = ReLU(Dropout2d(GroupNorm(4, h)(Conv2d(c_in, h, 3, padding=1, bias=False)(x))) + proy(x))`. `proy` es una `Conv2d 1×1` sin sesgo, o la identidad si `c_in == h`, como en `EnhancedConvLSTMCell`. Hay un `MaxPool2d(2)` antes de cada escala salvo la primera. Solo se usa `x[:, -1]`.
- `SpreadCNN.__init__` llama a `super().__init__`, sustituye el codificador y vuelve a llamar a `self._initialize_weights()`.
- `SpreadLSTM` reordena a `(B·H·W, T, C)`, pasa por `nn.LSTM(C, hidden_dims[0]) → Dropout → nn.LSTM(hidden_dims[0], hidden_dims[1])` y toma la última salida. La concatena con `x[:, -1, C:]` reordenado a `(B·H·W, n_rasgos)`, y aplica `Linear(hidden_dims[-1] + n_rasgos, hidden_dims[0]) → ReLU → Dropout → Linear(hidden_dims[0], 1)`. Después vuelve a la forma `(B, 1, H, W)`. Con `[32, 64]` son los anchos de la spec.

- [ ] **Step 4: Ejecutar los tests**

Run: `pytest tests/test_ablaciones_propagacion.py tests/test_spread_outputs.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/models/prop.py tests/test_ablaciones_propagacion.py
git commit -m "feat: la CNN y la LSTM de propagacion, como recortes de la ConvLSTM"
```

---

### Task 7: Entrenar y evaluar propagación por arquitectura

**Files:**
- Modify: `scripts/train_spread.py`, `scripts/evaluate_spread.py`, `src/models/spread_checkpoint.py`
- Test: `tests/test_ablaciones_propagacion.py` (añadir), `tests/test_spread_checkpoint.py` y `tests/test_contrato_tta.py` (añaden `arquitectura="convlstm"` a sus checkpoints de prueba)

**Interfaces:**
- Consumes: `construir_modelo_propagacion` (Task 6), `rasgos_por_pixel`, `RASGOS_FRENTE` (Task 4), `canales_de`, `MuestrasSpread` (Task 5).
- Produces:
  - `OBLIGATORIAS_AL_GUARDAR` añade `"arquitectura"`. `OBLIGATORIAS` (al cargar) no cambia.
  - `MuestrasSpread(..., rasgos_frente: tuple[Tensor, Tensor] | None = None)`: el nombre no es `rasgos` para no confundirlo con `--rasgos v1/v2`. Si recibe `(media5, desv5)`, calcula `rasgos_por_pixel(x_crudo_ya_transformado, fuego=x[-1, i_fire] > 0, canales)[..., :5]`, lo normaliza y lo añade como 5 canales repetidos en los T instantes, **después** de normalizar los 24.
  - `estadisticas_rasgos(items, canales) -> tuple[Tensor, Tensor]`: media y desviación de los 5 rasgos sobre todas las celdas de las muestras de train sin transformar.
  - CLI de `train_spread.py`: `--arquitectura {convlstm,cnn,lstm}`, por defecto `convlstm`, y `--sobrescribir`. Sin `--sobrescribir`, `main()` lanza `SystemExit` si `--salida` ya existe; el valor por defecto de `--salida` es el checkpoint entregado, `models/spread_effis_v1.pth`. El checkpoint guarda `arquitectura` y, solo para la LSTM, `rasgos_frente=list(RASGOS_FRENTE)`, `rasgos_media` y `rasgos_desv` (listas de float).
  - `evaluate_spread.py` construye con `construir_modelo_propagacion(ck.get("arquitectura", "convlstm"), …)`, carga las muestras con `canales=ck["canales"]` y, si hay `rasgos_media`, también con los rasgos. Normaliza con `rasgos=ck["canales"][:-1]`.

- [ ] **Step 1: Escribir los tests que fallan**

```python
def test_los_rasgos_se_calculan_despues_del_espejo(tmp_path):
    # MuestrasSpread v1 con transformaciones=(0, ESPEJO_V1) y rasgos_frente=(zeros(5), ones(5)):
    # los 5 ultimos canales de la vista espejo == rasgos_por_pixel(espejo_v1(x_crudo)...)[..., :5]

def test_la_muestra_con_rasgos_trae_29_canales(): ...   # (3, 29, 32, 32)

def test_guardar_sin_arquitectura_falla(tmp_path):
    with pytest.raises(ValueError, match="arquitectura"): guardar_checkpoint(tmp_path / "c.pth", **sin_arquitectura)

def test_un_checkpoint_lstm_sin_estadisticas_de_rasgos_no_se_evalua(): ...  # SystemExit nombrando rasgos_media

def test_el_entrenador_no_pisa_una_salida_existente(tmp_path, monkeypatch):
    # crear tmp_path/"c.pth"; main() con argv ["--salida", str(tmp_path/"c.pth"), ...] -> SystemExit nombrando --sobrescribir
    # antes de cargar ningun dato

@pytest.mark.skipif(not Path("models/spread_effis_v1.pth").exists(), reason="sin checkpoint local")
def test_el_checkpoint_entregado_sigue_construyendose():
    # construir_modelo_propagacion(ck.get("arquitectura", "convlstm"), ...).load_state_dict(ck["model_state_dict"])  # strict
```

- [ ] **Step 2: Ejecutar y ver que fallan**

Run: `pytest tests/test_ablaciones_propagacion.py tests/test_spread_checkpoint.py tests/test_contrato_tta.py -v`
Expected: FAIL (`estadisticas_rasgos` no existe y la arquitectura todavía no es obligatoria).

- [ ] **Step 3: Implementar**

- En `train_spread.py`, el modelo sale de la fábrica con `input_channels=len(canales)`. Con `--arquitectura lstm`, el script calcula `estadisticas_rasgos` sobre `tr.items` antes de construir los datasets y se las pasa a los dos.
- `evaluar` y `umbral_por_f1` no cambian.

- [ ] **Step 4: Ejecutar los tests**

Run: `pytest tests/test_ablaciones_propagacion.py tests/test_spread_checkpoint.py tests/test_contrato_tta.py tests/test_condiciones_v1.py -v`
Expected: PASS.

- [ ] **Step 5: Suite completa con el disco montado**

Run: `pytest -q 2>&1 | tail -3`
Expected: 0 failed, 1 xfailed.

- [ ] **Step 6: Commit**

```bash
git add scripts/train_spread.py scripts/evaluate_spread.py src/models/spread_checkpoint.py tests/test_ablaciones_propagacion.py tests/test_spread_checkpoint.py tests/test_contrato_tta.py
git commit -m "feat: propagacion entrena y evalua por arquitectura"
```

---

### Task 8: El resumen entre semillas

**Files:**
- Modify: `src/metrics.py`
- Create: `scripts/resumen_ablaciones.py`
- Test: `tests/test_metrics.py` (añadir)

**Interfaces:**
- Produces:
  - `resumen_semillas(valores: list[float]) -> dict`, que devuelve `{"media", "sigma", "n", "valores"}`. `sigma` es la desviación muestral (`ddof=1`); con un solo valor es `None`.
  - `scripts/resumen_ablaciones.py --tarea {ignicion,propagacion}` escribe `outputs/ablaciones_{tarea}.json`, con `{arquitectura: {metrica: resumen_semillas(...)}}`, para las métricas `auprc`, `auroc` (solo ignición), `precision`, `recall`, `f1` y `fpr` o `iou` según la tarea, en test. También escribe `auprc_val`.
  - Lee los ficheros de las Tasks 9–12: `outputs/test_results_{arq}{etiqueta}.json` y `outputs/ignition_metrics_*.json` (clave `auprc`) en ignición; `outputs/resultados_spread_{arq}_s{semilla}.json` y la clave `auprc_val` de `{modelos_dir}/spread_{arq}_v1_s{semilla}.pth` en propagación, con `--modelos-dir` por defecto `config.PROCESSED_DIR / "modelos_ablaciones"` (Ruling R5). La ConvLSTM de propagación con semilla 42 es la entregada, sin reentrenar: test de `outputs/resultados_spread_v2.json` y validación de `models/spread_effis_v1.pth`. El checkpoint de la puerta (`*_puerta.pth`) **no** entra en el resumen.

- [ ] **Step 1: Test que falla**

```python
def test_la_sigma_es_la_publicada():
    r = resumen_semillas([0.5707, 0.5857, 0.6017, 0.5951])
    assert r["media"] == pytest.approx(0.5883, abs=1e-4) and r["sigma"] == pytest.approx(0.01346, abs=1e-4) and r["n"] == 4

def test_una_semilla_no_tiene_sigma():
    assert resumen_semillas([0.7438])["sigma"] is None
```

- [ ] **Step 2: Ejecutar y ver que falla**

Run: `pytest tests/test_metrics.py -v -k semilla`
Expected: FAIL por `ImportError`.

- [ ] **Step 3: Implementar `resumen_semillas` y el script**

- [ ] **Step 4: Ejecutar los tests**

Run: `pytest tests/test_metrics.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/metrics.py scripts/resumen_ablaciones.py tests/test_metrics.py
git commit -m "feat: el resumen de las ablaciones, media y sigma entre semillas"
```

---

### Task 9: [disco] Puerta: reproducir la ConvLSTM v1 desde HEAD

> **Ruling R5 (2026-10-21):** el disco interno se llenó. Los checkpoints nuevos y la caché van al disco externo. Antes de los comandos de las Tasks 9–12: `M="/Volumes/Erick /fireeye/data/modelos_ablaciones"; mkdir -p "$M"`. Los JSON pequeños (`outputs/*.json`) siguen en el repo.

Sin código nuevo. **Si la puerta falla, se para el plan entero y se informa al usuario.**

- [ ] **Step 1: Avisar a las sesiones peer** (Global Constraints) y comprobar que el disco está montado:

Run: `ls "/Volumes/Erick /fireeye/data/patches/spread_effis/train" | wc -l`
Expected: `2141`

- [ ] **Step 2: Entrenar**

Run: `python scripts/train_spread.py --arquitectura convlstm --rasgos v1 --augmentacion espejo_v1 --hidden 32 64 --epocas 40 --paciencia 8 --semilla 42 --salida "$M/spread_convlstm_v1_s42_puerta.pth" --historial outputs/historial_spread_puerta_s42.json`
Expected: termina con `🏁 mejor epoca … | AUPRC val X`.

- [ ] **Step 3: Comprobar la puerta**

Expected: `|X − 0,5707| < 0,01346`.
- Si **pasa**: se apunta X en el informe y se sigue.
- Si **no pasa**: se para. La primera sospecha es `spread_stats.json`, que se regeneró para la v2 (spec §2.1); se informa al usuario con X y el historial antes de tocar nada.

- [ ] **Step 4: Commit**

```bash
git add outputs/historial_spread_puerta_s42.json
git commit -m "feat: la ConvLSTM v1 se reproduce desde HEAD (puerta de las ablaciones)"
```

---

### Task 10: [disco] Propagación: 11 corridas y su evaluación

Depende de que la Task 9 haya pasado. Son unas 4 h.

- [ ] **Step 1: Entrenar**

Para cada `(arq, s)` en `convlstm × {1,2,3}`, `cnn × {42,1,2,3}` y `lstm × {42,1,2,3}`:

Run: `python scripts/train_spread.py --arquitectura $arq --rasgos v1 --augmentacion espejo_v1 --hidden 32 64 --epocas 40 --paciencia 8 --semilla $s --salida "$M/spread_${arq}_v1_s$s.pth" --historial outputs/historial_spread_${arq}_s$s.json`
Expected: cada corrida termina con `💾` y su sha256. Si alguna muere porque se cae el disco, se repite esa corrida; las demás no se tocan.

- [ ] **Step 2: Evaluar en test**

Para cada checkpoint del Step 1:

Run: `python scripts/evaluate_spread.py --checkpoint "$M/spread_${arq}_v1_s$s.pth" --out outputs/resultados_spread_${arq}_s$s.json`
Expected: un JSON con `auprc`, `precision`, `recall`, `f1` e `iou`, y `tta: false`.

- [ ] **Step 3: Resumen**

Run: `python scripts/resumen_ablaciones.py --tarea propagacion`
Expected: `outputs/ablaciones_propagacion.json` con `n = 4` para cada arquitectura.

- [ ] **Step 4: Commit**

```bash
git add outputs/historial_spread_*_s*.json outputs/resultados_spread_*_s*.json outputs/ablaciones_propagacion.json
git commit -m "feat: CNN, LSTM y ConvLSTM de propagacion, cuatro semillas cada una"
```

---

### Task 11: [disco] Ignición: caché, LSTM con tres semillas y su evaluación

- [ ] **Step 1: Avisar a las sesiones peer y extraer la caché** (~1,9 h)

Run: `python scripts/extraer_series_ignicion.py`
Expected: un recuento por split con 0 ilegibles, o menos del 1 % y anotados. Se crea `/Volumes/Erick /fireeye/data/series_ignicion.npz`, de ~58 MB.

- [ ] **Step 2: Entrenar con las semillas 42, 1 y 2**

Run: `python -m src.train --arquitectura lstm --series "/Volumes/Erick /fireeye/data/series_ignicion.npz" --modelos-dir "$M" --epochs 15 --paciencia 3 --semilla $s --etiqueta _s$s`
Expected: `$M/ignition_lstm_v2_s$s.pth` y `outputs/ignition_metrics_lstm_s$s.json`.

- [ ] **Step 3: Comprobar la caché contra los parches**

Run: `python scripts/evaluate_ignition.py --model_path "$M/ignition_lstm_v2_s42.pth" --split val --out outputs/val_results_lstm_s42.json`
Expected: su `auprc` coincide con el `auprc` guardado en el checkpoint, con `|Δ| < 1e-6`. Si no coincide, la caché tiene un defecto: se para y se informa.

- [ ] **Step 4: Evaluar en test las tres semillas**

Run: `python scripts/evaluate_ignition.py --model_path "$M/ignition_lstm_v2_s$s.pth" --out outputs/test_results_lstm_s$s.json`
Expected: `n: 13059`, `positivos: 4353`.

- [ ] **Step 5: Commit**

```bash
git add outputs/ignition_metrics_lstm_s*.json outputs/test_results_lstm_s*.json outputs/val_results_lstm_s42.json
git commit -m "feat: la LSTM de ignicion, tres semillas sobre el pixel central"
```

---

### Task 12: [disco] Ignición: la CNN

Son 7–10 h. Conviene lanzarla cuando nadie más use el disco.

- [ ] **Step 1: Avisar a las sesiones peer y entrenar**

Run: `python -m src.train --arquitectura cnn --modelos-dir "$M" --epochs 15 --paciencia 3 --semilla 42`
Expected: `$M/ignition_cnn_v2.pth` y `outputs/ignition_metrics_cnn.json`. Si el disco se cae, se cierra con `python -m src.train --arquitectura cnn --modelos-dir "$M" --finalizar-desde "$M/ignition_cnn_v2_parcial.pth"` y en el JSON queda `"interrumpida": true`.

- [ ] **Step 2: Evaluar en test**

Run: `python scripts/evaluate_ignition.py --model_path "$M/ignition_cnn_v2.pth" --out outputs/test_results_cnn.json`
Expected: `n: 13059`.

- [ ] **Step 3: Resumen**

Run: `python scripts/resumen_ablaciones.py --tarea ignicion`
Expected: `outputs/ablaciones_ignicion.json` con la CNN (`n = 1`) y la LSTM (`n = 3`).

- [ ] **Step 4: Commit**

```bash
git add outputs/ignition_metrics_cnn.json outputs/test_results_cnn.json outputs/ablaciones_ignicion.json
git commit -m "feat: la CNN de ignicion, el ultimo dia del parche sin recurrencia"
```

---

### Task 13: La figura de ignición y el informe

**Files:**
- Modify: `scripts/figuras/a2_auprc_ignicion.py`
- Create: `docs/resultados_ablaciones.md`

- [ ] **Step 1: Añadir la CNN y la LSTM a `MODELOS`**

Cada entrada lleva su fuente: `test_results_cnn.json`, y la media de `ablaciones_ignicion.json` para la LSTM. Se insertan en el orden de AUPRC creciente que la propia figura comprueba al dibujar.

Run: `python scripts/figuras/a2_auprc_ignicion.py`
Expected: regenera `docs/memoria/figuras/a2_auprc_ignicion.pdf` sin el error «MODELOS ya no esta ordenado».

- [ ] **Step 2: Escribir `docs/resultados_ablaciones.md`**

Siguiendo el patrón de `docs/resultados_spread_v2.md`, debe incluir:
- Las dos tablas (ignición con los nueve modelos; propagación con las tres arquitecturas en media ± σ y las líneas base).
- El resultado de la puerta y la comprobación de la caché.
- La lectura del 2×2.
- Las tres limitaciones de la spec, §3.
- El texto LaTeX propuesto para `resultados.tex` y `desarrollo.tex`, listo para pegar.

- [ ] **Step 3: Commit**

```bash
git add scripts/figuras/a2_auprc_ignicion.py docs/memoria/figuras/a2_auprc_ignicion.pdf docs/resultados_ablaciones.md
git commit -m "docs: el informe de las ablaciones y la figura de ignicion con nueve modelos"
```

---

### Task 14: La memoria (sincronizado)

- [ ] **Step 1: Sincronizar**

Hacer `ListAgents`. Si la sesión que edita `resultados.tex`/`desarrollo.tex` está viva, enviarle `docs/resultados_ablaciones.md` y acordar quién aplica el cambio. Si no está, preguntar al usuario antes de editar.

- [ ] **Step 2: Aplicar el texto del informe**

- Filas en `tab:ignicion_lb` y `tab:confusion`, la tabla de propagación, el párrafo del 2×2 y las limitaciones en `resultados.tex`.
- Las dos arquitecturas en `desarrollo.tex`.

- [ ] **Step 3: Compilar la memoria** (o pedir al usuario que compile en Overleaf, si no hay toolchain local) y comprobar que no queda ninguna referencia `??`.

- [ ] **Step 4: Commit**

```bash
git add docs/memoria/resultados.tex docs/memoria/desarrollo.tex
git commit -m "docs: la CNN y la LSTM entran en la memoria, el objetivo se cumple"
```
