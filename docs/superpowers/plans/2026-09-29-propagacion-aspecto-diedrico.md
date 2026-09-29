# Orientación completa y augmentación diédrica en propagación — plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Dar al modelo de propagación las nueve variables de orientación del terreno en
lugar de tres, y usar esa simetría completa para entrenar con el grupo diédrico entero (8
transformaciones exactas) más SWA, buscando superar AUPRC 0,57068 en validación.

**Architecture:** `SPREAD_FEATURES` pasa de 23 a 29 variables añadiendo `aspect_1,2,3,7,8`
y `aspect_NODATA` (las nueve ya están en `IberFire.nc`; no hay reingesta). Un módulo nuevo
`src/data/aspecto.py` concentra la geometría: derivar el rumbo del terreno, y las
permutaciones de los ocho sectores bajo rotación y espejo. El `Dataset` del entrenador
sustituye su espejo único por las 8 transformaciones, y la selección de época pasa de
argmax a SWA.

**Tech Stack:** Python 3, PyTorch 2.8 (solo MPS), xarray, NumPy, pytest 9.1.

**Spec:** [`docs/superpowers/specs/2026-09-29-propagacion-aspecto-diedrico-design.md`](../specs/2026-09-29-propagacion-aspecto-diedrico-design.md)

## Global Constraints

- `DATACUBE_PATH` e `IBERFIRE_PROCESSED_DIR` por entorno, **nunca rutas absolutas ni
  relativas fijas**.
- **Sólo MPS.** Nada de CUDA ni `torch.cuda.amp`.
- Split temporal: train ≤2020, val 2021-2022, test 2023-2024.
- **Prohibido `try/except` que devuelva un valor por defecto plausible.** Un fallo debe
  fallar.
- Todas las decisiones se toman en **validación**. Test se mide **una sola vez**, en la
  Task 7, con el umbral ya congelado.
- El checkpoint v1 (`models/spread_effis_v1.pth`) y los parches v1
  (`patches/spread_effis/`) **no se tocan ni se borran**.
- **Fuera de alcance:** `src/api/inference.py` y `src/api/legacy_spread_config.py`. No se
  modifican ni se commitean; `inference.py` tiene cambios sin commitear que se dejan tal
  cual.
- Intérprete: `.venv/bin/python`. Tests: `.venv/bin/python -m pytest`.

## Review Focus

Cinco modos de fallo que la spec implica y que, sin un test que los fije, muerden:

1. **La permutación girada entrena física falsa en silencio.** No hay excepción, no hay
   NaN: el modelo converge y aprende que el fuego sube por la ladera equivocada. El único
   síntoma sería "no ha subido", indistinguible de que el prior no sirviera. → Task 2,
   puerta empírica contra el gradiente del terreno.
2. **El vector del viento rotado con el signo cambiado.** Mismo fallo silencioso que (1) y
   por la misma vía: `(wind_u, wind_v)` tiene que girar como vector, no como dos escalares
   independientes. → Task 4, test de rotación de vector.
3. **Entrenar con los parches v1 (24 canales) contra un modelo de 30.** Los directorios se
   parecen (`spread_effis` vs `spread_effis_v2`) y un `--datos` mal puesto es un martes
   cualquiera. Tiene que **fallar ruidosamente**, no recortar ni difundir. → Task 3, test
   de que el `Dataset` comprueba la lista de canales del `.pt` contra la esperada.
4. **SWA sin `update_bn` mide peor de lo que es.** El decoder lleva `BatchNorm2d`;
   promediar pesos deja sus estadísticas desfasadas, y el modelo promediado parecería peor
   que el argmax, llevando a descartar SWA por un error de implementación. → Task 5.
5. **Huecos en los canales nuevos rellenados con 0,0 crudo.** `relleno_por_canal` rellena
   con 0.0 en unidades crudas salvo los `nan_neutral`. Para una fracción de orientación,
   0,0 significa "esta celda no mira a ninguna parte", que es exactamente lo que
   `aspect_NODATA` ya codifica — pero si NODATA también viene NaN, la celda queda mintiendo
   en las nueve. → Task 3, test sobre las muestras generadas.

---

### Task 1: Registrar las seis variables de orientación

**Files:**
- Modify: `src/features.py:79-81` (registro) y `src/features.py:169-193` (`SPREAD_FEATURES`)
- Test: `tests/test_features.py:66-70`

**Interfaces:**
- Consumes: nada.
- Produces: `F.SPREAD_FEATURES` con 29 entradas y los ocho sectores contiguos en orden de
  brújula; `F.N_SPREAD_CHANNELS == 29`.

- [ ] **Step 1: Escribir el test que falla**

En `tests/test_features.py`, sustituye `test_channel_counts_are_pinned` y añade el nuevo:

```python
def test_channel_counts_are_pinned():
    """Cambiar estos numeros obliga a reentrenar: que no pase por accidente."""
    assert F.N_IGNITION_CHANNELS == 37
    assert F.N_SPREAD_CHANNELS == 29


def test_spread_trae_los_ocho_sectores_contiguos_y_en_orden():
    """La permutacion diedrica es un desplazamiento ciclico sobre este bloque:
    si los sectores no van seguidos y en orden de brujula, la permutacion
    mezcla canales que no se corresponden y nadie se entera."""
    esperado = [f"aspect_{i}" for i in range(1, 9)]
    i = F.SPREAD_FEATURES.index("aspect_1")
    assert F.SPREAD_FEATURES[i:i + 8] == esperado
    assert "aspect_NODATA" in F.SPREAD_FEATURES
    assert "aspect_NODATA" not in F.SPREAD_FEATURES[i:i + 8]
```

- [ ] **Step 2: Ejecutar y ver que falla**

Run: `.venv/bin/python -m pytest tests/test_features.py -k "pinned or sectores" -v`
Expected: FAIL — `assert 23 == 29` y `ValueError: 'aspect_1' is not in list`.

- [ ] **Step 3: Registrar las seis variables**

En `src/features.py`, sustituye las tres líneas 79-81 por las nueve:

```python
    _f("aspect_1", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("aspect_2", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("aspect_3", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("aspect_4", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("aspect_5", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("aspect_6", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("aspect_7", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("aspect_8", Kind.STATIC, "fraction", 0.0, 1.0),
    _f("aspect_NODATA", Kind.STATIC, "fraction", 0.0, 1.0),
```

- [ ] **Step 4: Ampliar `SPREAD_FEATURES`**

En `src/features.py`, sustituye la línea `"aspect_4", "aspect_5", "aspect_6",` dentro de
`SPREAD_FEATURES` por:

```python
    # Los OCHO sectores, contiguos y en orden de brujula (1=N, 2=NE ... 8=NO).
    # Quedarse con las caras sur (4,5,6) es correcto para IGNICION: son las mas
    # secas. Para PROPAGACION no: el fuego sube por la ladera mire donde mire, y
    # con tres sectores el modelo veia el 41 % de la orientacion definida.
    # El orden importa: src/data/aspecto.py permuta este bloque ciclicamente.
    "aspect_1", "aspect_2", "aspect_3", "aspect_4",
    "aspect_5", "aspect_6", "aspect_7", "aspect_8",
    # Terreno llano, sin orientacion definida: el 39,5 % de las celdas validas.
    # Va FUERA del bloque porque es invariante a rotacion.
    "aspect_NODATA",
```

- [ ] **Step 5: Ejecutar los tests y ver que pasan**

Run: `.venv/bin/python -m pytest tests/test_features.py -v`
Expected: PASS, todos.

- [ ] **Step 6: Comprobar que las guardianas de ingesta NO saltan**

Run: `.venv/bin/python -m pytest tests/test_ingesta_cubo.py tests/test_no_duplicate_feature_lists.py -v`
Expected: PASS. El aspecto es `Kind.STATIC`, así que `VARIABLES_DINAMICAS` sigue siendo 18
y el cubo mensual no cambia. Si alguna falla, **para**: significa que la suposición de que
esto no toca la ingesta era falsa.

- [ ] **Step 7: Commit**

```bash
git add src/features.py tests/test_features.py
git commit -m "feat: las nueve variables de orientacion entran en SPREAD_FEATURES

El modelo de propagacion veia aspect_4/5/6 -- el 41 % de la orientacion
definida y nada del terreno llano, que es el 39,5 % de las celdas. Los ocho
sectores quedan contiguos y en orden de brujula porque la augmentacion
diedrica los permuta ciclicamente."
```

---

### Task 2: La puerta — medir la convención del aspecto contra el terreno

**Files:**
- Create: `src/data/aspecto.py`
- Create: `tests/test_aspecto.py`

**Interfaces:**
- Consumes: `F.SPREAD_FEATURES` de la Task 1.
- Produces:
  - `rumbo_desde_elevacion(z: np.ndarray) -> np.ndarray` — grados, horario desde el norte.
  - `sector_desde_rumbo(rumbo: np.ndarray) -> np.ndarray` — enteros 0..7, donde 0 = N y el
    sector `i` corresponde a `aspect_{i+1}`.
  - `permutacion_rotacion(k: int) -> list[int]` — índices para `nuevo[s] = viejo[perm[s]]`.
  - `permutacion_espejo() -> list[int]` — ídem para el espejo horizontal.
  - `rotar_viento(u, v, k)` y `espejar_viento(u, v)`.

**La derivación, para que el implementador entienda lo que verifica:**

En el ráster `y` es decreciente, así que **la fila 0 es el norte** y la columna crece hacia
el **este**. El aspecto es la dirección a la que *mira* la ladera, es decir la del descenso
más rápido: `-∇z`. En componentes (este, norte) eso es `(-dz/dcol, +dz/dfila)`, y el rumbo
horario desde el norte es `atan2(este, norte)`.

`np.rot90(m, k=1)` gira la imagen en sentido **antihorario** vista con la fila 0 arriba.
Con el norte arriba, algo que apuntaba al norte pasa a apuntar al oeste: el rumbo **baja**
90° por cada `k`. Un sector `s` (rumbo 45·s) pasa a rumbo 45·s − 90·k, luego el canal del
sector `s` en la imagen girada tiene que traer el dato que en la original estaba en
`(s + 2k) mod 8`.

El espejo horizontal (este↔oeste) manda el rumbo θ a −θ, luego `nuevo[s] = viejo[(−s) mod 8]`.
**Comprobación de coherencia:** con 0=N, SE es s=3 y SW es s=5; (−3) mod 8 = 5, así que el
espejo intercambia SE↔SO, y S (s=4) queda fijo — exactamente lo que dice a mano el
comentario de `scripts/train_spread.py:62-69`. Que la teoría reproduzca el comentario
escrito por otra persona es evidencia, **no es la puerta**. La puerta es el Step 3.

- [ ] **Step 1: Escribir el módulo**

Crea `src/data/aspecto.py`:

```python
"""La geometria de la orientacion del terreno, en un solo sitio.

El ráster tiene `y` decreciente: la fila 0 es el NORTE y la columna crece hacia
el ESTE. El aspecto es la direccion a la que MIRA la ladera -- la del descenso
mas rapido, -grad(z) -- y se mide como rumbo horario desde el norte.

La convencion 1=N, 2=NE ... 8=NO NO se da por supuesta: `tests/test_aspecto.py`
la mide contra el gradiente de `elevation_mean` del datacubo. Si el datacubo
cambiara de convencion, ese test falla antes de que nada se entrene.
"""
import numpy as np

# Los ocho sectores en orden de brujula. El indice i de este modulo corresponde
# a `aspect_{i+1}`: indice 0 = aspect_1 = Norte.
N_SECTORES = 8
GRADOS_POR_SECTOR = 360.0 / N_SECTORES


def rumbo_desde_elevacion(z: np.ndarray) -> np.ndarray:
    """Rumbo (grados, horario desde el norte) al que mira la ladera."""
    dz_fila = np.gradient(z, axis=-2)   # la fila crece hacia el SUR
    dz_col = np.gradient(z, axis=-1)    # la columna crece hacia el ESTE
    este = -dz_col
    norte = dz_fila
    return np.degrees(np.arctan2(este, norte)) % 360.0


def sector_desde_rumbo(rumbo: np.ndarray) -> np.ndarray:
    """Sector 0..7. El 0 (norte) abarca [-22,5, 22,5)."""
    return (np.round(np.asarray(rumbo) / GRADOS_POR_SECTOR).astype(int)) % N_SECTORES


def permutacion_rotacion(k: int) -> list[int]:
    """Para `np.rot90(..., k)`: nuevo[s] = viejo[permutacion_rotacion(k)[s]]."""
    return [(s + 2 * k) % N_SECTORES for s in range(N_SECTORES)]


def permutacion_espejo() -> list[int]:
    """Para el espejo en el eje x (este<->oeste): nuevo[s] = viejo[perm[s]]."""
    return [(-s) % N_SECTORES for s in range(N_SECTORES)]


def rotar_viento(u, v, k: int):
    """(u, v) son las componentes (este, norte). Giran con la imagen."""
    for _ in range(k % 4):
        u, v = -v, u
    return u, v


def espejar_viento(u, v):
    """El espejo este<->oeste cambia el signo de la componente este."""
    return -u, v
```

- [ ] **Step 2: Escribir los tests algebraicos (no necesitan datacubo)**

Crea `tests/test_aspecto.py`:

```python
import numpy as np
import pytest

from src.data import aspecto as A


def test_el_grupo_de_rotaciones_cierra():
    """Cuatro cuartos de vuelta son la identidad."""
    ident = list(range(8))
    assert A.permutacion_rotacion(0) == ident
    assert A.permutacion_rotacion(4) == ident
    dos_veces = [A.permutacion_rotacion(1)[A.permutacion_rotacion(1)[s]] for s in range(8)]
    assert dos_veces == A.permutacion_rotacion(2)


def test_el_espejo_es_su_propia_inversa():
    p = A.permutacion_espejo()
    assert [p[p[s]] for s in range(8)] == list(range(8))


def test_el_espejo_intercambia_sureste_y_suroeste_y_deja_el_sur():
    """Reproduce a mano lo que dice scripts/train_spread.py:62-69.
    Indices 0-based: 3 = aspect_4 = SE, 4 = aspect_5 = S, 5 = aspect_6 = SO."""
    p = A.permutacion_espejo()
    assert p[3] == 5
    assert p[5] == 3
    assert p[4] == 4


def test_el_viento_gira_como_vector_no_como_dos_escalares():
    """(u, v) = (este, norte). Un viento hacia el este, girado un cuarto de
    vuelta antihorario con la imagen, apunta al norte."""
    u, v = A.rotar_viento(1.0, 0.0, 1)
    assert (u, v) == pytest.approx((0.0, 1.0))
    assert A.rotar_viento(1.0, 0.0, 4) == pytest.approx((1.0, 0.0))


def test_el_espejo_del_viento_solo_toca_la_componente_este():
    assert A.espejar_viento(3.0, -2.0) == pytest.approx((-3.0, -2.0))


def test_el_rumbo_de_una_ladera_sintetica():
    """Un plano que baja hacia el este mira al este: rumbo 90."""
    z = np.tile(np.arange(10, 0, -1, dtype=np.float64), (10, 1))
    r = A.rumbo_desde_elevacion(z)
    assert r[5, 5] == pytest.approx(90.0, abs=1.0)
    assert A.sector_desde_rumbo(r[5, 5]) == 2   # 2 = aspect_3 = Este
```

- [ ] **Step 3: Escribir LA PUERTA — el test contra el terreno real**

Añade a `tests/test_aspecto.py`:

```python
@pytest.mark.datacube
def test_la_convencion_del_datacubo_es_la_supuesta():
    """LA PUERTA. Mide contra el gradiente de elevation_mean que aspect_k es
    el sector k-1 de la brujula.

    Si esto falla, PARA: la permutacion de la augmentacion estaria girada y el
    entrenamiento aprenderia fisica falsa sin lanzar una sola excepcion.
    """
    import os
    import xarray as xr
    ruta = os.environ.get("DATACUBE_PATH")
    if not ruta:
        pytest.skip("DATACUBE_PATH no definido")

    ds = xr.open_dataset(ruta)
    z = ds["elevation_mean"].values.astype(np.float64)
    sector_del_terreno = A.sector_desde_rumbo(A.rumbo_desde_elevacion(z))

    for i in range(8):
        canal = ds[f"aspect_{i + 1}"].values
        # Celdas donde ESE sector domina la celda de 1 km.
        dominante = np.isfinite(canal) & (canal > 0.5)
        if dominante.sum() < 500:
            pytest.skip(f"aspect_{i + 1} no domina en suficientes celdas")
        acierto = (sector_del_terreno[dominante] == i).mean()
        # El aspecto del cubo se agrego de un DEM mas fino que 1 km, asi que no
        # puede coincidir celda a celda con un gradiente calculado a 1 km. Lo
        # que se exige es que el sector correcto sea el MAS frecuente con
        # holgura: el azar daria 0,125.
        assert acierto > 0.45, (
            f"aspect_{i + 1} coincide con el sector {i} solo el {acierto:.1%} "
            f"de las veces. La convencion NO es 1=N,2=NE...8=NO. PARA el plan "
            f"y corrige src/data/aspecto.py con lo que diga esta medida."
        )
    ds.close()
```

- [ ] **Step 4: Ejecutar los tests**

Run: `.venv/bin/python -m pytest tests/test_aspecto.py -v`
Expected: PASS, los seis algebraicos y la puerta.

**Si la puerta falla, el plan se detiene aquí.** No se sigue a la Task 3: se corrige
`src/data/aspecto.py` con la correspondencia que devuelva la medida y se vuelve a pasar.

- [ ] **Step 5: Commit**

```bash
git add src/data/aspecto.py tests/test_aspecto.py
git commit -m "feat: la geometria de la orientacion, con su puerta de verificacion

La convencion 1=N..8=NO no se da por supuesta: se mide contra el gradiente de
elevation_mean. Una permutacion girada no lanzaria ninguna excepcion -- el
modelo converge y aprende que el fuego sube por la ladera equivocada."
```

---

### Task 3: Regenerar estadísticas y parches v2

**Files:**
- Modify: `scripts/train_spread.py` (solo `MuestrasSpread.__init__`, la comprobación de canales)
- Test: `tests/test_parches_v2.py` (crear)
- Genera: `spread_stats.json` (sobrescribe) y `patches/spread_effis_v2/`

**Interfaces:**
- Consumes: `F.SPREAD_FEATURES` (Task 1).
- Produces: `patches/spread_effis_v2/{train,val,test}/fuego_*.pt` con `x` de forma
  `(3, 30, 32, 32)` y `canales` de 30 nombres.

- [ ] **Step 1: Escribir el test que falla**

Crea `tests/test_parches_v2.py`:

```python
import os
from pathlib import Path

import pytest
import torch

from src.features import SPREAD_FEATURES

ESPERADOS = list(SPREAD_FEATURES) + ["fire_state"]


def _dir_v2():
    base = os.environ.get("IBERFIRE_PROCESSED_DIR")
    if not base:
        pytest.skip("IBERFIRE_PROCESSED_DIR no definido")
    d = Path(base) / "patches" / "spread_effis_v2"
    if not d.exists():
        pytest.skip(f"parches v2 no generados en {d}")
    return d


@pytest.mark.datacube
def test_las_muestras_v2_traen_los_treinta_canales():
    for split in ("train", "val", "test"):
        f = sorted((_dir_v2() / split).glob("fuego_*.pt"))
        assert f, f"no hay muestras en {split}"
        d = torch.load(f[0], weights_only=False)
        assert d["canales"] == ESPERADOS
        assert d["x"].shape == (3, len(ESPERADOS), 32, 32)


@pytest.mark.datacube
def test_la_orientacion_no_quedo_rellenada_a_cero_en_masa():
    """Modo de fallo 5 del plan: si los nueve canales de orientacion vienen a
    0,0 en una celda, esa celda miente diciendo 'ni orientada ni llana'."""
    import numpy as np
    i0 = ESPERADOS.index("aspect_1")
    ceros = total = 0
    for f in sorted((_dir_v2() / "train").glob("fuego_*.pt"))[:200]:
        a = torch.load(f, weights_only=False)["x"][-1, i0:i0 + 9].numpy()
        ceros += int((np.abs(a).sum(axis=0) < 1e-6).sum())
        total += a.shape[-1] * a.shape[-2]
    assert ceros / total < 0.05, (
        f"{ceros / total:.1%} de las celdas tienen los nueve canales de "
        f"orientacion a cero: ni orientadas ni llanas, que es imposible."
    )
```

- [ ] **Step 2: Ejecutar y ver que se salta**

Run: `.venv/bin/python -m pytest tests/test_parches_v2.py -v`
Expected: SKIPPED — los parches v2 todavía no existen. Eso confirma que el test los busca
donde toca.

- [ ] **Step 3: Regenerar las estadísticas**

Run:
```bash
.venv/bin/python scripts/compute_spread_stats.py --end-year 2020
```
Expected: escribe `spread_stats.json` con entradas para los 29 canales.

Comprueba: `.venv/bin/python -m pytest tests/test_spread_stats_coverage.py -v` → PASS.
Si alguna `std` sale 0, **para**: un canal de orientación constante significa que la
variable está vacía en el cubo, y normalizar por 0 manda el tensor al infinito.

- [ ] **Step 4: Generar los parches v2**

Primero una corrida de humo de 20 muestras para no descubrir un fallo a las dos horas:

```bash
.venv/bin/python scripts/prepare_spread_patches.py \
  --salida "$IBERFIRE_PROCESSED_DIR/patches/spread_effis_v2" --limite 20
```

Comprueba a ojo que el manifiesto declara 30 canales. Después, la corrida completa:

```bash
.venv/bin/python scripts/prepare_spread_patches.py \
  --salida "$IBERFIRE_PROCESSED_DIR/patches/spread_effis_v2"
```

Si el disco externo se desconecta a mitad, **relanza el mismo comando**: `pendientes()` en
`src/data/spread_effis.py` salta los ficheros ya escritos.

Expected al terminar: 3.496 muestras (train 2141 / val 771 / test 584), los mismos
descartes que el manifiesto v1 (`sin_deteccion` 27, `no_cabe` 4, `fuera_del_raster` 6).
Si los recuentos difieren, **para**: la selección de muestras no debería cambiar al añadir
canales, y que cambie significa que algo más se movió.

- [ ] **Step 5: Hacer que el `Dataset` compruebe los canales**

En `scripts/train_spread.py`, dentro de `MuestrasSpread.__init__`, después de
`d = torch.load(...)`, añade:

```python
            if d["canales"] != CANALES:
                raise RuntimeError(
                    f"{f} trae {len(d['canales'])} canales y el entrenador espera "
                    f"{len(CANALES)}. Los directorios de parches v1 y v2 se parecen: "
                    f"comprueba --datos. Recortar o difundir aqui entrenaria un "
                    f"modelo con los canales desalineados y sin un solo aviso."
                )
```

- [ ] **Step 6: Ejecutar los tests**

Run: `.venv/bin/python -m pytest tests/test_parches_v2.py tests/test_spread_stats_coverage.py -v`
Expected: PASS.

Y comprueba a mano que apuntar al v1 ahora falla ruidosamente:
```bash
.venv/bin/python scripts/train_spread.py --datos "$IBERFIRE_PROCESSED_DIR/patches/spread_effis" --epocas 1
```
Expected: `RuntimeError` con el mensaje de los canales, **no** un entrenamiento que arranca.

- [ ] **Step 7: Commit**

```bash
git add scripts/train_spread.py tests/test_parches_v2.py
git commit -m "feat: parches v2 de 30 canales y comprobacion de la lista de canales

Los directorios spread_effis y spread_effis_v2 se parecen demasiado: un --datos
mal puesto entrenaria con los canales desalineados y sin un aviso. Ahora falla."
```

---

### Task 4: La transformación diédrica

**Files:**
- Modify: `scripts/train_spread.py:37-71` (`MuestrasSpread`)
- Test: `tests/test_diedrico.py` (crear)

**Interfaces:**
- Consumes: `src.data.aspecto` (Task 2), parches v2 (Task 3).
- Produces: `MuestrasSpread(directorio, media, desv, diedrico=False)`; con `diedrico=True`
  el dataset mide `len(items) * 8` y `__getitem__` aplica la transformación `i // n`.

- [ ] **Step 1: Escribir el test que falla**

Crea `tests/test_diedrico.py`:

```python
import numpy as np
import pytest
import torch

from src.data import aspecto as A


def _aplicar(x, t, i0_aspecto, i_u, i_v):
    """La transformacion t (0..7) sobre un tensor (T, C, H, W).
    Importada del entrenador en el Step 3; aqui se declara lo que debe hacer."""
    from scripts.train_spread import transformar_diedrico
    return transformar_diedrico(x, t, i0_aspecto, i_u, i_v)


def _tensor_de_prueba(n_canales=30, i0=2):
    x = torch.zeros(3, n_canales, 8, 8)
    for s in range(8):
        x[:, i0 + s] = float(s + 1)        # cada sector, su marca
    x[:, 0, 2, 5] = 7.0                     # un escalar asimetrico
    return x


def test_la_identidad_no_toca_nada():
    x = _tensor_de_prueba()
    assert torch.equal(_aplicar(x, 0, 2, 20, 21), x)


def test_ocho_transformaciones_distintas():
    x = _tensor_de_prueba()
    vistos = {_aplicar(x, t, 2, 20, 21).numpy().tobytes() for t in range(8)}
    assert len(vistos) == 8, "dos transformaciones del grupo dan el mismo tensor"


def test_cuatro_rotaciones_vuelven_al_origen():
    x = _tensor_de_prueba()
    y = x
    for _ in range(4):
        y = _aplicar(y, 1, 2, 20, 21)
    assert torch.equal(y, x)


def test_la_rotacion_permuta_los_sectores_como_dice_aspecto():
    x = _tensor_de_prueba()
    y = _aplicar(x, 1, 2, 20, 21)
    perm = A.permutacion_rotacion(1)
    for s in range(8):
        assert y[0, 2 + s].max().item() == pytest.approx(float(perm[s] + 1))


def test_el_viento_rota_como_vector():
    x = torch.zeros(3, 30, 8, 8)
    x[:, 20] = 1.0    # wind_u: viento hacia el este
    x[:, 21] = 0.0    # wind_v
    y = _aplicar(x, 1, 2, 20, 21)
    assert y[0, 20].mean().item() == pytest.approx(0.0, abs=1e-6)
    assert y[0, 21].mean().item() == pytest.approx(1.0, abs=1e-6)


def test_los_escalares_solo_se_mueven_de_sitio():
    """Un canal escalar rotado conserva sus valores; solo cambian de posicion."""
    x = _tensor_de_prueba()
    y = _aplicar(x, 1, 2, 20, 21)
    assert sorted(y[0, 0].flatten().tolist()) == sorted(x[0, 0].flatten().tolist())
```

- [ ] **Step 2: Ejecutar y ver que falla**

Run: `.venv/bin/python -m pytest tests/test_diedrico.py -v`
Expected: FAIL — `ImportError: cannot import name 'transformar_diedrico'`.

- [ ] **Step 3: Implementar la transformación**

En `scripts/train_spread.py`, añade después de los `IDX_*` y **sustituye** las constantes
`IDX_SE, IDX_SW` (ya no hacen falta):

```python
from src.data import aspecto

CANALES = list(SPREAD_FEATURES) + ["fire_state"]
IDX_U, IDX_V = CANALES.index("wind_u"), CANALES.index("wind_v")
IDX_ASPECTO_0 = CANALES.index("aspect_1")   # los ocho van contiguos: lo fija test_features


def transformar_diedrico(x, t: int, i0_aspecto: int, i_u: int, i_v: int):
    """La transformacion `t` (0..7) del grupo diedrico sobre (T, C, H, W).

    t en 0..3 son las rotaciones de 90*t; t en 4..7 son esas mismas compuestas
    con el espejo horizontal. Las ocho son EXACTAS -- no interpolan -- porque
    los ocho sectores de orientacion permutan y el viento gira como vector.
    """
    k, espejo = t % 4, t >= 4
    y = torch.rot90(x, k, dims=(-2, -1))
    perm = aspecto.permutacion_rotacion(k)
    u, v = aspecto.rotar_viento(y[:, i_u].clone(), y[:, i_v].clone(), k)
    if espejo:
        y = torch.flip(y, [-1])
        u, v = aspecto.espejar_viento(torch.flip(u, [-1]), torch.flip(v, [-1]))
        perm = [aspecto.permutacion_espejo()[s] for s in perm]
    y = y.clone()
    y[:, i0_aspecto:i0_aspecto + 8] = y[:, [i0_aspecto + p for p in perm]]
    y[:, i_u], y[:, i_v] = u, v
    return y


def transformar_etiqueta(t: int, *tensores):
    """Las mismas rotaciones y espejo sobre y / mascara, que no tienen canales."""
    k, espejo = t % 4, t >= 4
    salida = []
    for a in tensores:
        a = torch.rot90(a, k, dims=(-2, -1))
        salida.append(torch.flip(a, [-1]) if espejo else a)
    return salida
```

- [ ] **Step 4: Cablearla en el `Dataset`**

En `scripts/train_spread.py`, sustituye `__len__` y `__getitem__` de `MuestrasSpread`, y el
parámetro `espejo` por `diedrico`:

```python
    def __init__(self, directorio, media, desv, diedrico=False):
        self.diedrico = diedrico
        ...

    def __len__(self):
        return len(self.items) * (8 if self.diedrico else 1)

    def __getitem__(self, i):
        n = len(self.items)
        x, y, m = self.items[i % n]
        if self.diedrico:
            t = i // n
            x = transformar_diedrico(x, t, IDX_ASPECTO_0, IDX_U, IDX_V)
            y, m = transformar_etiqueta(t, y, m)
        return (x - self.media) / self.desv, y, m
```

Y en `main()`, cambia `espejo=True` por `diedrico=True` y el mensaje
`f"📦 train {len(tr)} (espejo x2) | val {len(va)}"` por `(diedrico x8)`.

- [ ] **Step 5: Ejecutar los tests**

Run: `.venv/bin/python -m pytest tests/test_diedrico.py tests/test_aspecto.py -v`
Expected: PASS, todos.

- [ ] **Step 6: Comprobar que arranca y el recuento cuadra**

Run: `.venv/bin/python scripts/train_spread.py --datos "$IBERFIRE_PROCESSED_DIR/patches/spread_effis_v2" --epocas 1`
Expected: imprime `📦 train 17128 (diedrico x8) | val 771` y completa una época.

- [ ] **Step 7: Commit**

```bash
git add scripts/train_spread.py tests/test_diedrico.py
git commit -m "feat: el grupo diedrico completo sustituye al espejo horizontal

Ocho transformaciones exactas en vez de dos. No son x8 datos -- son los mismos
2.141 incendios -- sino el prior de que la fisica del fuego es equivariante a
rotacion, que hasta ahora no se podia imponer por faltar cinco sectores."
```

---

### Task 5: SWA y la rejilla del umbral

**Files:**
- Modify: `scripts/train_spread.py` (bucle de entrenamiento, `umbral_por_f1`)
- Test: `tests/test_swa_y_umbral.py` (crear)

**Interfaces:**
- Consumes: la Task 4.
- Produces: `promediar_pesos(estados: list[dict]) -> dict`; `umbral_por_f1` con 400
  cuantiles.

- [ ] **Step 1: Escribir el test que falla**

Crea `tests/test_swa_y_umbral.py`:

```python
import numpy as np
import pytest
import torch


def test_promediar_pesos_es_la_media_elemento_a_elemento():
    from scripts.train_spread import promediar_pesos
    a = {"w": torch.tensor([0.0, 2.0]), "b": torch.tensor([4.0])}
    b = {"w": torch.tensor([2.0, 4.0]), "b": torch.tensor([6.0])}
    m = promediar_pesos([a, b])
    assert torch.equal(m["w"], torch.tensor([1.0, 3.0]))
    assert torch.equal(m["b"], torch.tensor([5.0]))


def test_promediar_pesos_respeta_los_enteros():
    """num_batches_tracked de BatchNorm es int64: promediarlo como float lo
    corrompe y la pasada de update_bn arranca de un contador absurdo."""
    from scripts.train_spread import promediar_pesos
    a = {"n": torch.tensor(10, dtype=torch.int64)}
    b = {"n": torch.tensor(20, dtype=torch.int64)}
    m = promediar_pesos([a, b])
    assert m["n"].dtype == torch.int64


def test_promediar_pesos_exige_al_menos_uno():
    from scripts.train_spread import promediar_pesos
    with pytest.raises(ValueError):
        promediar_pesos([])


def test_la_rejilla_del_umbral_tiene_400_puntos():
    """Con 60 cuantiles el umbral depende de la resolucion del barrido: medido
    el 2026-09-29, 60 puntos dan 0,99037 y 400 dan 0,99316 sobre los MISMOS
    scores, con recalls de test que difieren en 5 puntos."""
    import inspect
    from scripts import train_spread
    src = inspect.getsource(train_spread.umbral_por_f1)
    assert "400" in src, "la rejilla sigue siendo la de 60 puntos"


def test_promediar_pesos_deja_las_estadisticas_de_batchnorm_desfasadas():
    """Modo de fallo 4 del plan, fijado por escrito: promediar pesos NO arregla
    BatchNorm. Este test documenta por que la pasada de recalculo existe -- si
    alguien la borra por parecer redundante, aqui esta la razon."""
    bn_a = torch.nn.BatchNorm2d(2)
    bn_b = torch.nn.BatchNorm2d(2)
    bn_a(torch.randn(8, 2, 4, 4) * 1.0 + 10.0)      # una estadistica
    bn_b(torch.randn(8, 2, 4, 4) * 5.0 - 10.0)      # otra muy distinta
    from scripts.train_spread import promediar_pesos
    medio = promediar_pesos([bn_a.state_dict(), bn_b.state_dict()])
    # La media de las running_mean NO es la running_mean de los datos juntos.
    assert not torch.allclose(medio["running_mean"], torch.zeros(2), atol=1e-3)


def test_el_recalculo_de_batchnorm_reinicia_las_estadisticas():
    """Lo que hace el Step 4: reset_running_stats + momentum None + una pasada."""
    bn = torch.nn.BatchNorm2d(2)
    bn(torch.randn(8, 2, 4, 4) + 50.0)
    assert bn.running_mean.abs().max() > 1.0
    bn.reset_running_stats()
    bn.momentum = None
    assert bn.running_mean.abs().max() == 0.0
    bn.train()
    with torch.no_grad():
        bn(torch.randn(16, 2, 4, 4))
    assert bn.running_mean.abs().max() < 1.0, "la pasada no recalculo sobre los datos nuevos"


def test_el_umbral_maximiza_f1_sobre_las_evaluables():
    from scripts.train_spread import umbral_por_f1
    rng = np.random.default_rng(0)
    p = rng.random(20000)
    y = rng.random(20000) < (p ** 6)       # positivas concentradas arriba
    m = np.ones(20000, dtype=bool)
    u, f1 = umbral_por_f1(y, p, m)
    peor = 2 * ((p >= 0.5) & y).sum() / max(((p >= 0.5).sum() + y.sum()), 1)
    assert f1 >= peor
    assert 0.0 < u < 1.0
```

- [ ] **Step 2: Ejecutar y ver que falla**

Run: `.venv/bin/python -m pytest tests/test_swa_y_umbral.py -v`
Expected: FAIL — `ImportError: cannot import name 'promediar_pesos'` y el de la rejilla.

- [ ] **Step 3: Implementar**

En `scripts/train_spread.py`, añade:

```python
def promediar_pesos(estados: list) -> dict:
    """La media elemento a elemento de varios state_dict (SWA).

    Los tensores enteros -- num_batches_tracked de BatchNorm -- se copian del
    primero en vez de promediarse: promediarlos como float los corrompe.
    """
    if not estados:
        raise ValueError("no se puede promediar una lista vacia de pesos")
    media = {}
    for k in estados[0]:
        if not estados[0][k].is_floating_point():
            media[k] = estados[0][k].clone()
            continue
        media[k] = torch.stack([e[k].float() for e in estados]).mean(0).to(estados[0][k].dtype)
    return media
```

Y cambia la rejilla en `umbral_por_f1`:

```python
    for u in np.quantile(pv, np.linspace(0.90, 0.9999, 400)):
```

- [ ] **Step 4: Cablear SWA en el bucle**

En `scripts/train_spread.py`, añade el argumento y la recogida de pesos:

```python
    ap.add_argument("--swa-desde", type=int, default=0,
                    help="epoca a partir de la cual se promedian los pesos (0 = argmax)")
```

Dentro del bucle de épocas, después de calcular `auprc`:

```python
        if args.swa_desde and ep >= args.swa_desde:
            pesos_swa.append({k: v.detach().cpu().clone()
                              for k, v in modelo.state_dict().items()})
```

(inicializa `pesos_swa = []` junto a `historial`). Y sustituye
`modelo.load_state_dict(estado_mejor)` por:

```python
    if args.swa_desde:
        if not pesos_swa:
            raise RuntimeError(
                f"--swa-desde {args.swa_desde} pero el entrenamiento paro antes de "
                f"llegar ahi: no hay pesos que promediar."
            )
        print(f"🔁 SWA sobre {len(pesos_swa)} epocas (desde la {args.swa_desde})")
        modelo.load_state_dict(promediar_pesos(pesos_swa))
        # El decoder lleva BatchNorm2d: promediar pesos deja sus estadisticas
        # desfasadas y el modelo promediado MIDE PEOR de lo que es. Esta pasada
        # las recalcula sobre train. No es opcional.
        torch.optim.swa_utils.update_bn(c_tr, modelo, device=dispositivo)
        estado_mejor = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
    else:
        modelo.load_state_dict(estado_mejor)
```

**Cuidado:** `update_bn` pasa los lotes del cargador tal cual al modelo. `c_tr` entrega
`(x, y, m)`, así que hace falta un cargador que entregue solo `x`, o envolver el modelo.
La forma más simple y sin sorpresas es recorrer a mano:

```python
        for modulo in modelo.modules():
            if isinstance(modulo, torch.nn.modules.batchnorm._BatchNorm):
                modulo.reset_running_stats()
                modulo.momentum = None
        modelo.train()
        with torch.no_grad():
            for x, _, _ in c_tr:
                modelo(x.to(dispositivo))
        modelo.eval()
```

Usa esta segunda forma y **borra** la llamada a `torch.optim.swa_utils.update_bn`.

- [ ] **Step 5: Ejecutar los tests**

Run: `.venv/bin/python -m pytest tests/test_swa_y_umbral.py -v`
Expected: PASS.

- [ ] **Step 6: Humo de dos épocas con SWA**

Run:
```bash
.venv/bin/python scripts/train_spread.py \
  --datos "$IBERFIRE_PROCESSED_DIR/patches/spread_effis_v2" \
  --epocas 2 --swa-desde 1 --salida /tmp/humo.pth
```
Expected: imprime `🔁 SWA sobre 2 epocas` y guarda sin lanzar.

- [ ] **Step 7: Commit**

```bash
git add scripts/train_spread.py tests/test_swa_y_umbral.py
git commit -m "feat: SWA sobre la meseta en vez del argmax, y rejilla de umbral a 400

Entre la epoca 19 y la 40 el AUPRC de val oscila 0,554-0,571 sin tendencia:
quedarse con el maximo es quedarse con el pico del ruido. Y con 60 cuantiles el
umbral depende de la resolucion del barrido."
```

---

### Task 6: TTA y el contrato `tta` del checkpoint

**Files:**
- Modify: `src/models/spread_checkpoint.py`
- Modify: `scripts/evaluate_spread.py`
- Test: `tests/test_contrato_tta.py` (crear)

**Interfaces:**
- Consumes: `transformar_diedrico` (Task 4).
- Produces: `predecir_con_tta(modelo, x, ...) -> torch.Tensor`; el checkpoint acepta y
  exige la clave `tta`.

- [ ] **Step 1: Escribir el test que falla**

Crea `tests/test_contrato_tta.py`:

```python
import pytest
import torch

from src.models.spread_checkpoint import cargar_checkpoint, guardar_checkpoint

BASE = dict(model_state_dict={"w": torch.zeros(1)}, canales=["a", "fire_state"],
            umbral=0.5, temporal_context=3, hidden_dims=[32, 64], radio=16)


def test_un_checkpoint_sin_tta_no_carga(tmp_path):
    """Un checkpoint cuyo umbral se congelo con TTA y que se sirve sin el
    tiene el umbral desplazado, y no lo dice nadie. Que falle."""
    ruta = tmp_path / "sin.pth"
    torch.save(dict(BASE, n_channels=2), ruta)
    with pytest.raises(RuntimeError, match="tta"):
        cargar_checkpoint(ruta)


def test_guardar_exige_declarar_tta(tmp_path):
    with pytest.raises(ValueError, match="tta"):
        guardar_checkpoint(tmp_path / "x.pth", **BASE)


def test_un_checkpoint_con_tta_carga_y_lo_declara(tmp_path):
    ruta = tmp_path / "con.pth"
    guardar_checkpoint(ruta, **BASE, tta=True)
    assert cargar_checkpoint(ruta)["tta"] is True
```

- [ ] **Step 2: Ejecutar y ver que falla**

Run: `.venv/bin/python -m pytest tests/test_contrato_tta.py -v`
Expected: FAIL — los tres: `tta` todavía no es obligatoria.

- [ ] **Step 3: Meter `tta` en el contrato**

En `src/models/spread_checkpoint.py`, cambia:

```python
OBLIGATORIAS = ("model_state_dict", "canales", "umbral", "temporal_context",
                "hidden_dims", "radio", "tta")
```

Y amplía la nota de cabecera del módulo:

```python
`tta` es obligatoria desde el v2: si el umbral se congelo promediando las ocho
transformaciones y luego se sirve sin promediarlas, la distribucion de scores
cambia y el umbral no transfiere -- el mismo defecto que cerro la auditoria,
pero mudo. Quien sirva el checkpoint tiene que leer esta clave y aplicarla.
```

- [ ] **Step 4: Implementar el TTA en la evaluación**

En `scripts/evaluate_spread.py`, añade e invoca:

```python
from train_spread import transformar_diedrico, transformar_etiqueta, IDX_ASPECTO_0, IDX_U, IDX_V


def predecir_con_tta(modelo, x, dispositivo):
    """Promedia las ocho transformaciones deshaciendo cada una antes de sumar.

    La inversa de la rotacion k es la 4-k; el espejo es su propia inversa, y
    como se aplico DESPUES de rotar, se deshace ANTES de desrotar.
    """
    acumulado = None
    for t in range(8):
        logit = modelo(transformar_diedrico(x, t, IDX_ASPECTO_0, IDX_U, IDX_V).to(dispositivo))
        p = torch.sigmoid(logit["spread_probability"]).cpu()
        if t >= 4:
            p = torch.flip(p, [-1])
        p = torch.rot90(p, -(t % 4), dims=(-2, -1))
        acumulado = p if acumulado is None else acumulado + p
    return acumulado / 8.0
```

Añade el interruptor al `ArgumentParser`:

```python
    ap.add_argument("--tta", action="store_true",
                    help="promedia las ocho transformaciones diedricas en inferencia")
```

Sustituye el bucle de predicción:

```python
    Y, P, M = [], [], []
    with torch.no_grad():
        for x, y, m in cargador:
            if args.tta:
                p = predecir_con_tta(modelo, x, disp)[:, 0].numpy()
            else:
                logit = modelo(x.to(disp))["spread_probability"].cpu()
                p = torch.sigmoid(logit)[:, 0].numpy()
            Y.append(y[:, 0].numpy().astype(bool))
            P.append(p)
            M.append(m[:, 0].numpy().astype(bool))
```

Y añade al diccionario `res` que se serializa:

```python
        "tta": bool(args.tta),
```

**Comprobación que no se salta:** si `args.tta != ck["tta"]`, el script tiene que lanzar.
Un checkpoint cuyo umbral se congeló con TTA medido sin él da números que no significan
nada. Justo después de `cargar_checkpoint`:

```python
    if args.tta != ck["tta"]:
        raise RuntimeError(
            f"el checkpoint declara tta={ck['tta']} y se esta evaluando con "
            f"tta={args.tta}. El umbral se congelo con un preprocesado y se "
            f"estaria aplicando a otro."
        )
```

- [ ] **Step 5: Escribir el test de que el TTA deshace bien las transformaciones**

Añade a `tests/test_contrato_tta.py`:

```python
def test_el_tta_deshace_cada_transformacion_antes_de_promediar():
    """Con un modelo que devuelve la entrada, promediar las ocho vistas tiene
    que recuperar la entrada: si una no se deshace, el promedio la emborrona."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from evaluate_spread import predecir_con_tta

    class Identidad(torch.nn.Module):
        def forward(self, x):
            # Logit cuyo sigmoide reproduce el canal 0 del ultimo instante.
            return {"spread_probability": torch.logit(x[:, -1, :1].clamp(1e-6, 1 - 1e-6))}

    x = torch.rand(2, 3, 30, 8, 8)
    salida = predecir_con_tta(Identidad(), x, torch.device("cpu"))
    assert torch.allclose(salida, x[:, -1, :1], atol=1e-4)
```

Nota para quien lo implemente: este test solo pasa si el canal 0 es invariante a la
transformación. El canal 0 de `SPREAD_FEATURES` es `elevation_mean`, que rota con la
imagen pero no cambia de valores — y el test compara contra `x` **sin** transformar, así
que lo que verifica es que rotar y desrotar se cancelan. Es justo lo que se quiere fijar.

- [ ] **Step 6: Ejecutar los tests**

Run: `.venv/bin/python -m pytest tests/test_contrato_tta.py -v`
Expected: PASS.

Y la suite entera, que el contrato lo tocan otros: `.venv/bin/python -m pytest -q`
Expected: los que fallen tienen que ser solo por `tta` faltante en checkpoints de prueba
de otros tests — arréglalos añadiendo `tta=False`.

- [ ] **Step 7: Commit**

```bash
git add src/models/spread_checkpoint.py scripts/evaluate_spread.py tests/test_contrato_tta.py
git commit -m "feat: TTA diedrico y la clave tta obligatoria en el checkpoint

La API queda fuera de alcance de este trabajo, asi que la condicion de 'TTA en
val, test y servicio o en ninguno' no puede depender de que alguien se acuerde
cuando llegue. Va en el contrato: un checkpoint sin declararlo no carga."
```

---

### Task 7: Entrenar, congelar en validación, medir test una vez

**Files:**
- Genera: `models/spread_effis_v2.pth`, `outputs/historial_spread_v2.json`,
  `outputs/resultados_spread_v3.json`
- Create: `docs/resultados_spread_v2.md`

**Interfaces:**
- Consumes: todo lo anterior.
- Produces: el veredicto.

- [ ] **Step 1: Entrenar contra validación**

```bash
.venv/bin/python scripts/train_spread.py \
  --datos "$IBERFIRE_PROCESSED_DIR/patches/spread_effis_v2" \
  --epocas 40 --swa-desde 20 \
  --salida models/spread_effis_v2.pth \
  --historial outputs/historial_spread_v2.json
```

`--swa-desde 20` sale de la meseta medida del v1 (el AUPRC de val deja de tener tendencia
en la época 19). Si la curva del v2 tiene otra forma, ajusta el valor **mirando
`historial_spread_v2.json`, que es validación** — nunca test.

- [ ] **Step 2: Decidir el TTA, en validación**

Evalúa el checkpoint sobre **val** con y sin `--tta`:

```bash
.venv/bin/python scripts/evaluate_spread.py --checkpoint models/spread_effis_v2.pth \
  --datos "$IBERFIRE_PROCESSED_DIR/patches/spread_effis_v2" \
  --split val --out /tmp/val_sin_tta.json
.venv/bin/python scripts/evaluate_spread.py --checkpoint models/spread_effis_v2.pth \
  --datos "$IBERFIRE_PROCESSED_DIR/patches/spread_effis_v2" \
  --split val --tta --out /tmp/val_con_tta.json
```

Si el TTA sube el AUPRC de val, se adopta: se reentrena el umbral con TTA activo y se
vuelve a guardar el checkpoint con `tta=True`. Si no, `tta=False`. **Esta decisión sale de
val y solo de val.**

- [ ] **Step 3: Comprobar el criterio de éxito ANTES de tocar test**

Lee el `auprc` de validación. El criterio de la spec es **> 0,57068**.

Anótalo. Pase lo que pase, el Step 4 se ejecuta una sola vez.

- [ ] **Step 4: Medir test, una vez**

```bash
.venv/bin/python scripts/evaluate_spread.py --checkpoint models/spread_effis_v2.pth \
  --datos "$IBERFIRE_PROCESSED_DIR/patches/spread_effis_v2" \
  --split test --out outputs/resultados_spread_v3.json
```

(con `--tta` si y solo si el Step 2 lo adoptó).

**Una vez. No se repite con otro umbral, ni con otra época, ni con otro `--swa-desde`.**

- [ ] **Step 5: Escribir el resultado, suba o no suba**

Crea `docs/resultados_spread_v2.md` con: AUPRC de val del v1 (0,57068) y del v2; AUPRC de
test del v1 (0,55465) y del v2; las cinco líneas base de `outputs/baselines_spread.json`;
si el TTA se adoptó y con qué diferencia en val; y el recall partido por geometría
(4-vecindad y diagonal) para comparar con el v1.

**Si no ha subido, eso es el resultado y se escribe igual**, con la hipótesis que queda
viva: el techo son los 4.839 positivos de train y el ruido de los perímetros diarios de
EFFIS, no la representación de la orientación. Para la memoria vale lo mismo: es una
ablación medida, no un fracaso.

- [ ] **Step 6: Commit**

```bash
git add models/spread_effis_v2.pth outputs/historial_spread_v2.json \
        outputs/resultados_spread_v3.json docs/resultados_spread_v2.md
git commit -m "feat: el modelo de propagacion v2 con orientacion completa y diedrico

<AUPRC val v2> frente a 0,57068 del v1 en validacion; <AUPRC test v2> frente a
0,55465 en test. Umbral congelado en validacion y test medido una sola vez."
```

---

## Lo que este plan NO hace

- **No toca la API.** `src/api/inference.py` y `legacy_spread_config.py` quedan como están,
  con sus cambios sin commitear. El v2 no se sirve hasta ese trabajo posterior, y el
  contrato del checkpoint (Task 6) impide servirlo mal por descuido.
- **No borra ni modifica el v1**, ni el checkpoint ni los parches.
- **No atacará la diagonal como vía propia.** Medido: 98 positivas diagonales de 1.124.
  La Task 1 ya la ataca por la vía correcta al dar de alta NE y NO, que no existían.
