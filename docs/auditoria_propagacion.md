# Auditoría — Pipeline de Propagación

Fecha: 23/09/2026. Rama `fix/audit-corrections`, HEAD `a178f19`.

Todos los números de este documento están **medidos ejecutando código**, no leídos.
Cada hallazgo lleva el comando que lo reproduce. Donde una afirmación previa del
proyecto resultó falsa, se dice y se corrige.

Suite en el momento de la auditoría: `178 passed, 1 xfailed`, con el volumen externo
montado.

---

## Resumen

El modelo de propagación que sirve la API **pierde contra copiar el mapa de fuego del
día anterior**, por un factor de dos, en el mismo dominio que su documentación elige
para presentarse. La causa no es el optimizador ni la arquitectura: la tarea estaba mal
planteada. La etiqueta era el mapa de fuego completo de mañana, y el mapa de hoy iba
dentro de la entrada, así que copiar puntuaba alto sin aprender nada.

Alrededor de eso hay una métrica de selección inflada 5,5×, un centrado de parches que
deja el 60 % de las muestras de test sin fuego dentro, una divergencia completa entre lo
que se entrena y lo que se sirve, y un conjunto de datos que ya no existe en ningún
disco.

| | |
|---|---|
| Críticos | 6 |
| Altos | 7 |
| Medios | 10 |
| Bajos | 5 |

---

## 🔴 CRÍTICOS

### C1. El modelo servido pierde contra la persistencia

Los parches originales no existen, así que se reconstruyó el conjunto de test de
2023-2024 desde el datacubo con el único orden de canales que el repositorio declara
para ese checkpoint (`src/api/legacy_spread_config.SPREAD_CHANNELS`) y la única
normalización que la API le aplica (`SPREAD_STATS`). Es decir: se midió la configuración
**servida**.

| dominio | n | IoU modelo servido | IoU persistencia |
|---|---|---|---|
| todas las muestras | 353 | 0,1323 | **0,2130** |
| dominio documentado (`y_sum > 0`) | 54 | 0,2695 | **0,5523** |

La reconstrucción es fiel: da **0,2695** donde `resultados_spread_v1.md` publica
**0,2884**. Es el mismo modelo, medido sobre el mismo tipo de dominio.

En el escenario que el documento elige para presentarse —parches centrados en fuego,
sólo días con propagación— copiar la máscara de ayer **dobla** al modelo.

El modelo predice 4,4 píxeles de media y deja 264 de 353 muestras completamente en
blanco.

**Corolario medido:** al invertir el signo del viento en la entrada, la máscara predicha
a 0,5 **no cambia ni un píxel** (IoU 1,0 entre ambas predicciones; `max|Δp| = 0,479`).
Un modelo de propagación al que le da igual hacia dónde sopla el viento está copiando la
entrada.

---

### C2. La métrica que elige el checkpoint premia no predecir nada

`calculate_iou` calcula `(inter + 1e-6) / (union + 1e-6)`. Con ambas máscaras vacías
devuelve **1,0**.

```
IoU(predicción vacía, etiqueta vacía) = 1.0000
```

Sobre el conjunto de test reconstruido:

```
muestras totales                                        353
  con fuego mañana dentro del 32×32                      54   (15,3 %)
  con etiqueta VACÍA                                    299   (84,7 %)
    de esas, el modelo también predice vacío → IoU 1,0  243

IoU medio con la convención de los entrenadores : 0,7296
IoU medio descartando las vacías (lo honesto)   : 0,1323
```

**Inflada 5,5×**, y es exactamente la métrica del `if v_iou > best_iou: torch.save(...)`.
El checkpoint guardado es el que mejor acertó a no predecir nada en parches vacíos.

---

### C3. El parche «centrado en fuego» no contiene fuego

`_get_fire_center` (`src/data/data_prop_improved.py:369`) centra en el centroide de
**todo el fuego de España** ese día, y `_filter_samples_with_fire_logic` suma `is_fire`
sobre toda la península. Con dos incendios lejanos, el centroide cae en medio de la nada.

Medido sobre los 1.413 días con ≥5 píxeles de fuego:

| | train | val | test |
|---|---|---|---|
| días | 874 | 300 | 239 |
| la celda central está en llamas | 35,8 % | 13,0 % | 18,8 % |
| el parche 32×32 **no contiene fuego** | 46,5 % | **62,7 %** | **59,8 %** |
| fuego del día capturado por el 32×32 | 28,8 % | 15,9 % | 17,9 % |
| fuego del día capturado por el 224×224 | 81,6 % | 58,8 % | 71,4 % |

Ejemplo concreto: 2024-04-06, el día de más fuego del último año del cubo. Centroide
global en la celda (146, 434). **Fuego en esa celda: 0.**

El 59 % de los días de test tiene más de un incendio simultáneo (1.535 incendios en 360
días, 4,3 por día), que es lo que rompe el centroide.

C2 y C3 se alimentan: el centrado malo produce el 85 % de etiquetas vacías, y la métrica
las puntúa con 1,0.

---

### C4. El vector viento se sirve girado 180°

| | wind_u | wind_v |
|---|---|---|
| `src/data/preprocessing.py` (entrenamiento) | `-ws·sin(wd)` | `-ws·cos(wd)` |
| `src/data/data_prop_improved.py:312` (entrenamiento) | `-ws·sin(wd)` | `-ws·cos(wd)` |
| **`src/api/data_fetcher.py:448,452` (la API)** | `+ws·sin(wd)` | `+ws·cos(wd)` |

`tests/test_spread_wind_convention.py` se titula *«El vector viento apunta a favor del
viento en TODOS los caminos que lo calculan»* y comprueba tres caminos: `SpreadDataset`,
`preprocessing` y `compute_spread_stats`. **No comprueba `get_spread_tensor`, que es el
único que sirve.** El commit `28d6468` («wind sign at every site») no toca
`data_fetcher.py`.

Ningún test del repositorio ejecuta `get_spread_tensor`. La cabecera de
`tests/test_train_serve_parity.py` lo declara explícitamente: *«…que este archivo nunca
ejecuta. Un desfase en `get_spread_tensor` no lo [detecta]»*. La deuda estaba declarada;
lo que faltaba era medir qué había dentro.

---

### C5. Los parches no existen: nada de esto es reproducible

```
data/processed/patches/          → no existe
/Volumes/Erick /fireeye/data/    → sólo patches_temporal_strict_FULL (ignición)
```

Ni `spread_224`, ni `spread_32_all`, ni `spread_224_fires_only`. Los seis entrenadores y
los seis scripts de análisis apuntan al vacío.

El modelo que sirve la API se entrenó con datos que ya no están, con un código que hoy
construiría 24 canales en vez de 12, y cuyo orden de canales sólo sobrevive como literal
escrito a mano en tres ficheros. Se buscó esa lista en los 97 commits del historial: no
aparece en ninguna versión de `data_prop_improved.py`.

---

### C6. La línea base de persistencia está medida sobre otra etiqueta

`scripts/baseline_persistence.py` mide sobre `is_fire_firms`; `SpreadDataset` entrena y
evalúa sobre `is_fire` del datacubo. **Son etiquetas distintas.**

| 2023-2024 | días con fuego | píxeles-día |
|---|---|---|
| `is_fire` (el modelo) | 361 | 10.273 |
| `is_fire_firms` (la persistencia) | 542 | 5.745 |

En los cinco días de más fuego su IoU mutuo va de **0,16 a 0,62**.

Recalculada sobre la etiqueta correcta, con la misma fórmula y el mismo protocolo:

| | etiqueta | días | IoU | precisión | recall |
|---|---|---|---|---|---|
| publicado (`outputs/baseline_persistence.json`) | `is_fire_firms` | 632 | 0,0522 | 0,1269 | 0,1246 |
| **recalculado** | **`is_fire`** | 454 | **0,1603** | 0,2620 | 0,2599 |

**Tres veces más.** La advertencia de `docs/resultados_v2.md` §5 —«no puede presentarse
como una mejora de 5,5× sobre la persistencia»— se queda corta: con la etiqueta correcta
la mejora aparente ya baja a 1,8×, y todavía comparando dos dominios distintos a favor
del modelo.

El ruling R28 de la sesión de ignición pedía recalcular la persistencia sobre el dominio
de parches. Es necesario pero **no suficiente**: hay que hacerlo además sobre la misma
etiqueta.

---

## 🟠 ALTOS

### A1. Tres checkpoints distintos en circulación

| | fichero | sha256 |
|---|---|---|
| lo que documenta `resultados_spread_v1.md` | `spread_v1_valIoU0536_testIoU0289.pth` | `1d6c16dd…` |
| lo que **sirve la API** | `best_convlstm_v4_spread.pth` | `26447a3c…` |
| lo que usan **todas las figuras** | `best_spread_model.pth` | `37cef3e7…` |

`best_convlstm_v4_spread.pth` es byte a byte idéntico a
`BEST_convlstm_v4_spread_IoU5344_20260225.pth`. El documentado y el servido comparten
arquitectura pero difieren en **46 de 50 tensores**: son dos corridas distintas.

Cinco de los seis scripts de análisis (SHAP, mapas de error, comparativa, visualización,
depuración) cargan el tercero. Las figuras del repositorio describen un modelo que no es
ni el documentado ni el desplegado, y **ninguna se puede regenerar** porque leen
`data/processed/patches/spread_224/`.

---

### A2. Un parche corrupto puntúa IoU 1,0 y puede elegir el checkpoint

`src/data/dataset_patch.py:45-48` atrapa cualquier error de carga y devuelve
`torch.zeros(3, 12, 224, 224), torch.zeros(1, 224, 224)`.

Medido con tres parches buenos y uno con los bytes alterados —exactamente lo que
`scripts/verify_patches.py` documenta de este volumen, cuyo mapa de objetos de APFS está
dañado y cuya corrupción `torch.load` no detecta:

```
parche          x.sum        y.sum   IoU si el modelo predice 0
sample_000.pt  -458.22        1500              0.0000
sample_001.pt  2355.46        1467              0.0000
sample_002.pt  -748.09        1461              0.0000
sample_003.pt     0.00           0              1.0000   ← el corrupto
```

Cadena completa: parche corrupto → ceros silenciosos (sólo un `print`, perdido bajo
tqdm) → `calculate_iou` = 1,0 → sube `v_iou` medio → `torch.save`. **Una época que leyó
más parches corruptos puede sobrescribir el checkpoint de una época mejor.** El
`zeros(3, 12, 224, 224)` está además hardcodeado y no coincide con el dataset actual.

---

### A3. Dos tablas de normalización que no coinciden en ninguna variable

| | `spread_stats.json` (medido) | `SPREAD_STATS` de la API |
|---|---|---|
| `wind_u` std | 1,989 | **5,00** |
| `wind_v` std | 1,771 | **5,00** |
| `elevation_mean` media | 686,265 | 554,24 |
| `FWI` media / std | 14,807 / 17,528 | 14,09 / 16,41 |
| `NDVI` media | 0,423 | 0,47 |
| `hydric_stress`, `solar_risk` | **ausentes** | 0/10 y 15/10 |

El viento entra al modelo servido con una escala **2,5× menor** que la medida del
proyecto.

---

### A4. El checkpoint no declara nada de sí mismo

Los cinco `.pth` de propagación son `OrderedDict` de 50 claves con **0 claves
no-tensor**: sin umbral, sin número de canales, sin arquitectura, sin lista de canales.

Por eso `src/api/inference.py:137` fija `input_channels=12`. Ese **12 es correcto** —
medido: `conv_gates.weight` tiene forma `(256, 76, 3, 3)`, y 76 − 64 = 12. Lo que está
mal es el comentario contiguo, que dice «DEFAULT_FEATURE_VARS (29+1=30 ch)» cuando
`DEFAULT_FEATURE_VARS` tiene **23** entradas → 24.

**Escenario de fallo concreto:** hoy los entrenadores construyen un modelo de 24 canales
y lo guardan sobre `models/best_convlstm_v4_spread.pth`. La API lo carga con
`input_channels=12`, `load_state_dict` lanza, el `except Exception` de
`inference.py:150` asigna `__spread_model = "DUMMY"` y el endpoint devuelve
`{"error": ...}` para siempre. **Reentrenar rompe la API en silencio.**

---

### A5. Lo que la API construye no es lo que el modelo vio al entrenarse

| canal | entrenamiento | API (`get_spread_tensor`) |
|---|---|---|
| `fire_state` | máscara real de `is_fire` | **cuadrado 5×5 de unos en el centro, fabricado** |
| `solar_risk` | `t2m_max × south_aspect` | `t2m_max × 0,3`, una constante |
| `hydric_stress` | `lst_celsius − t2m_mean` | lo mismo, **recortado a ±20** |
| `FWI` | campo espacial del datacubo | **un escalar** difundido a todo el mapa |
| `CLC_current_*` | CLC dinámico por año | `CLC_2018_*` siempre |
| ventana | recortes de 32×32 | **64×64** |

Además `data_fetcher.py:440` tiene `if np.nanmean(lst_map) < 270: lst_map = (t2m +
273.15) + 5.0`: un valor por defecto plausible sin `try/except`, prohibido igual por las
restricciones del proyecto.

---

### A6. La cabeza direccional se sirve sin haberse entrenado

`forward()` devuelve siempre `propagation_direction`. Medida la suma absoluta de sus
sesgos, que se inicializan a 0 y sólo se mueven si reciben gradiente:

```
best_spread_model.pth         direction_head.0.bias = 0.000000
spread_v1_…0289.pth           direction_head.0.bias = 0.000000
best_convlstm_v2_spread.pth   direction_head.0.bias = 0.000000
best_convlstm_v3_spread.pth   direction_head.0.bias = 0.108463   ← el único
best_convlstm_v4_spread.pth   direction_head.0.bias = 0.000000   ← el que sirve la API
```

Es el mismo defecto que `confidence_head`/`risk_head` en ignición, medio arreglado: se
retiró `intensity_head` del dict de salida y se dejó ésta.
`tests/test_spread_outputs.py` la fijaba como contrato con un docstring que la declaraba
entrenada.

Tras el commit `a178f19` **no tiene ninguna pérdida en todo el repositorio**. Decidir si
se retira del `forward()` queda abierto.

---

### A7. Seis entrenadores, cuatro convenciones de directorio, dos IoU incompatibles

Ignición pasó de tres entrenadores a uno (Task 2). Propagación tenía seis, leyendo de
cuatro directorios distintos:

| script | leía de | guardaba en |
|---|---|---|
| `train_spread.py` | `spread_32_all` **o** `spread_224_fires_only` (autodetección) | `best_spread_model.pth` |
| `train_spread_v2.py` | `spread_224` | `best_convlstm_v2_spread.pth` |
| `train_spread_v3.py` | `spread_224` | `best_convlstm_v3_spread.pth` |
| `train_spread_v4.py` | `spread_224` | `best_convlstm_v4_spread.pth` |
| `train_swinv2_spread.py` | `spread_224` | `best_swinv2_spread.pth` |
| `prop.py::train_robust_spread_model` | el que le pasen | `best_robust_spread_model.pth` (CWD) |

`train_spread.py` **elige el dataset según qué directorio exista** y no registra cuál
usó: un valor por defecto plausible con otro nombre.

Y las dos definiciones del IoU discrepan justo en el caso mayoritario:

```
caso                                    calculate_iou      segmentation_metrics
vacío / vacío  (85 % de las muestras)          1.0000                  0.0000
vacío real / predicción con 1 px               0.0000                  0.0000
1 px real / predicción vacía                   0.0000                  0.0000
acierto perfecto de 4 px                       1.0000                  1.0000
```

Cualquier comparación entre un número de `prop.py` y uno de los `train_spread_*.py` es
inválida, y nada en el repositorio lo advertía.

**Cerrado** en el commit `a178f19`: quedan `scripts/train_spread.py` como único
entrenador, y una sola definición del IoU.

---

## 🟡 MEDIOS

### M1. La etiqueta del último día del cubo es la entrada

`t_next = min(t0 + 1, len(time) - 1)` (`data_prop_improved.py:264`). En el último índice
temporal la etiqueta pasa a ser `is_fire(t0)`, idéntica al canal `fire_state` de la
entrada. Medido: `fire_state(t0) == y(t+1)` → `True`, byte a byte. Una muestra de
persistencia perfecta regalada.

### M2. La caché de índices ignora la configuración que la produjo

La clave es `md5(time_indices)` (`data_prop_improved.py:124`): no incluye
`min_fire_pixels`, `temporal_context`, `crop_size` ni `feature_vars`. Medido:

```
min_fire_pixels=50 → 3 muestras
min_fire_pixels=1  → 3 muestras   (debería dar más; reutilizó la caché)
```

### M3. Train y val ven dominios distintos

`train_spread_v4.py` usaba `PairedRandomCrop(32)` en train y `PairedCenterCrop(32)` en
val, con el filtro `y.sum() >= min_fire_pixels` aplicado sobre el parche **224×224**. Un
parche conservado por tener propagación puede entregar un recorte aleatorio de 32×32 sin
un solo píxel de fuego. El recorte central de val, sobre un parche nominalmente centrado
en fuego, sesga el IoU de validación al alza.

### M4. `DirectionalConsistencyLoss` se evalúa donde su objetivo vale cero

Su objetivo es `torch.gradient` de la etiqueta binaria, no nulo **sólo en el borde**; su
máscara es `spread_target > 0.5`, el **interior quemado**, donde ese gradiente es 0.
Medido sobre los 3.530 perímetros de EFFIS:

```
celdas donde la pérdida se aplica          : 30.061
  con dirección objetivo NULA              :  7.798  (25,9 %)
  en incendios de 20+ celdas               :          53,1 %

incendio cuadrado 12×12, predicciones OPUESTAS:
  pérdida con  A : 0.137057
  pérdida con −A : 0.144193      (5 % de diferencia)
  etiqueta vacía : 0.000000  grad_fn=None
```

**Eliminada** en `a178f19`.

### M5. La pérdida física de SwinV2 lee el día equivocado

`fire_mask_t0 = x[:, 0, -1:, :, :]` toma el **primer** timestep, que en `SpreadDataset`
es `t0−2`. Medido sobre los incendios de EFFIS:

```
con fuego detectado hoy (t0)                    : 3.522
  con la ventana de anteayer (t0−2) VACÍA       : 2.813  (79,9 %)
ventanas donde «alcanzable» = 0                 : 2.814  (79,8 %)
```

En 4 de cada 5 muestras la penalización se aplica a las 1.024 celdas por igual, también
a las correctas: un empujón uniforme a no predecir nada. **Eliminada** con
`train_swinv2_spread.py` en `a178f19`.

### M6. El ROS que la API devuelve es cero casi siempre

`avance_frente_m = max(0, radio_final − radio_inicial)`, con `radio_inicial` calculado
sobre el cuadrado 5×5 fabricado (2.821 m). Hacen falta **26 píxeles predichos** para que
el avance sea positivo. Medido con el modelo servido:

```
todas las muestras (n=353)      → ROS = 0 en 340  (96,3 %)
dominio con fuego mañana (n=54) → ROS = 0 en  46  (85,2 %)
```

El usuario ve «velocidad de propagación: 0 m/min», y no es una medida: es una resta mal
planteada.

### M7. Reanudación desalineada en el generador v2

`save_all_samples` reanuda contando ficheros (`if i < existing: continue`) mientras el
`except Exception` de más abajo salta una muestra **sin incrementar `saved`**. Si una
corrida falló en la muestra *k*, al reanudar se saltan muestras distintas de las
guardadas. Es el defecto que los rulings R17 y R18 cerraron para ignición en la Task 7.

### M8. CUDA y mixed precision contra la restricción global

`src/models/prop.py:411/436/456` (numeracion previa al commit) y el `--device` por
defecto de los cinco scripts de
entrenamiento. **Cerrado** en `a178f19` salvo lo que quede en `train_spread.py`.

### M9. Ninguna corrida es reproducible

Ningún entrenador de propagación llama a `torch.manual_seed` ni a
`np.random.default_rng(42)`; las augmentaciones usan `random.random()` global.

### M10. `except` que se tragan muestras sin contarlas

_Las referencias a `train_spread_v4.py` son a su estado previo al commit `a178f19`._

`train_spread_v4.py:73` (`except Exception: pass` dentro del filtro) y
`data_prop_improved.py:192-194` (si falla leer `is_fire` devuelve una máscara de ceros y el
parche se centra en mitad del mapa).

---

## 🟢 BAJOS

- **B1.** Comentarios que contradicen al código (estado previo a `a178f19`):
  `train_spread_v4.py:224` dice «Val:
  mantenemos TODOS los patches para evaluación real sin sesgo» justo encima de un
  `FireSpreadFilteredDataset(..., min_fire_pixels=1)` que filtra.
- **B2.** La lista de 11 canales duplicada en tres sitios: `legacy_spread_config.py:32`,
  `map_test_samples.py:27`, `visualize_global_grid_errors.py:53`. Verificado que las tres
  coinciden — hoy.
- **B3.** El GeoJSON recorre `range(64)` fijo y calcula el paso como
  `(max_lat − min_lat) / 64`, tratando una caja en EPSG:3035 como rejilla regular en
  lat/lon. Si el punto cae cerca del borde y la ventana se rellena para centrarse, la
  máscara deja de alinearse con `cell_bounds`.
- **B4.** `spread_stats.json` trae una clave huérfana, `wind_speed_mean`, que el
  generador actual ya no produce: el fichero no es exactamente reproducible.
- **B5.** Código muerto: `prepare_spread_patches_v2.py` calcula `cx`/`cy` cargando una
  muestra entera del disco y no los usa.
- **B6.** `main.py` construía el modelo con `hidden_dims=[32, 64, 128]`, una arquitectura
  que no coincide con ningún checkpoint guardado. **Cerrado** en `a178f19`.

---

## Lo que se comprobó y está bien

Se sospechó de estos puntos y la medición los absolvió. Constan para que no se vuelvan a
auditar:

- **El `--end-year 2020` de `compute_spread_stats.py` se aplica de verdad.** Reproducido:
  el `spread_stats.json` vivo coincide con el recálculo a 2020 con una suma de
  diferencias absolutas de **0,000015** sobre 23 variables, y se separa del recálculo a
  2024 en **6,259084**. **No hay fuga de test en la normalización.**
- **El *dropout* topográfico de SwinV2** se aplica después de normalizar, así que poner 0
  equivale a imputar la media. Correcto.
- **`fire_state` no lleva estadísticas**, se queda sin normalizar y la máscara sigue
  siendo binaria (0/1). La pérdida física no recibía valores negativos.
- **La aritmética de `area_hectares`** (1 px = 1 km² = 100 ha) es correcta.
- **Las correcciones del vector viento en las ocho augmentaciones** son algebraicamente
  consistentes entre `prepare_spread_patches.py` y `train_spread.py`.
- **El `input_channels=12` de la API** es el número correcto para ese checkpoint.

## Fuera de alcance

- Las 667 líneas de `src/models/prop_swinv2.py` **por dentro** (bloques de atención,
  *window partition*, *patch merging*). Se auditó su interfaz, su pérdida y su métrica,
  no la implementación del transformer. No está servido ni sostiene ninguna conclusión
  de la memoria.
- `src/data/data_tab.py`, de la rama tabular.

---

## Conclusión: la tarea estaba mal planteada

El modelo recibe el mapa de fuego de hoy dentro de la entrada y se le pide el mapa de
fuego completo de mañana. Copiar puntúa alto sin aprender. Arreglar el centrado, la
métrica y la paridad dejaría un modelo mejor entrenado para una tarea que **sigue siendo
trivial de aprobar copiando**.

Se midió la alternativa literal —el frente nuevo diario sobre `is_fire`— y no es
entrenable:

| | train | val | test |
|---|---|---|---|
| incendios con frente ≥1 celda | **150** | 152 | 206 |
| celdas de frente nuevo | **754** | 752 | 1.022 |
| tasa de propagación | 4,7 % | 8,0 % | **13,4 %** |

La tasa **se triplica** de train a test, y no porque ardiera más: `is_fire` es una
máscara de detecciones cuya cobertura cambia radicalmente por año (2007: 0 px; 2022:
25.861 px, casi tanto como los catorce años de train juntos, 31.355). El split temporal
deja casi toda la densidad de datos en validación.

### La tarea nueva

Unidad de muestra: **un incendio** de `effis_fire_events.parquet` — área quemada real,
no detecciones sueltas.

Etiqueta: **la huella de EFFIS menos las celdas que ya ardían en `t0`**. Las casillas
nuevas. No la huella entera: el **74,6 %** de ella ya estaba ardiendo, y predecirla
regalaría tres cuartas partes del acierto — el mismo defecto, más pequeño.

| | train | val | test |
|---|---|---|---|
| incendios | 2.147 | 801 | 585 |
| huella total (celdas) | 18.531 | 8.652 | 3.986 |
| ya ardían | 13.660 | 6.750 | 2.829 |
| **casillas NUEVAS** | **4.871** | **1.902** | **1.157** |
| incendios con ≥1 nueva | 1.844 (86 %) | 704 (88 %) | 496 (85 %) |

Casillas nuevas por incendio: mediana 2, p90 4, máx 29. Prevalencia en la ventana 32×32:
**0,22 %**.

Seis veces más positivos que la alternativa diaria, y sin regalo.

**El horizonte:** EFFIS asigna toda la huella a la fecha de inicio, así que la etiqueta
no declara cuántos días cubre. Medido cruzando cada perímetro con las detecciones
diarias: el **73,5 %** de los incendios arde **un solo día** (mediana 1, media 1,44,
p99 6, máx 10; el 10 % más grande, mediana 2). El horizonte implícito es de un día para
tres de cada cuatro incendios.

**La ventana:** 32×32 celdas centrada en el centroide de las detecciones dentro del
perímetro. El **99,9 %** de los perímetros cabe. El **99,2 %** de los incendios tiene al
menos una detección dentro, y ese centro difiere del centroide del perímetro en 0,47
celdas de mediana (máx 1,1), así que `fire_state` puede ser el fuego **real**, no el
cuadrado fabricado que sirve la API hoy.

**Los canales:** las 23 de `SPREAD_FEATURES` más `fire_state`. Fuera quedan
`hydric_stress` y `solar_risk`, las dos sintéticas del checkpoint heredado.

**La salida:** un mapa de probabilidad de 32×32 — p(esta celda arderá y hoy no arde) —
**calibrado sobre validación** y verificado con curva de fiabilidad, más un umbral
congelado que viaja dentro del checkpoint para poder dibujar también un contorno
binario.

**Las líneas base:** quemar lo detectado (el suelo), dilatación calibrada por distancia
(el rival de verdad) y logística por píxel con distancia, alineación con el viento,
pendiente, FWI y combustible (el equivalente de la logística de píxel central de
ignición). Si el modelo no bate a la dilatación, no aporta — y puede batirla, porque la
dilatación es isotrópica y el modelo ve el viento.

**La capacidad:** con 4.871 celdas positivas, `hidden_dims=[64,128]` son 1.381.413
parámetros. Se propone `[32,64]` (360.213) como configuración base, decidiendo entre
ambas con validación en vez de por inercia.

---

## Cómo reproducir

Con el volumen montado y `DATACUBE_PATH` / `IBERFIRE_PROCESSED_DIR` definidos en `.env`.

| medición | dónde |
|---|---|
| IoU del modelo servido y de la persistencia (C1) | reconstruir el test con `SpreadDataset(feature_vars=SPREAD_CHANNELS[:11], crop_size=224)`, recortar el centro 32×32, normalizar con `SPREAD_STATS` |
| inflado de la métrica (C2) | contar `y_sum == 0` y aplicar `(inter+1e-6)/(union+1e-6)` |
| centrado de parches (C3) | por cada día con ≥5 px, centroide de `is_fire` y contar fuego en ±16 y ±112 |
| signo del viento (C4) | comparar `data_fetcher.py:448` con `data_prop_improved.py:312` |
| persistencia sobre `is_fire` (C6) | `scripts/baseline_persistence.py` cambiando la etiqueta |
| hashes de checkpoints (A1) | `shasum -a 256 models/*.pth` |
| parche corrupto (A2) | alterar bytes de un `.pt` y cargarlo con `PatchDataset` |
| procedencia de las stats (absuelto) | `scripts/compute_spread_stats.py --end-year 2020 --output /tmp/a.json` y comparar |
| inventario de EFFIS (conclusión) | `effis_fire_events.parquet` agrupado por `fire_id`, cruzado con `is_fire` en `t0` |

---

## Reflexión

Tres de los seis críticos son la misma clase de error: **un número medido sobre un
dominio y presentado como si fuera de otro**. El IoU del modelo frente a una persistencia
de otro dominio y otra etiqueta; una métrica de validación promediada sobre muestras
vacías; unos parches llamados «centrados en fuego» que no lo están. Ninguno se detecta
leyendo el código: los tres exigían ejecutar.

El segundo patrón es el silencio. `PatchDataset` devuelve ceros, el filtro hace `pass`,
la API cae a `"DUMMY"`, `_load_sample` devuelve una máscara vacía, la pérdida direccional
devuelve un tensor sin grafo. Cada uno por separado parece defensivo. Juntos hacen que el
estado de un disco averiado pueda decidir qué checkpoint se guarda.

Y el tercero es de método: la auditoría de ignición corrigió el signo del viento «en
todos los sitios», y el test que lo fija se llama así. Pero el único camino que sirve el
modelo no estaba entre esos sitios, y ningún test lo ejecuta. Un test que declara cubrir
«todos los caminos» debe enumerarlos, o no declararlo.
