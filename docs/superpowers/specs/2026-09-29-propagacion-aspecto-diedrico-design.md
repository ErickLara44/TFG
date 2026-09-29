# Propagación: orientación completa y augmentación diédrica — diseño

Fecha: 2026-09-29
Estado: **pendiente de revisión del usuario.**

## Por qué existe esta spec

El modelo servido (`models/spread_effis_v1.pth`) saca **AUPRC 0,55465 en test**, 3,43x la
línea base más fuerte (`xgboost_rico`, 0,16157) y 268x el azar (la prevalencia, 0,00207).
El tutor considera que 0,5 es bajo.

Esta spec **no discute esa valoración** — el usuario eligió explícitamente atacar el
número, no el marco de comparación. Se deja constancia de lo medido por si se retoma:
`huot2022` (*Next Day Wildfire Spread*, IEEE TGRS, el conjunto de referencia de esta
tarea) reporta en su Tabla II **AUC-PR 0,284** para su red neuronal, 0,225 para Random
Forest y 0,115 para persistencia, y su etiqueta es la **máscara de fuego completa** en
t+1 — incluye las celdas que ya ardían, que es justo el 74,6 % que esta tarea descarta.
Ese dato además cierra el campo `comparacion_profundo_vs_tabular:
"texto_completo_pendiente"` del registro `huot2022` en `outputs/prisma_revision.json`.

### El diagnóstico: está limitado por datos, no por capacidad

De `outputs/historial_spread.json`, 40 épocas:

| | época 1 | época 19 | época 40 |
|---|---|---|---|
| pérdida de train | 0,9641 | 0,0453 | 0,0269 |
| AUPRC de val | 0,02351 | 0,55400 | 0,56190 |

La pérdida de train sigue cayendo mientras el AUPRC de val se estanca en ~0,56 desde la
época 19. **Más épocas, más parámetros o una loss más sofisticada no mueven esto.** Lo
que queda es añadir información o añadir un prior correcto.

### Lo que hay que añadir

`src/features.py` registra y usa **tres** de las nueve variables de orientación:
`aspect_4` (SE), `aspect_5` (S), `aspect_6` (SO). El datacubo trae las nueve.

Medido sobre `datacube_static.nc`, 1.092.960 celdas válidas:

| | media de la fracción |
|---|---|
| los 8 sectores juntos | 0,5806 |
| `aspect_NODATA` (llano, sin orientación) | 0,3645 |
| **los 3 que ve el modelo hoy (`4+5+6`)** | **0,2362** |

El modelo ve hoy **el 41 % de la orientación definida y nada del terreno llano**, que es
el 39,5 % de las celdas. Y el SHAP (`outputs/shap_propagacion.json`) dice que la
topografía es lo que más pesa: `slope_mean` es el canal nº1 (0,0650) y `aspect_5`,
`aspect_4` y `aspect_6` son el nº2, nº4 y nº5.

Quedarse con las caras sur es la elección correcta para **ignición** — son las más secas.
Para **propagación** no: el fuego sube por la ladera mire donde mire.

### Y lo que eso desbloquea

El comentario de `scripts/train_spread.py:62-69` explica que la augmentación está limitada
al espejo horizontal **porque no hay canal para el este**. Con los ocho sectores, el grupo
diédrico completo (4 rotaciones × 2 espejos) pasa a ser exactamente representable.

Eso **no son x8 datos**: son los mismos 2.141 incendios. Lo que impone es que la física
del fuego es **equivariante a rotación**, que es un prior correcto y fuerte. En régimen de
pocos datos suele valer; no está garantizado.

## Restricción vinculante

Del proyecto, sin excepciones:

- `DATACUBE_PATH` e `IBERFIRE_PROCESSED_DIR` por entorno, **nunca rutas absolutas ni
  relativas fijas**.
- **Sólo MPS.** Nada de CUDA ni `torch.cuda.amp`.
- Split temporal: train ≤2020, val 2021-2022, test 2023-2024.
- **Prohibido `try/except` que devuelva un valor por defecto plausible.** Un fallo debe
  fallar.

## Criterio de éxito, y cómo se decide

Checkpoint nuevo `models/spread_effis_v2.pth`. El v1 **no se toca ni se borra**.

**Éxito = AUPRC de validación > 0,57068**, la del v1. Todas las decisiones —arquitectura,
épocas, SWA, TTA, umbral— se toman **en validación**. Test se mide **una sola vez**, al
final, con el umbral ya congelado, y se reporta suba o no suba.

### Declaración de contaminación

Durante la sesión de diagnóstico del 2026-09-29 se midió el conjunto de **test** del v1 a
nueve umbrales distintos (0,99037 a 0,50), y se midió el recall de test partido por
geometría (4-vecindad 0,7427 / diagonal 0,4388). Esos números están en el historial de la
conversación y **no fundamentan ninguna decisión de esta spec**: el criterio de éxito, la
elección de canales y el criterio de umbral salen todos de validación o del datacubo.

Se escribe aquí porque el tribunal puede preguntar y porque la auditoría del 2026-09-23
existe precisamente por haber ajustado un umbral sobre el conjunto que se reportaba.

## Diseño

### 1. Canales: orientación completa

`SPREAD_FEATURES` pasa de **23 a 29** variables. Las tres que ya están (`aspect_4`, `5`,
`6`) se quedan donde están; se **añaden las seis que faltan**: `aspect_1`, `aspect_2`,
`aspect_3`, `aspect_7`, `aspect_8` y `aspect_NODATA`. El resultado es el grupo completo
`aspect_1` … `aspect_8` más `aspect_NODATA`.

Con `fire_state`, el tensor de entrada pasa de **24 a 30 canales**: `x` queda
`(3, 30, 32, 32)`.

Las seis nuevas hay que declararlas en `REGISTRY` como las tres existentes:
`Kind.STATIC`, unidad `"fraction"`, rango `0.0`–`1.0`.

El orden dentro de `SPREAD_FEATURES` debe dejar los ocho sectores **contiguos y en orden
de brújula**, porque la permutación de la sección 2 es un desplazamiento cíclico sobre ese
bloque. `aspect_NODATA` va fuera del bloque.

`aspect_NODATA` entra por dos razones: es el 39,5 % de las celdas válidas, y es
**invariante a rotación** (el terreno llano sigue llano al girar), así que no interfiere
con la sección 2.

**No hay que reingestar el cubo.** Las nueve variables ya están dentro de `IberFire.nc`
(261 variables, comprobado). `VARIABLES_DINAMICAS` de `src/ingesta/cubo.py` solo recoge
las `Kind.DYNAMIC`, así que añadir estáticas no altera el ensamblado mensual.

### 2. La transformación diédrica

Sustituye al espejo horizontal actual en `MuestrasSpread.__getitem__`. Ocho
transformaciones exactas: identidad, 3 rotaciones de 90°, y las cuatro anteriores
compuestas con el espejo horizontal.

Por cada una:

| qué | cómo se transforma |
|---|---|
| la imagen (`x`, `y`, `mascara`) | `rot90` / `flip` sobre los ejes espaciales |
| los 8 sectores de aspecto | permutación cíclica; 90° = desplazar **2** posiciones. **El signo del desplazamiento (+2 o −2) no se supone: lo fija la medida de la sección 3.** |
| `aspect_NODATA` | invariante |
| `(wind_u, wind_v)` | rotación de vector; el espejo en x cambia el signo de `wind_u` |
| el resto de canales | invariantes (escalares: FWI, NDVI, pendiente, elevación, distancias, CLC, meteorología) |

Como hoy, la augmentación es **solo de train**. Val y test se leen sin transformar.

No se materializan en RAM: se aplican en `__getitem__` sobre el índice, igual que el
espejo actual. El coste en memoria no cambia (~1,25 GB con 30 canales).

### 3. La puerta de verificación de la convención

**Esta es la parte crítica del diseño.**

La convención deducida es `1=N, 2=NE, 3=E, 4=SE, 5=S, 6=SO, 7=O, 8=NO`, horario desde el
norte. Sale de dos sitios independientes: `src/data/preprocessing.py:93` suma
`aspect_4,5,6` como `south_aspect` para el riesgo solar, y el comentario de
`scripts/train_spread.py:62-69` dice que el espejo horizontal intercambia SE↔SO dejando S
fijo.

**No se da por buena.** Si la permutación está girada o invertida, el entrenamiento **no
falla**: converge igual y aprende física falsa, y el único síntoma sería "no ha subido" —
indistinguible de que el prior no sirviera.

Antes de entrenar, un test deriva la orientación del **gradiente de `elevation_mean`** en
el propio datacubo y comprueba, celda a celda sobre una muestra amplia, qué canal
`aspect_k` corresponde a qué sector real de la brújula. **Si no cuadra con la convención
supuesta, el plan se detiene en ese punto** y se corrige la permutación con lo que diga la
medida.

Un segundo test comprueba la propiedad algebraica: aplicar las 8 transformaciones a una
muestra sintética y verificar que el grupo cierra (dos rotaciones de 90° = una de 180°,
etc.) y que la identidad se recupera.

### 4. SWA en lugar de "mejor época"

La meseta de validación es ruidosa: entre la época 19 y la 40 el AUPRC oscila entre
0,55400 y 0,57068 sin tendencia. Quedarse con el máximo es **quedarse con el pico del
ruido**, y explica parte de la brecha val 0,57068 / test 0,55465 que la spec anterior
atribuyó a ausencia de sobreajuste.

Se promedian los pesos de la meseta (Stochastic Weight Averaging) en lugar de guardar el
argmax.

**Detalle de corrección, no opcional:** el decoder de `RobustFireSpreadModel` lleva
`BatchNorm2d`. Promediar pesos deja las estadísticas de BN desfasadas, así que hace falta
la pasada de `torch.optim.swa_utils.update_bn` sobre el cargador de train después de
promediar y **antes** de evaluar. Sin eso el modelo promediado mide peor de lo que es.

El SWA devuelve **un solo** `state_dict`, así que encaja con el contrato de
`src/models/spread_checkpoint.py` sin tocarlo. Un ensemble de semillas no: `OBLIGATORIAS`
pide `model_state_dict` en singular, y cinco pesos romperían el contrato y la API. Por eso
SWA y no ensemble.

### 5. TTA: todo o nada

Promediar las 8 transformaciones en inferencia (aplicar, predecir, deshacer, promediar).

**Condición vinculante:** o se usa en validación, en test y en la API, o en ninguno de los
tres. Si el umbral se congela en val sin TTA y luego se sirve con TTA, la distribución de
scores cambia y **el umbral no transfiere** — que es la misma clase de fallo que cerró la
auditoría.

Se mide en validación y se adopta solo si sube.

**La API queda fuera del alcance de este plan** (decisión del usuario, 2026-09-29: se
actualiza más tarde). Eso no anula la condición, la aplaza: si se adopta TTA, el
checkpoint v2 **no es servible** hasta que la API lo aplique también. Para que eso no se
pierda, si se adopta TTA se guarda `tta: true` dentro del checkpoint y el cargador de
`src/models/spread_checkpoint.py` **falla** si la ruta de servicio no lo implementa. Un
checkpoint que se sirve con un preprocesado distinto del que fijó su umbral es el mismo
defecto que cerró la auditoría, y aquí no puede depender de que alguien se acuerde.

### 6. Umbral

Igual que hoy: `umbral_por_f1` sobre validación, una sola vez, congelado dentro del
checkpoint, y `evaluate_spread.py` lo **lee**.

Nota medida durante el diagnóstico: el máximo de F1 en esa meseta es plano, y la rejilla
de 60 cuantiles frente a una de 400 da umbrales distintos (0,99037 vs 0,99316) con
recalls de test que difieren en 5 puntos. **La rejilla se sube a 400 puntos** para que el
umbral no dependa de la resolución del barrido. Esto no cambia el protocolo, solo su
precisión numérica.

## Alcance de ficheros

| fichero | cambio |
|---|---|
| `src/features.py` | registrar 6 estáticas nuevas; `SPREAD_FEATURES` 23 → 29 |
| `scripts/compute_spread_stats.py` | recalcular `spread_stats.json` con los canales nuevos |
| `scripts/prepare_spread_patches.py` | regenerar a **directorio nuevo** `patches/spread_effis_v2`; el v1 intacto |
| `scripts/train_spread.py` | grupo diédrico, SWA + `update_bn`, rejilla de umbral a 400 |
| `scripts/evaluate_spread.py` | TTA si se adopta |
| `src/models/spread_checkpoint.py` | solo si se adopta TTA: guardar y exigir `tta` (sección 5) |
| `tests/` | dos tests nuevos (sección 3) + los guardianes que salten |

**Fuera de alcance de este plan**, por decisión del usuario del 2026-09-29:
`src/api/inference.py` y `src/api/legacy_spread_config.py`. La API se actualiza en un
trabajo posterior; hasta entonces sigue sirviendo el v1, que es lo que ya hace. La
condición de la sección 5 se mantiene viva por la vía del contrato del checkpoint, no por
la memoria de nadie.

Guardianes que van a saltar, y está bien que salten: **`test_features.py`** (el recuento
de canales está clavado a 23) y **`test_spread_stats_coverage.py`** (hasta que se
regeneren las estadísticas).

`test_ingesta_cubo.py` y `test_no_duplicate_feature_lists.py` **no** deberían saltar: el
aspecto es `Kind.STATIC`, así que `VARIABLES_DINAMICAS` sigue siendo 18, y la otra
comprobación es de identidad de listas, no de contenido. El plan verifica que efectivamente
no saltan; si lo hacen, la suposición de que esto no toca la ingesta era falsa y hay que
parar.

**Aviso de estado del árbol:** `src/api/inference.py` está modificado sin commitear en la
rama actual (`feat/ingesta-2025-2026`). Al quedar la API fuera de alcance, este plan **no
lo toca ni lo commitea**: se deja tal cual está.

## Riesgos

| riesgo | mitigación |
|---|---|
| **La permutación girada enseña física falsa en silencio** | La puerta de la sección 3. Es un bloqueo duro, no un aviso. |
| El techo real es ruido de etiqueta de los perímetros diarios de EFFIS (4.839 celdas positivas en train) | No se puede mitigar. Si no sube, **se escribe que no sube, con sus números** — para la memoria vale igual que si subiera. |
| El disco externo se desconecta durante la regeneración de parches | `pendientes()` en `src/data/spread_effis.py` ya salta los ficheros escritos: una corrida cortada se reanuda. Y las estáticas que faltaban ya están en el cubo, así que no hay reingesta. |
| Las 8 transformaciones cuadruplican el coste por época | Se compensa con menos épocas necesarias; y el dataset sigue precargado en RAM una sola vez. |

## Lo que se descartó, y por qué

**Atacar la diagonal como vía propia** (loss ponderada por geometría, convoluciones
diagonales dedicadas). Medido en test durante el diagnóstico: solo hay **98 positivas
diagonales de 1.124** (8,7 %). Con recall diagonal perfecto se ganarían ~5 puntos de
recall y bastante menos de AUPRC. La palanca es pequeña, y la sección 1 ya ataca la
diagonal por la vía correcta — dos de las cuatro orientaciones diagonales (NE y NO) hoy ni
existen como canal.

**Ensemble de semillas.** Rompe el contrato del checkpoint y la API. SWA da el mismo tipo
de estabilización con un solo `state_dict`.

**Más épocas, más capacidad, loss focal/Tversky/Lovász.** La curva de la sección "el
diagnóstico" dice que el modelo ya ajusta train y se estanca en val. Son palancas para un
problema de capacidad, y este no lo es.
