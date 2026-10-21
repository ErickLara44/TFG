# CNN y LSTM como ablaciones de la ConvLSTM — diseño

Fecha: 2026-10-21
Estado: **pendiente de revisión del usuario.**

## Por qué existe esta spec

El objetivo específico de `docs/memoria/introduccion.tex:185` promete entrenar y comparar
**Random Forest, XGBoost, CNN, LSTM y ConvLSTM**. Tres de los cinco están evaluados:

| Modelo | Estado |
|---|---|
| Random Forest | evaluado: `random_forest_central`, AUPRC test 0,7781 (ignición) |
| XGBoost | evaluado: cuatro variantes, la mejor `xgboost_parche` 0,8512 (ignición) |
| ConvLSTM | evaluada en ignición (0,7438) y en propagación (0,5547) |
| **CNN** | no existe |
| **LSTM** | no existe |

El usuario confirma que la CNN y la LSTM **son obligatorias** — no vale reescribir el
objetivo. Esta spec las define y fija cómo se entrenan y se comparan.

### Decisiones tomadas por el usuario

1. **En las dos tareas**, ignición y propagación.
2. **Como ablaciones de la ConvLSTM** (enfoque A), no como arquitecturas de manual: todo
   idéntico a la ConvLSTM de cada tarea salvo el núcleo. Así la diferencia entre filas
   se puede atribuir a la estructura espacial o temporal, no a una cabeza, un entrenador
   o unos hiperparámetros distintos.
3. **La LSTM de propagación ve la geometría del frente** (los 5 rasgos que ya usan la
   logística y los XGBoost por píxel), no solo la serie de su píxel. Una LSTM ciega no
   puede saber dónde está el fuego: las casillas a predecir no ardían en t0.
4. **Ignición**: la CNN con parada temprana (`--paciencia 3`) porque cada época cuesta
   lectura de disco; la LSTM desde una caché de series centrales.

### El diseño 2×2

| | sin espacio | con espacio |
|---|---|---|
| **sin tiempo** | XGBoost / RF de píxel central (ya medidos) | **CNN**: último día, parche entero |
| **con tiempo** | **LSTM**: serie de 3 días de un píxel | ConvLSTM (ya medida) |

Frase para la memoria: **la CNN es la ConvLSTM sin recurrencia; la LSTM es la ConvLSTM
con kernel 1×1.**

### Lo medido el 2026-10-21 que condiciona el diseño

- Parches de ignición en `patches_temporal_strict_FULL`: **94.365 / 24.309 / 13.059**,
  cada uno `(3, 37, 64, 64)` float32. Lectura: **51 ms por parche** → ~80 min por época
  solo de lectura en train, ~20 min en val. 15 épocas de CNN serían ~25 h.
- Muestras de propagación en `patches/spread_effis`: **2.141 / 771 / 584**, se precargan en
  RAM. ~20 min por corrida.
- **El entrenador de propagación de HEAD ya no reproduce el modelo entregado.** El v1
  (`models/spread_effis_v1.pth`, el de la memoria) se entrenó con 23 variables y un espejo
  que intercambia `aspect_4↔aspect_6` (código en `ece38f7:scripts/train_spread.py`). HEAD
  usa 29 variables y el espejo corregido. Las semillas 1–3 del v1 se corrieron en un
  worktree temporal (`/private/tmp/v1-semillas`) que ya no existe.

## 1. Ignición

### 1.1 Modelos (`src/models/ignition.py`)

Los dos aceptan la **misma entrada que la ConvLSTM**, `(B, T, C, H, W)`, y devuelven el mismo
`{"ignition": logit}`. El entrenador, el evaluador y los exportadores no distinguen el tipo
de entrada; cada modelo toma lo que le corresponde dentro de su `forward`.

**`IgnitionCNN`**
- Usa solo `x[:, -1]`: el último día, 37 canales, 64×64.
- Dos bloques `Conv2d 3×3 → GroupNorm(4) → ReLU → Dropout2d`, anchos `[64, 128]`, con el
  mismo `AvgPool2d(2)` entre ellos que `MultiScaleConvLSTM`. Mismo `dropout`.
- Después, **idéntico** a `RobustFireIgnitionModel`: `SpatialAttention`, `pool_centrado`
  (exacto + vecindad 2×2 + regional, 6C), `feature_extractor` 768→512→256, `ignition_head`.
- Sin `TemporalAttention`: con T=1 su softmax vale 1 siempre y sus parámetros no reciben
  gradiente. Se declara en la memoria.

**`IgnitionLSTM`**
- Toma el píxel etiquetado, `x[:, :, :, H//2, W//2]` → `(B, T, 37)`. Con un parche de 64
  es el `(32, 32)` que leen `vector_central` y `pool_centrado`; con un tensor `(…, 1, 1)`
  de la caché es el `(0, 0)`. Un solo `forward` para los dos orígenes.
- Dos `nn.LSTM` apiladas, 37→64→128 (los anchos de la ConvLSTM), `Dropout` entre ellas.
- `TemporalAttention(128)` sobre las T salidas, `feature_extractor` 128→512→256,
  `ignition_head`. Idéntico a la ConvLSTM a partir de ahí.

Los tres modelos exponen `hidden_dims`, `num_input_channels` y `temporal_context` como
atributos, para que `guardar_checkpoint` no tenga que conocer el tipo.

### 1.2 Entrenador (`src/train.py`)

- `--arquitectura {convlstm,cnn,lstm}`, por defecto `convlstm`.
- `--semilla` (por defecto 42): `sembrar()` y `semilla_de_worker` la reciben en vez del
  `SEMILLA` fijo.
- `--paciencia N` (por defecto ninguna, que es el comportamiento actual de la ConvLSTM).
- `--series RUTA.npz`: entrena desde la caché de series centrales (§1.3) en vez de los
  parches. Solo válido con `--arquitectura lstm`.
- El checkpoint añade la clave **`arquitectura`**. El nombre por defecto pasa a
  `ignition_{arquitectura}_v2{etiqueta}.pth`; para `convlstm` sigue siendo exactamente
  `ignition_convlstm_v2{etiqueta}.pth`.
- **`cargar_checkpoint`, `cargar_stats` e `indices_existentes` conservan su firma**: los
  importa `scripts/export_test_predictions.py`, de la otra sesión. `cargar_checkpoint`
  construye el modelo según `ck["arquitectura"]`; si un checkpoint no trae la clave se lee
  como `convlstm`, que es lo único que existía antes. Si eso fuese falso, la carga de pesos
  es estricta y falla con las claves en el mensaje, no en silencio.
- Las métricas van a `ignition_metrics_{arquitectura}{etiqueta}.json`; las de la ConvLSTM
  siguen en `ignition_metrics_v2{etiqueta}.json`.

### 1.3 La caché de series centrales (`scripts/extraer_series_ignicion.py`)

Una sola pasada por los tres splits (~132k parches, ~1,9 h). Por parche guarda la serie
del píxel `(32, 32)`, `(3, 37)` float32, la etiqueta y el número de parche. ~58 MB en total.

- **Lectura estricta, sin sustitución**: cada fichero se reintenta con
  `ESPERAS_REINTENTO`, como `_cargar` de `scripts/baselines_ignicion.py`. Nunca se
  sustituye por un vecino (que es lo que hace `_cargar_con_reintento` del dataset y que
  cambiaría en silencio el conjunto evaluado). Los ilegibles se cuentan, se informan y por
  encima del 1 % del split se aborta.
- **Relleno de NaN idéntico al del dataset** (el mismo vector `_nan_fill`, por canal, en
  unidades crudas). **Sin normalizar**: la normalización va después de la augmentación.
- Se escribe en local, en `data/processed/series_ignicion.npz` (ya ignorado por git). El
  entrenamiento de la LSTM no toca el disco externo.

El `Dataset` de la caché aplica, por muestra y en este orden, lo mismo que
`PrecomputedIgnitionDataset`: `augment_patch` sobre `(T, C, 1, 1)` y la normalización
por canal. Sobre un píxel aislado los giros espaciales son la identidad, pero la parte que
transforma los pares seno/coseno del viento se aplica igual. Esa transformación es la que
importa conservar.

### 1.4 Evaluación en test

`scripts/evaluate_ignition.py` sin cambios de interfaz: lee el checkpoint con
`cargar_checkpoint` y recorre los **13.059 parches de test del disco**, igual que con la
ConvLSTM. La LSTM recibe el parche entero y toma el centro dentro de su `forward`. Así
el conjunto de test y el preprocesado son literalmente los mismos para los cinco modelos.

**Comprobación de la caché**: el AUPRC de validación de la LSTM calculado desde la caché
y calculado desde los parches tiene que coincidir (tolerancia 1e-6). Si no coincide,
la caché tiene un defecto y la corrida no vale.

### 1.5 Corridas

| Modelo | Semillas | Épocas | Coste estimado |
|---|---|---|---|
| CNN | 42 | máx. 15, `--paciencia 3` | 7–10 h de disco |
| LSTM | 42, 1, 2 | máx. 15, `--paciencia 3` | 1,9 h la caché, minutos por corrida |

El resto de hiperparámetros, idénticos a la ConvLSTM: `TRAINING_CONFIG` (batch 4, lr 1e-3,
weight decay 0,01), `CosineAnnealingLR`, `BCEWithLogitsLoss` con `pos_weight` medido,
selección por AUPRC de validación y umbral elegido una vez sobre el mejor estado.

La CNN guarda su mejor estado en cada época (`_parcial.pth`, ya existe). Si el disco se
cae, se cierra con `--finalizar-desde`, como la ConvLSTM.

La ConvLSTM de ignición **no se reentrena**: una semilla, 0,7438. La CNN también lleva
una sola semilla, por coste. La LSTM lleva tres porque es barata. La memoria dice esto tal
cual.

### 1.6 Hallazgo lateral: la augmentación desplaza el píxel etiquetado

Los parches miden 64×64 y no tienen centro exacto. `torch.flip` lleva el índice 32 al 31.
Medido sobre las 16 combinaciones de `augment_patch`, **solo 4 dejan el píxel etiquetado
en `(32, 32)`**. En el 75 % de las muestras de entrenamiento, la componente «exacto» de
`pool_centrado` lee un vecino a 1 km del píxel etiquetado; en validación y test (sin
augmentación) lee el correcto.

- Afecta a la ConvLSTM entregada y, por construcción, a la CNN. **No se corrige aquí**:
  corregirlo exige reentrenar la ConvLSTM (~10 h) y cambiaría el modelo de la tabla.
  **Decisión del usuario (2026-10-21): la ConvLSTM se deja para después.** Esta spec no
  la reentrena ni la toca.
- La LSTM lee de la caché el píxel etiquetado de verdad, así que **no lo sufre**. Es una
  asimetría a su favor y se declara junto a su número.
- Queda apuntado como trabajo pendiente, con la medida.

## 2. Propagación

### 2.1 Las condiciones del v1, reproducibles desde HEAD

En `scripts/train_spread.py`:

- `--rasgos {v1,v2}`, por defecto `v2` (el comportamiento actual). `v1` es la lista de 23
  de `ece38f7:src/features.py`, registrada en `src/features.py` como
  `SPREAD_FEATURES_V1`; `CANALES` se deriva de la elección.
- `--augmentacion espejo_v1`: el espejo del v1. Voltea en x, niega `wind_u` e intercambia
  `aspect_4↔aspect_6`. La permutación es **errónea a sabiendas** (la correcta es `4↔5`) y
  se replica para que las tres arquitecturas se entrenen en las condiciones del modelo
  entregado. El comentario lo dice y remite a la tabla de ablación de la memoria.
- `--datos` apunta a `patches/spread_effis` (v1, 24 canales); el control de canales de
  `MuestrasSpread` ya rechaza mezclar v1 y v2.
- `spread_stats.json` se usa tal cual. El plan comprueba que da la misma media y
  desviación para las 23 variables que la normalización con la que se entrenó el v1; si no
  coincide, la puerta §2.2 lo detectará.

La configuración v1 completa: `--rasgos v1 --augmentacion espejo_v1 --hidden 32 64
--epocas 40 --paciencia 8 --lr 1e-3 --batch 16`, sin TTA y sin SWA.

### 2.2 Puerta: reproducir el v1 antes de entrenar nada nuevo

Reentrenar la **ConvLSTM** con la configuración v1 y `--semilla 42` desde HEAD. Su AUPRC
de validación tiene que quedar **a menos de una σ (0,01346) de 0,5707**. Si no queda,
**se para** y se informa al usuario: las condiciones no son las del modelo entregado, y
comparar contra él no sería justo.

### 2.3 Modelos (`src/models/prop.py`)

Los dos devuelven `{"spread_probability": logit (B, 1, H, W)}`, que es todo lo que leen
el entrenador y el evaluador.

**`SpreadCNN`**: `RobustFireSpreadModel` con el codificador `MultiScaleFireConvLSTM`
sustituido por uno convolucional que usa **solo el último día** (24 canales). Cada escala
calcula `h = ReLU(Dropout2d(GroupNorm(4)(Conv2d 3×3(x))) + proy_1×1(x))`, con la
proyección residual 1×1 que también lleva `EnhancedConvLSTMCell`. Anchos `[32, 64]` y el
mismo `MaxPool2d(2)` entre escalas. El codificador devuelve el mismo formato `[timesteps][escalas]` (con un único
timestep), así que el bloque direccional, la atención, el decodificador y la cabeza son
los del modelo original sin tocar una línea.

**`SpreadLSTM`**: una `nn.LSTM` **por píxel**, sin ninguna convolución espacial aprendida.
- La serie de 3 días de los 24 canales del píxel, `(B·H·W, 3, 24)`. Dos LSTM apiladas,
  24→32→64.
- A la última salida se le concatenan los **5 rasgos del frente** de ese píxel
  (distancia al fuego, alineación con el viento, celdas ardiendo en 3×3, 5×5 y 7×7) →
  `Linear 69→32 → ReLU → Dropout → Linear 32→1` → se devuelve a `(B, 1, H, W)`.
- Los rasgos los calcula el `Dataset` sobre los valores **crudos y ya augmentados** (como
  `rasgos` de las líneas base) y se normalizan con media y desviación medidas en train.
  Viajan como 5 canales extra repetidos en los tres instantes, para que el tensor siga
  siendo `(T, C, H, W)`: la LSTM lee solo los 24 primeros y la cabeza toma los 5 del
  último instante. Esas medias y desviaciones se guardan en el checkpoint para que la
  evaluación aplique exactamente lo mismo.
- En la memoria se dice así: «sin espacio» significa **sin convolución aprendida**. Los
  rasgos del frente sí resumen la vecindad, igual que para la logística y los XGBoost por
  píxel.

### 2.4 Una mina en las líneas base: índices de canal escritos a mano

`scripts/baselines_spread.py:52` fija `SLOPE, CLC_FOREST, …, WIND_U, WIND_V, FWI, NDVI =
1, 5, 6, 14, 15, 16, 18, 19`. Solo son correctos con la lista de 23. Con la de 29 que
tiene HEAD, `WIND_U = 15` cae en `dist_to_waterways_mean`, y volver a correr las líneas base
daría números erróneos sin un solo aviso.

- `rasgos` pasa a `src/models/spread_baselines.py` como `rasgos_por_pixel(x, fuego,
  canales)`, que **busca los canales por nombre** y falla si falta alguno.
- `scripts/baselines_spread.py` la importa. Un test fija que, con la lista v1, devuelve
  **exactamente** lo mismo que la función antigua (copiada al test como referencia).
- `SpreadLSTM` usa los 5 primeros rasgos de esa misma función: la LSTM y la logística ven
  la misma geometría por construcción, no por una copia parecida.

### 2.5 Checkpoint y evaluación

- `guardar_checkpoint` recibe `arquitectura` y, para la LSTM, las estadísticas de los
  rasgos. `OBLIGATORIAS_AL_GUARDAR` añade `arquitectura`. Al cargar no se exige: los
  checkpoints anteriores son todos ConvLSTM, y la carga estricta de pesos fallaría si no lo
  fueran.
- `scripts/evaluate_spread.py` construye el modelo según `arquitectura`, carga las
  muestras con los rasgos si es la LSTM y escribe donde diga `--out`.

### 2.6 Corridas

| Modelo | Semillas | Corridas |
|---|---|---|
| ConvLSTM v1 | 42 (puerta), 1, 2, 3 | 4 |
| CNN | 42, 1, 2, 3 | 4 |
| LSTM | 42, 1, 2, 3 | 4 |

Las 12 corridas, ~20 min cada una, **≈ 4 h**. Cada una lee las muestras una vez al
arrancar. Las de la ConvLSTM se necesitan porque de las semillas 1–3 solo hay AUPRC de
validación (sus checkpoints no están en `models/`), y la comparación de test necesita las
cuatro.

Se reporta, por arquitectura, **media ± σ** de AUPRC en validación y en test, y además
precisión, recall, F1 e IoU al umbral congelado. El 0,5547 del checkpoint entregado no se
toca: es uno de los cuatro de la ConvLSTM.

## 3. Lo que entra en la memoria

- **Ignición**: dos filas más en `tab:ignicion_lb` y `tab:confusion` (la LSTM con media
  ± σ de tres semillas), y en `figuras/a2_auprc_ignicion.pdf` (su script lee los nuevos
  JSON). Un párrafo que lea el 2×2 junto a la escalera tabular.
- **Propagación**: una tabla CNN / LSTM / ConvLSTM con media ± σ, junto a las líneas base.
- **Desarrollo**: la descripción de las dos arquitecturas como ablaciones, con la frase
  del kernel 1×1.
- **Limitaciones**: una sola semilla en CNN y ConvLSTM de ignición; el desplazamiento del
  píxel etiquetado (§1.6); la permutación v1 replicada a propósito (§2.1).
- `introduccion.tex` no cambia: el objetivo pasa a ser cierto tal y como está escrito.

**Coordinación**: `resultados.tex` y `desarrollo.tex` los está editando otra sesión
(`iberfire-f4`). Los cambios en la memoria se le envían o se aplican después de
sincronizar con ella, nunca en paralelo. El código, en cambio, no tiene conflicto: esa sesión
no toca `src/models/` ni `src/train.py`.

## 4. Tests

Todo con datos sintéticos; no necesitan el disco salvo donde se indica.

- Forma de salida de los cuatro modelos nuevos, y que aceptan `(B, T, C, H, W)`.
- **La CNN no ve el tiempo**: cambiar `x[:, :-1]` no cambia la salida.
- **La LSTM no ve el espacio**: en ignición, cambiar cualquier píxel que no sea el
  etiquetado no cambia la salida; en propagación, cambiar los canales de un píxel solo
  cambia la salida de ese píxel (con los rasgos del frente fijos).
- `IgnitionLSTM` da la misma salida sobre el parche entero que sobre su `(…, 1, 1)`.
- `cargar_checkpoint` de ignición: lee un checkpoint sin `arquitectura` como ConvLSTM;
  reconstruye la arquitectura correcta para cada una de las tres; las firmas no cambian.
- `guardar_checkpoint` de propagación rechaza un checkpoint sin `arquitectura`.
- La caché: lectura estricta (un ilegible no se sustituye), relleno de NaN igual al del
  dataset, y abortar por encima del 1 %.
- `espejo_v1` reproduce bit a bit el `__getitem__` de `ece38f7` sobre una muestra sintética.
- `rasgos_por_pixel` con la lista v1 = la función antigua; con la lista v2 lee `wind_u` de
  verdad.
- `--semilla`: misma semilla, mismos pesos; semillas distintas, distintos.
- La suite entera (459 + nuevos) con `DATACUBE_PATH` montado antes de cada commit que
  toque código compartido.

## 5. Fuera de alcance

- La API (`src/api/`), como en las specs anteriores.
- Reentrenar la ConvLSTM de ignición o corregir el desplazamiento del centro (§1.6).
- Calibración isotónica de cualquiera de los modelos nuevos.
- Ajuste de hiperparámetros de la CNN o la LSTM: una ablación con hiperparámetros propios
  dejaría de ser una ablación.

## 6. Criterio de éxito

Que las dos tablas de la memoria tengan las filas de CNN y LSTM, medidas con el mismo
protocolo que el resto, **sea cual sea el resultado**. Si la CNN o la LSTM superan a la
ConvLSTM, eso se escribe; si quedan por debajo de XGBoost, también. No hay un número que
haya que alcanzar.
