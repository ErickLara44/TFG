# Instrucciones para auditar el modelo de propagación

Pega esto en la sesión nueva.

---

Actúa como científico de datos y machine learning engineer senior. Quiero una
**auditoría del modelo de propagación** de IberFire (mi TFG sobre predicción de
incendios en la Península Ibérica).

## Antes de tocar nada

1. Lee `ignition_pendiente.md` y `docs/resultados_v2.md`. La auditoría del
   modelo de **ignición** ya está hecha y te dan el estándar de rigor que
   espero, además de los defectos que ya aparecieron una vez y probablemente
   se repitan aquí.
2. Lee el ledger de aquella sesión:
   `.superpowers/sdd/2026-09-22-modelo-y-protocolo-ignicion/progress.md`.
   Tiene 36 rulings con su razonamiento. No repitas decisiones ya tomadas.
3. Usa la skill `superpowers:brainstorming`. Esto es arquitectural: no empieces
   a escribir código ni un plan hasta que hayamos acordado el diseño.

## Restricciones del proyecto (vinculantes)

- `DATACUBE_PATH` por entorno, **nunca rutas absolutas**
- **Solo MPS. Nada de CUDA ni `torch.cuda.amp`**
- Split temporal: train ≤2020, val 2021-2022, test 2023-2024
- **Prohibido `try/except` que devuelva un valor por defecto plausible.** Un
  fallo debe fallar, no degradarse en silencio
- `np.random.default_rng(42)`, nunca `np.random.*` global
- Tests nuevos con docstring explicando QUÉ DEFECTO fijan; comentarios y
  nombres de test en español sin acentos
- Un commit por tarea, mensajes en inglés con prefijo convencional

## El disco externo se desconecta

Aloja `IberFire.nc` y los parches. Se cayó **dos veces** el 2026-09-23, una de
ellas matando 11 horas de entrenamiento. Compruébalo con
`ls "/Volumes/Erick /fireeye"` antes de lanzar nada largo.

Sin disco: `170 passed, 8 skipped`. Para trabajar sin él, exporta
`IBERFIRE_PROCESSED_DIR` y `DATACUBE_PATH` a un directorio local vacío.

`scripts/verify_patches.py` documenta que el volumen tiene el mapa de objetos
de APFS dañado y que **`torch.load` no detecta la corrupción**: un `.pt` con
bytes alterados devuelve un tensor con la forma correcta y valores mal.

## Punto de partida: lo que ya encontré sin auditar

No lo des por bueno. **Verifica cada punto ejecutando**, no leyendo.

### Seis entrenadores divergentes

```
scripts/train_spread.py        scripts/train_spread_v3.py
scripts/train_spread_v2.py     scripts/train_spread_v4.py
scripts/train_swinv2_spread.py
src/models/prop.py:394  train_robust_spread_model
```

Ignición tenía tres y se unificaron en uno. Aquí hay seis.

### CUDA y mixed precision, contra la restricción global

```
src/models/prop.py:411  'cuda' if torch.cuda.is_available()
src/models/prop.py:436  torch.cuda.amp.GradScaler()
src/models/prop.py:456  torch.cuda.amp.autocast()
```

### El modelo se elige por IoU a un umbral fijo de 0,5

```
scripts/train_spread_v4.py:148  preds = (y_pred > 0.5).float()
scripts/train_spread_v4.py:260  if v_iou > best_iou: torch.save(...)
```

Nadie justifica ese 0,5. En ignición el defecto equivalente era elegir por F1
con el umbral móvil; aquí está congelado sin argumento.

### El checkpoint servido no lleva metadatos

`torch.save(model.state_dict(), ...)` guarda un `OrderedDict` pelado: sin
umbral, sin número de canales, sin arquitectura. Por eso
`src/api/inference.py:137` **hardcodea** `input_channels=12`, con un comentario
que admite que debería ser 30.

### La API sirve un checkpoint distinto del que documentan los resultados

| | fichero | fecha |
|---|---|---|
| `resultados_spread_v1.md` documenta | `spread_v1_valIoU0536_testIoU0289.pth` | 26 feb |
| `src/api/inference.py:128` sirve | `best_convlstm_v4_spread.pth` | 25 feb |

Tamaños distintos. **Los resultados publicados no son los del modelo que se
sirve.** Confírmalo y mide qué da realmente el que se sirve.

### Degradación silenciosa en la API

`src/api/inference.py:150` tiene un `except Exception` que asigna
`__spread_model = "DUMMY"`. Un fallo de carga se convierte en un modelo falso
que sigue respondiendo.

### El IoU 0,2884 no es comparable con la persistencia

Ya medido en la sesión anterior (ruling R28):

| | IoU | dominio |
|---|---|---|
| persistencia `fire(t+1)=fire(t)` | 0,0522 | raster de toda España, 632 días |
| ConvLSTM v1 | 0,2884 | parches 32×32 centrados en fuego, sólo `y_sum > 0` |

El segundo **excluye los días de extinción**, que son justo los que la
persistencia puntúa 0,0. Para una comparación válida hay que recalcular la
persistencia sobre el dominio de parches. Está en
`scripts/baseline_persistence.py` y en `outputs/baseline_persistence.json`.

## Lo que quiero de ti

1. **Verifica esos ocho puntos ejecutando código**, y descarta los que no se
   sostengan. En la auditoría de ignición yo mismo afirmé dos cosas falsas que
   tuve que retractar: prefiero que me corrijas a que me des la razón.
2. **Busca lo que yo no he mirado**: `src/data/data_prop_improved.py` (722
   líneas), `src/models/prop_swinv2.py` (667) y la generación de parches
   (`prepare_spread_patches.py` y `_v2.py`). Ninguno se auditó.
3. Presta atención especial a estos patrones, que aparecieron repetidamente en
   ignición:
   - **tests que no pueden fallar** (salieron ocho)
   - **fuentes de verdad duplicadas**
   - **fugas de datos** entre train/val/test
   - **métricas medidas sobre un dominio y presentadas como si fueran de otro**
4. Cada hallazgo con **evidencia medida**, no con lectura del código. Y con un
   escenario concreto de fallo: qué entrada produce qué resultado incorrecto.

Empieza explorando y dime qué encuentras antes de proponer nada.
