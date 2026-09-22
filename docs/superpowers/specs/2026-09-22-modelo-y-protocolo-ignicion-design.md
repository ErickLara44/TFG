# Modelo y protocolo de ignición — diseño

Fecha: 2026-09-22
Estado: aprobado por el usuario, pendiente de plan de implementación.

## Por qué existe esta spec

El plan [2026-08-26-correccion-iberfire](../plans/2026-08-26-correccion-iberfire.md)
nació de una auditoría de **datos y pipeline** (F-01..F-12, V-01..V-08) y ha cerrado
las tareas T0..T12. Una segunda auditoría, del 2026-09-21, entró por otra puerta:
**las interioridades del modelo y el protocolo de entrenamiento**, que aquel plan no
cubría.

Lo que encontró invalida la Task 13 tal y como está escrita. T13 reentrena la misma
arquitectura, con el mismo criterio de selección de modelo, y evalúa con un script que
reajusta el umbral sobre el conjunto de test. Ejecutarla sin esta spec produce un
modelo con un módulo muerto y unas métricas que no son un estimador insesgado de nada.

Esta spec **se ejecuta antes que T13 y la reescribe**.

## Restricción vinculante

**Una sola corrida limpia de entrenamiento.** Decisión del usuario. El soporte externo
pierde bloques de forma progresiva (263 parches ilegibles al verificar, 349 tras un
entrenamiento, 381 unas horas después) y el cómputo es caro. Por tanto:

> Todo defecto de arquitectura, protocolo y evaluación queda corregido **y verificado
> por un test que falla hoy** antes de gastar la corrida. Un test que falla cuesta
> segundos; una corrida mal protocolizada cuesta días y disco.

Esto descarta ablaciones salvo que salgan gratis.

## Estado de los datos

La generación de parches terminó el 2026-09-22 a las 02:26. Verificado:

| split | parches | años |
|---|---|---|
| train | 94.365 | 2012-2020 |
| val | 24.309 | 2021-2022 |
| test | 13.059 | 2023-2024 |

Tensores de 37 canales, coherentes con `N_IGNITION_CHANNELS`. Los ficheros en disco
cuadran **exactamente** con los índices declarados en `estado.json`, y el log no
registra ni un `Error en índice`.

**El camino crítico es, a partir de ahora, sólo código.**

## Alcance

### Dentro

El camino de ignición completo (dataset → modelo → entrenamiento → evaluación → API),
más la línea base de persistencia de propagación y la higiene medida del pipeline de
generación.

### Fuera, declarado

Estas ~3.800 líneas **no han sido auditadas**. No tocan la corrida de ignición, y la
distinción importa: "no auditado" no significa "correcto".

| Fichero | Líneas |
|---|---|
| `src/data/data_tab.py` | 746 |
| `src/data/data_prop_improved.py` (salvo los splits) | 722 |
| `src/models/prop_swinv2.py` | 667 |
| `src/models/deeplearning_fire_dual.py` | 381 |
| `src/api/fwi.py` + `src/FWI_baseline.py` | 235 |
| `src/DatacubeValidation/stations.py` | 198 |
| `src/models/XGBoost.py` | 139 |

---

## Hallazgos, con su evidencia

### H1 — La atención temporal es una constante

`src/models/ignition.py:136` aplica `nn.Softmax(dim=1)` a un tensor `(B*T, 1)`. La
dimensión 1 tiene tamaño 1, así que el softmax devuelve exactamente 1.0 siempre.
Comprobado:

    temporal attn weights (B*T,1) softmax dim=1 -> tensor([1., 1., 1., 1., 1., 1.])

Consecuencias: no hay ponderación temporal; `ignition.py:143` calcula una **suma** y no
una media ponderada; `Linear(2688, 1344)` son ~3,6 M de parámetros entrenándose para
producir una constante; y la "distribución de atención temporal" que el README ofrece
como interpretabilidad es un vector de unos.

### H2 — La selección de modelo mide con una regla sesgada

`ignition.py:451-455` optimiza el umbral sobre validación en cada época y
`ignition.py:488` selecciona el mejor modelo por ese F1. Umbral y modelo se eligen con
los mismos datos con los que se reporta.

Historial real (`ignition_training_metrics.json`):

| época | train | val | F1 | AUROC | lr |
|---|---|---|---|---|---|
| 3 | 0,3854 | **0,4181** (mínimo) | 0,8713 | 0,9338 | 7,9e-04 |
| 20 | 0,2250 | 0,6110 | **0,8863** (guardado) | 0,9426 | 5,0e-04 |
| 30 | 0,1623 | **1,1327** | 0,8817 | 0,9377 | **1,0e-03** |

El checkpoint servido (`epoch: 19`, 0-indexado) está un 46 % por encima del mínimo de
val_loss. El F1 se mantiene plano mientras la val_loss casi se triplica, porque
reajustar el umbral cada época enmascara el sobreajuste. El early stopping vigila justo
la métrica anestesiada y nunca dispara. El AUROC gana 0,9 puntos entre la época 3 y la
20: veintisiete épocas que no compraron nada.

### H3 — Dos schedulers peleando

`ignition.py:321` (`CosineAnnealingWarmRestarts`, T_0=10, T_mult=2) recalcula el lr desde
`base_lrs`, así que borra cada reducción de `ReduceLROnPlateau` (`ignition.py:324`).
Evidencia: el lr vuelve a 1,0e-03 exactamente en las épocas 10 y 30. El plateau es
decorativo.

### H4 — La API no puede ejecutar el modelo

`src/api/inference.py:19` construye el modelo con 18 canales; `src/api/data_fetcher.py:319`
construye el tensor con 37. Comprobado:

    RuntimeError: Given groups=1, weight of size [256, 82, 3, 3],
    expected input[1, 101, 64, 64] to have 82 channels, but got 101 channels instead

Ningún checkpoint del disco encaja con el registro actual: `..._18ch.pth` tiene 18
canales de entrada, `best_robust_ignition_model.pth` tiene 41, el registro declara 37.
**Las métricas de `ignition_training_metrics.json` describen un conjunto de features que
ya no existe en el código.**

Y **106 tests pasan** con ese endpoint roto: `test_train_serve_parity` compara formas de
tensor sin llamar al modelo, y `test_inference_loading` afirma que el checkpoint encaja
con `IGNITION_NUM_CHANNELS=18`, es decir, fija el defecto en su sitio.

### H5 — El umbral del modelo y el de la API se contradicen

El checkpoint guarda `threshold: 0.0987`. `inference.py:87-94` lo ignora y aplica bandas
fijas 0,25 / 0,50 / 0,75. El punto de operación óptimo del modelo queda por debajo de la
primera banda: **todo lo que el modelo clasifica como ignición se reporta al usuario como
"Low"**.

Raíz: muestreo 2:1 más `pos_weight≈2` encima, partiendo de una prevalencia real de
~1e-5 por píxel-día. La salida del sigmoide está descalibrada varios órdenes de magnitud
y nadie la recalibra.

### H6 — La evaluación de test también reajusta el umbral

`scripts/evaluate_ignition.py:126-129` llama a `precision_recall_curve` sobre test y elige
el mejor umbral ahí. T13 paso 4 invoca ese script. Sin corregirlo, ni los números "de
test" posteriores al reentrenamiento serían defendibles.

### H7 — Etiqueta puntual, modelo regional

La etiqueta es fuego en el **píxel central** en t+1, pero `ignition.py:173-177` hace
`AdaptiveAvgPool2d((1,1))` sobre el parche entero de 64x64 km. Además el rechazo de
negativos sólo comprueba el píxel central
(`data_ignition_improved.py:442`): un parche etiquetado 0 puede contener un incendio
activo lejos del centro. Con pooling global eso es ruido de etiqueta.

Medido sobre 150 parches: el **99,3 %** tiene el píxel etiquetado en (32,32); el único de
borde sale en (37,32). El desplazamiento de ventana es determinista y se recalcula desde
`cy`/`cx`, que ya van guardados en cada `.pt`. **No hace falta regenerar nada.**

### H8 — Cabezas expuestas sin entrenar

`ignition.py:394` entrena `confidence` con MSE contra un tensor de unos: aprende a decir
siempre 1,0. `risk_head` (`ignition.py:201`) no recibe gradiente de ninguna pérdida.

La regla contra esto **ya existe en el repositorio**, con test:
`tests/test_spread_outputs.py:46`, `test_no_expone_la_cabeza_de_intensidad_sin_entrenar`,
que prohíbe devolver `fire_intensity` porque "invita a servir el ruido de su
inicializacion". Se aplicó a propagación y no se cruzó a ignición.

### H9 — Colisión de índices latente en la generación

`scripts/precompute_data.py` hace `global_indices[split] += saved_count`, pero
`precompute_patches` no incrementa `saved_count` cuando un guardado falla, mientras los
ficheros se escriben en `start_index + i`. Un solo fallo desplaza la numeración: el mes
siguiente escribe sobre índices existentes, el guardia `if save_path.exists()` los salta
en silencio y los cuenta como guardados.

**No se disparó en esta corrida** (cero errores en el log, cuentas exactas). Queda armado
para cualquier re-ejecución sobre un disco que ya ha perdido bloques antes.

### H10 — Otros defectos medidos

- **`lst_units` no se pasa.** `precompute_data.py` llama a `compute_derived_features(ds_chunk)`
  sin el argumento, así que cae en `"auto"` por chunk: exactamente lo que V-05 prohibió.
  El arreglo vive en `preprocessing.py` y el llamante no lo honra. Impacto acotado a
  `hydric_stress`, que ningún modelo usa; el contrato está roto donde importa.
- **El último día de cada mes no produce muestras.** `t_target = t+1` cae fuera del chunk
  mensual: ~156 días de 4.700, un 3 %, perdidos en silencio.
- **`np.nan_to_num(raw, nan=0.0)`** se aplica en el `return` de `data_fetcher` sobre el
  tensor **ya normalizado**, contradiciendo el contrato F-07 que la propia función
  documenta en quince líneas, y tapando cualquier NaN que el relleno por canal no cogiera.
- **El borde diverge.** El entrenamiento **desplaza** la ventana; la API **rellena con
  ceros en unidades crudas** y luego normaliza, convirtiendo el relleno en un z-score muy
  negativo. Afecta a puntos a menos de 32 km del borde. El test de paridad usa un punto
  interior y nunca pisa ese camino.
- **Dos convenciones de georreferenciación.** `data_fetcher` usa centro más cercano
  (`argmin`); `firms.py` usa borde (`floor((x-x0)/res)`). Difieren en media celda.
- **BatchNorm1d con batch 4** (`ignition.py:188` + config): estadísticas ruidosas, y sin
  `drop_last=True` un último batch de tamaño 1 lanza excepción en entrenamiento.
- **`Dropout2d` dentro de las puertas recurrentes** (`ignition.py:41`), con máscara
  remuestreada en cada timestep.
- **Kaiming ReLU sobre puertas sigmoide/tanh** (`ignition.py:210`).
- **Sin semilla global** en `src/train.py`, y `default_rng(42)` compartido por los cuatro
  workers (`data_ignition_improved.py:728`).
- **Tres entrenadores divergentes**: `src/train.py`, `scripts/train_ignition.py` y
  `src/models/deeplearning_fire_dual.py`.
- **`precision_recall_curve`**: `thresholds` tiene longitud n-1 y `precision`/`recall`
  longitud n, porque el punto final de la curva (precision=1, recall=0) no tiene umbral
  asociado. **Corrección medida (2026-09-22):** la primera versión de esta spec afirmaba
  que `thresholds[argmax(f1)]` da IndexError cuando el máximo cae en ese punto final. Es
  falso: ese IndexError no es alcanzable. El F1 del punto final es siempre 0, y el del
  primer umbral real es siempre positivo (ahí se predice todo positivo, así que
  recall = 1 y precision = prevalencia > 0). Comprobado sobre 17.980 casos aleatorios
  más el peor caso construido a mano: el argmax nunca cae en el último índice. Recortar
  el F1 a n-1 es correcto y mantiene la alineación con `thresholds`, pero defiende de un
  cambio de contrato de la librería, no de una entrada que se pueda construir.
- **`except:` desnudo** que convierte cualquier fallo en `auroc = 0.0` (`ignition.py:464`).

## Verificaciones que salieron limpias

Se registran para que nadie las repita.

- **Alineación de la rejilla FIRMS.** Sospecha: `floor((x - x0)/res)` trata `ds.x[0]` como
  borde, mientras el resto del código lo trata como centro; eso desplazaría cada etiqueta
  media celda. Comprobado por correlación cruzada de `is_fire_firms` contra el `is_fire`
  del datacubo sobre los 12 días más activos: el pico está en (0,0) con 3.161 celdas
  frente a 2.675-2.875 en los vecinos. **No hay desplazamiento de celda entera.** Un sesgo
  sub-celda no es resoluble con esta prueba, pero queda acotado.
- **Union-find de `firms.py`.** El semi-estencil de 13 vecinos (`(dt,dy,dx) > (0,0,0)`)
  cubre todos los pares adyacentes. Correcto.
- **`cell_bounds` de propagación.** Usa `res = 32000` (±32 km), así que cada píxel del
  polígono es 1 km y la geometría es consistente con las hectáreas reportadas. Correcto.
- **Confundido estacional.** Una lectura aislada de `IgnitionDataset` sugería que los
  negativos se muestrean uniformemente sobre el año mientras los positivos se concentran
  en verano. **Es falso en el pipeline real**: `precompute_data.py` construye un dataset
  por mes, así que el 2:1 se cumple dentro de cada mes.

## Limitaciones aceptadas, con su medida

### El criterio de sitio fijo no es causal

`firms.py` marca como instalación toda celda con detecciones en 8 o más años distintos.
`build_firms_label.py` lo aplica **antes** de recortar a 2012, así que cuenta sobre
2009-2024: 16 años, no los 13 que declara la docstring. Reproducido: 234 celdas, que es
justo lo que documenta.

Que una celda esté enmascarada en 2013 depende de si volvió a arder en 2023, y 2023 es
test. Medido el equivalente causal (contar sólo hasta 2020, umbral reescalado a la misma
proporción, 6 de 12):

| umbral causal | celdas borradas gracias al futuro | detecciones de train afectadas |
|---|---|---|
| 5 | 4 | 31 de 111.876 (0,028 %) |
| **6** | **22** | **189 de 111.876 (0,169 %)** |
| 7 | 59 | 635 (0,568 %) |
| 8 | 113 | 1.490 (1,332 %) |

**Decisión: se documenta, no se regenera.** Ser una instalación industrial es una
propiedad estable, así que la información filtrada es casi con seguridad verdadera
también en los años de train. Regenerar 131.733 parches por el 0,17 % de las detecciones
no se sostiene. La memoria declara el número medido.

Corolario menor: la docstring de `firms.py` declara un periodo (2012-2024) que no es el
que recorre el código (2009-2024). El número es correcto; el periodo, no.

### Otras limitaciones para la memoria

- **LST de tres fuentes** (V-10), con el cambio de v1.0 a v2.0 cayendo exactamente en la
  frontera train/val, y resolución real de 5 km remuestreada a 1 km.
- **Etiqueta puntual frente a modelo regional**, mitigada por la cabeza centrada pero no
  eliminada: los negativos siguen comprobando sólo el píxel central.
- **El 3 % de días perdidos** por el corte mensual, si se decide no corregirlo.

---

## Diseño

### D1 — Un solo entrenador, un solo contrato

`src/train.py` queda como CLI sobre un único bucle de entrenamiento. Se eliminan
`train_robust_ignition_model` y el entrenador de `deeplearning_fire_dual.py`.

Se separan tres cosas hoy fundidas:

| | hoy | diseño |
|---|---|---|
| Elegir el modelo | F1 con umbral reajustado en val cada época | **AUPRC en val**, que no depende de ningún umbral |
| Elegir el umbral | se reelige cada época sobre val | **una vez**, en val, sobre el modelo ya elegido; se congela en el checkpoint |
| Reportar | val, con el umbral ajustado ahí mismo | **test 2023-24**, leyendo el umbral del checkpoint, una sola vez |

Dentro del mismo bucle: un solo scheduler (cosine, sin el plateau que lo pisa),
`drop_last=True`, semilla global, `worker_init_fn` para que los cuatro workers no
compartan estado de RNG, y `weight_decay` y `pin_memory` leídos de config en vez de
ignorados.

### D2 — El modelo

1. **Atención temporal real**: `.view(B, T, 1)` antes del softmax, con `dim=1` sobre el
   eje T.
2. **Cabeza centrada**: el pooling multi-escala se aplica sobre un recorte alrededor del
   píxel etiquetado, no sobre el parche entero. El offset se recalcula desde `cy`/`cx`.
3. **Fuera `confidence` y `risk_distribution`** del dict de salida.

### D3 — Servir y evaluar sin mentir

4. `IGNITION_NUM_CHANNELS` desaparece; el modelo se construye desde `N_IGNITION_CHANNELS`.
5. La API lee `threshold` del checkpoint; las bandas de riesgo se derivan de cuantiles de
   validación, no de 0,25/0,50/0,75.
6. `evaluate_ignition.py` **lee** el umbral en vez de calcularlo.
7. **Precisión a prevalencia realista, por reponderación y no por regeneración.**

   El diseño inicial pedía un split `test_deployment` con ratio alto. Medido durante la
   autorrevisión, es inviable: con 4.353 positivos en test, un ratio 100:1 son 439.653
   parches (~773 GB), 3,3 veces el dataset entero, y **no cabe** en los 658 GB libres.

   No hace falta. TPR y FPR son condicionales a la clase verdadera, así que **no dependen
   de la prevalencia** y se miden tal cual sobre el test actual. La precisión al desplegar
   sale de ahí:

       Precision(pi) = TPR*pi / (TPR*pi + FPR*(1-pi))

   con `pi` la prevalencia real de arranque por celda-día. El ledger la da medida: FIRMS
   marca 55.913 de 2.003.093.540 celdas-día, es decir **pi ~ 2,8e-5**.

   Se reporta una curva de precisión frente a `pi` en un rango plausible, con el valor
   medido señalado, y se declara el supuesto. Coste: cero cómputo adicional.

   Esto sustituye a la generación de `test_deployment`, que queda descartada.
8. Línea base de persistencia para propagación **antes** de tocar sus pérdidas.

9. **Líneas base de ignición.** Sin ellas, ninguna métrica de la ConvLSTM significa nada:
   un AUROC de 0,93 sólo es defendible frente a lo que cuesta menos. Dos, ambas sobre los
   mismos parches y el mismo test, con el mismo protocolo de umbral:

   - **FWI solo**: `FWI(t) > umbral`, umbral elegido en validación. Es la referencia
     operativa que usan los servicios de emergencias, y la pregunta que un tribunal hace
     primero. Ojo al interpretarla: `PHYSICS_RULES` ya exige `FWI >= 1.0` a positivos y
     negativos, así que el margen que le queda al FWI dentro del conjunto filtrado es
     estrecho por construcción, y eso debe declararse junto al número.
   - **Regresión logística sobre el píxel central**, con los 37 canales del día t y sin
     estructura espacial ni temporal. Aísla la pregunta que de verdad importa: ¿aporta
     algo la maquinaria ConvLSTM, o el trabajo lo hacen las variables?

   Si la ConvLSTM no bate claramente a ambas, **ese es el resultado** y se defiende como
   tal. Coste: minutos, sobre datos ya generados.

### D4 — Higiene

9. Colisión de índices en `precompute_data.py`.
10. `lst_units` explícito en el llamante.
11. Fuera el `nan_to_num` sobre el tensor normalizado.
12. Fuente única de georreferenciación, al modo en que `features.py` lo es para las
    variables.
13. El último día de cada mes: corregir o documentar.
14. Limitaciones a la memoria, con los números medidos de esta spec.

## Contratos verificables

Cada uno debe **fallar hoy** y pasar al terminar. Son la condición para gastar la corrida.

| # | Contrato |
|---|---|
| C1 | Los pesos de atención temporal no son todos iguales y suman 1 a lo largo de T |
| C2 | El dict de salida de ignición no contiene `confidence` ni `risk_distribution`, y sí contiene `ignition` |
| C3 | El camino de test no llama a `precision_recall_curve`: el umbral se lee del checkpoint |
| C4 | La paridad train/serve hace `forward` sobre el tensor del fetcher, no sólo compara formas |
| C5 | La paridad incluye un punto a menos de 32 km del borde del cubo |
| C6 | El offset recalculado desde `cy`/`cx` coincide con el contenido real del parche, verificado contra la elevación del datacubo |
| C7 | El checkpoint guardado corresponde al mejor AUPRC de validación, no al mejor F1 reajustado |
| C8 | Un fallo de guardado en `precompute_patches` no desplaza la numeración del mes siguiente |
| C9 | La precisión reponderada coincide con la medida directa en un caso sintético de prevalencia conocida |
| C10 | Las líneas base de ignición se evalúan sobre el mismo test y con el mismo protocolo de umbral que la ConvLSTM |

## Orden

1. Contratos C1-C8 escritos y **fallando**.
2. D1 (entrenador unificado) y D2 (modelo), contra C1, C2, C6, C7.
3. D3.4-D3.6 (API y evaluación), contra C3, C4, C5.
4. D4.9-D4.12 (higiene), contra C8.
5. **Corrida única.**
6. D3.7 (precisión reponderada), D3.8 (persistencia) y D3.9 (líneas base de ignición):
   pueden ir en paralelo a partir del paso 2, porque no tocan el entrenador. D3.9 debe
   estar lista **antes** de reportar resultados, no después.
7. D4.13-D4.14 y la reescritura de T13/T14 del plan original.

## Riesgos

| Riesgo | Mitigación |
|---|---|
| La cabeza centrada empeora el resultado | C6 verifica el offset antes de entrenar. Si empeora, es un resultado, no un fallo: se reporta |
| El disco pierde más bloques durante la corrida | `MAX_FRACCION_SUSTITUIDA` ya aborta si supera el 1 %; los parches ilegibles conocidos se excluyen de `indices` |
| Las métricas honestas caen mucho respecto a las publicadas | Es el resultado esperado y así lo dice ya el plan original: la cifra anterior medía separabilidad artificial |
| Queda un defecto en las 3.800 líneas sin auditar | Declarado en Alcance. No toca la corrida de ignición |

## Criterios de aceptación

- C1-C8 en verde, y la suite completa sin regresiones sobre los 106 tests actuales.
- Un único entrenador en el repositorio.
- Un checkpoint de 37 canales que la API carga **y ejecuta**.
- Métricas de test reportadas **una vez**, con umbral procedente de validación.
- `docs/resultados_v2.md` con la comparación honesta antes/después, las líneas base de
  D3.9 junto a la ConvLSTM en la misma tabla, y las limitaciones medidas de esta spec.
