# Modelo y protocolo de propagación — diseño

Fecha: 2026-09-23
Estado: **pendiente de revisión del usuario.**

## Por qué existe esta spec

La auditoría del 2026-09-23 ([`docs/auditoria_propagacion.md`](../../auditoria_propagacion.md))
midió el modelo de propagación y encontró que **pierde contra copiar el mapa de fuego
del día anterior**: IoU 0,2695 frente a 0,5523 de la persistencia, en el dominio que su
propia documentación elige para presentarse.

El diagnóstico no es de implementación. Arreglar el centrado, la métrica y la paridad
entrenamiento/servicio dejaría un modelo mejor entrenado **para una tarea que sigue
siendo trivial de aprobar copiando**: la etiqueta era el mapa de fuego completo de
mañana, y el mapa de hoy iba dentro de la entrada.

Esta spec redefine la tarea y el protocolo. El commit `a178f19` ya cerró la parte de
limpieza: de seis entrenadores queda uno.

## Restricción vinculante

Del proyecto, sin excepciones:

- `DATACUBE_PATH` e `IBERFIRE_PROCESSED_DIR` por entorno, **nunca rutas absolutas ni
  relativas fijas**.
- **Sólo MPS.** Nada de CUDA ni `torch.cuda.amp`.
- Split temporal: train ≤2020, val 2021-2022, test 2023-2024.
- **Prohibido `try/except` que devuelva un valor por defecto plausible.** Un fallo debe
  fallar.
- `np.random.default_rng(42)` y `torch.manual_seed`, nunca `np.random.*` global.
- Tests nuevos con docstring explicando **qué defecto fijan**; comentarios y nombres de
  test en español sin acentos.
- Un commit por tarea, mensaje en inglés con prefijo convencional.

## Estado de los datos

| | |
|---|---|
| `IberFire.nc` | 920×1188×6241, 261 variables, 2007-12-01 → 2024-12-31. Presente. |
| Parches de propagación | **No existen.** Ni `spread_224`, ni `spread_32_all`, ni `spread_224_fires_only`. |
| `effis_fire_events.parquet` | 31.169 filas, 3.533 incendios, 2009-2024. Presente. |
| `spread_stats.json` | Presente y **verificado**: reproduce el recálculo con `--end-year 2020` con 0,000015 de diferencia. Sin fuga de test. |
| Disco externo | Mapa de objetos de APFS dañado; se desconectó dos veces el 2026-09-23. `torch.load` no detecta su corrupción. |

## Alcance

### Dentro

- Un generador único de muestras, sobre EFFIS.
- Un entrenador único, reescrito: `scripts/train_spread.py`.
- Contrato de checkpoint con canales, arquitectura, umbral y calibración.
- Métrica AUPRC agrupada, umbral congelado en validación, calibración verificada.
- Tres líneas base.
- Tests que fijan cada defecto medido.
- Rectificación de lo heredado: documentos, figuras y endpoint.

### Fuera, declarado

- **Las tripas de `src/models/prop_swinv2.py`.** Se auditó su interfaz, su pérdida y su
  métrica, no la implementación del transformer. Sin entrenador desde `a178f19`.
- **La rama tabular** (`src/data/data_tab.py`, XGBoost, CatBoost…).
- **Reentrenar ignición.** Sus hallazgos abiertos siguen en `ignition_pendiente.md`.
- **Los incendios de menos de 30 ha.** EFFIS no los recoge; el modelo aprende de
  incendios grandes, y eso se declara en la memoria, no se corrige.
- **El horizonte multi-día explícito.** La etiqueta no dice cuántos días cubre.

---

## D1 — La muestra y la etiqueta

**Unidad: un incendio de `effis_fire_events.parquet`.** No un día. El centrado actual
apunta al centroide de todo el fuego de España, y el 59 % de los días de test tiene más
de un incendio simultáneo.

**Ventana:** 32×32 celdas (32 km), centrada en el centroide de las detecciones de
`is_fire` que caen dentro del perímetro el día de inicio.

- El 99,9 % de los perímetros cabe en 32×32. Los que no, **se descartan y se cuentan**;
  no se recortan en silencio.
- El 99,2 % de los incendios tiene al menos una detección dentro. Los 27 que no (0,8 %)
  se descartan y se cuentan.
- Ese centro difiere del centroide del perímetro en 0,47 celdas de mediana (máx 1,1).

**Contexto temporal:** 3 días, `t0−2`, `t0−1`, `t0`, con **`t0` el último**. El orden
importa: la pérdida física de SwinV2 leía `x[:, 0]` creyendo que era hoy, y era
anteayer.

**Entrada:** `(3, 24, 32, 32)`.

**Etiqueta:** `(1, 32, 32)` binaria — **la huella de EFFIS de ese `fire_id` menos las
celdas ya detectadas en `t0`**. Las casillas nuevas.

No la huella entera: el **74,6 %** de ella ya estaba ardiendo. Predecirla regalaría tres
cuartas partes del acierto, que es el mismo defecto del modelo viejo a menor escala.

| | train (≤2020) | val (2021-22) | test (2023-24) |
|---|---|---|---|
| incendios | 2.147 | 801 | 585 |
| huella total (celdas) | 18.531 | 8.652 | 3.986 |
| ya ardían | 13.660 | 6.750 | 2.829 |
| **casillas nuevas** | **4.871** | **1.902** | **1.157** |
| incendios con ≥1 nueva | 1.844 (86 %) | 704 (88 %) | 496 (85 %) |

Mediana 2 casillas nuevas por incendio, p90 4, máx 29. Prevalencia en la ventana:
**0,22 %**.

**Las celdas que ya arden se excluyen de la evaluación**, no sólo de la etiqueta: la
pregunta es únicamente sobre las nuevas. Se marcan con una máscara de evaluación que
acompaña a cada muestra.

**Alternativa medida y descartada:** el frente diario sobre `is_fire` da 150 incendios y
754 celdas positivas en catorce años de train, con la tasa triplicándose de train
(4,7 %) a test (13,4 %) por cobertura de satélite, no por actividad. No es entrenable.

## D2 — Los canales

Las 23 de `src.features.SPREAD_FEATURES` más `fire_state`. Total **24**.

```
topografía     elevation_mean, slope_mean, aspect_4, aspect_5, aspect_6
combustible    CLC_current_forest, CLC_current_scrub, CLC_current_agricultural, NDVI
barreras       dist_to_roads_mean, dist_to_waterways_mean, is_waterbody
meteo          t2m_mean, t2m_max, RH_min, wind_speed_max, wind_u, wind_v,
               total_precipitation_mean, LST
humedad suelo  SWI_001, SWI_020
riesgo         FWI
estado         fire_state   (binario, sin normalizar)
```

Fuera quedan `hydric_stress` y `solar_risk`, las dos sintéticas del checkpoint heredado:
no están en `SPREAD_FEATURES`, no tienen estadísticas, y la API las calcula distinto de
como se entrenaron.

`wind_u`/`wind_v` con la convención del entrenamiento (`-ws·sin`, `-ws·cos`), la que
apunta a favor del viento.

La normalización sale de `spread_stats.json`, que cubre las 23 y está verificado
train-only. `fire_state` no se normaliza.

## D3 — El generador

**Un solo script**, `scripts/prepare_spread_patches.py`, que sustituye a los dos
actuales. Sin autodetección de directorios: lee `IBERFIRE_PROCESSED_DIR` y escribe en un
único sitio.

Sin silencios, que es donde estaba el daño:

- **`PatchDataset` lanza** ante un fichero ilegible en vez de devolver
  `torch.zeros(3, 12, 224, 224)`. Medido: un `.pt` con bytes alterados se convertía en
  una muestra de ceros que puntuaba IoU 1,0 y podía decidir qué checkpoint se guardaba.
- **Guardia de soporte degradado** como el de ignición: cuenta los parches sustituidos
  sobre el dataset entero —no por worker— y **aborta**, con el número en el mensaje.
- **Ningún `except` que salte una muestra sin contarla.** Si una muestra falla, el
  generador para y dice cuál.
- **Reanudación por identidad, no por conteo.** El nombre del fichero lleva el `fire_id`,
  así que reanudar comprueba qué `fire_id` faltan. El `if i < existing: continue` actual
  se desalinea en cuanto una muestra falla.
- **Caché con clave completa**: `feature_vars`, `crop_size`, `temporal_context` y la
  versión del generador entran en el hash, no sólo los índices de tiempo.
- La augmentación (8 transformaciones con corrección del vector viento) se aplica
  **al vuelo en el entrenamiento**, no horneada en disco. Hornearla multiplica por ocho
  el espacio y ata el conjunto a una decisión que luego no se puede cambiar.
- Las variables `aspect_4/5/6` **se rotan con la geometría** igual que el viento. Hoy no
  se corrigen: una ladera sur rotada 90° sigue declarándose sur.

## D4 — El entrenador

`scripts/train_spread.py`, único. Reescrito, no parcheado.

- **Selección por AUPRC**, no por IoU a 0,5. El IoU a umbral fijo depende de un umbral
  que nadie justifica, y el que hay premia con 1,0 la predicción vacía.
- **AUPRC agrupado sobre celdas**, no promediado por incendio. Promediar por muestra es
  lo que dejó entrar el vacío/vacío; agrupar hace que cada celda pese lo mismo.
- **Sólo se puntúan las celdas que hoy no arden**, con la máscara de evaluación de D1.
- Pérdida: BCE con `pos_weight` derivado de la prevalencia **medida** (0,22 %), no un
  `alpha=0.99` mágico. Sobre **logits**, no sobre una sigmoide ya aplicada: hoy
  `spread_head` termina en `nn.Sigmoid()` (`src/models/prop.py:241`) y el sexto
  entrenador le aplicaba `nn.BCELoss` encima, que es inestable y no admite
  `pos_weight`.

  **Consecuencia sobre el modelo:** se retira ese `nn.Sigmoid()` y `forward()`
  devuelve logits. La sigmoide y la calibración se aplican al evaluar y al servir.
  `nn.Sigmoid` no tiene parámetros, así que los checkpoints heredados siguen
  cargando con `strict=True` y `tests/test_spread_outputs.py` sigue verde — pero
  **cargados en la clase nueva devolverían logits**, así que ningún consumidor puede
  seguir umbralizándolos a 0,5. Es coherente con retirar el endpoint heredado
  (decisión 2); si esa decisión cambia, este punto hay que rehacerlo.
- `torch.manual_seed` y `np.random.default_rng(42)`. `num_workers` explícito y
  registrado.
- Dispositivo: MPS o CPU. **Sin rama CUDA.**
- Historial por época persistido **al cerrar cada época**, no al final: el disco se cae.

**Capacidad.** Con 4.871 celdas positivas, `hidden_dims=[64,128]` son 1.381.413
parámetros. Se entrena `[32,64]` (360.213) como configuración base y se compara con
`[64,128]` **en validación**, decidiendo con el número.

## D5 — Métrica, umbral y calibración

- **AUPRC** como criterio de selección, calculado sobre validación.
- **Umbral congelado una sola vez**, sobre el modelo ya elegido, en validación. Viaja
  dentro del checkpoint. La evaluación de test lo **lee**, nunca lo recalcula.
- **Calibración.** La sigmoide no devuelve una probabilidad: con 0,22 % de prevalencia y
  pérdida ponderada, el número sale desviado. Se ajusta una calibración isotónica **sobre
  validación**, sus parámetros viajan en el checkpoint, y se verifica con una **curva de
  fiabilidad**: agrupar las celdas por probabilidad predicha y comprobar que en el grupo
  del 0,20 arde el 20 %. Si no calibra, se dice; no se sirve un número que parece
  probabilidad y no lo es.
- **Curva operativa** a la prevalencia real, como en ignición §4: cuánto recall queda
  exigiendo cada nivel de precisión.

## D6 — El contrato del checkpoint

El defecto raíz de toda la auditoría es que `torch.save(model.state_dict(), ...)` no dice
nada de sí mismo: los cinco `.pth` son `OrderedDict` de 50 claves con cero claves
no-tensor.

El nuevo guarda un dict con:

```
model_state_dict     canales           (la LISTA ordenada, no el número)
umbral               n_channels        temporal_context
hidden_dims          calibracion       prevalencia_entrenamiento
sha256               fecha             commit
```

**Si falta cualquiera, la carga lanza.** Nada de `ck.get("hidden_dims", [64, 128])`: un
valor por defecto plausible reconstruye el modelo equivocado sin que nada falle. Es el
contrato que ya tiene ignición en `src/train.py` (ruling R15).

La lista de canales dentro del checkpoint retira de golpe las tres copias escritas a mano
que hoy son la única constancia del orden del modelo servido.

## D7 — Las líneas base

Tres, todas sobre el mismo dominio, la misma etiqueta y la misma máscara de evaluación:

1. **Quemar lo detectado** — probabilidad 1 en las celdas con fuego hoy. Sobre la
   etiqueta de casillas nuevas predice **cero por construcción**: es el suelo.
2. **Dilatación calibrada** — probabilidad función de la distancia a la celda ardiendo
   más cercana, ajustada sobre train. **Es el rival de verdad.** Captura «el fuego se
   extiende a lo que toca» sin saber nada de meteorología.
3. **Logística por píxel** — distancia, alineación con el viento, pendiente, FWI y
   combustible. Equivale a la logística de píxel central de ignición: ve las mismas
   variables sin estructura espacial, así que la diferencia mide lo que aporta la
   ConvLSTM.

**Si el modelo no bate a la 2, el capítulo se escribe como resultado negativo.** Puede
batirla: la dilatación es isotrópica y el modelo ve el viento.

La logística se ajusta **con `StandardScaler`**. La de ignición no lo llevaba y no
convergió, dejando su AUPRC como cota inferior — es el hallazgo abierto de
`ignition_pendiente.md`, y no se repite aquí.

## D8 — Qué pasa con lo heredado

- `models/best_convlstm_v4_spread.pth` y los otros cuatro se marcan como **heredados** y
  dejan de servirse. No se borran: son la evidencia de los números publicados.
- `resultados_spread_v1.md` lleva una **nota de retractación** al principio, con los dos
  números medidos y el hecho de que documenta un fichero distinto del que se sirve.
- Las figuras del repositorio salen de un tercer checkpoint y no se pueden regenerar. Se
  declaran como tales o se retiran.
- `src/api/legacy_spread_config.py` y las tres copias de la lista de 11 canales se
  retiran con el endpoint viejo.
- Mientras no haya modelo nuevo, el endpoint **devuelve un error explícito**, no un
  polígono. Hoy cae a `__spread_model = "DUMMY"` dentro de un `except Exception` y
  sigue respondiendo.

---

## Contratos verificables

Cada test declara en su docstring **qué defecto fija**, con el número medido:

| test | defecto que fija |
|---|---|
| `test_la_metrica_no_premia_la_prediccion_vacia` | `calculate_iou` daba 1,0 a vacío/vacío, el 85 % de las muestras |
| `test_el_parche_contiene_el_incendio_que_dice_contener` | el centrado global dejaba el 59,8 % de los parches de test sin fuego |
| `test_la_etiqueta_excluye_lo_que_ya_ardia` | el 74,6 % de la huella de EFFIS ya ardía |
| `test_un_parche_ilegible_lanza_en_vez_de_devolver_ceros` | un `.pt` corrupto puntuaba IoU 1,0 |
| `test_el_checkpoint_sin_canales_no_se_carga` | los cinco `.pth` no declaran nada de sí mismos |
| `test_el_umbral_se_lee_del_checkpoint_no_se_recalcula` | la evaluación de test reajustaba el umbral |
| `test_el_endpoint_heredado_falla_explicitamente` | hoy la API sirve un modelo que pierde contra la persistencia, con el viento girado 180° |
| `test_el_viento_servido_coincide_con_el_entrenado` | **ningún test ejecuta hoy `get_spread_tensor`**; se escribe cuando exista un camino de servicio nuevo, y debe ejecutarlo de verdad, no nombrarlo |
| `test_la_probabilidad_esta_calibrada` | la sigmoide no es una probabilidad a 0,22 % de prevalencia |
| `test_el_ultimo_dia_no_copia_la_entrada_en_la_etiqueta` | `t_next = min(t0+1, len-1)` hacía la etiqueta idéntica a la entrada |
| `test_la_cache_distingue_configuraciones` | la clave era `md5(time_indices)` y nada más |
| `test_aspect_rota_con_la_geometria` | la augmentación rota el viento y deja `aspect_*` sin rotar |

El de la paridad del viento es el que más importa: es el único hueco por el que se coló
un defecto que la auditoría anterior daba por cerrado «en todos los sitios».

## Decisiones que necesitan tu visto bueno

1. **`propagation_direction`.** Tras `a178f19` no tiene ninguna pérdida en el repositorio,
   y sus sesgos valen 0,0 exactos en el checkpoint servido. Propuesta: **retirarla del
   `forward()`**, como se hizo con `intensity_head`. Si la quieres de verdad, su objetivo
   correcto no es el gradiente de la etiqueta sino el vector desde el fuego hacia las
   celdas que acabaron quemadas, y eso es una cabeza nueva, no un arreglo.
2. **El endpoint de propagación.** Hoy sirve un modelo que pierde contra copiar ayer, con
   el viento girado, normalización que no coincide en ninguna variable y un ROS que sale
   0 el 96 % de las veces. Propuesta: **retirarlo** hasta que exista un modelo que bata a
   su línea base, devolviendo un error explícito en vez de un polígono.
3. **`resultados_spread_v1.md`.** Propuesta: **nota de retractación**, no borrado.
4. **Los checkpoints heredados.** Propuesta: **conservarlos**, marcados, fuera del camino
   de servicio.

## Limitaciones aceptadas, con su medida

- **EFFIS sólo recoge incendios de ≥30 ha.** El modelo aprende de incendios grandes
  (mediana 87 ha, p90 545 ha, máx 32.528 ha), no de conatos.
- **La etiqueta no declara horizonte.** Medido: el 73,5 % de los incendios arde un solo
  día (mediana 1, media 1,44, p99 6, máx 10). Para tres de cada cuatro incendios «huella
  final» y «mañana» coinciden; para el resto, no, y el mapa debe decirlo.
- **El centro de la ventana sale de detecciones, no del punto de ignición.** EFFIS no da
  la celda de inicio. Difiere del centroide del perímetro en 0,47 celdas de mediana.
- **4.871 celdas positivas de entrenamiento es poco.** Seis veces la alternativa diaria,
  pero poco en términos absolutos. De ahí la configuración base de 360 k parámetros.
- **El conjunto de test son 1.157 celdas positivas sobre 585 incendios.** Los intervalos
  de confianza van en la memoria; un AUPRC sin barra de error a este tamaño es engañoso.

## Orden

1. Generador único sobre EFFIS, con sus tests. Sin él no hay nada que entrenar.
2. Las tres líneas base, sobre el conjunto que produzca el paso 1. **Antes que el
   modelo**: si la dilatación ya resuelve el problema, conviene saberlo antes de entrenar.
3. Entrenador reescrito con el contrato de checkpoint.
4. Corrida, calibración y evaluación con curva operativa.
5. Rectificación de documentos y retirada del endpoint.

El paso 2 antes del 3 es deliberado. La auditoría existe porque se entrenó durante meses
sin una línea base con la que comparar.

## Riesgos

- **El disco externo.** Aloja el datacubo y se cayó dos veces el 2026-09-23, una matando
  once horas de entrenamiento. Comprobarlo antes de cada corrida larga y persistir por
  época.
- **Que la dilatación gane.** Es un resultado posible y hay que estar dispuesto a
  publicarlo. Con 2 casillas nuevas de mediana, una dilatación bien calibrada es un rival
  serio.
- **Que la calibración no cierre.** A 0,22 % de prevalencia la isotónica puede quedarse
  sin datos en los tramos altos. Si pasa, se sirve el ranking y se dice que el número no
  es una probabilidad literal.
- **Regenerar parches cuesta.** El datacubo está troceado en bloques de 781 pasos de
  tiempo, así que la lectura aleatoria por día es cara. El generador debe leer por
  bloques alineados con ese troceado, o tardará horas en vez de minutos.
