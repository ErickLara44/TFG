# Resultados v2 — modelo de ignición

Evaluación del 23/09/2026 sobre el conjunto de test (2023-2024), bajo el
protocolo corregido. Todos los números salen de ficheros versionados y se
citan sin redondear a favor.

| fuente | fichero |
|---|---|
| métricas de test | `outputs/test_results_v2.json` |
| líneas base de ignición | `outputs/baselines_ignicion.json` |
| línea base de propagación | `outputs/baseline_persistence.json` |
| historial de la corrida | `outputs/historial_corrida_v2.json` |
| huella del modelo | `outputs/checkpoint_sha256.json` |

---

## 1. Qué cambió y por qué

**Selección por AUPRC.** El modelo se elegía por F1 con el umbral reajustado
sobre validación en cada época; ahora se elige por AUPRC, que no depende de
ningún umbral y por tanto no se puede sostener moviendo el punto de corte.

**Umbral congelado.** Se elige una sola vez, sobre el modelo ya seleccionado, y
viaja dentro del checkpoint. La evaluación en test lo **lee**; antes lo
recalculaba sobre el propio test.

**Atención temporal.** El módulo aplicaba `softmax` sobre un eje de tamaño 1,
de modo que los tres días recibían siempre el mismo peso, 1/3. Los pesos ahora
se calculan sobre el eje temporal y varían con la entrada.

**Cabeza centrada.** El pooling global promediaba los 64×64 píxeles del parche
para predecir la etiqueta de uno solo, el central. Ahora concatena el píxel
exacto, su vecindad local y el contexto regional.

**Cabezas muertas fuera.** `confidence_head` y `risk_head` se entrenaban sin
supervisión y su salida se servía como si significara algo. Eliminadas.

---

## 2. Antes y después

> **Estas dos columnas no son directamente comparables.** El «antes» se midió
> con el umbral reajustado sobre el mismo conjunto con el que se reporta, con
> 18 canales en lugar de 37 y con un conjunto de negativos distinto. Se
> muestran juntas para documentar el cambio de protocolo, no para afirmar que
> el modelo empeoró.

| | v1 (época 20) | v2 (época 1) |
|---|---|---|
| F1 | 0,8863 | 0,6442 |
| AUROC | 0,9426 | 0,8184 |
| AUPRC | no se reportaba | 0,7438 |
| umbral | reajustado sobre el conjunto reportado | 0,3248, fijado en validación |
| canales | 18 | 37 |
| criterio de guardado | F1 con umbral móvil | AUPRC |

El F1 de 0,8863 de la v1 se obtuvo en la época 20, cuando la `val_loss` ya
estaba un 46 % por encima de su mínimo (época 3). El F1 se mantenía plano
mientras la pérdida de validación casi se triplicaba, porque reajustar el
umbral cada época enmascaraba el sobreajuste. Ese 0,8863 no mide capacidad de
generalizar: mide lo bien que se puede mover un umbral.

### Métricas completas de la v2

| | valor |
|---|---|
| n / positivos | 13.059 / 4.353 |
| AUPRC | 0,7438 |
| AUROC | 0,8184 |
| precisión | 0,6055 |
| recall | 0,6883 |
| F1 | 0,6442 |
| TPR / FPR | 0,6883 / 0,2242 |
| TP / FP / FN / TN | 2.996 / 1.952 / 1.357 / 6.754 |
| prevalencia del conjunto | 0,3333 |

El AUPRC de test (0,7438) **supera** al de validación (0,7250). El conjunto con
el que se eligieron modelo y umbral no está sobreajustado.

### La corrida quedó incompleta

Estaba prevista a 15 épocas y se interrumpió en la séptima: el disco externo se
desconectó y el guard que aborta cuando más del 1 % de los parches resulta
ilegible detuvo el entrenamiento. El modelo entregado es el de la época 1, que
fue la mejor AUPRC de las seis épocas completadas.

| época | train | val | AUPRC |
|---|---|---|---|
| **1** | 0,6926 | 0,7448 | **0,7250** |
| 2 | 0,6198 | 0,7918 | 0,7044 |
| 3 | 0,5881 | 0,8148 | 0,6928 |
| 4 | 0,5635 | 0,9133 | 0,6909 |
| 5 | 0,5392 | 0,8197 | 0,7221 |
| 6 | 0,5177 | 0,7897 | 0,7227 |

La pérdida de entrenamiento baja de forma monótona mientras la de validación
sube: el modelo sobreajusta desde la primera época. Es el mismo
comportamiento que la auditoría había medido en la v1, con la diferencia de
que aquí queda a la vista en lugar de quedar enmascarado. Queda sin responder
si las épocas 7-15, con el learning rate ya bajo, habrían superado a la
primera; las épocas 5 y 6 repuntaban tras el mínimo de la 4.

---

## 3. Líneas base

Mismo conjunto de test, mismas columnas. El umbral de cada línea base se elige
en validación y se aplica en test, igual que el del modelo.

| | AUPRC | AUROC | precisión | recall | F1 |
|---|---|---|---|---|---|
| FWI solo | 0,3788 | 0,5369 | 0,3355 | 0,9899 | 0,5012 |
| Logística de píxel central | 0,6130 | 0,7455 | 0,4539 | 0,8146 | 0,5830 |
| **ConvLSTM (este modelo)** | **0,7438** | **0,8184** | **0,6055** | 0,6883 | **0,6442** |

La ConvLSTM bate a la regresión logística sobre el píxel central por **+0,131
de AUPRC**. Esa es la comparación que importa: la logística ve exactamente las
mismas variables, pero sólo en el píxel central y sin historia temporal. La
diferencia mide lo que aporta la estructura espacio-temporal, no las variables.

El umbral sobre FWI queda en 0,3788 de AUPRC, apenas por encima de la
prevalencia del conjunto (0,3333). Conviene leerlo con cuidado: las
`PHYSICS_RULES` ya exigen `FWI ≥ 1,0` a positivos **y** negativos, así que el
margen que le queda a esta línea base dentro del conjunto filtrado es estrecho
por construcción.

---

## 4. Precisión a prevalencia de despliegue

El conjunto de test tiene un tercio de positivos porque los parches se
generaron con muestreo 2:1. El dominio real tiene una prevalencia de
**2,79e-05** (55.913 igniciones sobre 2.003.093.540 celdas-día). Una precisión
medida en el primero no se traslada al segundo.

Reponderando con `precision_a_prevalencia(tpr, fpr, π)`, a TPR y FPR fijos:

| prevalencia π | precisión |
|---|---|
| **2,79e-05** (dominio real) | **0,000086** |
| 1e-04 | 0,000307 |
| 1e-03 | 0,003063 |
| 1e-02 | 0,030074 |
| 0,33 (el conjunto de test) | 0,601899 |

A prevalencia real, el punto de operación elegido maximizando F1 daría del
orden de **11.671 falsas alarmas por cada acierto**, unas 94.600 alarmas
diarias sobre el territorio completo frente a 11,8 igniciones reales al día.

> **Estas dos cifras son cotas superiores, no medidas.** La reponderación es
> exacta si los negativos del conjunto de test representan a los del dominio, y
> no lo hacen: pasan `PHYSICS_RULES` (`FWI ≥ 1,0`, `SWI_001 ≤ 80`,
> `RH_min ≤ 90`), se muestrean en el mismo mes que los positivos y se rechazan
> si hay fuego en el píxel central. Son negativos difíciles y de temporada. El
> denominador del dominio incluye enero sobre suelo encharcado y láminas de
> agua, donde el modelo casi con seguridad no dispara. El FPR real de despliegue
> sería menor, y la precisión mayor, en un factor que no se ha medido.

Esto no dice que el modelo no discrimine: el AUROC de 0,8184 es
independiente de la prevalencia y dice que ordena bien. Dice que **el punto de
operación** óptimo para un conjunto remuestreado 2:1 no sirve en un dominio
35.000 veces más raro.

La curva operativa completa (60 puntos) está en `outputs/test_results_v2.json`.
Exigiendo precisión útil:

| precisión exigida | recall que queda | umbral | FPR |
|---|---|---|---|
| ≥ 1e-04 | 0,6232 | 0,3792 | 1,71e-01 |
| ≥ 1e-03 | 0,2419 | 0,9708 | 6,32e-03 |
| ≥ 1e-02 | 0,0510 | 0,9921 | 1,15e-04 |
| ≥ 1e-01 | 0,0005 | 0,9960 | 0,00e+00 |

### Trazabilidad del modelo

El `.pth` no viaja en git: son 7,6 MB de pesos que no se pueden revisar ni
diferenciar. La huella es lo único que ata estos números al fichero que los
produjo.

```
fichero  models/ignition_convlstm_v2.pth
sha256   919f3421f4d4b2104367639f2886aff27b6140879ae2229f8fd05578b145a625
bytes    7.932.957
```

---

## 5. Propagación: persistencia frente al modelo

> **Advertencia obligatoria sobre el dominio.** Los dos números de esta sección
> **no son directamente comparables**. Se declaran en filas separadas, con su
> dominio, precisamente para no sugerir una comparación que no se sostiene.

| | IoU | dominio de evaluación |
|---|---|---|
| Persistencia `fire(t+1) = fire(t)` | 0,0522 | raster de toda España, **todos** los días de 2023-2024 con fuego (632 días) |
| ConvLSTM de propagación (`resultados_spread_v1.md`) | 0,2884 | parches de 32×32 **centrados en fuego**, sólo muestras con `y_sum > 0` |

El segundo dominio **excluye los días de extinción**, que son justo aquellos en
los que la persistencia puntúa 0,0 — copiar el estado de ayer acierta cero
cuando el fuego se apaga. Poner ambos números en la misma celda de una tabla
sobreestimaría al modelo.

Para una comparación válida hay que recalcular la persistencia sobre el mismo
dominio de parches. Mientras eso no se haga, el 0,2884 **no puede presentarse
como una mejora de 5,5× sobre la persistencia**.

Métricas completas de la persistencia, sobre su propio dominio: IoU 0,0522,
Dice 0,0854, precisión 0,1269, recall 0,1246, en 632 días informativos de 731.

---

## 6. Limitaciones

Todas medidas, no estimadas.

**Criterio de sitio fijo no causal.** Las celdas con detecciones en 8 o más
años distintos se descartan como instalaciones industriales, contando los 13
años completos. Eso usa información posterior a 2020 para filtrar datos de
entrenamiento. El equivalente causal (contar sólo hasta 2020, umbral reescalado
a 6 de 12) afecta a **22 celdas y 189 de 111.876 detecciones de train, un
0,169 %**. Se documenta y no se corrige: ser una instalación industrial es una
propiedad estable, así que la información filtrada es casi con seguridad
verdadera también en los años de train, y regenerar 131.733 parches por el
0,17 % de las detecciones no lo justifica.

**LST de tres fuentes.** La variable de temperatura superficial combina tres
productos, con el cambio de versión v1.0→v2.0 cayendo en la frontera entre
train y validación. Su resolución real es de 5 km, remuestreada a 1 km: la
variable aparenta un detalle espacial que no tiene.

**Etiqueta puntual frente a modelo regional.** La etiqueta es la del píxel
central del parche, mientras el modelo ve 64×64. La cabeza centrada mitiga el
desajuste —el 99,3 % de los parches tiene su píxel etiquetado en (32,32)— pero
los negativos siguen comprobando únicamente el píxel central: un parche
etiquetado como negativo puede contener fuego fuera del centro.

**El 3 % de los días se pierde.** El generador procesa el datacubo por chunks
mensuales y `t_target = t+1` cae fuera del chunk en el último día de cada mes:
unos **156 días de 4.700** no producen muestras. Corregirlo obligaría a
regenerar los parches.

**Unas 3.800 líneas sin auditar.** Los modelos tabulares, SwinV2 y
`SpreadDataset` quedaron fuera del alcance de la auditoría. No intervienen en
la corrida de ignición que produce estos resultados, pero sí en otras partes
del repositorio.

**Diversidad de negativos.** El modelo ha visto ~63.000 negativos distintos de
un universo de 2.000 millones de celdas-día. Es la limitación con más recorrido
y está desarrollada en `trabajo_futuro.md`.
