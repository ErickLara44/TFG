# XGBoost de ignición — estado real y ajustes pendientes

Documento de trabajo. Recoge lo verificado el 2026-08-29 reejecutando la
evaluación sobre `models/SpainXGBoost.pkl`, no lo que decían los CSV guardados.

---

## 1. Qué modelo es y dónde está

`models/SpainXGBoost.pkl` (3,8 MB) — `XGBClassifier` binario.

```
objective binary:logistic   eval_metric auc      n_estimators 1000
max_depth 6                 learning_rate 0.1    scale_pos_weight 2.0
subsample 0.8               colsample_bytree 0.8
reg_alpha 0.1               reg_lambda 1.0       random_state 42
```

41 features. `is_near_fire` **no** está entre ellas: el metadata del dataset
lista 42, pero el modelo guardado tiene 41. La fuga clásica (contar incendios
históricos cerca) está cortada.

Dataset: `<PROCESSED_DIR>/tabular/`, 6 CCAA (Galicia, Asturias, Castilla y León,
Extremadura, C. Valenciana, Andalucía), ratio 2:1 negativos:positivos, offset
`features(t) → label(t+1)`. Train ≤2020 (74.778), val 2021-2022 (78.114),
test 2023-2024 (21.369).

**Es el mejor de los cuatro tabulares.** Random Forest queda por debajo
(AUROC test 0,9209 vs 0,9316) y pesa 289 MB frente a 3,8 MB. LightGBM y
CatBoost guardados son inservibles: 24 features de un dataset viejo y
`n_features_in_ = 0` respectivamente.

---

## 2. Trampas que ya han mordido — no repetirlas

### 2.1 El modelo exige features NORMALIZADAS

Pasarle `test.parquet` crudo no lanza error. Predice, y da basura:

| Entrada | AUROC val | AUROC test |
|---|---|---|
| `test_normalized.parquet` | 0,8684 | **0,9316** |
| `test.parquet` (crudo) | 0,5340 | **0,5459** |

Random Forest con el crudo baja a 0,363 — peor que tirar una moneda. Hay que
usar los `*_normalized.parquet` o aplicar `<PROCESSED_DIR>/tabular/scaler.pkl`.

**Ajuste pendiente:** guardar el scaler *dentro* del pickle del modelo
(`Pipeline(scaler, clf)`) para que sea imposible saltárselo. Es el fallo
silencioso más caro que tiene el repo ahora mismo.

### 2.2 Reetiquetar con FIRMS sin quitar los ambiguos da un número falso-malo

Al medir contra `is_new_fire_firms` en bruto sale AUROC 0,8196 / AP 0,2127.
Parece un desastre y no lo es. De las 7.123 celdas que `is_fire` marca como
fuego en el test, solo **1.617 (23%)** tienen anomalía térmica MODIS+VIIRS ese
día. Las otras 5.506 son perímetro quemado sin detección — y pasan a contar
como negativas, penalizando al modelo por acertar en ellas.

Probabilidad media por grupo:

| Grupo | n | p media |
|---|---|---|
| cubo=1, FIRMS=1 (ignición real) | 1.617 | 0,509 |
| cubo=1, FIRMS=0 (perímetro sin anomalía) | 5.506 | 0,480 |
| cubo=0, FIRMS=0 (celda aleatoria) | 14.246 | **0,029** |

Los dos primeros son indistinguibles para el modelo. No falla: la etiqueta le
pide separar dos cosas que son lo mismo.

Quitando las 5.506 ambiguas — **ignición FIRMS vs celda aleatoria**:

| Conjunto | n | pos | prev | AUROC | AP | lift |
|---|---|---|---|---|---|---|
| FIRMS 2023-2024 | 15.863 | 1.617 | 10,2% | **0,9358** | 0,702 | 6,89× |
| FIRMS 2023 | 8.314 | 1.183 | 14,2% | 0,9425 | 0,783 | 5,50× |
| FIRMS 2024 | 7.549 | 434 | 5,7% | 0,9127 | 0,447 | 7,78× |
| *(ref. etiqueta del cubo)* | 21.369 | 7.123 | 33,3% | 0,9316 | 0,876 | 2,63× |

**El modelo sale mejor con la etiqueta FIRMS independiente que con la del
datacubo.** El 0,93 publicado no es humo.

Script: `scripts/evaluate_xgboost_firms.py` (valida la alineación de rejilla
con asserts duros; falla en vez de dar métricas plausibles).

---

## 3. Lo que NO se puede afirmar del 0,93

### 3.1 La salida no es una probabilidad de ignición

Dentro del dataset la calibración es decente:

| Bin del modelo | n | p media | frecuencia real |
|---|---|---|---|
| [0,00–0,05) | 13.337 | 0,004 | 0,029 |
| [0,10–0,20) | 410 | 0,143 | 0,241 |
| [0,30–0,50) | 308 | 0,393 | 0,438 |
| [0,50–0,70) | 275 | 0,609 | 0,582 |
| [0,90–1,00] | 517 | 0,968 | 0,894 |

Pero ese "dentro" es un mundo artificial. Prevalencia del dataset: **1 de cada
9**. Prevalencia real medida sobre FIRMS en las 6 CCAA, 2023-2024:

```
celdas en la máscara:  286.899
días:                      731
celdas-día:        209.723.169
ignición FIRMS:          3.485
tasa base real:    1,662e-05  →  1 de cada 60.178
```

**Inflado 6.134×.** Corrigiendo el prior por Bayes (k = 1,465e-04):

| Dice el modelo | Prob. real de ignición | 1 de cada |
|---|---|---|
| 0,50 | 0,015 % | 6.827 |
| 0,90 | 0,13 % | 759 |
| 0,95 | 0,28 % | 360 |
| 0,99 | 1,43 % | 69 |
| 0,999 | 12,8 % | 7 |

Un 0,90 del modelo **no** es "90% de que arda", es ~1 entre 759. Si la web
publica ese número tal cual, es indefendible. Explica también por qué el umbral
óptimo salía en 0,015 sobre la etiqueta del cubo: el modelo no vive en la
escala que aparenta.

### 3.2 La tarea es más fácil de lo que suena

Los negativos se muestrean uniformemente al azar sobre toda España y todos los
días (`scripts/build_tabular_fast.py:113-127`). Una celda-día aleatoria suele
ser agua, urbano o secarral en enero — el modelo les da 0,029 de media.
Distinguir eso de "celda ardiendo en Galicia en agosto" no es el problema
operativo. El problema es cuál de las celdas *plausibles* se enciende mañana.

### 3.3 Val (0,868) sale peor que test (0,932)

Inversión anómala, sin investigar. Sugiere que el split de test es más fácil,
no que el modelo generalice mejor hacia el futuro. Es la pregunta más probable
en la defensa y la más barata de responder.

### 3.4 La etiqueta de entrenamiento no es homogénea

`is_fire` cambia de fuente en 2015: persistencia ~0% antes, 31-71% después.
Train es ≤2020, test 2023-2024. Este modelo se entrenó **antes** de que se
reconstruyera la etiqueta con FIRMS.

---

## 4. Ajustes pendientes, por orden

### P1 — Recalibrar la salida (horas)
Aplicar la corrección de prior de §3.1, o una isotónica/Platt sobre una muestra
**representativa** (sin inflar). Exponer en la API la probabilidad corregida,
no la cruda. Avisos: la corrección es global, así que no arregla que el modelo
esté peor calibrado en invierno que en agosto ni en Galicia que en Almería;
asume muestreo uniforme de negativos, que aquí sí se cumple.

### P2 — Empaquetar scaler + modelo juntos (horas)
`Pipeline(StandardScaler, XGBClassifier)` en un solo pickle. Cierra §2.1.

### P3 — Reconstruir el dataset con etiqueta FIRMS (días)
Positivos = `is_new_fire_firms`, negativos = aleatorios. Es el test honesto de
verdad: el actual muestrea positivos desde `is_fire`, así que los positivos
FIRMS son un subconjunto sesgado. Reentrenar sobre eso.

### P4 — Negativos duros (días)
Sustituir el muestreo uniforme por celdas con combustible, en temporada, que no
ardieron. Es lo que convierte el AUROC en una métrica operativa. Sube el listón:
esperar que el 0,93 baje, y eso será una buena señal, no una mala.

### P5 — Explicar la inversión val/test (§3.3)

### P6 — Reentrenar LightGBM y CatBoost o borrarlos
Los pickles actuales no cargan contra el dataset vigente. Ocupan sitio y
sugieren una comparación de cuatro modelos que hoy no se puede reproducir.

### P7 — Sacar los `.pkl` del control de versiones
Están trackeados; `SpainRandomForest.pkl` son 289 MB dentro del repo.

---

## 5. Sobre 2025-2026

**No se puede evaluar el XGBoost ahí, y no es cuestión de bajar más datos.**

Bajado el 2026-08-29 con `scripts/download_firms.py`:

| Fuente | Detecciones nuevas | Rango real |
|---|---|---|
| MODIS_SP | 17.444 | 2025-01-01 → 2026-04-29 |
| VIIRS_SNPP_SP | 66.020 | 2025-01-01 → 2026-04-27 |

Eso da la **etiqueta**. Los 41 predictores (ERA5, NDVI, FAPAR, LAI, SWI, FWI,
LST) salen de `IberFire.nc`, que termina el 2024-12-31. Sin extender el
datacubo no hay `X` que darle al modelo.

Detalles de esa descarga:
- De 2026-05 en adelante no hay datos (retraso del archivo de procesado
  estándar). Quedaron 27 ventanas MODIS y 25 VIIRS con solo la cabecera CSV
  (127 bytes). **Existen en disco**, así que un relanzamiento las saltará por el
  `if destino.exists(): continue` de `download_firms.py:171`. Para rellenarlas
  cuando la NASA publique esos meses:
  ```
  find "$IBERFIRE_PROCESSED_DIR/firms" -name "202[56]-*.csv" -size -200c -delete
  ```
- Los consolidados `modis_sp_2025_2026.csv` y `viirs_snpp_sp_2025_2026.csv`
  contienen en realidad **toda la serie** desde 2009 y 2012: el script hace glob
  del directorio entero y solo usa `--start/--end` para el nombre. Solapan con
  los `*_2009_2024.csv` / `*_2012_2024.csv` anteriores.
- `is_fire_firms.nc` sigue cubriendo 2012-01-20 → 2024-12-31. Habría que
  regenerarlo para incorporar 2025-2026.

---

## 6. Aviso que no es de XGBoost pero cuelga de aquí

`resultados_test_effis_2025.md` presenta un 95% de accuracy del ConvLSTM sobre
incendios de 2025 como validación en datos futuros. Ese número **no se
sostiene**: se sirvió con el remapeo silencioso que corrigió el hallazgo F-07.
El propio código lo documenta al lanzar ahora la excepción
(`src/api/data_fetcher.py:303-307`): "antes se remapeaba en silencio al mismo
día de 2021, lo que servía predicciones con topografía y NDVI de otro año sin
avisar". Si ese documento va al TFG tal cual, es atacable.
