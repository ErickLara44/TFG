# Un XGBoost que compita de verdad con la ConvLSTM — spec de diseño

Fecha: 2026-09-25
Alcance: tarea de ignición. Líneas base y capítulo de Resultados.
Estado: propuesta, pendiente de aprobación.

---

## 1. El problema, medido

El repositorio contiene dos modelos de ignición cuyas cifras invitan a una
comparación que **no es válida**:

| | AUROC | Dominio | Negativos | Etiqueta |
|---|---|---|---|---|
| XGBoost tabular | 0,9316 | 6 CCAA | **aleatorios** | `is_fire` del cubo |
| ConvLSTM | 0,8184 | todo el datacubo | **filtrados por física** | fuegos > 30 ha |

Puestas juntas sin explicación, cualquier lector concluye que el modelo profundo
es peor. La conclusión sería falsa, y el motivo está en el código.

### 1.1 La causa: cómo se muestrean los negativos

`src/data/data_tab.py` toma los negativos así:

```python
t_samples  = rng.choice(t_pool, size=batch)         # cualquier día
px_samples = rng.integers(0, n_pixels, size=batch)  # cualquier celda
if (t, y, x) not in fire_set:                       # solo rechaza fuegos reales
    neg_events.append(...)
```

Uniformes en espacio y tiempo. **`PHYSICS_RULES` aparece cero veces** en
`data_tab.py` y en `build_tabular_fast.py`.

`src/data/data_ignition_improved.py`, en cambio, aplica:

```python
PHYSICS_RULES = (("FWI", "ge", 1.0), ("SWI_001", "le", 80.0), ("RH_min", "le", 90.0))
```

por igual a positivos y negativos, en el mismo mes, rechazando si hay fuego en
el píxel central.

El comentario que acompaña a esa constante (hallazgo **F-02** de la auditoría)
ya explica por qué importa: filtrar sólo una clase hacía las dos
«trivialmente separables con las mismas variables de entrada».

### 1.2 Qué pregunta responde cada modelo

- **XGBoost:** ¿es esto un día de agosto en Galicia con combustible, o una celda
  cualquiera en enero sobre suelo encharcado?
- **ConvLSTM:** entre celdas que **todas** cumplen FWI≥1, suelo seco y humedad
  baja, en el mismo mes y junto a un fuego real, ¿cuál se enciende?

La primera se resuelve casi con la temperatura y el mes.

---

## 2. Qué NO hay que hacer

**No rehacer el pipeline tabular entero.** Aunque se le añadiera el filtro de
física, seguirían difiriendo el dominio, la etiqueta y la extracción de
variables. Serían dos pipelines paralelos que hay que mantener sincronizados
para que la comparación se sostenga, y esa sincronización se rompe al primer
cambio. Es el mismo error que llevó a tener seis entrenadores de propagación.

---

## 3. Enfoque propuesto

**El XGBoost entra como una línea base más dentro del arnés que ya existe**,
`scripts/baselines_ignicion.py` (199 líneas), que hoy produce las dos
referencias del capítulo.

Ese script ya tiene todas las piezas:

- `_cargar(split_dir, extractor, limite)` — lee los `.pt` de un split
- `vector_central(x)` — extrae el píxel central de un parche
- `_metricas(y_true, scores, umbral)` — calcula el bloque de métricas
- selección de umbral en validación, aplicación en prueba

Consumiendo **los mismos parches `.pt` que entrena la ConvLSTM**, el XGBoost
hereda gratis y por construcción: los mismos negativos filtrados por física, la
misma etiqueta de 30 ha, el mismo dominio, la misma partición temporal y el
mismo protocolo de umbral. La comparación pasa a ser válida sin mantener nada
sincronizado, porque no hay dos fuentes de datos: hay una.

### 3.1 La escalera de variantes

En lugar de un único XGBoost, se proponen **tres**, que convierten la línea base
en una ablación capaz de responder a la pregunta que de verdad importa: *¿qué
aporta la arquitectura espaciotemporal?*

| Variante | Qué ve | Nº de variables | Qué mide |
|---|---|---|---|
| **XGB-central** | píxel central, último instante | 37 | el algoritmo, sin estructura |
| **XGB-temporal** | píxel central, los 3 instantes | 111 | qué aporta la historia temporal |
| **XGB-parche** | estadísticos del parche (media, máx, desv. por canal e instante) | ~333 | qué aporta el contexto espacial |

La interpretación del resultado está definida de antemano, que es la única forma
de que la comparación sea honesta:

- Si **XGB-parche** alcanza a la ConvLSTM, la arquitectura profunda no está
  justificando su complejidad, y hay que decirlo.
- Si la ConvLSTM se mantiene por delante de **XGB-parche**, entonces aporta algo
  que unos estadísticos agregados no capturan, y la afirmación del capítulo
  queda reforzada con un rival serio en lugar de con una logística que no
  convergió.

Ambos desenlaces son publicables. Comprometerse con la lectura antes de medir
es lo que impide elegir la narrativa después.

### 3.2 Arreglar la logística en la misma pasada

El mismo arnés contiene el hallazgo abierto: la regresión logística
**no convergió** y se ajustó sin normalizar.

```python
clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
```

Sin `StandardScaler` por delante. Dado que hay que tocar el fichero, se corrige
a la vez:

- anteponer `StandardScaler`
- elevar `max_iter` y **verificar** la convergencia en lugar de suponerla
- abortar si no converge, en vez de reportar un número silenciosamente sesgado

Esto cierra el `PENDIENTE` de `ignition_pendiente.md` y elimina la cota superior
que hoy afecta al resultado central del capítulo.

### 3.3 Random Forest

Añadir también **RandomForest** en la variante `central`, por dos motivos: está
declarado en los objetivos de la memoria (§2.2) y el coste marginal es una
llamada, ya que comparte el arnés.

---

## 4. Qué sale de aquí

### 4.1 Datos

`outputs/baselines_ignicion.json` amplía su estructura con las claves nuevas,
manteniendo las existentes para no romper las figuras ya generadas:

```
fwi_solo                      (existente)
logistica_pixel_central       (existente, ahora convergida y normalizada)
random_forest_central         (nueva)
xgboost_central               (nueva)
xgboost_temporal              (nueva)
xgboost_parche                (nueva)
```

Cada entrada conserva el bloque de métricas actual: `auprc`, `auroc`,
`precision`, `recall`, `f1`, `tpr`, `fpr`, `tp/fp/fn/tn`, `umbral`,
`prevalencia_del_conjunto` y el recuento de parches leídos.

### 4.2 Figuras

- **A2** pasa de 3 modelos a 6 en sus seis paneles. Se regenera sola: lee el
  JSON, no tiene cifras escritas a mano.
- **A9 (nueva):** la escalera de ablación — qué gana cada modelo conforme se le
  da más contexto, hasta la ConvLSTM.

### 4.3 Memoria

- **§5.4.5 Líneas base:** describir las cuatro nuevas y el criterio de lectura.
- **§6.1.3:** la tabla comparativa crece.
- **§6.2.1 «Qué aporta la estructura espaciotemporal»:** hoy se apoya en la
  diferencia con una logística no convergida. Pasa a apoyarse en la ablación
  completa, que es un argumento mucho más difícil de discutir.
- **§6.2.2:** si la logística converge, la limitación declarada desaparece o se
  cuantifica.
- **Objetivos (§2.2):** Random Forest y XGBoost dejan de ser una promesa sin
  respaldo en los resultados.

---

## 5. Coste y riesgos

**Volumen.** Según `baselines_ignicion.json`, el arnés ya lee 20.000 parches de
entrenamiento, 24.309 de validación y 13.059 de prueba. Las variantes nuevas no
añaden lecturas: se extraen los tres vectores en la misma pasada.

**El disco externo.** Es la restricción real. Se desconecta bajo carga sostenida
y `torch.load` no detecta la corrupción. Mitigación: una única pasada de lectura
que materialice las tres matrices de variables en memoria o en un `.npz` local,
y entrenar después contra eso. Si el disco cae a mitad, se reanuda desde el
`.npz` sin volver a leerlo.

**Fuga por normalización.** `StandardScaler` se ajusta **sólo** con
entrenamiento y se aplica a validación y prueba. Ajustarlo sobre el conjunto
completo sería una fuga, y es un error clásico.

**Sobreajuste del XGBoost.** Con 333 variables y 20.000 muestras,
`xgboost_parche` puede sobreajustar. Los hiperparámetros se eligen en
validación, nunca en prueba, y se registran en el JSON.

**Riesgo narrativo, que conviene nombrar.** Es posible que `xgboost_parche`
**gane** a la ConvLSTM. Sería un resultado incómodo y perfectamente publicable:
significaría que, en este problema y con estos datos, unos estadísticos
agregados bastan. Dado que el hilo conductor del trabajo ha sido detectar
métricas que se sostienen mal, ocultarlo sería incoherente.

---

## 6. Orden de ejecución

1. Arreglar la logística (`StandardScaler` + convergencia verificada) y
   comprobar cuánto se mueve el 0,6130
2. `XGB-central` y `RandomForest-central`
3. `XGB-temporal`
4. `XGB-parche`
5. Regenerar `baselines_ignicion.json` y la figura A2
6. Figura A9 con la escalera
7. Actualizar §5.4.5, §6.1.3, §6.2.1 y §6.2.2

Los pasos 1 y 2 ya responden a la pregunta principal. Del 3 en adelante es
refinamiento.

---

## 7. Decisiones abiertas

1. **¿Se retira el pipeline tabular antiguo?** Sus cinco `.pkl` quedarían sin
   uso en la memoria. Propuesta: conservarlos marcados y explicar en el Anexo
   por qué sus cifras no son comparables — es la tercera fuga documentada del
   trabajo, después de `is_near_fire` y de la huella completa en propagación.
2. **¿Entran CatBoost y LightGBM?** Están entrenados. Sobre el arnés nuevo el
   coste marginal es bajo, pero cuatro modelos tabulares en una tabla aportan
   poco sobre dos.
3. **¿Qué se hace si `xgboost_parche` gana?** Conviene decidirlo **ahora**, no
   al ver el número.
