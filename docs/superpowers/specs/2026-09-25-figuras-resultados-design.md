# Figuras y tablas del capítulo de Resultados — spec de diseño

Fecha: 2026-09-25
Alcance: capítulo 6 (Resultados y discusión) de la memoria del TFG.
Estado: propuesta, pendiente de aprobación.

---

## 1. El problema que resuelve esta spec

El capítulo de Resultados está redactado (`docs/memoria/resultados.tex`) pero **sin
una sola figura**. El repositorio contiene 19 ficheros `.png`, y **ninguno es
utilizable**: todos son anteriores a las correcciones de septiembre de 2026, y dos
de ellos describen el Swin Transformer en lugar del modelo entregado.

Esta spec enumera qué figuras conviene generar, con qué forma, desde qué dato
medido, y en qué orden de prioridad.

## 2. Las dos restricciones que gobiernan todo

### 2.1 La memoria se imprime, y puede imprimirse en blanco y negro

Es la restricción dominante y descarta de entrada cualquier figura cuya identidad
dependa del color. Consecuencia práctica, aplicable a **todas** las figuras con
más de una serie:

- cada serie se distingue por **estilo de línea** (continua, discontinua, punteada,
  raya-punto) **y** por **forma de marcador** (círculo, cuadrado, triángulo, rombo),
  no solo por color;
- toda serie lleva **etiqueta directa** junto a su trazo, además de la leyenda;
- los rellenos usan **textura direccional** a 45° / 135° cuando hay solapamiento.

El color queda como refuerzo, nunca como portador único de identidad.

### 2.2 Ningún eje doble

Prohibido mezclar dos escalas en un mismo plot. Afecta a una figura concreta: el
historial de entrenamiento tiene pérdidas (≈0,5–0,9) y AUPRC (≈0,69–0,73). No van
juntos en un eje: van en **dos paneles apilados que comparten el eje X**.

### 2.3 Regla de forma

La forma se elige por el trabajo del dato, antes del color:

| Trabajo del dato | Forma |
|---|---|
| Comparar magnitud entre modelos | barras horizontales |
| Compromiso entre dos métricas continuas | curva |
| Evolución por época | línea, un panel por magnitud |
| Una serie es el mensaje, el resto contexto | **énfasis**: una destacada, el resto en gris |
| Dos números contrastados | **no es figura**: es tabla o cifra destacada |
| Caída con la distancia | barras o escalón, no línea suave |

---

## 3. Inventario de figuras

### NIVEL A — generables ahora, sin disco externo y sin reentrenar

Todas salen de JSON ya medidos que están en `outputs/`. Coste bajo, valor alto.

---

**A1. Curva operativa a prevalencia de despliegue** ← la figura más importante del capítulo

- **Qué muestra:** sensibilidad frente a precisión reponderada a la prevalencia real
  ($2{,}79\cdot10^{-5}$), recorriendo los 60 umbrales medidos.
- **Forma:** curva simple, un solo trazo, escala logarítmica en el eje de precisión.
- **Por qué:** es la traducción visual del argumento central de §6.2.4 — el modelo
  sirve para *priorizar* y no para *detectar*. La tabla da dos puntos; la curva
  muestra que no existe ningún umbral que resuelva el problema, y eso es lo que hay
  que defender.
- **Datos:** `outputs/test_results_v2.json` → `curva_operativa[].tpr` y
  `.precision_real` (60 puntos, umbral 0,231–0,996).
- **Anotar:** el punto de operación elegido ($\theta = 0{,}3248$) marcado y
  etiquetado, y el punto de $\theta \approx 0{,}994$ donde la precisión sube a
  0,0062 a costa de un recall de 0,0255.
- **Ubicación:** §6.1.4, junto a la Tabla de prevalencia.

---

**A2. Comparación de AUPRC frente a líneas base — ignición**

- **Qué muestra:** AUPRC de FWI (0,3788), logística (0,6130) y ConvLSTM (0,7438),
  con la prevalencia del conjunto (0,3333) como línea de azar.
- **Forma:** barras horizontales ordenadas, **con énfasis**: la ConvLSTM destacada,
  las dos líneas base en gris. Regla de azar como línea vertical de referencia.
- **Por qué énfasis y no categórico:** el mensaje es una serie, no tres identidades.
- **Datos:** `outputs/baselines_ignicion.json` + `outputs/test_results_v2.json`.
- **Ubicación:** §6.1.3.

---

**A3. Comparación de AUPRC frente a líneas base — propagación**

- **Qué muestra:** los cuatro valores en validación y test: quemar lo detectado
  (0,0023 / 0,0021), dilatación (0,0837 / 0,0554), logística (0,1641 / 0,1260),
  ConvLSTM (0,5707 / 0,5546).
- **Forma:** barras horizontales agrupadas por modelo, dos barras por grupo
  (val / test), con **textura** distinguiendo val de test para que sobreviva al
  blanco y negro. Escala logarítmica: hay tres órdenes de magnitud entre el azar y
  el modelo.
- **Por qué:** enseña a la vez la magnitud de la mejora (4,4×) y la estabilidad
  val↔test, que son dos de los cuatro argumentos de §6.2.5.
- **Anotar:** que «quemar lo detectado» **coincide exactamente** con la prevalencia.
  Es la verificación de que la etiqueta quedó bien definida y merece una anotación
  explícita en la figura, no solo en el texto.
- **Datos:** `outputs/baselines_spread.json` + `outputs/resultados_spread_v2.json`.
- **Ubicación:** §6.1.5.

---

**A4. Historial de la corrida de ignición** ← la figura que hace visible el sobreajuste

- **Qué muestra:** las seis épocas ejecutadas.
- **Forma:** **dos paneles apilados** compartiendo eje X (época).
  - Panel superior: pérdida de entrenamiento y de validación. Dos series → dos
    estilos de línea + dos marcadores + etiqueta directa.
  - Panel inferior: AUPRC de validación, con la época elegida marcada.
  - Zona 7–15 sombreada y rotulada «no ejecutadas».
- **Por qué dos paneles:** un solo eje mezclaría pérdida y AUPRC. Eje doble prohibido.
- **Por qué importa:** el cruce de las dos pérdidas —una baja, la otra sube— es el
  argumento de §6.2.3, y en texto cuesta; en figura es inmediato.
- **Datos:** `outputs/ignition_metrics_v2.json` → `historial`.
- **Ubicación:** §6.1.2.

---

**A5. Alcance de la propagación**

- **Qué muestra:** p(arder) por distancia al frente: 0,1196 a 1 celda, 0,0224 en
  diagonal, 0,0000 a partir de 2.
- **Forma:** barras verticales, tres barras visibles más una zona rotulada «0,0000 en las 38 distancias restantes». **No** curva suave: la caída es un escalón, y
  una línea interpolaría valores que no existen.
- **Por qué:** es el hallazgo físico del trabajo y justifica la arquitectura
  convolucional. Una figura lo fija en la memoria del lector.
- **Datos:** `outputs/baselines_spread.json` → `dilatacion_tabla` (40 distancias, 38 nulas).
- **Ubicación:** §6.1.6.

---

**A6. Curva ROC de ignición con líneas base** *(opcional)*

- **Qué muestra:** TPR frente a FPR para los tres modelos.
- **Forma:** tres curvas, estilos de línea distintos, diagonal de azar punteada.
- **Por qué solo opcional:** el AUROC es optimista bajo prevalencia baja, como se
  argumenta en §4.4. Incluirla por convención está bien; presentarla como
  resultado principal contradiría el propio Marco Teórico. Si entra, va
  **después** de A1 y A2, nunca antes.
- **Datos:** los 60 puntos de `curva_operativa` para la ConvLSTM. Para las dos
  líneas base solo hay el punto de operación, no la curva completa → o se
  recalculan, o se dibujan como **puntos** sobre el plano ROC en lugar de curvas.
- **Ubicación:** §6.1.3.

---

### NIVEL B — requieren disco externo y ejecutar inferencia

Coste medio. Ojo con el disco: se desconecta bajo carga sostenida.

---

**B1. SHAP sobre el modelo entregado**

- **Qué muestra:** importancia de las 37 entradas de ignición.
- **Forma:** barras horizontales para el resumen; *beeswarm* para la distribución.
- **Por qué es obligatoria:** cierra el objetivo específico de interpretabilidad que
  declara §2.2. Ahora mismo ese objetivo no tiene resultado que lo respalde.
- **Crítico:** las `shap_swinv2_*.png` existentes son del **Swin**, no del modelo
  entregado, y de febrero. Hay que regenerarlas sobre
  `models/ignition_convlstm_v2.pth` (sha `919f3421…`).
- **Contrastar:** qué variables dominan frente a lo que predice la literatura del
  Estado del Arte. Si coinciden, refuerza; si no, es un hallazgo.
- **Ubicación:** §6.1.7, que ahora está vacía.

---

**B2. Mapa de probabilidad de ignición**

- **Qué muestra:** salida del modelo sobre el territorio para una fecha de test.
- **Forma:** mapa coroplético, **rampa secuencial de un solo tono**, claro→oscuro.
  Nunca arcoíris. Leyenda de escala obligatoria.
- **Por qué:** es la única figura que demuestra que el sistema produce algo
  espacialmente coherente, y responde al objetivo de visualización geoespacial.
- **Sugerencia de fecha:** un día de la oleada de agosto, para que se vea señal.
- **Regenerar:** `map_probability_2023.png` es de febrero y del pipeline anterior.
- **Ubicación:** §6.1.7 o sección propia.

---

**B3. Predicción de propagación sobre un incendio concreto**

- **Qué muestra:** para un incendio de test: celdas que ya ardían, celdas nuevas
  reales, y celdas nuevas predichas.
- **Forma:** tres paneles pequeños uno al lado de otro (*small multiples*) sobre la
  misma ventana 32×32. **Categorías, no rampa**: tres estados discretos, cada uno
  con relleno y textura distinguibles en blanco y negro.
- **Por qué:** con prevalencia del 0,2 %, las métricas agregadas son abstractas.
  Un caso concreto hace tangible qué acierta y qué falla.
- **Elegir:** un incendio con varias celdas nuevas — la mediana es 2, así que
  conviene uno del percentil alto para que se vea algo.
- **Ubicación:** §6.1.5.

---

### NIVEL C — requieren cómputo que todavía no existe

---

**C1. Curva de fiabilidad y Brier score**

- **Estado:** es el trabajo pendiente declarado en §6.2.6. El checkpoint lleva
  `calibracion=None`.
- **Forma, cuando exista:** probabilidad predicha frente a frecuencia observada,
  con la diagonal de calibración perfecta punteada e histograma de ocupación de
  cada intervalo debajo.
- **Nota:** `outputs/tabular_stats/calibration.png` existe, pero es del pipeline
  tabular sobre 6 CCAA. **No sirve** como calibración de los modelos entregados.

---

## 4. Lo que NO debe hacerse

| Tentación | Por qué está mal |
|---|---|
| Pérdidas y AUPRC en un mismo plot con dos ejes | La alineación de escalas es arbitraria e inventa correlación |
| Tres heatmaps de matriz de confusión | Tres modelos × 4 celdas es una tabla. Ya está como tabla |
| Barras coloreadas más oscuras donde más altas | Doble codificación: la longitud ya dice la magnitud |
| Rampa arcoíris en el mapa | Un tono, claro→oscuro |
| Un gráfico de 0,6055 vs 8,57·10⁻⁵ | Dos números no son figura. Es tabla o cifra destacada |
| Tarta de nada | No hay dato de parte-a-todo en este capítulo |
| Reutilizar las `.png` existentes | Todas anteriores a las correcciones |

---

## 5. Veredicto sobre los 19 PNG existentes

| Fichero | Fecha | Veredicto |
|---|---|---|
| `confusion_matrices.png` | 13/02/26 | descartar: ya es tabla, y es previa |
| `roc_comparison.png` | 13/02/26 | regenerar como A6 si se quiere ROC |
| `map_predictions_2023.png` | 16/02/26 | regenerar → B2 |
| `map_probability_2023.png` | 16/02/26 | regenerar → B2 |
| `feature_scatterplot_matrix.png` | 17/02/26 | descartar del capítulo: es exploración de datos, no resultado. Cabe en Desarrollo o anexo |
| `shap_swinv2_beeswarm.png` | 24/02/26 | **no usar**: es del Swin. Regenerar → B1 |
| `shap_swinv2_importance_bar.png` | 24/02/26 | **no usar**: idem |
| `validacion_series_temporales_compacto.png` | 07/10/25 | posible reutilización en **Desarrollo** como esquema del protocolo de validación, no como resultado |
| `mapa_area_quemada_simple.png` | 09/10/25 | candidata para la **introducción**, no para resultados |
| `outputs/tabular_stats/*.png` (7) | — | dominio de 6 CCAA. Solo si los modelos tabulares entran en el capítulo, y declarando el cambio de dominio |
| `reports/figures/*.png` (3) | — | revisar: probablemente exploración de datos |

---

## 6. Orden de ejecución propuesto

1. **A4** (historial) — la más simple y sostiene §6.2.3
2. **A2** y **A3** (comparativas de líneas base) — el núcleo del capítulo
3. **A1** (curva operativa) — la más importante, pero requiere cuidado con la
   escala logarítmica
4. **A5** (alcance)
5. **A6** (ROC) si se decide incluirla
6. **B1** (SHAP) — necesaria para cerrar el objetivo de interpretabilidad
7. **B2**, **B3** (mapas) — las que mejor comunican, las más costosas
8. **C1** queda como trabajo futuro declarado

Los seis primeros pasos no tocan el disco externo ni reentrenan nada: salen de
JSON ya medidos.

## 7. Implementación

- **matplotlib**, sin estilos por defecto: rejilla fina y recesiva, sin marcos
  superiores ni derechos, sin líneas de rejilla discontinuas.
- Salida en **PDF vectorial** (`.pdf`), no PNG, para que el texto de los ejes
  escale con la memoria. `\includegraphics` acepta PDF sin cambios.
- Un script por figura en `scripts/figuras/`, cada uno leyendo su JSON y sin
  dependencias entre ellos, de modo que regenerar una no obligue a regenerar todas.
- Tipografía de los ejes a un tamaño que, reducido al ancho de columna, siga siendo
  legible: comprobar al 100 % de escala impresa, no en pantalla.
- Paleta: validar con `scripts/validate_palette.js` de la skill `dataviz` antes de
  fijarla, y aun así no depender del color para la identidad (§2.1).

## 8. Decisiones abiertas

1. ¿Entra la **ROC** (A6)? Es convención en la literatura, pero el Marco Teórico
   argumenta que es optimista bajo prevalencia baja.
2. ¿Entran los **modelos tabulares** en el capítulo? Si sí, hay que declarar que su
   dominio son 6 CCAA y que sus métricas no son comparables con la ConvLSTM.
3. ¿**Color o blanco y negro**? La spec asume que debe funcionar en ambos. Si la
   entrega es digital y en color garantizado, algunas restricciones se relajan —
   pero no recomiendo asumirlo.
