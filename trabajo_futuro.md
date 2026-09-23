# Trabajo futuro — modelo de ignición

Este documento recoge las líneas de trabajo que la evaluación del 23/09/2026
dejó justificadas con medidas, no con intuiciones. Cada una cita la evidencia
que la motiva.

Estado del que se parte: ConvLSTM de ignición, AUPRC 0,7438 y AUROC 0,8184 en
el conjunto de test (2023-2024), frente a 0,6130 de una regresión logística
sobre el píxel central y 0,3788 de un umbral sobre FWI. Los detalles están en
`outputs/test_results_v2.json` y `outputs/baselines_ignicion.json`.

---

## 1. Ampliar el conjunto negativo

**La línea con más recorrido, y la que mejor está respaldada por los datos.**

### El problema, medido

El conjunto de entrenamiento tiene ~31.000 positivos y ~63.000 negativos
(ratio 2:1, medido en el arranque del entrenamiento como `neg/pos 2.03`).
El dominio real son 421.882 celdas de España × 4.748 días ≈ 2.000 millones de
celdas-día, de las cuales 55.913 son ignición: una prevalencia de 2,79e-05.

El modelo ha visto **63.000 negativos distintos de un universo de 2.000
millones**. No es que el ratio de entrenamiento sea incorrecto — es que la
*diversidad* de la clase negativa es minúscula.

Eso se manifiesta en la curva operativa de `outputs/test_results_v2.json`:

| precisión exigida (a prevalencia real) | recall que queda | umbral | FPR |
|---|---|---|---|
| ≥ 1e-04 | 0,6232 | 0,3792 | 1,71e-01 |
| ≥ 1e-03 | 0,2419 | 0,9708 | 6,32e-03 |
| ≥ 1e-02 | 0,0510 | 0,9921 | 1,15e-04 |
| ≥ 1e-01 | 0,0005 | 0,9960 | 0,00e+00 |

Para bajar los falsos positivos el modelo tiene que volverse casi mudo. Ese
perfil es el síntoma de no haber visto suficientes negativos difíciles como
para separarlos en la parte alta de la curva.

### Lo que NO es la solución

Reentrenar con el ratio real, 1:35.000. Dos razones:

1. **No cabe.** 31.000 positivos a prevalencia real exigirían 1.100 millones de
   negativos.
2. **No haría falta aunque cupiera.** El ratio de entrenamiento no determina si
   el modelo discrimina, sino a qué *prior* queda calibrado. La prueba está en
   los propios resultados: el AUROC de 0,8184 mide capacidad de ordenar y es
   independiente del umbral y de la prevalencia. Si el muestreo 2:1 hubiera
   impedido aprender, el AUROC sería 0,5.

Entrenar remuestreado y reportar a prevalencia real es la práctica correcta,
siempre que el prior se declare. `src/metrics.py` y la curva operativa de
`scripts/evaluate_ignition.py` existen precisamente para eso.

### La propuesta

Mantener los positivos y multiplicar el número **absoluto** de negativos:

| | positivos | negativos | total |
|---|---|---|---|
| Actual (2:1) | ~31.000 | ~63.000 | ~94.000 |
| Propuesta (10:1) | ~31.000 | ~310.000 | ~341.000 |

Cinco veces más variedad de «parece ignición y no lo es». El desequilibrio de
la pérdida ya está compensado por `pos_weight`, que se mide en el arranque del
entrenamiento, así que el cambio no exige tocar el entrenador.

Coste estimado: los parches actuales ocupan 160 GB para 94.365 muestras de
train (1,82 MB cada una). 310.000 negativos añadirían ~450 GB. **Es el
principal obstáculo práctico**, y obliga a decidir antes si se guardan en
float16 (la mitad de espacio y de tiempo de lectura) o si se generan al vuelo.

### Sobre la correspondencia geográfica

Los negativos actuales ya están emparejados, y conviene no perderlo de vista
antes de rediseñar el muestreo. Hoy se exige que un negativo:

- caiga dentro de la máscara `is_spain` (si no, el mar y Francia hacen la clase
  negativa trivialmente separable — hallazgo F-01);
- pertenezca al **mismo mes** que los positivos con los que se compara, lo que
  elimina el confusor estacional;
- cumpla las mismas reglas físicas que los positivos —
  `PHYSICS_RULES = FWI ≥ 1,0; SWI_001 ≤ 80; RH_min ≤ 90` — aplicadas a ambas
  clases por igual (hallazgo F-02);
- no solape ninguna celda que arda.

Es decir: no son puntos al azar del mapa, son puntos con meteorología de
incendio que no ardieron. Eso ya es emparejamiento caso-control.

Lo que queda por explorar es si conviene **estratificar además por territorio**
(por provincia, por clase de CORINE Land Cover o por altitud), de modo que la
distribución geográfica de los negativos replique la de los positivos.

Hay un riesgo que hay que medir antes de adoptarlo: si el emparejamiento se
aprieta demasiado, se elimina señal real. La distribución geográfica de los
incendios **es** información predictiva — el noroeste arde más que el sureste—
y forzar a los negativos a imitarla se la esconde al modelo. El emparejamiento
sirve para quitar confusores, no para quitar señal.

**Cómo decidirlo con datos en vez de por intuición:** generar dos conjuntos
negativos, uno estratificado por territorio y otro no, entrenar con ambos y
comparar el AUPRC en el mismo conjunto de test. Es un experimento acotado y
responde la pregunta directamente.

---

## 2. Completar la corrida de 15 épocas

La corrida del 22-23/09/2026 se interrumpió en la época 7 porque el disco
externo se desconectó. El modelo entregado es el de la época 1, que fue la
mejor AUPRC de las seis épocas completadas:

| época | train | val | AUPRC |
|---|---|---|---|
| 1 | 0,6926 | 0,7448 | **0,7250** |
| 2 | 0,6198 | 0,7918 | 0,7044 |
| 3 | 0,5881 | 0,8148 | 0,6928 |
| 4 | 0,5635 | 0,9133 | 0,6909 |
| 5 | 0,5392 | 0,8197 | 0,7221 |
| 6 | 0,5177 | 0,7897 | 0,7227 |

Queda sin responder si las épocas 7-15, con el learning rate ya bajo por el
coseno, habrían superado a la primera. Las épocas 5 y 6 repuntaban (0,7221 y
0,7227) tras el mínimo de la 4, lo que sugiere que podría haber margen.

Requisito antes de repetirla: un soporte de almacenamiento fiable. El actual
tiene el mapa de objetos de APFS dañado y se desconecta bajo carga sostenida.

---

## 3. Calibración de probabilidades para despliegue

El modelo emite `p(ignición | x)` bajo un prior de 1/3, el del conjunto
remuestreado. Un despliegue real necesita probabilidades calibradas al prior
del dominio. La corrección de prior es cerrada y no exige reentrenar:

```
odds_desplegado = odds_modelo × [π_real/(1-π_real)] / [π_train/(1-π_train)]
```

Ahora mismo esa traducción se aplica a las *métricas*
(`precision_a_prevalencia` en `src/metrics.py`), pero no a las probabilidades
que sirve la API. Un mapa de riesgo que muestre 0,60 donde la probabilidad real
es 8,6e-05 induce a error a quien lo lea.

Conviene no confundir esta línea con la anterior: la corrección de prior arregla
la **interpretación** de las probabilidades, no la capacidad de ordenar. El
orden de las celdas, y por tanto AUROC y AUPRC, no cambia. Para mejorar la
capacidad de ordenar hace falta la línea 1.
