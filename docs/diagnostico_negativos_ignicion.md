# Los negativos de ignición salen de 5.507 píxeles fijos

Fecha: 20-11-2026, con el reentrenamiento de la ConvLSTM añadido el 21-11. Estado: medido y
reproducible. Decisión (20-11, comunicada por la sesión iberfire-6c): Erick quiere negativos
variados, es decir, la opción C; la prepara esa sesión.

## Qué pasa

El conjunto de ignición tiene dos negativos por cada positivo. Los negativos deberían
ser píxeles de España elegidos al azar en días al azar. No lo son: salen siempre de la
misma lista corta de píxeles.

| | Muestras | Píxeles distintos |
|---|---|---|
| Positivos de train | 31.455 | 25.709 |
| **Negativos de train** | **62.910** | **5.507** |
| Negativos de validación | 16.206 | 6.469 |
| Negativos de test | 8.706 | 2.909 |

- El **99,98 %** de los negativos de test está en un píxel que ya fue negativo en train
  (todos menos 2). En validación, el 92,0 %.
- El mismo mes de dos años seguidos comparte, de mediana, el 41 % de sus píxeles
  negativos, y el 80 % o más en uno de cada diez pares de meses.

El píxel se identifica por sus 14 variables estáticas en el centro del parche (relieve,
CORINE, distancias, población, Natura 2000): es muy improbable que dos píxeles distintos las compartan todas.

## Por qué

`scripts/precompute_data.py` genera los parches mes a mes y crea un `IgnitionDataset`
nuevo para cada mes. Dentro, `_generate_spatial_samples` empieza con

```python
rng = np.random.default_rng(42)      # src/data/data_ignition_improved.py, línea 311
```

Esa línea se puso para que la generación fuera reproducible, y lo es demasiado: cada
mes reinicia la misma secuencia aleatoria y vuelve a sacar los mismos píxeles. Un mes
con muchos incendios pide más negativos y avanza más por la secuencia; por eso el total
no son unas decenas sino 5.507.

## Qué consecuencia tiene

Las variables estáticas funcionan como un identificador del píxel. Un modelo puede
acertar aprendiendo de memoria cuáles son los píxeles negativos, sin aprender nada
sobre cuándo ni por qué arde.

**Se ve en tres medidas independientes.**

1. **Solo con las estáticas se acierta más que con todo.** Mismo XGBoost y mismo
   protocolo que las líneas base (AUPRC en test):

   | Variables | Píxel central | Con el parche |
   |---|---|---|
   | Todas | 0,864 | 0,904 |
   | Solo las 14 estáticas | **0,926** | **0,944** |
   | Solo las dinámicas | 0,600 | 0,738 |

2. **Quitando esa vía, los árboles pierden entre 0,14 y 0,16.** Se reparten los
   píxeles negativos en 5 pliegues; se ajusta sin los negativos de un pliegue y se
   evalúa solo contra ellos, de modo que ningún negativo evaluado está en un píxel visto
   al ajustar (AUPRC en test, media ± σ entre pliegues):

   | Modelo | Publicado | Píxeles disjuntos | AUROC |
   |---|---|---|---|
   | Logística, píxel central | 0,617 | 0,614 ± 0,021 | 0,749 |
   | Random Forest, píxel central | 0,869 | 0,714 ± 0,021 | 0,809 |
   | XGBoost, píxel central | 0,864 | 0,702 ± 0,025 | 0,804 |
   | XGBoost, tres días | 0,844 | 0,712 ± 0,021 | 0,810 |
   | XGBoost, parche | 0,904 | **0,759 ± 0,021** | 0,834 |
   | XGBoost central, solo estáticas | 0,926 | 0,579 ± 0,033 | 0,731 |
   | XGBoost central, solo dinámicas | 0,600 | 0,586 ± 0,030 | 0,733 |
   | XGBoost parche, solo estáticas | 0,944 | 0,669 ± 0,030 | 0,782 |
   | XGBoost parche, solo dinámicas | 0,738 | 0,716 ± 0,026 | 0,799 |

   La logística no cambia, porque no puede memorizar píxeles: sirve de control. Los
   modelos de solo estáticas se hunden y los de solo dinámicas apenas se mueven.

3. **En píxeles nuevos, la ConvLSTM queda por delante de XGBoost.** 2022 es el único
   año con negativos en píxeles no vistos en train (1.287 de 11.052; en 2021, 10; en
   2023, 0; en 2024, 2), porque fue el año con más fuego y avanzó más por la
   secuencia. Positivos de 2022 frente a cada grupo de negativos (AUROC):

   | Negativos de 2022 | XGBoost parche | ConvLSTM | Diferencia (IC 95 %) |
   |---|---|---|---|
   | En píxel ya visto (9.765) | 0,865 | 0,819 | −0,046 [−0,051; −0,040] |
   | En píxel nuevo (1.287) | 0,743 | 0,773 | **+0,029 [+0,018; +0,040]** |

   Esto explica también por qué 2022 parecía «el año difícil» y por qué validación
   daba mucho menos que test.

## Qué se puede afirmar hoy y qué no

- **Se puede:** las cifras de 0,86–0,90 de los árboles miden en buena parte memoria de
  píxeles. Su rendimiento sin esa vía está en **0,70–0,76 de AUPRC** (AUROC 0,80–0,83).
- **Se puede:** la ventaja de 0,10–0,16 de los árboles sobre las redes desaparece.
  En la única comparación limpia que existe hoy (negativos de píxel nuevo de 2022), la
  ConvLSTM supera a XGBoost.
- **Se puede:** el patrón «el espacio aporta y los días previos no» se mantiene con
  píxeles disjuntos (parche 0,759; tres días 0,712; un día 0,702).
- **Se puede, con cautela:** dar una cifra de la ConvLSTM con píxeles disjuntos. Está
  reentrenada en un pliegue (sección siguiente): 0,760 de AUPRC en test, frente a 0,782
  de XGBoost parche en ese mismo pliegue. Es un pliegue, una semilla y un entrenamiento
  que el disco cortó en la quinta época.
- **No se puede:** dar una cifra corregida de la CNN ni de la LSTM. Las publicadas
  (0,732 y 0,719 ± 0,026) se midieron contra negativos en píxeles vistos, así que son
  una cota superior. Corregirlas exige reentrenar.
- **No se puede:** leer el apilado de XGBoost con la ConvLSTM como «la red no aporta».
  Se midió en test, donde todos los negativos están en píxeles vistos y XGBoost
  juega con ventaja.

Límites de la evaluación con píxeles disjuntos: los negativos siguen siendo los mismos
~5.500 lugares, cada uno repetido en muchos días; y el 29 % de los positivos de test
está en un píxel que ya ardió en train, que es recurrencia real y no se ha tocado.

## La ConvLSTM con píxeles disjuntos (opción B, 21-11-2026)

Se reentrenó la ConvLSTM de ignición sin los 11.845 negativos de train del pliegue 0
(82.520 muestras), con los hiperparámetros de la entregada (lote 16, semilla 42), y se
evaluó en val y test contra los negativos de ese pliegue, que están en píxeles que no ha
visto. Son las mismas muestras con las que se evalúan las líneas base en ese pliegue.

| Pliegue 0, píxeles disjuntos | AUPRC val | AUPRC test | AUROC test | F1 test |
|---|---|---|---|---|
| ConvLSTM | **0,711** | 0,760 | 0,830 | 0,662 |
| XGBoost parche | 0,665 | **0,782** | 0,845 | 0,692 |
| XGBoost central | 0,593 | 0,741 | 0,828 | 0,644 |
| Random Forest | 0,596 | 0,740 | 0,825 | 0,644 |
| Regresión logística | 0,522 | 0,615 | 0,760 | 0,615 |

Val: 4.693 muestras (1.576 positivas). Test: 2.465 (852 positivas).

Lo que dice:

- La distancia entre el mejor árbol y la red, que publicada era de 0,16 de AUPRC (0,904
  frente a 0,744), queda en **0,02** en test, y en validación la red va 0,05 por delante.
  La desviación de XGBoost parche entre los cinco pliegues es 0,021: con un pliegue, la
  diferencia de test no distingue a uno de otro.
- La ConvLSTM se queda por encima de XGBoost central, Random Forest y la logística, que
  no ven el vecindario.
- Con el umbral de validación, la red es más conservadora que XGBoost parche: menos
  falsos positivos (tasa 0,166 frente a 0,268) y menos recall (0,649 frente a 0,798).

Lo que no dice, y por qué:

- **Es un entrenamiento cortado.** El disco externo dejó de encontrar ficheros en la
  quinta época (826 parches ilegibles, a las 00:12 del 21-11) y el guion cerró desde el
  parcial, como estaba previsto. Hubo cuatro épocas completas de 15 previstas; la
  elegida es la tercera (AUPRC de validación 0,668, 0,683, **0,711**, 0,686). El JSON
  de métricas dice «3 épocas completadas» porque se cerró desde el parcial de la tercera. La curva
  no estaba agotada: es una cota inferior de lo que da la red con este protocolo.
- **Un pliegue y una semilla.** La entregada tampoco tiene más de una semilla.
- **No hay intervalo de la diferencia.** Haría falta guardar las predicciones por
  muestra de los dos modelos en el pliegue; `ignicion_pixeles_disjuntos.py` no las
  guarda.
- **No es comparable con el 0,744 publicado de la ConvLSTM:** aquel es sobre el test
  entero (13.059 muestras) y con el modelo entrenado con todos los negativos.

Ficheros: `outputs/val_results_convlstm_pxd0.json`, `outputs/test_results_convlstm_pxd0.json`
e `outputs/ignition_metrics_v2_pxd0.json` (dice `interrumpida: true`). El modelo,
`modelos_ablaciones/ignition_convlstm_v2_pxd0.pth` en el disco externo. Guion:
`scripts/exploracion/correr_convlstm_pixeles_disjuntos.sh`.

Con la opción C (negativos regenerados) esta medida deja de hacer falta, pero queda como
la cifra «antes» y como comprobación: si con negativos variados la red y XGBoost parche
vuelven a separarse 0,16, algo sigue filtrándose.

## Cómo se corrige (decisión de Erick)

| Opción | Qué se hace | Coste | Qué se obtiene |
|---|---|---|---|
| A | Declararlo en la memoria y dar los tabulares con píxeles disjuntos. Las redes, como cota superior. | Hecho hoy | Comparación honesta de los tabulares; la de las redes queda abierta |
| B | Reentrenar las redes con el mismo protocolo de píxeles disjuntos (un pliegue). No hay que generar parches. | ~10 h de disco por red (ConvLSTM, CNN); la LSTM, minutos | La comparación completa, con los datos que ya hay |
| C | Regenerar los negativos con una semilla por mes y rehacer todo | Días de disco: ~87.000 parches y todos los entrenamientos | El conjunto correcto |

La opción B es la que cabe antes de la congelación del 29-11. La C es la limpia, y no
cabe sin mover fechas.

En cualquier caso, la línea 311 se corrige (semilla derivada del año y del mes) para
que nadie vuelva a generar con ella. No se ha tocado: cambia el conjunto de datos y
tiene tests de reproducibilidad encima.

## Otra diferencia de protocolo, encontrada de paso

La CNN y la LSTM de ignición no se entrenaron con el tamaño de lote de la ConvLSTM.

- ConvLSTM entregada: `--batch-size 16` (5.897 pasos por época en
  `logs/train_ignition_v2.log`; el comando está en el ledger del plan de ignición).
- CNN y LSTM: los comandos del plan de ablaciones no llevan `--batch-size`, así que
  usaron el valor por defecto de `src/config.py`, que es 4 (23.591 pasos por época).

Son cuatro veces más pasos de optimizador por época y estadísticas de `BatchNorm` sobre
4 muestras en lugar de 16. La memoria dice que las tres arquitecturas comparten
hiperparámetros, y en esto no es así. No cambia la lectura de la ablación, porque las
tres ya quedaban dentro del ruido entre semillas, pero hay que declararlo o repetir la
CNN y la LSTM con lote 16.

El reentrenamiento de la ConvLSTM con píxeles disjuntos (opción B) usa lote 16, como
la entregada.

## Cómo se reproduce

Todo lee cachés que ya existen en el disco externo; nada lee los parches ni el cubo.

```bash
D="/Volumes/Erick /fireeye/data"
python scripts/exploracion/ignicion_negativos_fijos.py \
    --cache "$D/cache_baselines_ignicion_completo.npz" \
    --series "$D/series_ignicion.npz" --red "$D/predicciones_ignicion_convlstm.npz"
python scripts/exploracion/xgb_estaticas_vs_dinamicas.py \
    --cache "$D/cache_baselines_ignicion_completo.npz"
python scripts/exploracion/ignicion_pixeles_disjuntos.py \
    --cache "$D/cache_baselines_ignicion_completo.npz"
```

Salidas: `outputs/ignicion_negativos_fijos.json`,
`outputs/xgb_estaticas_vs_dinamicas.json` y `outputs/ignicion_pixeles_disjuntos.json`.
Los controles reproducen las cifras publicadas con las columnas completas (0,8642 y
0,9041).
