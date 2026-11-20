# Resultados de las ablaciones CNN / LSTM / ConvLSTM

Fecha: 2026-11-20. Este informe es la Task 13 del plan `docs/superpowers/plans/2026-10-21-cnn-lstm-ablaciones.md`, y la base de las tareas B7 y E2 de `docs/plan_entrega_20_diciembre.md`.

Las cifras salen de JSON versionados. No hay ninguna escrita a mano:

| Tarea | Ficheros |
|---|---|
| Ignición | `outputs/ablaciones_ignicion.json`, `outputs/baselines_ignicion_completo.json` |
| Propagación | `outputs/ablaciones_propagacion_firms.json`, `outputs/baselines_spread_firms.json` |

Figuras:
- `docs/memoria/figuras/a2_auprc_ignicion.pdf` (nueve modelos);
- `docs/memoria/figuras/a10_ablaciones_propagacion_firms.pdf` (sustituye a la A3).

## 0. Dos cambios respecto a lo que dice hoy la memoria

1. **La propagación se rehízo sobre FIRMS** (A1/A2 del plan de entrega, `893d726`). La etiqueta antigua, las casillas nuevas con `is_fire` del cubo en `t0`, resultó ser el borde de rasterización de los polígonos finales de EFFIS: el 99,2 % de las casillas nuevas cae en ese borde. Las cifras viejas de propagación miden un artefacto:
   - ConvLSTM ~0,60, CNN ~0,49, LSTM ~0,14;
   - el modelo entregado, 0,5547;
   - la A3 y la «3,43×».

   Se conservan como evidencia de la segunda auditoría, no como resultado.
2. **Las líneas base de ignición se rehicieron con el train completo** (B8, `49fd75c`). Las publicadas en `tab:ignicion_lb` se ajustaron con 20.000 de las 94.365 muestras: `--limite_train` valía 20000 por defecto. Las redes usaban todas. La frase de `resultados.tex` «Todas las filas de la tabla comparten conjunto de entrenamiento» **era falsa** y hay que corregirla.
   - Con el train completo, todos los modelos de árboles suben entre 0,05 y 0,09.
   - La logística no cambia (0,6188 → 0,6169).
   - La comprobación cruzada de la sesión iberfire-3e reproduce exactamente el XGBoost central: 0,8642.

## 1. Ignición: test, n = 13.059, prevalencia 0,3333

| Modelo | Vars. | AUPRC | AUROC | Prec. | Recall | F1 | FPR |
|---|---|---|---|---|---|---|---|
| Umbral sobre FWI | — | 0,3788 | 0,5369 | 0,3355 | **0,9899** | 0,5012 | 0,9801 |
| Logística, píxel central | 37 | 0,6169 | 0,7514 | 0,4630 | 0,8098 | 0,5891 | 0,4697 |
| LSTM por píxel (3 semillas) | 37×T | 0,7189 ± 0,0261 | 0,8008 ± 0,0174 | 0,5847 ± 0,0716 | 0,6827 ± 0,0906 | 0,6236 ± 0,0256 | 0,2547 ± 0,1128 |
| CNN (1 semilla) | parche | 0,7322 | 0,7892 | 0,6651 | 0,5955 | 0,6284 | 0,1499 |
| ConvLSTM (1 semilla) | parche×T | 0,7438 | 0,8184 | 0,6055 | 0,6883 | 0,6442 | 0,2242 |
| XGBoost, tres instantes | 111 | 0,8441 | 0,8914 | 0,7091 | 0,7735 | 0,7399 | 0,1586 |
| XGBoost, píxel central | 37 | 0,8642 | 0,9077 | 0,7166 | 0,8038 | 0,7577 | 0,1590 |
| Random Forest, píxel central | 37 | 0,8694 | 0,9174 | 0,7391 | **0,8247** | 0,7796 | 0,1455 |
| **XGBoost, parche** | 444 | **0,9041** | **0,9307** | **0,8494** | 0,7774 | **0,8118** | **0,0689** |

AUPRC de validación de las redes:

| Red | AUPRC de validación |
|---|---|
| LSTM | 0,6350 ± 0,0223 |
| CNN | 0,7323 |
| ConvLSTM | 0,7250 |

Matrices de confusión, para `tab:confusion` (TP / FP / FN / TN):

| Modelo | TP / FP / FN / TN |
|---|---|
| CNN | 2592 / 1305 / 1761 / 7401 |
| ConvLSTM | 2996 / 1952 / 1357 / 6754 |
| LSTM (media de 3) | 2972 / 2217 / 1381 / 6489 |
| XGBoost parche | 3384 / 600 / 969 / 8106 |

### Lectura

- **Las tres redes no se distinguen entre sí.** De la LSTM a la ConvLSTM van 0,025, y la σ entre semillas de la LSTM es 0,026. Con una semilla en CNN y ConvLSTM no se puede afirmar un orden.
- **Los cuatro modelos de árboles superan a las tres redes por 0,10–0,16 de AUPRC.** El caso más incómodo es XGBoost sobre el píxel central: con 37 valores de un solo píxel y un solo día obtiene 0,864. La ConvLSTM, que ve 32×32 píxeles y 3 días, obtiene 0,744.
- **Validación frente a test.** En los modelos por píxel la validación sale peor que el test: XGBoost central da 0,705 en val y 0,864 en test, y la LSTM 0,635 frente a 0,719. Según iberfire-3e:
  - la segunda mitad de val, en orden temporal y probablemente 2022, es un periodo difícil (0,548 frente a 0,836 en la primera mitad);
  - la CNN y la ConvLSTM no muestran ese salto.

  Pendiente: el AUPRC de validación por año (B8, segunda parte).

### Comprobaciones

- **Puerta** (Task 9): la ConvLSTM v1 se reproduce desde HEAD, con AUPRC de val 0,5782 frente a 0,5707 publicado. La diferencia, 0,0075, queda dentro de la tolerancia de 0,0135.
- **Caché de series** (Task 11): leer la caché da exactamente la misma validación que leer los parches (0,65926). Tiene 94.365 / 24.309 / 13.059 muestras, sin ilegibles ni NaN.

## 2. Propagación con el estado en `t0` de FIRMS: test

Conjunto (`patches/spread_firms`):
- 2.001 incendios: train 1.216 / val 458 / test 327;
- prevalencia de test 0,0049;
- métrica: AUPRC agrupado sobre celdas.

| Modelo | AUPRC test | AUPRC val | Semillas (42, 1, 2, 3) |
|---|---|---|---|
| Quemar lo detectado (= azar) | 0,0049 | 0,0097 | |
| Dilatación calibrada | 0,1067 | 0,1529 | |
| XGBoost por píxel, 10 rasgos | 0,1568 | 0,2033 | |
| Random Forest, 100 rasgos | 0,1762 | 0,1958 | |
| Logística por píxel, 10 rasgos | 0,1769 | 0,2310 | |
| LSTM por píxel | 0,1829 ± 0,0136 | 0,2463 ± 0,0043 | 0,1815 / 0,1907 / 0,1644 / 0,1950 |
| XGBoost, vista rica, 100 rasgos | 0,1950 | 0,2254 | |
| CNN | 0,2183 ± 0,1421 | 0,1984 ± 0,1254 | 0,3021 / 0,2785 / **0,0056** / 0,2868 |
| CNN, las 3 semillas que convergen | 0,2892 ± 0,0120 | | |
| **ConvLSTM** | **0,2885 ± 0,0271** | 0,2425 ± 0,0302 | 0,2921 / 0,2631 / 0,3250 / 0,2740 |

### Lectura

- **El contexto espacial es lo que cuenta.** La CNN, en sus tres semillas que convergen, y la ConvLSTM empatan en ~0,29. La LSTM por píxel (0,18) queda por debajo del mejor modelo tabular (0,195). La recurrencia no añade nada sobre la CNN.
- **Al revés que en ignición, aquí las redes con contexto espacial ganan a los árboles.** La ventaja es de 0,09, un 48 % sobre XGBoost con la vista rica.
- **Referencia de nivel, solo indicativa.** Huot et al. (2022), *Next Day Wildfire Spread*, dan 0,284 para su red. Su etiqueta es la huella completa y su conjunto, otro.
- **La semilla s2 de la CNN no aprendió.** La pérdida solo bajó de 1,41 a 1,30 y la validación se quedó en 0,011. Propuesta: dar las 4 semillas, señalar la s2 y dar como cifra secundaria la media de las 3 que convergen. **Pendiente de decisión del usuario.**

## 3. Limitaciones a declarar

1. **Una sola semilla** en la CNN y la ConvLSTM de ignición: unas 9 h por corrida.
2. **Desplazamiento del píxel etiquetado** en ignición (spec §1.6 y E8). El 25 % de las augmentaciones deja la etiqueta fuera del centro del parche. La caché de series lee el píxel real y los parches el desplazado, de modo que la LSTM y las redes de parche no ven exactamente el mismo objetivo.
3. **Propagación con FIRMS:**
   - parte de las casillas nuevas son omisiones de FIRMS en `t0` (nubes, humo, horario de las pasadas), no avance posterior;
   - el 11 % están a más de 5 celdas del fuego detectado;
   - solo hay 2.001 incendios utilizables desde 2012, porque FIRMS no cubre 2008–2011 (525 descartes).
4. **La permutación v1 replicada a propósito** (spec §2.1) **ya no aplica**. Se usó en la propagación vieja; la de FIRMS usa la variante v2 con el espejo correcto.

## 4. Texto propuesto para la memoria

**No se aplica desde esta sesión** sin coordinar quién edita `resultados.tex` y `desarrollo.tex` (Task 14, regla E: un `.tex`, una sesión).

### 4.1 `resultados.tex`, ignición

Sustituir el cuerpo de `tab:ignicion_lb`:

```latex
    Umbral sobre FWI              & ---  & 0,3788 & 0,5369 & 0,3355 & \textbf{0,9899} & 0,5012 & 0,9801 \\
    Logística de píxel central    & 37   & 0,6169 & 0,7514 & 0,4630 & 0,8098 & 0,5891 & 0,4697 \\
    \textit{LSTM por píxel}$^{\dagger}$ & 37 × 3 & \textit{0,7189} & \textit{0,8008} & \textit{0,5847} & \textit{0,6827} & \textit{0,6236} & \textit{0,2547} \\
    \textit{CNN}                  & ---  & \textit{0,7322} & \textit{0,7892} & \textit{0,6651} & \textit{0,5955} & \textit{0,6284} & \textit{0,1499} \\
    \textit{ConvLSTM}             & ---  & \textit{0,7438} & \textit{0,8184} & \textit{0,6055} & \textit{0,6883} & \textit{0,6442} & \textit{0,2242} \\
    XGBoost, tres instantes       & 111  & 0,8441 & 0,8914 & 0,7091 & 0,7735 & 0,7399 & 0,1586 \\
    XGBoost, píxel central        & 37   & 0,8642 & 0,9077 & 0,7166 & 0,8038 & 0,7577 & 0,1590 \\
    Random Forest, píxel central  & 37   & 0,8694 & 0,9174 & 0,7391 & \textbf{0,8247}$^{\ast}$ & 0,7796 & 0,1455 \\
    \textbf{XGBoost, parche}      & 444  & \textbf{0,9041} & \textbf{0,9307} & \textbf{0,8494} & 0,7774 & \textbf{0,8118} & \textbf{0,0689} \\
```

El mejor recall sigue siendo el del umbral sobre FWI (0,9899), que marca casi todo. La marca $^{\ast}$ distingue el mejor recall entre los modelos útiles; si no se quiere, se quita.

Añadir al pie: «$^{\dagger}$ Media de tres semillas; σ del AUPRC $0{,}026$. Todas las filas se ajustan con el conjunto de entrenamiento completo (94\,365 parches).»

Sustituir la frase «Todas las filas de la tabla comparten conjunto de entrenamiento…» por:

> Todas las filas comparten conjunto de entrenamiento completo (94\,365 parches), conjunto de prueba y criterio de selección de umbral. Una versión anterior de esta tabla ajustaba los modelos tabulares con una submuestra de 20\,000 parches; con el conjunto completo, todos los modelos de árboles mejoran entre $0{,}05$ y $0{,}09$ de AUPRC, y la conclusión se refuerza.

Párrafo de lectura, a continuación de la tabla:

> Las tres arquitecturas neuronales ---LSTM por píxel, CNN sobre el parche y ConvLSTM sobre el parche y el tiempo--- obtienen entre $0{,}719$ y $0{,}744$ de AUPRC. La diferencia entre ellas ($0{,}025$) es del orden de la variación entre semillas de la LSTM ($\sigma = 0{,}026$), de modo que no puede afirmarse que una supere a otra. Los cuatro modelos de árboles las superan a todas, por entre $0{,}10$ y $0{,}16$. En ignición, sobre este conjunto, la estructura espacio-temporal que explotan las redes no compensa la ventaja de los árboles sobre variables tabulares.

### 4.2 `resultados.tex`, propagación

La sección actual, con la ConvLSTM 0,5547, las líneas base EFFIS y la «3,43×», pasa a ser la narración de la segunda auditoría (E2): qué se midió, por qué era el borde de rasterización y cómo se comprobó. La tabla nueva:

```latex
\begin{table}[tb]
    \centering
    \small
    \begin{tabular}{|l|c|c|}
    \hline
    & \textbf{AUPRC prueba} & \textbf{AUPRC validación} \\
    \hline
    Quemar lo detectado (azar)        & 0,0049 & 0,0097 \\
    Dilatación calibrada              & 0,1067 & 0,1529 \\
    XGBoost por píxel, 10 rasgos      & 0,1568 & 0,2033 \\
    Random Forest, 100 rasgos         & 0,1762 & 0,1958 \\
    Logística por píxel, 10 rasgos    & 0,1769 & 0,2310 \\
    \textit{LSTM por píxel}           & \textit{0,1829 ± 0,0136} & \textit{0,2463 ± 0,0043} \\
    XGBoost, vista rica, 100 rasgos   & 0,1950 & 0,2254 \\
    \textit{CNN}$^{\dagger}$          & \textit{0,2183 ± 0,1421} & \textit{0,1984 ± 0,1254} \\
    \textbf{ConvLSTM}                 & \textbf{0,2885 ± 0,0271} & \textbf{0,2425 ± 0,0302} \\
    \hline
    \end{tabular}
    \caption{Propagación con el estado en $t_0$ tomado de FIRMS, conjunto de prueba (327 incendios, prevalencia $0{,}0049$). AUPRC agrupado sobre celdas. Redes: media ± σ de cuatro semillas (42, 1, 2, 3). $^{\dagger}$ Una de las cuatro semillas de la CNN no aprendió (AUPRC $0{,}0056$, al nivel del azar); la media de las tres restantes es $0{,}2892 \pm 0{,}0120$.}
    \label{tab:propagacion_firms}
\end{table}
```

Párrafo:

> En propagación el orden se invierte respecto a la ignición. Las dos redes que ven el entorno espacial, la CNN (en sus tres semillas que convergen) y la ConvLSTM, empatan en torno a $0{,}29$ y superan en un 48\,\% al mejor modelo tabular (XGBoost con la vista rica, $0{,}195$). La LSTM, que ve la serie temporal de un único píxel, se queda en $0{,}18$, por debajo de ese modelo tabular. Lo que aporta valor es el contexto espacial; la recurrencia no añade nada sobre la CNN. El nivel es comparable, solo a título indicativo, al de \citet{huot2022} ($0{,}284$), cuya etiqueta y conjunto difieren de los de este trabajo.

### 4.3 `desarrollo.tex`, las dos ablaciones

> Para aislar qué aporta cada componente de la ConvLSTM se entrenan dos ablaciones con el mismo protocolo. La \textbf{CNN} sustituye las celdas ConvLSTM por convoluciones y procesa el parche del último día, sin recurrencia. La \textbf{LSTM} conserva la recurrencia pero elimina el contexto espacial: equivale a una ConvLSTM con núcleo $1 \times 1$ sobre la serie del píxel central. Las tres comparten variables de entrada, conjunto de entrenamiento, función de pérdida y criterio de selección en validación.

Comprobado en el código: las dos CNN usan solo el último día (`IgnitionCNN` en `src/models/ignition.py` y `CodificadorConvMultiescala` en `src/models/prop.py`, con `x[:, -1]`). En ignición, la LSTM es la serie del píxel central (`IgnitionLSTM`). En propagación es una LSTM por cada píxel, con los rasgos de geometría del frente (`SpreadLSTM`).
