# Revisiones pendientes de la memoria

Cosas que he visto al colocar tu texto en la plantilla. **Nada de esto está
aplicado**: el `.tex` lleva tu texto literal. Aplica solo lo que te convenza.

## Capítulo 2 — Introducción

### 1. El rango temporal del datacubo no cuadra

En Motivación pone **2008–2024** y en Objetivos **2016–2024**. El dato real,
según `docs/superpowers/specs/2026-09-23-modelo-y-protocolo-propagacion-design.md`:

    IberFire.nc -> 920x1188x6241, 261 variables, 2007-12-01 -> 2024-12-31

Los eventos de EFFIS (`effis_fire_events.parquet`) van de **2009 a 2024**
(31.169 filas, 3.533 incendios). Hay que elegir una cifra y usarla en los dos
sitios.

### 2. Objetivos que nombran cosas que no están en el código

| Objetivo escrito | Estado en el repositorio |
|---|---|
| Random Forest | existe (`SpainRandomForestPredictor` en `src/models/XGBoost.py`) |
| XGBoost | existe (`src/models/XGBoost.py`) |
| ConvLSTM | existe (`src/models/ignition.py`, `models/spread_effis_v1.pth`) |
| **CNN** suelto | no hay archivo ni checkpoint propio |
| **LSTM** suelto | no hay archivo ni checkpoint propio |
| SHAP / feature importance | existe |
| Validación temporal | existe (`src/models/t_validation.py`) |
| **Índices $r_{hybridk}$, $s_{hybridk}$** | no aparecen en el código |

Y al contrario: el **Swin Transformer V2 3D** (`src/models/prop_swinv2.py`) está
implementado y no lo menciona ningún objetivo.

Dos salidas: implementar lo que falta, o ajustar la redacción a lo que hay.

### 3. Falta un objetivo de propagación

Todos los objetivos específicos hablan de *ocurrencia* de incendios. La mitad
del trabajo es propagación y no aparece.

### 4. La lista de capítulos no es la de la plantilla

Tu §Estructura del documento lista 5 capítulos (Introducción, Estado del Arte,
Metodología, Resultados, Discusión y Conclusiones). La plantilla tiene 8:

1. *(por confirmar — en tu índice la Introducción es el capítulo 2 y empieza en
   la página 3, así que el 1 ocupa las páginas 1–2)*
2. Introducción
3. Estado del arte
4. Marco Teórico
5. *Cómo escribir en Latex* — boilerplate de la plantilla, se borra
6. Resultados y discusión
7. Gestión del proyecto
8. Conclusiones
+ Anexos

**La plantilla no tiene capítulo de Desarrollo ni de Metodología.** Dijiste que
tienes desarrollo ya redactado: hay que decidir dónde va. Lo más limpio es que
ocupe el hueco del 5 al borrar «Cómo escribir en Latex», así la numeración del
resto no se mueve.

### 5. Citas por verificar

No he podido confirmar estas contra un DOI: `hardy2023`, `nguyen2023`,
`krause2024`, `abatzoglou2023`, `mcfarland2025`. Tampoco el dato de «22 km/h»
de velocidad de propagación. Conviene comprobarlas antes de la defensa.

## Aviso para cuando lleguemos a Resultados

Dos documentos del repositorio no se pueden trasladar tal cual:

- `resultados_spread_v1.md` — **retractado**. El modelo que describe pierde
  contra copiar el fuego del día anterior (IoU 0,2695 frente a 0,5523).
- `conclusiones_modelos.md` — la comparación Swin 56,39 % vs ConvLSTM 56,62 %
  se apoya en el mismo IoU que la auditoría invalidó: devuelve 1,0 en
  vacío/vacío, que es el 85 % de las muestras.

Los resultados válidos están en `docs/resultados_v2.md` (ignición) y en
`docs/auditoria_propagacion.md` + el modelo `spread_effis_v1.pth`.

---

# PENDIENTE: subsección de fugas de datos en el Desarrollo

Falta escribir en el capítulo de Desarrollo una subsección sobre **detección y
corrección de fugas de datos**. Es de lo más defendible del trabajo y no está en
ningún capítulo. Todas las cifras de abajo están verificadas en el repositorio.

## Fuga 1 — `is_near_fire` en ignición

Fuente: `CAMBIOS_RECIENTES.md`, apartado 1.

`is_near_fire` es una **dilatación espacial de `is_fire` en el mismo timestep**.
No es una variable ambiental independiente: se deriva de la etiqueta. Como el
modelo usa features en `t` para predecir fuego en `t+1`, contiene la respuesta.

Medido:

- El **100 %** de los píxeles con fuego en `t+1` tenían `is_near_fire=1` en `t`.
- Acaparaba el **95,07 % de la importancia** del XGBoost.

Métricas antes y después de retirarla (**pipeline tabular, XGBoost** — NO la
ConvLSTM, cuyo AUROC es 0,8184):

| Métrica | Con `is_near_fire` | Sin ella |
|---|---|---|
| AUROC | 0,9906 | 0,9316 |
| Sensibilidad | 0,9584 | **0,4921** |
| Especificidad | 0,9645 | 0,9821 |
| Precisión | 0,9310 | 0,9322 |
| F1 | 0,9445 | 0,6441 |

Confirmación adicional en `ajustes_futuros_xgboost.md`: el modelo guardado tiene
41 features y `is_near_fire` no está entre ellas.

El argumento de por qué no puede entrar en ignición: la ignición es la transición
`0 -> 1`. Si una celda arde porque su vecina ardía, eso es propagación. Y si ya
ardía en `t`, no hubo ignición sino continuación. Lo dicen los comentarios de
`check_leakage.py`.

El efecto físico **sí está modelado**, en la tarea correcta: el modelo de
propagación lleva `fire_state` como canal 24 y su etiqueta excluye lo que ya
ardía, de modo que el estado del fuego vecino es una entrada legítima. La tabla
de alcance lo cuantifica: 0,1196 a distancia 1, 0,0224 en diagonal, 0 más allá.

## Fuga 2 — la huella completa en propagación

Ya está contada en el Anexo~\ref{anx:auditoria}. Misma forma: la etiqueta estaba
dentro de la entrada, el 74,6 % de la huella ya ardía.

## Cómo conviene contarlo

Las dos fugas tienen **la misma forma**: la etiqueta estaba contenida en la
entrada. Presentadas juntas dejan de ser dos anécdotas y se convierten en el
criterio metodológico del trabajo, que es lo que justifica la insistencia en las
líneas base. Conviene una subsección única que las trate como un patrón, no dos
notas separadas.

# PENDIENTE: decisiones de diseño sin documentar

Del historial de git, decisiones que el Desarrollo debería contar:

| Decisión | Commit |
|---|---|
| Líneas base medidas ANTES de entrenar el modelo | `dfc875a` |
| Umbral leído del checkpoint, nunca ajustado en test | `a38bdb9` |
| Contrato de checkpoint: `hidden_dims` obligatorio, un lector junto al escritor | `0eaf544`, `4692839` |
| La API construye el modelo desde el checkpoint y sirve su propio umbral | `2ccb2ae` |
| Precisión reponderada a prevalencia de despliegue, supuesto declarado | `910c625`, `0c83438` |
| Persistir estado cuando mejora el AUPRC; `--finalizar-desde` | `429aadd`, `70ef937` |
| Sin relleno silencioso de NaN; una convención de rejilla; `lst_units` explícito | `ecafef3` |
| `SoporteDegradado`: el abort no se puede tragar | `9cffb50` |
| Una sola definición de la convención de viento | `fe4b479` |
| Un entrenador por tarea: borrados 5 de propagación y el 2.º de ignición | `a178f19`, `f26af40` |

Suite: **222 tests**.

# RESUELTO (25/09/2026): el papel de los modelos tabulares

Los **cinco** de `models/` (`SpainRandomForest`, `SpainXGBoost`,
`SpainXGBoost_Ablated`, `SpainCatBoost`, `SpainLightGBM`) **no** entran en la
memoria como resultados. Su dominio no es el de la ConvLSTM: cubren 6 CCAA con 41
variables, negativos aleatorios sin filtro físico y la etiqueta `is_fire` cruda,
de modo que sus métricas no son comparables y compararlas habría sido el mismo
error que este capítulo denuncia.

Lo que se hizo en su lugar: **reentrenar la familia tabular sobre los mismos
parches, los mismos negativos y el mismo protocolo** que la ConvLSTM
(`scripts/baselines_ignicion.py` y `scripts/baselines_spread.py`). Esos modelos
sí van en Resultados, y son los que sostienen el capítulo:

| tarea | ConvLSTM | mejor rival tabular | cociente |
|---|---|---|---|
| Ignición | 0,7438 | 0,8512 (`xgboost_parche`, 444 var.) | **0,87× — pierde** |
| Propagación | 0,5547 | 0,1616 (`xgboost_rico`, 100 var.) | **3,43× — gana** |

Los cinco modelos antiguos quedan fuera. Si el tutor pregunta por ellos, la
respuesta está en el párrafo de arriba: se descartaron por dominio incomparable,
no por resultado.

# RESUELTO (25/09/2026): el número del código

`src/api/inference.py:139` y el docstring de `scripts/train_spread.py` decían que
la barra a batir era «AUPRC 0,1057». Se esperó a tener la cifra definitiva antes
de tocarlo, porque las líneas base de propagación cambiaron dos veces: primero al
reforzar la logística con geometría del frente (0,1057 -> 0,12600) y después al
añadir los dos XGBoost (-> **0,16157**, `xgboost_rico`). Ambos ficheros citan ya
esa cifra y las cinco líneas base.

# PENDIENTE: descripción del frontend en §5.6

Falta describir la interfaz más allá de «Next.js + React + Leaflet + Tailwind».
No la he escrito porque no la he verificado: no sé qué capas muestra el mapa,
qué controles ofrece ni cómo presenta la probabilidad. Hacen falta capturas o
una descripción. Es opcional: el capítulo se sostiene sin ella.

---

# RESUELTO (29/09/2026): auditoria y reconstruccion de la bibliografia

Se comprobaron los 37 DOI del `.bib` de Overleaf contra la API de Crossref **y**
por resolucion directa en `doi.org`. Resultado: **solo 3 apuntaban al trabajo que
decian citar**. Dos DOI eran relleno literal (`...-XXXXX`, `...1234567`), 18 daban
404 y 14 resolvian a articulos sin relacion alguna (endodoncia, trigo de invierno,
PM2.5 en Sudamerica).

Detalle completo, con la accion para cada entrada: `auditoria-bibliografia.md`.

## Lo que se hizo

1. **13 citas recuperadas**: 9 corrigiendo el DOI y 4 extrayendo el DOI de los PDF
   que ya estaban en `~/Erick/Uni/TFG/REFERENCIA/`.
2. **20 sustituciones** en el Estado del arte por trabajos de los 40 verificados en
   la busqueda PRISMA, eligiendo en cada caso uno que **sostenga la afirmacion
   concreta**, no solo que trate el tema.
3. **26 correcciones** en Introduccion, Desarrollo y Marco teorico.
4. **14 marcas `% REVISAR (29/09/2026)`** en los puntos donde la afirmacion se quedo
   sin fuente y NO se le puso una cita de relleno. Estan en el propio `.tex`.
5. El dato «1 evento por cada 80.000--100.000 no eventos», que se apoyaba en una cita
   inexistente, se sustituyo por **la prevalencia medida en este trabajo**
   ($2{,}79\cdot10^{-5}$, 1 de cada 35.800), que es propia y verificable.

**Resultado: 0 citas fabricadas en los seis capitulos.**

## Lo que queda por hacer en Overleaf (no lo puedo hacer yo)

Corregir 9 DOI y borrar 23 entradas caidas mas los duplicados de `bowman2020` y
`abatzoglou2023`, que estan dos veces cada uno y pueden romper la compilacion.
La lista literal esta en `auditoria-bibliografia.md`.

# RESUELTO (29/09/2026): metodologia PRISMA en el Estado del arte

- Nueva **Seccion 3.1 "Metodologia de la revision"** en `estado_arte.tex`: pregunta,
  criterios de elegibilidad, fuentes con fecha de consulta, las tres cadenas de
  busqueda y cuatro limitaciones declaradas.
- **Figura C1**, diagrama de flujo PRISMA 2020 de dos columnas
  (`scripts/figuras/c1_prisma_flujo.py`). Lee TODOS los recuentos de
  `outputs/prisma_revision.json` y **aborta si la aritmetica no cuadra**.
- **Anexo `anexo_prisma.tex`** con los 27 items. Los 10 que no aplican llevan el
  motivo escrito, no una casilla vacia.

Falta incluirlo en `main.tex`: `\include{anexo_prisma}` despues de `\appendix`, y
comprobar que se carga `\usepackage{longtable}`.

# RESUELTO (29/09/2026): xgboost_parche persistido

El bloqueo no era el disco externo: `--cache` de `baselines_ignicion.py` **solo
escribia y nunca leia**, pese a que su ayuda prometia lo contrario. Ahora es
bidireccional y ademas comprueba que reajustar desde la cache reproduzca las cifras
publicadas, abortando si no. Las seis salen identicas bit a bit.

`models/baselines/xgboost_parche.ubj` existe, y con el se completo la comparacion
SHAP ConvLSTM contra XGBoost: **Spearman rho = 0,673**.
