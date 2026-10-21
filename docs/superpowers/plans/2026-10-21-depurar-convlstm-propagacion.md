# Depurar la ConvLSTM de propagación — plan de investigación

Fecha: 2026-10-21
Estado: **pendiente. Se ejecuta en otra conversación.**
Para empezar en esa conversación: «ejecuta `docs/superpowers/plans/2026-10-21-depurar-convlstm-propagacion.md`».

## Por qué existe este plan

El usuario considera bajo el AUPRC de la ConvLSTM de propagación; antes lo consideró bajo el tutor («0,5 es bajo»). Este plan no da por hecho que haya un fallo. Hace tres cosas, en este orden:

1. **Fija qué significa «bueno» en esta tarea:** un techo medido, un intervalo de confianza y la literatura.
2. **Mira dónde se equivoca el modelo** antes de cambiar nada.
3. **Prueba las hipótesis estructurales de la más barata a la más cara**, con un criterio de decisión fijado de antemano.

Cuando exista código nuevo, sigue el flujo habitual del repo (spec, luego plan, luego subagentes). Este documento es la investigación que decide qué merece ese código.

## Lo que hay que saber antes de tocar nada

### La tarea
- **Muestra:** un incendio de EFFIS.
- **Entrada:** `(3, 24, 32, 32)`, que son los días `t0−2, t0−1, t0` con 23 variables más `fire_state`.
- **Etiqueta:** las **casillas nuevas**, es decir, la huella de EFFIS menos lo que ya arde en `t0`.
- **Evaluación:** solo sobre las celdas que no arden en `t0`. Métrica: AUPRC agrupado sobre celdas. Prevalencia: **0,22 %**.
- **Escala del problema:** mediana de 2 casillas nuevas por incendio; 1.157 celdas positivas en test.
- `t0` es la fecha del incendio en EFFIS, no un día cualquiera de su evolución.
- Spec de la tarea: `docs/superpowers/specs/2026-09-23-modelo-y-protocolo-propagacion-design.md`. Auditoría: `docs/auditoria_propagacion.md`.

### Los números actuales

Condiciones v1: 23 variables, `espejo_v1`, `[32, 64]`, 40 épocas.

| Modelo | Semilla | AUPRC val | AUPRC test |
|---|---|---|---|
| ConvLSTM entregada (`models/spread_effis_v1.pth`) | 42 | 0,5707 | 0,5547 |
| ConvLSTM reentrenada desde HEAD | 1 | 0,5990 | 0,6062 |
| ConvLSTM reentrenada desde HEAD | 2 | 0,6045 | 0,6037 |
| ConvLSTM reentrenada desde HEAD | 3 | 0,6056 | 0,6072 |
| ConvLSTM, puerta de reproducción | 42 | 0,5782 | — |
| CNN (sin recurrencia) | 42 / 1 | — | 0,4831 / 0,4932 |
| XGBoost rico (100 rasgos por píxel) | — | 0,2304 | 0,1616 |
| Logística por píxel | — | 0,1641 | 0,1260 |
| Dilatación calibrada | — | 0,0837 | 0,0554 |

Notas a la tabla:
- **σ entre semillas ≈ 0,0135**, sobre la validación.
- **El modelo entregado es la peor de las cuatro semillas.** En test, la media de las cuatro ronda 0,59.
- Las semillas 1–3 reentrenadas dan en validación valores algo distintos de los publicados (0,5857 / 0,6017 / 0,5951). Es el no determinismo de MPS.
- Las cifras completas de CNN y LSTM (4 semillas cada una) estarán en `outputs/ablaciones_propagacion.json` cuando cierre la Task 10 de `docs/superpowers/plans/2026-10-21-cnn-lstm-ablaciones.md`.

### Ya probado y descartado: no repetir

Todo medido sobre validación, en `docs/resultados_spread_v2.md` y en la sección de ablación de `resultados.tex`.

| Cambio | Efecto en AUPRC |
|---|---|
| Pasar de 23 a 29 variables (las nueve de orientación) | −0,047 |
| Augmentación diédrica ×8 | 0,4337 frente a 0,5707 (peor) |
| Espejo con la permutación «correcta» `4↔5` sobre 29 variables | −0,070 |
| Más canales en general (WildfireSpreadBench 2026: de 7 a 23 canales) | +0,03 de AP en esa referencia; los canales no son la palanca |

### La literatura

`huot2022` (*Next Day Wildfire Spread*) reporta un AUC-PR de 0,284 para su red y 0,115 para la persistencia. Su etiqueta es la huella completa, que incluye lo que ya ardía y es más fácil. El 0,60 de aquí es sobre la etiqueta difícil.

### Hechos medidos que orientan la búsqueda

1. **El fuego no salta más de una celda.** La probabilidad de arder es 0,1196 en distancia 1, 0,0224 en diagonal y 0,0000 a 2 km o más.
2. **Solo el 36 % de las muestras tiene fuego antes de `t0`.** En validación son 278 de 771; las celdas que arden en la ventana son 2.242 en `t0−2`, 4.011 en `t0−1` y 15.457 en `t0`. En dos de cada tres incendios los días previos no traen fuego, así que la ventaja de la ConvLSTM sobre la CNN (+0,11) no puede venir solo de «ver avanzar el frente».
3. **El decodificador no tiene conexiones de salto.** `RobustFireSpreadModel.forward` (`src/models/prop.py`) usa solo `multiscale_outputs[-1][-1]`: con `[32, 64]` son los rasgos de 16×16. Los de resolución completa (32×32) se descartan, y la salida se reconstruye con una sola `ConvTranspose2d`. La tarea exige precisión de una celda (hecho 1).
4. **La curva de aprendizaje de la semilla 1 sigue subiendo al final.** AUPRC de validación: 0,514 en la época 16, 0,557 en la 26, 0,597 en la 31 y 0,594 en la 36, con el `CosineAnnealingLR` llevando el lr a ~0 en la 40. El «se estanca en la época 19» de `estado_propagacion` era de la corrida vieja.
5. **La pérdida de train cae hasta ~0,025 mientras la validación se queda en ~0,60**, señal de sobreajuste. `pos_weight` ≈ 450 (prevalencia 0,22 %).
6. **El 73,5 % de los incendios arde un solo día.** Para el resto, la etiqueta («huella final») no es «mañana»: no declara horizonte.

## Reglas del juego (no negociables)

- **Nunca se selecciona con test.**
  - Toda comparación se hace en validación, con **≥3 semillas por configuración**.
  - Una mejora cuenta solo si supera la media de la referencia en **≥0,03 (≈2σ)**.
  - El test se mira **una vez**, al final, para la configuración elegida.
- **La referencia es la ConvLSTM v1 con sus semillas.** Todas las variantes se entrenan en las mismas condiciones salvo lo que se mide: `--rasgos v1 --augmentacion espejo_v1 --hidden 32 64 --epocas 40 --paciencia 8`.
- **Los checkpoints nuevos van al disco externo**, a `M="/Volumes/Erick /fireeye/data/modelos_ablaciones"`.
  - El disco interno tiene ~6 GB: nada grande en local.
  - `train_spread.py` se niega a pisar un fichero existente salvo con `--sobrescribir`. **No pisar `models/spread_effis_v1.pth`.**
- **El disco externo se desconecta bajo carga.** No lances corridas largas a la vez que la CNN de ignición, si está corriendo. Antes de algo largo, `ListAgents` y avisa a las sesiones `iberfire*` que haya.
- **`resultados.tex` lo edita otra sesión.** Los cambios en la memoria se sincronizan con ella; no se editan en paralelo.
- **La suite** (`.venv/bin/python -m pytest -q`, ~537 tests) se corre con el disco montado antes de cada commit que toque código compartido.

## Paso 0 — ¿Es bajo? Fijar la vara de medir

Sin entrenar nada. Coste: una tarde.

**0.1 Intervalo de confianza del test.** Bootstrap **por incendio** (no por celda: las celdas de un incendio no son independientes), 1.000 remuestreos, sobre los 4 checkpoints de la ConvLSTM. Salida: AUPRC de test con un IC del 95 % por semilla y para la media.

**0.2 Cuánto se puede predecir, por estratos de la etiqueta.**
- **Alcanzables:** qué fracción de las casillas nuevas está en distancia 1 o en diagonal del fuego de `t0`, y qué fracción a ≥2 celdas, que solo pueden arder en días posteriores (hecho 6).
- **Por horizonte:** AUPRC del modelo sobre los incendios de un solo día frente a los de varios días. Si los de varios días hunden la cifra, el límite está en la definición de la etiqueta, no en la red.

**0.3 Tabla para el tutor.** Una tabla de tres columnas: dónde estamos (media ± IC), el techo por estratos (0.2) y la literatura (Huot). Todo en un `docs/diagnostico_propagacion.md`.

**Decisión:** si el IC y los estratos muestran que la cifra está limitada por la etiqueta (por ejemplo, los incendios de un día dan 0,8 y los de varios días 0,3), lo que hay que contar en la memoria es eso. Los pasos 2–3 quedan como mejoras, no como arreglo de un fallo.

## Paso 1 — Dónde se equivoca (análisis de errores, sin entrenar)

Sobre los 4 checkpoints de la ConvLSTM, en **validación**:

- **AUPRC por estrato:**
  - número de casillas nuevas del incendio (1, 2–3, ≥4);
  - días que arde (1 frente a >1);
  - **fuego antes de `t0` sí/no** (hecho 2);
  - distancia de cada positiva al fuego de `t0` (1, √2, ≥2);
  - FWI y velocidad del viento en `t0` (terciles);
  - año.
- **Los 20 incendios con más falsos negativos y los 20 con más falsos positivos**, en mapas (`scripts/visualize_spread.py` como punto de partida). Hay que mirar:
  - si los FN están lejos del fuego, que serían inalcanzables;
  - si los FP se concentran a sotavento o en los bordes de la ventana;
  - si el modelo «dilata» uniformemente, es decir, si ignora el viento.
- **La misma estratificación para la CNN.** Si la ventaja de la ConvLSTM se concentra en el 36 % con fuego previo, la recurrencia aporta lo que se esperaba. Si se reparte, la ventaja viene de otra cosa: la tendencia meteorológica o la capacidad.

Salida: `outputs/diagnostico_propagacion.json` y las figuras. **Reordena las hipótesis del paso 2 según lo que salga aquí.**

## Paso 2 — Hipótesis, de la más barata a la más cara

Cada una con 3 semillas en validación contra la referencia, y anotada en una tabla `hipótesis | cambio | media ± σ val | Δ | ¿supera 0,03?`.

| # | Hipótesis | Prueba | Coste |
|---|---|---|---|
| H1 | **Ensemble de semillas.** Promediar las probabilidades de los 4 checkpoints que ya existen. | Script de evaluación que promedia; sin entrenar. | Minutos |
| H2 | **Cuello de botella de resolución** (hecho 3). | (a) `--hidden 32`: una sola escala, sin pooling y con el decodificador vacío, **sin tocar código**. (b) Conexión de salto tipo U-Net: concatenar los rasgos de escala 0 a la salida del decodificador antes de `spread_head`. Es código nuevo y lleva spec. | (a) 1 h, (b) medio día |
| H3 | **Faltan épocas** (hecho 4). | `--epocas 80 --paciencia 15`. | ~1 h |
| H4 | **Sobreajuste** (hecho 5). | `weight_decay` 1e-3 (hoy 1e-4) y `dropout` 0,3 (hoy 0,15). Si no son flags, añadirlos. | ~1 h |
| H5 | **La pérdida.** Un `pos_weight` ≈ 450 con BCE puede desordenar el ranking, y el AUPRC es ranking. | `pos_weight` √450 ≈ 21 y una focal loss (γ = 2). | Medio día |
| H6 | **De dónde sale la ventaja temporal** (hecho 2, paso 1). | CNN con los 3 días apilados como canales (fusión temprana). Separa «recurrencia» de «tener 3 días». | Medio día |
| H7 | **La orientación.** Que la permutación errónea `4↔6` ayude más que la correcta es raro. | Referencia v1 **sin** los canales `aspect_*`. Si da igual o mejor, la orientación no aporta y la cuestión de la permutación deja de importar. | ~1 h |
| H8 | **Limitado por datos.** | Curva de aprendizaje con el 25/50/75/100 % de los incendios de train. Si sigue subiendo al 100 %, más arquitectura no lo arregla. | ~2 h |

**H1, H2a, H3 y H7 no requieren código nuevo o casi no lo requieren:** son lo primero que se hace. H2b, H5 y H6 son código y pasan por spec, plan y subagentes.

## Paso 3 — Cerrar

1. Combina lo que haya superado 0,03 en un solo paso, comprobando en validación que las mejoras se suman y no se pisan.
2. Configuración final: 4 semillas, umbral elegido en validación, **test una sola vez**.
3. Actualiza `outputs/ablaciones_propagacion.json` o crea un `outputs/propagacion_v4.json`, y escribe `docs/resultados_spread_v3.md`.
4. Para la memoria: la tabla del paso 0.3, la tabla de hipótesis (también las que no funcionaron, como se hizo con la ablación de orientación) y la cifra final con su IC. Se sincroniza con la sesión que edita `resultados.tex`.

## Ficheros y comandos útiles

- **Checkpoints existentes de la ConvLSTM:**
  - `models/spread_effis_v1.pth` (s42, entregado).
  - `$M/spread_convlstm_v1_s{1,2,3}.pth`.
  - `$M/spread_convlstm_v1_s42_puerta.pth`.
- **Entrenar:**
  `.venv/bin/python scripts/train_spread.py --arquitectura convlstm --rasgos v1 --augmentacion espejo_v1 --hidden 32 64 --epocas 40 --paciencia 8 --semilla S --salida "$M/<nombre>.pth" --historial outputs/historial_<nombre>.json`
- **Evaluar:**
  `.venv/bin/python scripts/evaluate_spread.py --checkpoint <ckpt> --split val --out <json>`. El `--split` por defecto es `test`: **no lo uses hasta el paso 3**.
- **Modelo:** `src/models/prop.py`. **Datos:** `scripts/train_spread.py` (`MuestrasSpread`, `espejo_v1`, `estadisticas_rasgos`). **Métrica:** `src/models/spread_baselines.py` (`auprc_agrupado`).
- **Registro de la sesión que dejó todo esto:** `.superpowers/sdd/2026-10-21-cnn-lstm-ablaciones/progress.md`.
