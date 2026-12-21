# Plan hasta la entrega del 20 de diciembre de 2026

Fecha del plan: domingo 15-11-2026. Quedan **5 semanas**. La entrega se fija el **viernes 18-12**, dos días antes del límite, por margen.

Las tres ideas que ordenan el plan:

1. **Primero lo que puede tumbar una sección entera.** La sospecha sobre `is_fire` en propagación se comprueba el lunes 16, antes que nada.
2. **Congelación de experimentos el domingo 29-11.** A partir de ahí no se entrena nada nuevo: solo se escribe.
3. **El tutor ve el borrador completo el viernes 4-12.** Hacen falta una semana de correcciones y otra de margen. El 8-12 es festivo.

## Hitos

| Fecha | Hito |
|---|---|
| lun 16-11 | Sospecha de `is_fire` comprobada y decidida. Tutor avisado del cambio de planteamiento en propagación. |
| dom 22-11 | Ablaciones cerradas: CNN y LSTM en las dos tareas, más el RF de propagación. |
| dom 29-11 | **Congelación de experimentos.** Están todos los números que van a la memoria. |
| vie 04-12 | **Borrador completo al tutor.** |
| dom 13-12 | Correcciones del tutor aplicadas. |
| vie 18-12 | **Entrega.** |
| dom 20-12 | Límite. |

## Qué pide la propuesta oficial y cómo queda cada punto

Fuente: `~/Erick/Uni/TFG/Propuesta TFG.pdf`. Los objetivos de la memoria (`introduccion.tex`) **no coinciden** con la propuesta. Se reescriben para alinearlos con ella (tarea E1), y en Conclusiones se repasan los objetivos uno por uno (tarea E3).

| Objetivo de la propuesta | Decisión | Tarea |
|---|---|---|
| 1. Clasificación binaria de ignición | ✅ hecho | — |
| 2. Propagación: dirección, ROS y tiempo de llegada | **Dirección:** se cumple. **ROS y ETA:** se justifica con datos (el 73,5 % de los incendios arde un solo día; el frente diario da 150 incendios en train). Requiere que el tutor esté de acuerdo. | B5, F1 |
| 3. RF y XGBoost frente a CNN, LSTM y ConvLSTM **en ambos subproblemas** | Se cumple. Faltan la CNN y la LSTM de ignición, y el RF de propagación. | B1, B2, B4 |
| 4. Métricas: AUROC, sensibilidad y especificidad; MAE del ROS, error de ETA y desviación angular | Ignición: ✅. Desviación angular: se cumple. ROS y ETA: igual que en el 2. | B5 |
| 5. Importancia de variables ambientales y humanas | ✅ SHAP e importancias | — |
| 6. Flujo reproducible | ✅ | — |
| (descripción) Validación cruzada de series temporales | **Modelos tabulares:** se cumple. **Redes:** partición única, justificada por coste (~11 h por entrenamiento). | B6 |

Cosas que solo están en los objetivos de la memoria y **se quitan**:
- los índices `r_hybridk` y `s_hybridk`: no existen en ninguna parte;
- «ajustar los hiperparámetros»: se reescribe como «hiperparámetros fijos e idénticos», que es lo que ya defiende `desarrollo.tex`;
- «2016–2024»: el periodo real es 2007–2024;
- «todo el territorio español»: es la Península más Baleares.

## Tareas

Quién ejecuta cada una:
- **M**: la máquina; cómputo desatendido.
- **C**: Claude.
- **E**: Erick.

### A. La verificación que decide (lunes 16)

| # | Tarea | Quién | Esfuerzo |
|---|---|---|---|
| A1 | Comprobar la sospecha del 02-11 (`estado_propagacion.md`): ¿`is_fire` son polígonos finales de EFFIS marcados todos los días del incendio? Pasos: (1) `is_fire` dentro de la huella en `t0`, `t0+1`… en incendios de varios días; (2) qué regla de rasterización sigue cada fuente; (3) origen de `effis_fire_events.parquet`. | C | 2 h |
| A2 | **Solo si A1 se confirma:** rehacer el estado en `t0` desde `is_fire_firms` (FIRMS). Supone regenerar los parches de propagación y reentrenar ConvLSTM, CNN, LSTM y líneas base. Ocupa la semana 2 entera y desplaza B5 y B6 a la semana 3. | C + M | 4–5 días |

### B. Experimentos (semanas 1 y 2)

**Regla: un solo entrenamiento a la vez en todo el equipo.** El 21-10 la swap llenó el disco interno.

| # | Tarea | Quién | Esfuerzo |
|---|---|---|---|
| B1 | LSTM de ignición con 3 semillas, comprobación caché contra parches, y test | M | ~5 h. **En marcha desde el 15-11.** |
| B2 | CNN de ignición, sola | M | 7–10 h, de noche |
| B3 | LSTM de propagación, semilla 3 | M | 15 min. En marcha. |
| B4 | **Random Forest de propagación**: mismos 100 rasgos que el XGBoost rico, con test | C | ~1 h |
| B5 | **Dirección de avance y desviación angular**, sobre las predicciones de la ConvLSTM que ya existen. Dirección real = desde el fuego de `t0` hacia las casillas nuevas. Línea base: el viento. | C | ~4 h |
| B6 | **Validación cruzada temporal progresiva** de RF, XGBoost y logística, con ventana creciente por años | C + M | ~1 día |
| B7 | Resumen media ± σ entre semillas y figura de las ablaciones (Task 13 del plan de ablaciones) | C | ~2 h |
| B8 | **Líneas base de ignición con el train completo.** Las publicadas usan 20.000 de las 94.365 muestras (`--limite_train` vale 20000 por defecto). Repetir las cinco con `--limite_train 100000`, de una vez y con el guion oficial, cuando el disco quede libre de las corridas de iberfire-3e. Añadir también el AUPRC de validación por año. | C | ~2 h de disco |

### C. Lo que dejó abierto la sesión de depuración de propagación

| # | Tarea | Quién | Esfuerzo |
|---|---|---|---|
| C1 | Llevar `419b119` a `feat/ingesta-2025-2026`: hay 2 tests rotos en `tests/test_contrato_tta.py`. Antes, revisar `01c7e0b`. | C | 30 min |
| C2 | Hipótesis de mejora: **solo si A1 no se confirma, y solo hasta el 29-11.** Se recortan a las tres primeras del orden R15 (H3 más épocas, H7 sin orientación, H2b con saltos). El resto pasa a «trabajo futuro». | M | ~1 día de máquina |
| C3 | Cifra final de propagación (Paso 3 del plan de depuración) y `docs/diagnostico_propagacion.md` | C | ~3 h |

### D. Aplicación web (semana 2)

| # | Tarea | Quién | Esfuerzo |
|---|---|---|---|
| D1 | Comprobar que backend y frontend arrancan con los modelos entregados. `src/api/inference.py` tiene cambios sin commitear: decidir qué se queda. | C | ~3 h |
| D2 | Capturas de la interfaz para `desarrollo.tex` (hay un PENDIENTE en la línea ~841) | E + C | 1 h |

### E. Memoria (semana 3, con huecos en las semanas 1 y 2)

**Regla: una sola sesión edita cada `.tex`.** Antes de tocar un capítulo, preguntar a las demás sesiones.

| # | Tarea | Quién | Esfuerzo |
|---|---|---|---|
| E1 | Reescribir los objetivos alineados con la propuesta, añadiendo un objetivo explícito de propagación. Quitar `r_hybridk`/`s_hybridk`, el ajuste de hiperparámetros, «2016» y «todo el territorio». | C + E | 2 h |
| E2 | Resultados: el 2×2 de arquitecturas en las dos tareas, el RF de propagación, la dirección y el ángulo, y la validación cruzada | C | 1 día |
| E3 | **Capítulo de Conclusiones (no existe).** Debe incluir la tabla de cumplimiento objetivo por objetivo de la propuesta: cumplido, en parte o no, y por qué. | C + E | 1 día |
| E4 | **Capítulo de Gestión del proyecto (lo pide la plantilla y no existe):** planificación, horas y recursos. Necesita datos de Erick. | E + C | medio día |
| E5 | Notas pendientes: 10 REVISAR en introducción, 6 en desarrollo, 3 en marco teórico, 2 en estado del arte. Incluye el pie de la figura de validación cruzada del estado del arte (`estado_arte.tex` ~327), que hoy dice que ese esquema es el de este trabajo. | C | medio día |
| E6 | Citas sin verificar: `hardy2023`, `nguyen2023`, `krause2024`, `abatzoglou2023`, `mcfarland2025`. Además, en `introduccion.tex` el texto dice «Nguyen et al. (2023) y Krause et al. (2024)» pero cita `\cite{becker2026, loan2022}`. Las cifras del MITECO también están por comprobar. | C + E | 2 h |
| E7 | «Estructura del documento» con los capítulos reales; resumen y abstract; agradecimientos (comprobar en Overleaf qué existe) | E | 2 h |
| E8 | Declarar el desajuste de la cabeza centrada de ignición (`ignition_pendiente.md`: el 25 % de las augmentaciones deja la etiqueta en el centro). Opción (a): declararlo, sin reentrenar. | C | 1 h |

### F. Tutor

| # | Tarea | Quién | Cuándo |
|---|---|---|---|
| F1 | Avisarle de que la propagación se reformuló como «casillas nuevas» y de por qué ROS y ETA no son medibles con estos datos. Mejor ahora que en la defensa. | E | semana 1 |
| F2 | Borrador completo | E | vie 04-12 |
| F3 | Aplicar sus correcciones | C + E | 07–13-12 |

### H. ROS y tiempo de llegada desde FIRMS (AL FINAL, si sobra tiempo)

Decidido el 15-11: se aparca hasta tener lo básico funcionando. Si no da tiempo, va a «trabajo futuro» con estos números, que ya justifican que es viable.

Medido el 15-11 sobre los CSV crudos de FIRMS (`data/firms/`, MODIS 2009–2024 y VIIRS 2012–2024, con `acq_time`). Se cruzan con la huella de cada incendio de EFFIS, desde el día anterior hasta 15 días después:

| | |
|---|---|
| Incendios con alguna detección en su huella | 2.852 de 3.533 (80,7 %) |
| Con progresión medible (≥3 celdas en ≥2 pasadas) | **1.113 (31,5 %)**: train 753, val 211, test 149 |
| Celdas detectadas por incendio | mediana 5, p90 18 |
| Pasadas distintas | mediana 3, p90 6 |
| Horas entre la primera y la última celda | mediana 12,9, p90 82 |
| Celdas con hora de primera detección | 12.350 |

El avance ocurre sobre todo dentro del mismo día, y el cubo diario lo colapsa.

| # | Tarea | Quién | Esfuerzo |
|---|---|---|---|
| H1 | Etiquetas de llegada por celda (primera detección de FIRMS), con su distribución de ROS | C | 1 día |
| H2 | Evaluar contra ellas los modelos que ya existen: ¿la probabilidad de la ConvLSTM ordena las celdas por hora de llegada? Dirección de avance real frente a la predicha. | C | 1 día |
| H3 | Un modelo específico de ETA | C + M | ~3 días. Trabajo futuro salvo que sobre mucho tiempo. |

Con H1 y H2, los objetivos 2 y 4 de la propuesta pasan a «cumplido en parte, con datos reales». Límites a declarar: la primera detección no es la llegada exacta (nubes, humo, horario de las pasadas); ROS grueso con celdas de 1 km; solo un tercio de los incendios.

## Calendario

| Semana | Máquina (de noche y en segundo plano) | Trabajo activo |
|---|---|---|
| **S1** 16–22 nov | B1, B3 (en marcha) → B2 (CNN de ignición, noche del 16 o 17) | **Lunes: A1.** Después B4, B7, C1. E1 y E6 en paralelo. Erick: F1. |
| **S2** 23–29 nov | B6 y C2, o A2 si A1 se confirmó | B5, D1, D2, C3. **Dom 29: congelación.** |
| **S3** 30 nov–6 dic | — | E2, E3, E4, E5, E7, E8. **Vie 4: borrador al tutor.** |
| **S4** 7–13 dic | — | F3. Figuras finales. Repaso de numeración y referencias cruzadas. |
| **S5** 14–20 dic | — | Margen. PDF final en Overleaf, lectura completa, **entrega vie 18**. |

## Si vamos tarde, qué se cae primero

Del más prescindible al menos:

1. C2: las hipótesis de mejora de propagación. Pasan a «trabajo futuro».
2. La calibración isotónica de propagación. Lo único de su spec que faltaba; se declara en limitaciones.
3. B6 en su versión completa: se queda en XGBoost solo.
4. D1 y D2: la web se describe sin capturas nuevas.

**No se caen nunca:** A1, B1, B2, B4, E1, E3, E5, E6 y F.

## Riesgos

| Riesgo | Mitigación |
|---|---|
| A1 se confirma: la etiqueta de propagación es un artefacto | Reservada la semana 2 entera (A2). C2 se cae. |
| El disco externo se desconecta durante B2 (7–10 h) | `src/train.py` guarda un parcial por época, y `--finalizar-desde` cierra la corrida. Lanzarla sola y con el portátil enchufado. |
| La swap llena el disco interno | Un entrenamiento a la vez. Los guiones paran si quedan menos de 3 GB libres. |
| El tutor tarda en revisar | El borrador sale el 4-12, no el 13. Si se retrasa, S5 es el margen. |
| Varias sesiones editando la memoria a la vez | Un capítulo, una sesión. Preguntar con `ListAgents` antes. |

## Seguimiento

El estado de cada tarea se anota en este mismo fichero, en una línea al final con fecha. Las ablaciones siguen en `.superpowers/sdd/2026-10-21-cnn-lstm-ablaciones/progress.md`, y la depuración de propagación en `.superpowers/sdd/2026-10-21-depurar-convlstm-propagacion/progress.md`.

### Registro
- 15-11: plan escrito. B1 y B3 en marcha.
- 15-11: B3 hecho (LSTM de propagación s3: val 0,2006). B4 implementado (`5fa47e6`), sin correr: espera a A2.
- 15-11: **A1 CONFIRMADA.** `is_fire` del cubo son polígonos de EFFIS rasterizados con la regla del centro de celda, no detecciones. En 60 días de 2021–2024, el 99,8 % de las celdas de los polígonos activos son `is_fire`. Sobre los 1.386 incendios de 2021–2024:
  - el **99,2 %** de las casillas nuevas de la etiqueta caen en el **borde de rasterización** del polígono de su propio incendio (celdas que toca sin cubrir su centro);
  - el 99,5 % del interior del polígono ya está en `is_fire` en `t0`.

  La etiqueta de propagación es un artefacto: la ConvLSTM (~0,60), la CNN, la LSTM y las líneas base de propagación miden geometría de rasterización. Guiones en `scripts/exploracion/a1_*.py`.
- 15-11: **A1 verificada de forma independiente** por la sesión iberfire-3e, con otra técnica (áreas de intersección con shapely) y también sobre los años de train. Muestra: 247 incendios de 2009–2024.
  - El 100 % de las casillas nuevas tienen el centro fuera de su polígono, con una cobertura mediana de 0,076: son esquirlas.
  - El 100 % del interior ya está en `is_fire` en `t0`, y el 0 % en `t0−1`.
  - En los incendios de 2 días o más, `is_fire` es idéntico en `t0` y `t0+1` (44 de 44).

  Matiz de redacción: `is_fire` no sigue exactamente la regla del centro. Contiene todo el interior y además ~55 % de las celdas de borde, posiblemente porque IberFire rasterizó otra versión de los polígonos. En la memoria se escribe «contiene el interior completo y parte del borde». Guion en `scripts/exploracion/a1_verificacion_independiente_shapely.py`.
- 15-11: **A2 viable con FIRMS.** Estado en `t0` = `is_fire_firms` dentro de la huella. Datos:
  - 2.014 incendios (train 1.224, val 462, test 328) y 14.817 casillas nuevas;
  - distancia al fuego detectado: 56 % a 1 celda, 16 % a 2, 16 % a 3–5, 11 % a más de 5;
  - límite a declarar: parte de las casillas nuevas son omisiones de FIRMS, no avance posterior.

  Guion en `scripts/exploracion/a2_viabilidad_estado_firms.py`. **C2 se cae.** B4 y B7 (propagación) se corren sobre los parches nuevos.
- 15-11: **A2 hecha** (`893d726`). Hay 2.001 muestras FIRMS (train 1.216 / val 458 / test 327). AUPRC de test con 4 semillas:
  - ConvLSTM 0,289 ± 0,027;
  - CNN 0,218 ± 0,142, porque la s2 no aprendió; las 3 que convergen dan 0,289 ± 0,012;
  - LSTM 0,183 ± 0,014;
  - XGBoost rico 0,195; RF 0,176. Con esto **B4 queda hecho**.
- 15-11: **B1 hecha** (`98dbe10`). La LSTM de ignición da 0,719 ± 0,026 en test con 3 semillas. La caché reproduce los parches exactamente.
- 16-11: **B2 hecha** (`63bdd69`). La CNN de ignición, semilla 42, da 0,7322 en test y 0,7323 en val; su mejor época fue la 3 de 6. Con una semilla por modelo, ConvLSTM, CNN y LSTM no se distinguen: las separan menos que la σ entre semillas.
- 16-11: **Las líneas base de ignición están entrenadas con 20.000 muestras.** Lo detectó iberfire-3e y lo he comprobado: las cinco registran `n_train=20000`.
  - Con el train completo, el XGBoost central da 0,864 en test (antes 0,802) y 0,705 en val (`outputs/xgb_offset_ignicion.json`).
  - El salto entre val y test es real: la segunda mitad de val, en orden temporal y probablemente 2022, es difícil (0,548). Los modelos por píxel muestran el mismo patrón; la CNN y la ConvLSTM, no.
  - La tabla de ignición de `resultados.tex` infravalora a los tabulares. Se rehace con B8.
- 16-11: el disco externo queda ocupado hasta la noche del 17-11 por iberfire-3e: ConvLSTM de ignición v3 y, a continuación, el híbrido XGBoost + ConvLSTM. Ninguna tarea de disco de esta sesión hasta entonces.
- 20-11: **B8 hecha** (`49fd75c`). Con el train completo: XGBoost parche 0,904, RF 0,869, XGBoost central 0,864, XGBoost temporal 0,844 y logística 0,617. Las redes, 0,72–0,74, quedan a 0,10–0,16 de los árboles. Falta el AUPRC de val por año.
- 20-11: **B7/Task 13 hecha.** Figura a2 con 9 modelos (`dee9be7`), figura a10 de propagación FIRMS (`6b4c9a8`) y `docs/resultados_ablaciones.md` con el texto LaTeX propuesto. La tabla y el texto de ignición de `resultados.tex` siguen con las cifras viejas hasta la Task 14/E2.
- 20-11: **E2 en gran parte hecha**, con el visto bueno que Erick delegó en iberfire-ff ("aprueba las cosas por mí"):
  - `resultados.tex` (`0f5dfa8`, `a786898`): ignición con nueve modelos y train completo; propagación sobre FIRMS; segunda auditoría; comparativa 0,82x / 1,48x; SHAP solo de ignición; discusión y amenazas a la validez;
  - `desarrollo.tex` (`5e4ad95`): formulación FIRMS, Fuga 3, ablaciones y variables;
  - anexo de propagación (`8a037e9`).
  Pendiente de E2: el mapa y la tabla por latitud con el XGBoost del train completo. Pendiente aparte: el pie de la matriz de correlación (cambios sin commitear ajenos) menciona aún los cinco sectores de orientación ajenos al arco SE-SO.
- 20-11 (noche): **HALLAZGO de iberfire-ff, abierto.** Los negativos de ignición son 5.507 píxeles fijos que se repiten en train, val y test (`default_rng(42)` reiniciado por mes en `_generate_spatial_samples`, `src/data/data_ignition_improved.py:311`).
  - XGBoost solo con las 14 estáticas: 0,926 (central) y 0,944 (parche), más que con todas las variables.
  - 2022 es el único año con negativos en píxeles nuevos.
  - iberfire-ff reevalúa los tabulares con píxeles disjuntos.
  - En `resultados.tex` hay notas % REVISAR junto a la tabla de ignición y la comparativa. Decide Erick.
- 20-11 (noche): **Erick decide regenerar los negativos (opción C).** Hechos sin disco:
  - `50bd0e3`: semilla de `_generate_spatial_samples` = `[42, día del primer día válido]`, con test (el mismo cubo desplazado un año compartía el 100 % de los píxeles negativos).
  - `ad5e32b`: `precompute_data.py` ya no borra el directorio de salida sin `--sobrescribir`; `--out_dir` nuevo. Antes, relanzarlo habría borrado `patches_temporal_strict_FULL`.
  - `scripts/exploracion/regenerar_ignicion_v3.sh`: parches en `patches_temporal_strict_FULL_v3` (~1 día, necesita 260 GB libres) y líneas base sobre ellos. Comprobación: con `--all_fires` deben salir 94.365 / 24.309 / 13.059 o muy cerca.
  - Orden cuando acabe el pxd0 de iberfire-ff: espacio libre → parches → líneas base → repetición de píxeles con `ignicion_negativos_fijos.py` → ConvLSTM, CNN, LSTM.
- 21-11 (00:26): **pxd0 de iberfire-ff terminado** (pliegue 0 con píxeles disjuntos; corrida interrumpida por el disco tras 4 épocas, una semilla). AUPRC test: ConvLSTM 0,760 frente a XGBoost parche 0,782; val 0,711 frente a 0,665. La distancia publicada de 0,16 queda en ~0,02. Detalle en `docs/diagnostico_negativos_ignicion.md` de `feat/metricas-ignicion`.
- 21-11: `51da2cc` (escritura atómica de parches; `precompute_data.py` para en el primer mes que falla). **Regeneración v3 lanzada** con `caffeinate`; log en `logs/precompute_v3.log`. Reanudar con `REANUDAR=1 PASO=parches bash scripts/exploracion/regenerar_ignicion_v3.sh`.
- 21-11: el disco se cayó tres veces más entre las 00:34 y las 01:00. Hechos para que la cadena aguante sin nadie delante:
  - `1689f45`: la regeneración espera al disco y reanuda sola.
  - `ed14916`: los lectores de parches (entrenador, evaluación, líneas base, series) esperan al disco desmontado en vez de contarlo como parches ilegibles. Así murió el pxd0.
  - `2f72197`: el aumento centrado de iberfire-3e, commiteado tal cual. Cierra E8 en el reentrenamiento.
  - `aed0b74`: `cadena_ignicion_v3.sh`, **lanzada y en espera**. Cuando los parches cuadren: líneas base → puerta de repetición (para si >40 % de los negativos de test cae en píxel visto; la caché vieja da el 99,98 %) → ConvLSTM y CNN (lote 16, aumento centrado) → LSTM s42/s1/s2. Salidas con sufijo `_negv3`; checkpoints y cachés en `models/negv3/` del disco interno. Log: `logs/cadena_ignicion_v3.log`.
  - Decidido (21-11): las redes v3 cambian a la vez los negativos, el lote (16 para las tres) y el aumento centrado (ConvLSTM y CNN). Se declara en el texto. El efecto de los negativos solos lo dan las líneas base v3 y el pxd0. Si Erick quiere aislarlo: una ConvLSTM v3 sin aumento al final de la cadena.
  - Al terminar: la web (`IGNITION_MODEL_PATH`) apunta a la ConvLSTM de `models/negv3/`, y se rehacen las capturas (los cortes de nivel 0,325/0,924/0,989 salen del checkpoint).
- 21-11 (tarde): **auditoría de corrección** (agente, código actual frente a `ignition_pendiente.md`, el informe del 22-09 y `auditoria_propagacion.md`). Arreglado:
  - `6c75ef5`: **relleno de huecos por la media** en todas las dinámicas continuas. Antes, 0 crudo: el 21-25 % de los parches llevaba celdas a 0 hPa / 0 K, el 30-41 % de los positivos frente al 16-17 % de los negativos. El cubo trae NaN también dentro de España (1,1 % un día de 2019).
  - `328cb5e`: cargador que reintenta el mismo parche, tope del 1 % por worker, aviso de cada sustitución; evaluación sin sustituir; curva operativa sin puntos con FP=0.
  - `748864c`: parche **centrado en la etiqueta también en el borde** (antes, ~0,7 % desplazados); la API igual que el entrenamiento; punto fuera del cubo da error.
  - Generación v3 parada y borrada (llevaba el relleno a 0); se relanza con todo lo anterior.
  - **Pendiente de medir antes de relanzar (A3):** si CLC_2018 trae ya quemados los incendios de 2016-2017 (`scripts/exploracion/fuga_clc_postincendio.py`). Si sí, CLC por año con el último inventario anterior al fuego.
  - Sin tocar, para la web (otra rama): `get_datacube` se traga errores, `cuantiles` no obligatorio, la API ignora `ck["arquitectura"]`.
  - `101dc7a`: el checkpoint declara `"relleno": "media"|"cero"` (sin la clave, "cero") y la API sirve cada modelo con el suyo. Lo detectó la sesión de la web: tras `6c75ef5` la API pasaba la media a v2. Para la memoria (nota de iberfire-ff): mientras se sirva v2, en el ~0,7 % de celdas a <32 km del borde del cubo v2 ve un parche centrado que no vio al entrenar (se entrenó con la ventana desplazada).
- 03-12: **A3 confirmado: CLC_2018 delataba los fuegos de train.** Ignición usaba `CLC_2018_*` en todos los años, y sus imágenes (2017-18) ya traen quemados los fuegos anteriores (`outputs/fuga_clc_postincendio{,_firms}.json`).
  - Sobre la etiqueta (fuego nuevo FIRMS): en las celdas que arrancaron en 2012-2017, el bosque cae entre CLC 2012 y 2018 de 4 a 7 veces más que de fondo. La clase «zona quemada» (334) de CLC 2018 es de 13 a 40 veces la de fondo en 2015-2017. Los fuegos de 2019-2020 (control) quedan como el fondo.
  - CLC 2012 ve los fuegos de 2013 (334: 37 veces el fondo).
  - Test (2023-24) no tenía fuga; lo que estaba mal era lo aprendido en train.
  - Arreglo: cada año lee el último inventario anterior a sus fuegos: 2012-13 → CLC_2006, 2014-18 → CLC_2012, desde 2019 → CLC_2018. El canal conserva el nombre `CLC_2018_*`.
  - El contrato va en `estado.json` de los parches y en el checkpoint (`"clc": "por_anyo"|"2018"`; sin la clave, "2018"). `precompute_data.py` no reanuda encima de otro contrato.
  - Para la API (rama de la web): con `"clc": "por_anyo"` y fechas anteriores a 2019, leer el inventario de `src.features.variable_clc`. Para 2019 en adelante no cambia nada.
  - **Propagación tiene la misma fuga** en `spread_effis._clc_del_anyo` (≤2015 → CLC_2012 ve 2013; 2016-18 → CLC_2018). Pendiente de decidir, porque obliga a reentrenar propagación.
- 03-12: **NDVI y LAI miraban al futuro, en todos los años y también en test.** Son compuestos decenales de Copernicus, y el cubo asigna cada uno a días anteriores a sus imágenes: cambian los días 6/16/26 (LAI) y 7/17/27 (NDVI). Lo mide `scripts/exploracion/fuga_composites_vegetacion.py` → `outputs/fuga_composites_vegetacion.json`.
  - Estudio de evento con 48 grandes incendios de 2012-2024, comparando las celdas quemadas con un anillo de 8 celdas sin quemar.
  - La víspera ya aparece el 44 % de la caída final del NDVI (−0,038 de −0,087) y el 34 % de la del LAI (−0,118 de −0,35). Nada se separa antes del día −12.
  - Losacio (17-07-2022) sale ya en el LAI del día 16.
  - LST y SWI, diarios, también se mueven antes (+0,8 K, suelo más seco), pero eso es tiempo real previo al fuego, no un artefacto.
  - Arreglo: NDVI y LAI se leen con `RETARDO_VEGETACION = 20` días, en ignición y en propagación. Contrato `"retardo_vegetacion"` en `estado.json`, en el checkpoint y en el manifiesto de propagación; sin la clave, 0.
  - **Consecuencia: los AUPRC de test publicados (ignición v2 y propagación FIRMS) pueden estar inflados.** Se sabrá al reentrenar.
  - Propagación: misma regla de CLC que ignición, y `prepare_spread_patches.py` no reanuda sobre un manifiesto anterior. `spread_firms` hay que regenerarlo en un directorio nuevo y reentrenar.
  - Para la API (rama de la web): con `"retardo_vegetacion": 20`, NDVI y LAI de t0−20. Hasta que lo tenga, `test_static_channels_are_identical` falla en esta rama, porque el entrenamiento ya retrasa y la API no.
- 03-12: **Erick decide: ignición = fuego que empieza lejos de cualquier fuego activo.**
  - Un «fuego nuevo» de FIRMS a 2 celdas o menos de una que ya ardía en t es el incendio de al lado que avanza: el 24 % de los positivos (14 % en 2013, 36 % en 2022, 26 % en 2023), y la LST de t ya enseñaba el fuego vecino.
  - `IgnitionDataset.RADIO_FUEGO_ACTIVO = 2` los excluye de los positivos y de los negativos. Contrato `"radio_fuego_activo"`; sin la clave, 0.
  - Los recuentos de v3 ya no son 94.365 / 24.309 / 13.059. La puerta de `regenerar_ignicion_v3.sh` exige ahora que los ficheros de cada split sean exactamente los índices consumidos de `estado.json` y que el contrato sea el de hoy. Escribe `RECUENTOS OK`, que es lo que espera la cadena.
- 03-12: la API de la web ya sigue el contrato nuevo (`55cf767` en `feat/interfaz-prueba`; iberfire-26). No se trae con cherry-pick porque su `data_fetcher.py` está reestructurado: la API coherente llega al fusionar esa rama entera (decide Erick). Hasta entonces, en esta rama falla `test_static_channels_are_identical` (NDVI/LAI).
- 03-12 (tarde): **regeneración v3 relanzada, ya con todo lo anterior** (`133e31a`, `6c8dd21`).
  - Primer intento parado antes de escribir nada: el trozo mensual de `precompute_data.py` traía 5 días de margen, y con el retardo de 20 la vegetación de los primeros días de cada mes habría salido de hace 5 días sin avisar. Ahora el margen suma el retardo, y un mes sin margen para la generación.
  - Del 20-01 al 10-02-2012 no hay historia (la etiqueta FIRMS empieza el 20-01) y esos días no son objetivo.
  - `scripts/exploracion/verificar_parches_v3.py` contrasta los primeros 60 parches de train con el cubo: 60 de 60 bien (fecha por t2m; NDVI y LAI de t0−20; CLC_2006 en 2012; presión > 500 hPa; positivos y negativos sin fuego activo a ≤ 2 celdas).
  - La comprobación detecta errores: con el NDVI del mismo día no casaría ninguno de los 60.
- 03-12 (17:37): **parches v3 terminados** en 5,5 h, sin caídas del disco: train 74.787 / val 16.728 / test 10.254.
  - Contrato en `estado.json`: relleno media, CLC por año, retardo de vegetación 20, radio de fuego activo 2.
  - Puerta: los ficheros coinciden con los índices consumidos (`RECUENTOS OK`).
  - Respecto a FULL: −21 % en train y test y −31 % en val. Casi todo son los positivos junto a un fuego activo (2022, en val, es el año con más).
  - La cadena arrancó sola con las líneas base.
- 03-12 (19:22): **puerta de repetición superada.** En test, el 9,0 % de los negativos cae en un píxel ya visto en train (antes 99,98 %); en val, el 8,9 % (antes 92 %). Es lo esperable por azar: los 49.858 negativos de train caen en 47.521 píxeles distintos (antes, 5.507).
  - **Líneas base v3** (test, prevalencia 1/3, train completo de 74.787; 0 parches ilegibles). Entre paréntesis, el valor sobre FULL con negativos fijos, fugas y positivos de propagación, cuyo train era de solo 20.000:
    - XGBoost parche 0,744 (0,851)
    - XGBoost temporal 0,695 (0,780)
    - Random Forest 0,692 (0,778)
    - XGBoost central 0,690 (0,802)
    - logística 0,564 (0,619)
    - FWI solo 0,368 (0,379)
  - La ConvLSTM entrena desde las 19:22: hasta 30 épocas, paciencia 5 (decisión de Erick).
- 04-12 (05:45): **ConvLSTM v3 terminada** (`models/negv3/ignition_convlstm_v2_negv3.pth`, semilla 42). Paró en la época 8 por paciencia 5; la mejor fue la 3 (73 min por época).
  - Validación: AUPRC 0,724, AUROC 0,818. Test 2023-24: AUPRC 0,710, AUROC 0,800 (umbral 0,4446, F1 0,620).
  - En el mismo test: XGBoost parche 0,744 / 0,827; Random Forest central 0,692 / 0,796; XGBoost temporal 0,695 / 0,797.
  - La red supera a los árboles que ven solo el píxel central, pero queda 0,034 por debajo de XGBoost parche. Es una semilla: falta el intervalo por remuestreo pareado antes de decir quién gana.
  - El pico en la época 3 y la validación ruidosa (la pérdida salta en la 7) apuntan a que la red sobreajusta pronto.
  - iberfire-26 avisada con la ruta y el contrato. La cadena sigue con la CNN y las LSTM con semillas 42/1/2.
- 04-12 (mediodía): **orden del disco, decidido por Erick:** primero propagación y después las semillas 1 y 2 de la ConvLSTM de ignición v3, que aprobó a través de iberfire-f2.
  - `scripts/exploracion/cadena_propagacion_a3.sh` espera a «CADENA TERMINADA» de la cadena de ignición v3 y entonces:
    1. regenera `spread_firms` en `patches/spread_firms_a3`;
    2. comprueba en el manifiesto que lleva CLC por año y retardo 20, con ±5 % de las 2.001 muestras;
    3. calcula las líneas base;
    4. entrena ConvLSTM, CNN y LSTM con las semillas 42/1/2/3, con los argumentos del 15-11 y los checkpoints en `models/spread_a3/`;
    5. entrena la ConvLSTM de ignición con las semillas 1 y 2.
  - iberfire-f2 rehace `resultados.tex` y pedirá predicciones por muestra para el bootstrap, SHAP v3 y el muestreo del cuaderno de AAA. Todavía no está en la cola: espera al visto bueno de Erick a su diseño.
- 05-12 (10:46): **CNN v3 terminada** (`models/negv3/ignition_cnn_v2_negv3.pth`, semilla 42). Paró en la época 9 por paciencia 5; la mejor fue la 4.
  - Validación: AUPRC 0,728, AUROC 0,818. Test 2023-24: AUPRC 0,710, AUROC 0,802 (umbral 0,512, F1 0,601).
  - Empata con la ConvLSTM (0,710 / 0,800) y queda igual de lejos de XGBoost parche (0,744 / 0,827). Una semilla cada una.
  - Debía acabar hacia las 17:00 del 04-12. El Mac, a batería, se durmió al cerrar la tapa de las 16:55 del 04-12 a las 10:17 del 05-12 (`pmset -g log`, «Clamshell Sleep»), y otra vez desde las 12:16 del 05-12, con la LSTM s42 a medias: ~26 h perdidas.
- 05-12 (21:00): **Erick paró la cadena y expulsó el disco.** Quedan hechas las series de la LSTM (`models/negv3/series_ignicion_v3*.npz`); la LSTM semilla 42 iba por la época 9 (mejor val 0,634 en la 5) y no tiene checkpoint final.
  - La cola de propagación A3 también se paró, sin haber empezado (seguía esperando).
  - Al volver el disco se relanzan las dos colas tal cual: la cadena se salta lo hecho y rehace la LSTM s42 desde cero (~1 min por época).
- 05-12 (23:57): **cadena de ignición v3 terminada.** Relanzada a las 22:24; la LSTM s42 repite la misma curva que la corrida cortada (mejor val 0,634 en la época 5).
  - LSTM, test 2023-24, AUPRC / AUROC: s42 0,694 / 0,790; s1 0,685 / 0,788; s2 0,691 / 0,789. Media 0,690 ± 0,005. En validación, 0,634 de media.
  - Empata con XGBoost temporal (0,695), que ve la misma serie de 3 días del píxel central. Queda 0,016 por debajo de la CNN y la ConvLSTM (una semilla cada una, sin dispersión medida).
  - En validación la distancia a la CNN es 0,09; en test, 0,016. El peso del entorno depende de los años: no afirmar más que eso sin el remuestreo.
- 06-12 (00:12): **propagación A3 en marcha.** `spread_firms_a3` regenerado: 2.001 muestras (1.216 / 458 / 327), CLC por año y retardo 20; puerta A3 superada. Líneas base hechas; entrenando la ConvLSTM s42.
- 06-12 (01:00): **propagación A3 terminada** (checkpoints en `models/spread_a3/`, resultados en `outputs/resultados_spread_firms_a3_*.json`). AUPRC de test, media ± σ de las semillas 42/1/2/3, entre paréntesis la cifra del 15-11 con las fugas:
  - ConvLSTM 0,277 ± 0,036 (0,289); IoU 0,210.
  - CNN 0,213 ± 0,144 (0,218). La s2 vuelve a no aprender (0,006), igual que el 15-11: con esa semilla la CNN no arranca. Las tres que convergen: 0,282 ± 0,051 (0,289).
  - LSTM por píxel 0,197 ± 0,004 (0,183).
  - XGBoost vista rica 0,193 (0,195); Random Forest 0,181 (0,176); logística 0,178 (0,177); XGBoost 10 rasgos 0,154 (0,157); dilatación 0,107 (0,107).
  - Las fugas de NDVI/LAI y CLC apenas movían propagación (≤ 0,014). La lectura no cambia: con contexto espacial, ~0,28 frente a ~0,19 del mejor tabular.
  - La cola sigue con la ConvLSTM de ignición s1 desde las 01:00 y después la s2 (~10 h cada una).
- 06-12 (01:30): **Erick pide buscar cómo pasar de 0,75 en ignición, y mejorar propagación.** Condición que puse: todo se elige en validación y el test se mira una vez; se reporta lo elegido aunque otra variante saque más en test.
  - **Propagación, promedio de semillas** (`scripts/exploracion/ensamble_semillas_spread.py`, `outputs/ensamble_semillas_spread_a3.json`). Entra una semilla si su AUPRC de validación pasa de 0,05 (fuera solo la CNN s2). Cada modelo reproduce su AUPRC publicado.

    | Candidato | AUPRC val | AUPRC test | IoU test |
    |---|---|---|---|
    | ConvLSTM, 4 semillas | 0,264 | 0,346 | 0,220 |
    | **CNN, 3 semillas (elegido)** | **0,290** | **0,319** | 0,239 |
    | ConvLSTM + CNN, 7 | 0,283 | 0,356 | 0,232 |
    | ConvLSTM + CNN + LSTM, 11 | 0,289 | 0,340 | 0,241 |

    Promediar semillas sube de ~0,28 por modelo a 0,32–0,36; el elegido da 1,8 veces la logística (0,178). Con 458 incendios de validación los cuatro candidatos están a menos de 0,03 entre sí en val: la validación no los separa bien.
  - **Ignición, XGBoost parche ajustado en validación** (`scripts/exploracion/xgb_ajuste_val_ignicion.py`, en marcha con `nice` en CPU, no frena a la ConvLSTM). La configuración publicada da 0,696 en validación (y reproduce 0,744 en test). **Resultado (02:24):** la elegida es profundidad 4, lr 0,1, min_child_weight 10, colsample 0,8 (382 árboles), con 0,719 en validación. En test da **0,7445 / AUROC 0,830, frente a 0,7437 de la publicada: no mejora.** Con otras cuatro semillas la misma configuración baja a 0,707–0,709 en validación, así que parte de su ventaja era suerte de la selección. El promedio de 5 no superó a la semilla 42 en validación y la regla se quedó con ella. Conclusión: XGBoost ya estaba en su techo con estas 444 variables. Dato que cuenta: en validación las redes (ConvLSTM 0,724, CNN 0,728) superan a XGBoost y en test es al revés, así que son complementarias.
  - **Ignición, XGBoost + redes** (`scripts/exploracion/cola_ensamble_ignicion.sh`): espera a «COLA A3 TERMINADA», saca la probabilidad por parche de todas las redes (`predicciones_ignicion_v3.py`) y elige en validación entre xgb, convlstm, xgb+convlstm, xgb+convlstm+cnn y xgb+convlstm+cnn+lstm (`ensamble_ignicion_v3.py`). Esas predicciones sirven también para el remuestreo pareado.
- **06-12 15:00, la cola A3 se paró.** El disco externo se desconectó hacia las 14:00 y no volvió en una hora (`train/patch_66778.pt`, «no ha vuelto en 3600 s»). En ese momento la ConvLSTM de ignición s1 iba por la época 3 (mejor val 0,710 en la época 2). Por eso tampoco corrió la combinación. Nadie lo vio hasta el 09-12 a las 23:10. El parcial no guarda el estado del optimizador, así que la s1 vuelve a empezar desde cero; con la semilla fija sale lo mismo.
- **09-12 23:14, nueva cola** (`scripts/exploracion/cola_semillas_convlstm_y_ensamble.sh`). Si el disco se cae, espera a que vuelva y repite el paso (hasta 4 intentos); para solo ante un fallo con el disco presente. Hace la combinación provisional, luego la ConvLSTM s1 y s2 y luego la combinación final con las tres semillas.
- **09-12 23:35, combinación XGBoost + redes, provisional con la ConvLSTM solo s42** (`outputs/ensamble_ignicion_v3_provisional_s42.json`). Cada red reproduce su AUPRC publicado en val y test.

    | Candidato | AUPRC val | AUPRC test | AUROC test |
    |---|---|---|---|
    | xgb (ajustado) | 0,719 | 0,7445 | 0,830 |
    | convlstm | 0,724 | 0,7096 | 0,800 |
    | xgb + convlstm | 0,740 | 0,7428 | 0,828 |
    | **xgb + convlstm + cnn (elegido)** | **0,745** | **0,7394** | 0,825 |
    | xgb + convlstm + cnn + lstm | 0,733 | 0,7403 | 0,825 |

    **No pasa de 0,75.** Combinar sube la validación unas 0,025, pero en test ningún candidato supera a XGBoost solo. Corrige lo que dije a las 02:24: en validación parecen complementarias, en test no. Lo que de verdad hay es un cambio entre periodos:

    | | val (2021–22) | test (2023–24) |
    |---|---|---|
    | XGBoost | 0,719 | 0,745 (sube) |
    | Redes | 0,72–0,73 | 0,71 (bajan) |

    Las redes generalizan peor a 2023–24. Para la memoria, la cifra elegida en validación es la del ensamble (0,739 provisional); XGBoost solo, 0,744, es el mejor modelo individual. Cualquier ajuste más guiado por test sería sobreajustar al test. La cifra final llega con la combinación de las tres semillas.
- **10-12 11:06, ConvLSTM de ignición v3, semilla 1.** Paró en la época 9: cinco épocas sin mejorar desde la 4, que se queda como elegida. Validación: AUPRC 0,712 (umbral 0,404). **Test: AUPRC 0,711, AUROC 0,808, F1 0,648.** La semilla 42 dio 0,710 en test, así que las dos coinciden. La semilla 2 empezó a las 11:06 y debería acabar hacia las 21:00–23:00. Después viene la combinación final.
- **10-12 23:13, la ConvLSTM s2 se cayó por sobrecarga del ordenador** («Shared memory manager connection has timed out»; carga 150–240 por otras sesiones de Claude Code en Antigravity), no por el disco. Iba por la época 7 (mejor val 0,705 en la 5). **Erick decide quedarse con 2 semillas** (s42 y s1, que en test coinciden: 0,710 y 0,711). En la memoria: la ConvLSTM de ignición se promedia sobre 2 semillas, la tercera cayó por un fallo de la máquina.
- **10-12 23:39, combinación XGBoost + redes, FINAL** (`outputs/ensamble_ignicion_v3.json`; ConvLSTM = media de s42 y s1, LSTM = media de 3, CNN 1 semilla). La s1 reproduce su AUPRC publicado en val y test.

    | Candidato | AUPRC val | AUPRC test | AUROC test |
    |---|---|---|---|
    | xgb (ajustado) | 0,719 | 0,7445 | 0,830 |
    | convlstm (2 semillas) | 0,727 | 0,7185 | 0,809 |
    | xgb + convlstm | 0,740 | 0,7465 | 0,831 |
    | **xgb + convlstm + cnn (elegido)** | **0,744** | **0,7416** | 0,827 |
    | xgb + convlstm + cnn + lstm | 0,732 | 0,7419 | 0,826 |

    **Cifra para la memoria: 0,742 de AUPRC en test** (AUROC 0,827, F1 0,657 con umbral 0,418 elegido en validación, precisión 0,647, exhaustividad 0,668). No llega a 0,75. Se reporta el elegido aunque xgb+convlstm saque 0,7465 en test. Promediar dos semillas sube la ConvLSTM sola de 0,710 a 0,719. Las diferencias entre candidatos (≤ 0,007) son del orden del ruido: se comprueba con el remuestreo pareado por días.
- **14-12, remuestreo pareado por bloques en test** (`scripts/exploracion/remuestreo_pareado.py`, `outputs/remuestreo_pareado.json`). La regla se fijó antes de correrlo:
  - Bloques: el día del parche en ignición, con la semana como prueba de sensibilidad; el incendio en propagación.
  - B = 2000 remuestreos, IC 95 % por percentiles.
  - p bilateral con la distribución centrada y corrección de Holm por tarea y métrica.
  - Todos los modelos reproducen exactamente su AUPRC publicado. Las líneas base se reajustaron sobre los mismos datos.
  - En ignición la fecha de cada parche sale del registro de generación (mes) y del `time_index` (día). Hay 695 días con parches entre el 2023-01-01 y el 2024-12-30.

  **Ignición**, AUPRC [IC 95 % por día]:

  | Modelo | AUPRC [IC 95 %] |
  |---|---|
  | XGBoost parche ajustado | 0,745 [0,688, 0,792] |
  | Ensamble elegido | 0,742 [0,683, 0,792] |
  | ConvLSTM (2 semillas) | 0,719 [0,657, 0,773] |
  | CNN | 0,710 [0,646, 0,765] |
  | LSTM (3 semillas) | 0,697 [0,635, 0,754] |
  | XGBoost temporal | 0,695 [0,635, 0,750] |
  | Random forest | 0,692 [0,634, 0,745] |
  | XGBoost central | 0,690 [0,628, 0,745] |
  | Logística | 0,564 [0,503, 0,619] |
  | FWI | 0,368 [0,331, 0,410] |

  Diferencias (Holm):

  | Comparación | Diferencia [IC 95 %] | p Holm | ¿Significativa? |
  |---|---|---|---|
  | Ensamble − XGBoost | −0,003 [−0,011, +0,005] | 0,88 | no |
  | XGBoost − ConvLSTM | +0,026 [+0,012, +0,040] | 0,004 | sí |
  | Ensamble − ConvLSTM | +0,023 | 0,004 | sí |
  | ConvLSTM − CNN | +0,009 | 0,33 | no |
  | ConvLSTM − LSTM | +0,021 | 0,016 | sí |
  | XGBoost parche − temporal | +0,049 | 0,004 | sí: los estadísticos del parche aportan |
  | XGBoost temporal − central | +0,005 | 0,88 | no: los días anteriores no aportan |

  Con bloques semanales (105) los IC se ensanchan, pero ninguna conclusión cambia. AUROC da lo mismo. Los IC de cada modelo son anchos (±0,05) porque el test son dos años, aunque las diferencias pareadas son estrechas.

  **Propagación**, AUPRC [IC 95 % por incendio], 327 incendios:

  | Modelo | AUPRC [IC 95 %] |
  |---|---|
  | ConvLSTM (4 semillas) | 0,346 [0,316, 0,386] |
  | CNN (3 semillas, la elegida en validación) | 0,319 [0,288, 0,357] |
  | LSTM (4 semillas) | 0,199 [0,169, 0,236] |
  | XGBoost rico | 0,193 [0,162, 0,234] |
  | Logística | 0,178 [0,149, 0,214] |
  | Dilatación | 0,107 [0,094, 0,123] |

  Diferencias (Holm):

  | Comparación | Diferencia [IC 95 %] | p Holm | ¿Significativa? |
  |---|---|---|---|
  | CNN − logística | +0,142 | 0,003 | sí |
  | CNN − XGBoost rico | +0,127 | 0,003 | sí |
  | ConvLSTM − XGBoost rico | +0,153 | 0,003 | sí |
  | ConvLSTM − CNN | +0,027 [−0,001, +0,057] | 0,078 | no |
  | ConvLSTM − LSTM | +0,147 | 0,003 | sí |
  | Logística − dilatación | +0,071 | 0,003 | sí |

  Lectura: en propagación las redes espaciales sí ganan a los modelos tabulares, y con claridad. En ignición, en cambio, gana XGBoost y combinar con las redes no aporta.
- **14-12, SHAP sobre los modelos finales.** Se miden con GradientExplainer sobre el logit y con TreeExplainer exacto para XGBoost. Cada análisis se repite con dos tandas de muestras de test (semillas 7 y 8).
  - **Propagación A3** (`outputs/shap_propagacion_a3_{convlstm,cnn}_s42_m{7,8}.json`; 60 incendios, fondo de 40 de train).
    - Estabilidad entre tandas: ρ = 0,97 (ConvLSTM) y 0,98 (CNN), con el mismo top 5.
    - Variables que más pesan: FWI, SWI_020, CLC agrícola, NDVI, t2m_max (ConvLSTM); SWI_020, FWI, CLC agrícola, LST, CLC bosque (CNN).
    - La ConvLSTM usa los tres días, con algo más de peso en el último. La CNN solo t0, por diseño.
    - La atribución se concentra junto al fuego de hoy, ×1,4 (ConvLSTM) y ×2,0 (CNN) en radio 0. `fire_state` se lleva solo ~1 %, porque el objetivo explicado es el logit MEDIO del parche: cuánto se propaga, no hacia dónde. Hay que declararlo.
    - Residuo relativo de aditividad: 0,18–0,25.
    - XGBoost rico (por ganancia, no SHAP) se apoya sobre todo en la geometría del frente (vecinos 7×7 0,24, distancia 0,14).
  - **Ignición v3** (`outputs/shap_ignicion_v3_m{7,8}.json`; 100 parches de test, fondo de 50 de train).
    - Estabilidad entre tandas: ρ = 0,99.
    - ConvLSTM: dominan variables estáticas de presencia humana y paisaje (densidad de población, distancia a carreteras y a cauces, pendiente, CLC matorral, NDVI, Natura 2000).
    - XGBoost parche: distancia a cauces, población, elevación, CLC agrícola y forestal, LST, pendiente, FWI.
    - Acuerdo entre los dos por canal: Spearman ρ = 0,45 (p = 0,005).
    - Encaja con que la gran mayoría de las igniciones en España son de origen humano. Hace falta cita.
    - Espacio: la ConvLSTM concentra la atribución en el centro (×54 en el píxel central, ×21 hasta radio 4; el 41 % de la atribución en el 2 % de las celdas), aunque un 38 % cae más allá del radio 12. Explica que el XGBoost con píxel central + estadísticos del parche la iguale.
    - El reparto por instante no se puede interpretar: los canales estáticos se repiten en los tres días.
    - **Residuo relativo de aditividad: 0,34–0,40, por encima de 0,3.** El orden es estable, pero el reparto fino no es fiable. Se repite con nsamples = 200 (`outputs/shap_ignicion_v3_m7_n200.json`).
    - **14-12, repetición con nsamples = 200** (tanda 7): residuo relativo 0,40 → **0,18**, ya por debajo de 0,3. El orden de canales no cambia (Spearman ρ = 0,998 con la corrida de 50; mismas 8 primeras, solo NDVI y Natura 2000 se intercambian). Acuerdo con XGBoost ρ = 0,43 (p = 0,008). Concentración espacial igual (41 % hasta radio 4). **Para la memoria se usa la de 200.**
  - **14-12, proporción REAL de ignición** (`scripts/exploracion/prevalencia_real_ignicion.py`, `outputs/prevalencia_real_ignicion.json`). Se cuenta el dominio entero del que se sortearon los negativos, con las mismas reglas que el generador (España, FWI ≥ 1, SWI_001 ≤ 80, RH_min ≤ 90, sin fuego a ≤ 2 celdas el día anterior). Comprobación superada: reproduce los positivos de test mes a mes y el total de val (5.576).
    - Proporción real: **test 1,3·10⁻⁵ (1 de cada 76.939 celdas-día candidatas)**; val 2,2·10⁻⁵. El conjunto tiene 1/3.
    - Los negativos se sortearon en proporción a los positivos de CADA mes. Se repesan mes a mes con w_m = N_m / n_neg_m, entre 10.009 (marzo de 2023) y 124.707 (junio de 2023).
    - A la proporción real: AUROC casi igual (ensamble 0,826). AUPRC ensamble 0,025 [0,008, 0,078], XGBoost 0,036 [0,013, 0,100], ConvLSTM 0,008 [0,0002, 0,061]. Es ×600–2.800 el azar, pero **muy ruidosa**: un negativo mal puntuado de un mes tranquilo pesa 10⁵. Las diferencias entre modelos no son significativas (p 0,13–0,25). Con el umbral de val, la precisión real es 4,7·10⁻⁵: unas 21.000 celdas-día marcadas por cada acierto.
    - **Métrica legible y estable, la captura.** El 1 % de celdas-día de más riesgo según el ensamble recoge el **27 % [21, 32] de las igniciones**; el 5 %, el 43 %; el 10 %, el 54 %; el 20 %, el 68 %. XGBoost y ConvLSTM, iguales dentro del IC. FWI solo: 1,6 %, 6 %, 14 % y 23 %, prácticamente el azar (AUROC real 0,53) dentro del dominio ya filtrado por FWI ≥ 1. Logística: 7 %, 20 %, 32 % y 48 %.
    - Corrección a priori con la proporción de val (sin mirar test): la probabilidad pasa de «0,9» a ~5·10⁻⁴ en el decil alto. Queda en el orden de magnitud correcto, aunque sobrestima ~1,5–2× porque 2023-24 tuvo menos igniciones por celda que 2021-22. La corrección por mes del calendario ajusta algo mejor los deciles bajos.
    - Para la memoria: dar AUPRC y F1 a 1:2 como métricas de ORDENACIÓN, declarar la proporción real y dar la captura. Para la web: niveles por percentil, o «× veces la media», nunca la probabilidad cruda.
  - **14-12, ¿usa la red de propagación la POSICIÓN del fuego?** Responde al ataque «solo predice cuánto, no dónde».
    - SHAP con objetivo «contraste» (logit medio a 0 < d ≤ 2 del fuego de hoy menos logit medio a d ≥ 4; `outputs/shap_propagacion_a3_{convlstm,cnn}_s42_m{7,8}_contraste.json`, nsamples 200):
      - La red pone ~19 logits (ConvLSTM) y ~15 (CNN) más junto al frente.
      - Mandan SWI_020, FWI, CLC y t2m_max. Estable: ρ m7–m8 = 0,98 / 0,97. Residuo 0,10–0,16.
      - `fire_state` solo se lleva el 1,5 % (ConvLSTM) y el 3,4 % (CNN).
    - **Prueba causal** (`scripts/exploracion/ablacion_fuego_propagacion.py`, `outputs/ablacion_fuego_propagacion.json`; 327 incendios de test, las 8 semillas). Reproduce la AUPRC publicada de cada semilla.
      - CNN s42/s1/s3 y ConvLSTM s2: sin `fire_state`, la AUPRC cae de ~0,30 a **~0,06**. Con el fuego desplazado 6 celdas en diagonal cae a ~0,04, y la predicción se mueve con el fuego. **Usan la posición del fuego.**
      - ConvLSTM s42/s1/s3: sin `fire_state`, 0,30 → 0,24 (−12 a −22 %); desplazarlo no mueve la predicción (seguimiento ≈ 0). Quitar también la LST no cambia nada.
      - Esas tres redes saben dónde está el fuego por el CENTRO DE LA VENTANA: las ventanas están centradas en las detecciones de hoy (centroide a 2,8 celdas del centro). Una línea base trivial, «cercanía al centro de la ventana», da AUPRC 0,147, más que la dilatación (0,107).
      - No es una fuga nueva: el centro sale de las detecciones de t0. La etiqueta es la huella final de EFFIS menos lo ya detectado; seleccionar incendios cuya huella cabe en la ventana es el diseño ya declarado. En la web también se centra la ventana en el punto elegido.
    - **Lecturas para la memoria:**
      - (1) Misma arquitectura y mismos datos, y las semillas aprenden mecanismos distintos con AUPRC parecida (subespecificación, D'Amour et al.). Hay que declararlo.
      - (2) La importancia de un canal por SHAP NO mide si la red lo necesita: la CNN depende causalmente de `fire_state` y SHAP le da el 3,4 %, porque el fondo también tiene el fuego en el centro. Para «dónde», la prueba es la ablación.
      - (3) Limitación: con incendios descentrados o varios focos en la ventana, 3 de las 4 ConvLSTM no siguen el fuego.
  - **14-12, SHAP por familias** (`scripts/exploracion/shap_por_familias.py`, `outputs/shap_por_familias.json`). Solo reagrupa los `por_canal` ya calculados.
    - **Corrige la lectura anterior**, «mandan las humanas y el paisaje, no la meteorología»: eso vale canal a canal, no en total.
    - Ignición ConvLSTM: estáticas 54 % / dinámicas 46 %.
      - Por familia: meteorología 25 % (15 canales, 1,7 % cada uno), presencia humana 22 % (4 canales, **5,4 % cada uno**, la más densa), cobertura 18 %, relieve e hidrografía 14 %.
    - Ignición XGBoost: estáticas 45 % / dinámicas 55 %; meteorología 39 %.
    - Propagación, las dos redes y los dos objetivos: relieve 37–41 % (13 canales, 9 de orientación), meteorología 29–31 %, cobertura 12–13 %, humedad del suelo 9–11 %, fuego de hoy 1–3 %.
    - Lectura honesta: en ignición, las variables humanas son las más influyentes una a una, pero estáticas y dinámicas pesan parecido en conjunto. El modelo aprende «sitios» Y «condiciones».
    - La suma por familia favorece a las familias con muchos canales, así que se dan las dos cifras.
  - **15-12, B6 con datos v3** (`scripts/exploracion/validacion_cruzada_temporal_v3.py`, `outputs/validacion_cruzada_temporal_v3.json`). Sustituye la corrida del 20-11, que es de antes de v3 y está en la rama `feat/metricas-ignicion`, sin fusionar. Sin disco: la fila i de la caché es el parche i, y su año sale del registro de generación. Comprobaciones superadas: los años casan con cada partición, y la logística, el RF y el XGBoost oficiales reproducen lo publicado (0,5639 / 0,6924 / 0,7437).
    - **Ventana creciente, pliegues de 2016 a 2022.** XGBoost parche 0,742 ± 0,046 [0,657, 0,785]; RF central 0,689 ± 0,045; logística 0,531 ± 0,028. **XGBoost gana en los 7 pliegues**, y el orden es el mismo que con la partición única. El año más difícil es 2022 (0,657).
    - **Partición oficial, por año (XGBoost):** 2021 0,757, 2022 0,657, 2023 0,797, 2024 0,665. La variación entre años (~0,14) es mayor que cualquier diferencia entre modelos: hay que decirlo al comparar.
    - **XGBoost por grupos de variables** (val / test):
      - todas 0,696 / 0,744;
      - solo estáticas 0,619 / 0,679;
      - solo dinámicas 0,622 / 0,689;
      - solo calendario 0,338 / 0,367 (= el azar, 1/3);
      - estáticas + calendario 0,653 / **0,731**;
      - dinámicas + calendario 0,616 / 0,695.
    - **Lectura:**
      - Estáticas y dinámicas solas dan casi lo mismo, así que el modelo aprende sitios Y condiciones.
      - El calendario solo no informa: el muestreo pone 2 negativos por positivo en CADA mes, así que la fecha no separa clases. El 0,74 NO es «en verano hay más riesgo»: es discriminar dentro del mismo mes.
      - Combinado con el sitio, el calendario suma mucho (0,679 → 0,731): el modelo aprende qué sitios arden en qué época (quemas agrícolas, por ejemplo).
      - La meteorología añade el último tramo (0,731 → 0,744).

- **21-12 — Entrega movida al 30-12. Desarrollo al día con v3 (commit c0afda1).**
    - **desarrollo.tex:**
      - etiqueta FIRMS v3, muestreo y tres fugas;
      - entrenamiento de ignición tal como está en el código: lotes de 16 para las tres, aumento centrado, 30 épocas con paciencia 5, coseno sin reinicios, sin precisión mixta ni OHEM, una sola cabeza y pooling centrado;
      - XGBoost ajustado en validación (rejilla de 24);
      - cifras de propagación desde macros;
      - las 4 notas REVISAR, resueltas.
    - **Hallazgos al revisar:**
      - el texto describía la red v2 (tres cabezas, reinicios del coseno, OHEM);
      - la vista rica de propagación tiene 124 variables, no 100;
      - dos frases no salían en el PDF porque estaban dentro de un comentario (la del viento y la de los modelos físicos).
    - **marco_teorico.tex:** `sct:calibracion_teoria` y la corrección a priori (saerens2002).
    - **Pendiente:**
      - 4 figuras de terceros sin atribución (neuronab, neuronf, CNN, CNN2): rehacerlas o citar su fuente;
      - B5, que espera al disco.
