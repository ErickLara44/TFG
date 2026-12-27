# Capítulo de Conclusiones — diseño corto

Fecha: 22-12-2026. Entrega: 30-12-2026.

## Para qué

La memoria no tiene capítulo de Conclusiones. El tribunal compara lo que se prometió con lo que se hizo, así que el capítulo tiene que decir objetivo por objetivo si se cumplió, con la prueba. Lo que no se cumplió se declara; no se esconde.

## Decidido por Erick

- **Objetivos:** los 7 originales de `introduccion.tex` (21-12). No hay párrafo aparte sobre la propuesta registrada. Los títulos siguen literales; el 22-12, con permiso de Erick, se reescribieron las descripciones de los objetivos 3, 6 y 7 (commit bd401f1): el 7 ya no promete mapas de la Península.
- **Enfoque:** la tabla primero, capítulo corto (22-12).

## Enfoques considerados

1. **La tabla primero, unas 4–5 páginas (elegido).** El tribunal ve el cumplimiento de un vistazo y no se repite la Discusión.
2. Relato por temas, con la tabla al final. Repite la Discusión y esconde el cumplimiento.
3. Un apartado por objetivo. Largo y repetitivo, y los «en parte» se diluyen.

## Estructura

`docs/memoria/conclusiones.tex`, `\chapter{Conclusiones} \label{chp:conclusiones}`.

1. **Conclusiones principales:** cuatro párrafos cortos (borrador abajo).
2. **Cumplimiento de los objetivos:** la tabla de 7 filas. Columnas: objetivo, estado (cumplido / en parte / no), evidencia (sección y cifra), por qué.
3. **Limitaciones:** lista corta que remite a la sección de amenazas a la validez (`subsec:disc_amenazas`); no se repite el argumento.
4. **Trabajo futuro:** lista corta.

## Borrador de la tabla (lo que hay que revisar)

| # | Objetivo | Estado | Evidencia | Por qué |
|---|---|---|---|---|
| 1 | Pipeline unificado | **En parte** | Desarrollo: datacubo → parches → entrenamiento → evaluación para las dos tareas; cada conjunto y cada checkpoint declaran sus reglas. | La propagación llega a la evaluación, pero no al servicio: la web retiró ese punto de acceso porque el modelo antiguo perdía contra copiar el fuego del día, y los modelos v3 no se han integrado. |
| 2 | Técnicas supervisadas | **Cumplido** | RF, XGBoost, CNN, LSTM y ConvLSTM en las dos tareas, con los mismos datos y el mismo protocolo, y líneas base (FWI, logística, dilatación). Ignición: ensamble 0,742 frente a XGBoost 0,744. Propagación: ConvLSTM 0,346, 1,80 veces la mejor línea base tabular. | — |
| 3 | Optimizar el rendimiento | **Cumplido** | 5 defectos de fuga detectados y corregidos (v2 → v3); época, hiperparámetros y umbral elegidos en validación; diferencias pareadas con IC por remuestreo y corrección de Holm; AUPRC, AUROC, sensibilidad y especificidad; en ignición, además, a la proporción real (el 1 % de más riesgo captura el 27 %). | Matiz: medir bien bajó las cifras (de 0,90 a 0,74 en ignición) y las redes no superan a XGBoost en ignición. |
| 4 | Factores humanos y ambientales | **Cumplido** | Análisis de redundancia (Desarrollo). XGBoost por grupos: estáticas 0,679, dinámicas 0,689, todas 0,744. SHAP por familias: estáticas 54 % / dinámicas 46 %; la presencia humana es la familia que más pesa por canal. | — |
| 5 | Validación cruzada temporal | **Cumplido** | Partición estricta 2012–2020 / 2021–2022 / 2023–2024, más la validación progresiva 2016–2022 en los modelos tabulares: XGBoost 0,742 ± 0,046; gana en los 7 pliegues. | — |
| 6 | Interpretabilidad | **Cumplido** | SHAP de ignición (ConvLSTM y XGBoost; acuerdo parcial, ρ de Spearman 0,43) y de propagación. Ablación del estado del fuego: la CNN y una ConvLSTM usan la posición del fuego; las otras tres ConvLSTM, el centro de la ventana. | — |
| 7 | Visualización geoespacial | **Cumplido si la web se arregla; si no, en parte** | La web da, sobre el mapa, el nivel de riesgo para una celda y un día, con las condiciones de la celda y la procedencia de cada dato (anexo de la web). | Hoy (22-12, rama `feat/interfaz-prueba` sin fusionar): por defecto carga el checkpoint de septiembre (`ignition_convlstm_v2.pth`, anterior a corregir las fugas), no los de `models/negv3/`; `EscalaRiesgo.tsx` sigue titulando «Probabilidad de ignición» y muestra la cifra cruda; los niveles usan el umbral y los cuantiles de validación (1:3), no la proporción real. El color de las celdas ya es solo el nivel. Para 2025–2026 no hay satélite (lo declara la propia web). |

En el capítulo, todas las cifras salen de macros `\cif...` de `generado/cifras.tex`.

## Borrador de las conclusiones principales

1. **El protocolo pesa más que la arquitectura.** Corregir las fugas bajó a los árboles entre 0,15 y 0,18 y a las redes entre 0,02 y 0,03, y le dio la vuelta a la comparación entre ellos.
2. **Ignición.** Con datos limpios, XGBoost sobre el parche iguala a las redes y al ensamble. A la proporción real, el 1 % de celdas-día de más riesgo concentra el 27 % de las igniciones: sirve para priorizar, no para detectar.
3. **Propagación.** La estructura espacial sí aporta: la ConvLSTM consigue 1,80 veces la AUPRC de la mejor línea base tabular. Pero tres de sus cuatro semillas se guían por el centro de la ventana y no por el fuego (subespecificación).
4. **Interpretabilidad.** En conjunto, los sitios y las condiciones pesan parecido. Para saber si un modelo usa una variable no basta con SHAP: hace falta una ablación.

## Limitaciones y trabajo futuro (borrador)

**Limitaciones:**
- Ninguna salida es una probabilidad calibrada.
- La dirección, la velocidad y el tiempo de llegada del frente no se midieron (salvo que llegue B5).
- La prueba son solo dos años.
- El dominio está filtrado por FWI.
- Las ventanas de propagación están centradas en el fuego.

**Trabajo futuro:**
- Medir la dirección y la velocidad de avance con datos de progresión.
- Calibrar las salidas.
- Entrenar la propagación con ventanas descentradas, para obligar a la red a usar la posición del fuego.
- Integrar la propagación v3 en la web y completar los datos de satélite de 2025–2026.
- Adaptar el flujo a otros riesgos naturales.

## Restricciones

- Tercera persona, coma decimal, nada de notas REVISAR.
- Toda cifra va con macro; si falta una, se añade al generador.
- `\input{generado/cifras}` en la primera línea, como en desarrollo y resultados.
- Las tablas siguen el formato de las de `resultados.tex`.
- No se toca `introduccion.tex`. Que su lista de capítulos no cuadre (anuncia «Discusión y Conclusiones» como capítulo 5) es cosa de Erick.
- **B5:** si llega antes de escribir, entra en la conclusión 3 y sale de las limitaciones; si no, «no medido».

## Abierto

- **Objetivo 7:** ¿se arregla la web antes del 30 (cargar `models/negv3/`, quitar la cifra cruda titulada «probabilidad» y calcular los niveles a la proporción real), y entonces «cumplido», o se declara «en parte» con esos motivos? La web y su anexo no son de esta sesión ni de la de modelos.
- **Probabilidad o nivel:** resuelto el 22-12: la otra sesión cambió el objetivo 7 a «nivel de riesgo» y desarrollo aclara que la salida no es una probabilidad. Queda la web (fila 7).
