# Propagación: orientación completa y augmentación diédrica — resultados

Fecha: 2026-09-30 (ampliado el mismo día con las semillas y el aislamiento)
Spec: [`docs/superpowers/specs/2026-09-29-propagacion-aspecto-diedrico-design.md`](superpowers/specs/2026-09-29-propagacion-aspecto-diedrico-design.md)
Plan: [`docs/superpowers/plans/2026-09-29-propagacion-aspecto-diedrico.md`](superpowers/plans/2026-09-29-propagacion-aspecto-diedrico.md)

## Veredicto

**El criterio de éxito no se alcanza.** Era AUPRC de validación > 0,57068, la del
checkpoint servido. Ninguna de las dos variantes entrenadas se acerca.

| | rasgos | vistas de entrenamiento | semilla | épocas | **AUPRC val** |
|---|---|---|---|---|---|
| v1 (servido) | 23 | espejo x2, permutación **errónea** | 42 | 40 | **0,57068** |
| v1 | 23 | espejo x2, permutación **errónea** | 1 | 40 | 0,58571 |
| v1 | 23 | espejo x2, permutación **errónea** | 2 | 40 | 0,60173 |
| v1 | 23 | espejo x2, permutación **errónea** | 3 | 40 | 0,59510 |
| A | 23 | ninguna | 1 | 34 (parada temprana) | 0,55822 |
| B | 29 | ninguna | 1 | 40 | 0,51087 |
| v3 | 29 | espejo x2, permutación correcta | 42 | 40 | **0,44070** |
| v2 | 29 | diédrico x8, SWA 20-30 | 42 | 30 (parada temprana) | **0,43366** |

La configuración de la v1 sobre cuatro semillas: **media 0,58830, σ 0,01346**,
recorrido [0,57068, 0,60173]. El 0,57068 servido es **el menor de los cuatro**.
La v3 queda a **11,0 σ** de esa media y la v2 a **11,5 σ**: la degradación no es
ruido de semilla.

Test **no se ha medido**. El criterio se decide en validación, ninguna variante lo
pasa, y gastar la medición en un modelo que no se reporta produce un número que luego
invita a comparar variantes por test — la contaminación que cerró la auditoría del
2026-09-23.

El v1 sigue siendo el checkpoint servido. No se ha tocado.

Estos resultados están redactados en la memoria: `docs/memoria/resultados.tex`,
sección «Qué no mejora el modelo: ablación de la representación de la orientación».

## Lo que la ablación separa, y lo que no

La v3 corre en **condiciones idénticas a la v1**: 40 épocas, sin parada temprana (`--paciencia 40`),
mismo horario de LR con su cola de recocido completa, selección por argmax y dos vistas
por muestra. Las únicas diferencias son las dos que se querían medir.

Eso **descarta la augmentación por rotación como causa**: la v3 no rota nada y saca
0,44070, indistinguible del 0,43366 de la v2 que sí rota. La hipótesis de que rotar
rompiera el acoplamiento entre orientación y humedad —los canales `LST`, `NDVI`, `SWI` y
`FWI` no giran con el terreno— es coherente físicamente pero **no explica los datos**: sin
rotaciones el resultado es el mismo.

Descartado también, por medida directa:

- **Las estadísticas de normalización.** Los 20 canales compartidos entre el
  `spread_stats.json` viejo y el regenerado coinciden con una discrepancia relativa
  máxima de 9·10⁻⁶, que es ruido de `float32`.
- **Los parches.** Comparadas 40 muestras de train celda a celda: diferencia máxima 0 en
  los 23 canales compartidos, y 0 celdas distintas en etiqueta y máscara. Los parches v2
  son los v1 más seis canales, nada más.
- **El horario de entrenamiento.** La cola de recocido que la v2 se perdió al parar en la
  época 30 vale +0,0187 en la v1, y la ventana mal elegida del SWA costó otros 0,0164:
  0,035 de una diferencia de 0,137. La v3 ya corre las 40 épocas y no cambia el cuadro.

Las dos causas candidatas **se separaron** con las corridas A y B, que quitan el
espejo de las dos ramas:

| componente | comparación | efecto |
|---|---|---|
| los 6 canales de orientación añadidos | A → B (semilla 1, sin espejo) | **−0,04735** |
| el espejo de la v1 | A → v1 s1 (semilla 1, 23 rasgos) | **+0,02749** |
| el espejo "correcto" sobre 29 rasgos | B → v3 (semilla 1 → 42) | **−0,07017** |

El término dominante es el tercero, y es el contraintuitivo: **corregir el defecto del
espejo empeora el resultado**.

**Hipótesis que mejor se ajusta.** El espejo horizontal codifica una invariancia que el
problema no tiene: reflejar intercambia el este con el oeste, y en la Península eso es
falso —fachada atlántica frente a mediterránea, flujo dominante del oeste, ladera este
que se seca de mañana frente a ladera oeste que se seca de tarde sobre combustible ya
calentado—. Con sólo tres canales, todos en el arco sur, el modelo **no puede
representar** esa asimetría y el espejo es ruido que preserva la etiqueta, o sea un
regularizador: de ahí el +0,027. Con nueve canales sí puede, y el espejo pasa a
enseñarle algo falso. Es una hipótesis compatible con lo medido, no una conclusión
demostrada.

## Lo que sí se corrigió, y es un hallazgo sobre el modelo servido

**La convención del aspecto del datacubo no es la que el repositorio daba por supuesta.**
Medido contra el gradiente de `elevation_mean` sobre 1.092.960 celdas válidas, cuatro
hipótesis de discretización:

| hipótesis | acierto medio |
|---|---|
| sector centrado en i·45° (lo que suponían `preprocessing.py` y `train_spread.py`) | 0,287 |
| **intervalo `[i·45°, (i+1)·45°)`** | **0,672** |
| sector centrado en (i+1)·45° | 0,628 |
| intervalo `[(i−1)·45°, i·45°)` | 0,233 |

`aspect_{i+1}` es el **intervalo** `[i·45°, (i+1)·45°)`: `aspect_1` va del norte al
nordeste, con centro en 22,5°, y no es un sector centrado en el norte. El acierto es
consistente entre 0,59 y 0,73 en los ocho canales, contra un azar de 0,125.

Con intervalos, el espejo este–oeste manda el intervalo `i` al `7−i`. Luego:

```
lo que hace la v1  : aspect_4 <-> aspect_6, aspect_5 fijo
lo que toca hacer  : aspect_4 <-> aspect_5, y aspect_6 -> aspect_3
```

**La mitad espejada del entrenamiento del checkpoint que sirve la API lleva la orientación
mal permutada.** Es un defecto real del v1, medido, independiente de que este trabajo
haya mejorado el AUPRC o no. Y `aspect_3` no existía en sus 23 canales, así que con la
convención correcta el espejo de la v1 era inexpresable.

## Limitación de esta comparación

La barra de error **ya existe** (σ = 0,01346 sobre cuatro semillas) y el veredicto
resiste. Quedan tres limitaciones, y conviene declararlas:

1. **El −0,07017 cruza semillas**: el 0,51087 es de la semilla 1 y el 0,44070 de la 42.
   Con σ = 0,01346 frente a una diferencia de 0,070, el signo no está en duda, pero la
   magnitud arrastra el ruido de una semilla. Cerrarlo son ~12 min de corrida.
2. **La corrida A paró en la época 34** por parada temprana, mientras que la B completó
   las 40. A no recibió la cola de recocido entera, que en la v1 vale +0,0187, así que el
   −0,047 atribuido a los seis canales es si acaso una cota inferior.
3. **Test sigue sin medirse** para ninguna variante, por la razón del veredicto.

## Estado del código

Todo lo construido queda en la rama y con tests, aunque el resultado no adopte los
checkpoints:

- `src/data/aspecto.py`: la geometría de la orientación, con la convención **medida** y no
  supuesta. `tests/test_aspecto.py` la vuelve a medir contra el datacubo en cada corrida
  de la suite: si el cubo cambiara de convención, falla antes de que nada se entrene.
- `scripts/train_spread.py`: `--augmentacion {ninguna,espejo,diedrico}`, SWA con el
  recálculo obligatorio de `BatchNorm`, y la rejilla del umbral a 400 cuantiles.
- `src/models/spread_checkpoint.py`: la clave `tta`, obligatoria al guardar.
- `MuestrasSpread` rechaza un directorio de parches cuya lista de canales no sea la
  esperada, en vez de recortar en silencio.
- Los parches v2 (3.496 muestras, 30 canales) y `spread_stats.json` regenerado quedan en
  `IBERFIRE_PROCESSED_DIR`. El v1 intacto.

Suite: 459 pasan y 1 xfailed, con el datacubo montado (la puerta del aspecto lo necesita).

Los tres checkpoints quedan registrados por huella en
[`outputs/checkpoint_sha256_spread.json`](../outputs/checkpoint_sha256_spread.json), ya que
`models/` está en `.gitignore`.

**Defecto lateral encontrado al registrarlos:** el `sha256` que el checkpoint lleva dentro
**no coincide con el hash del fichero**. `guardar_checkpoint` calcula la huella sobre el
`.pth` ya escrito y después la mete dentro y vuelve a guardar, con lo que el contenido
cambia. La huella identifica los pesos de forma determinista, pero la nota de
`outputs/checkpoint_sha256.json` —«esta huella identifica el fichero exacto»— no es
verificable recalculándola. El registro nuevo apunta las dos.
