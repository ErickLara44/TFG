# Ignición — lo que queda pendiente

Estado a 23/09/2026. El pipeline de ignición está corregido y produce
resultados defendibles (`docs/resultados_v2.md`), pero la revisión final de
rama dejó hallazgos abiertos. Este documento existe para que no se pierdan al
cambiar el foco al modelo de propagación.

Informe completo del revisor:
`.superpowers/sdd/2026-09-22-modelo-y-protocolo-ignicion/revision-final-informe.md`
(761 líneas, 5 críticos · 6 graves · 10 medios · 15 minors).

**Aviso sobre ese informe:** no es infalible. En G3 su tasa estaba mal por un
factor de cuatro (afirmaba 6,25 %, lo medido es 25 %). Verificar antes de
actuar.

---

## Ya resuelto en esta sesión

| | |
|---|---|
| Clave de la API de FIRMS en `.env.bak` | historial reescrito, objetos purgados, `.gitignore` endurecido a `.env*` |
| Segundo entrenador (`deeplearning_fire_dual.py`) | eliminado; la spec ya lo mandaba y sólo se había hecho la mitad |
| La reponderación se declaraba «exacta» | corregida a cota superior/inferior, en `src/metrics.py` y `docs/resultados_v2.md` §4 |

---

## Bloqueado por el disco externo

### La línea base logística no convergió — PRIORIDAD MÁXIMA

```
ConvergenceWarning: lbfgs failed to converge after 2000 iteration(s)
```

`scripts/baselines_ignicion.py:177` ajusta `LogisticRegression(max_iter=2000,
class_weight="balanced")` **sin `StandardScaler`**, sobre variables en unidades
crudas que van de 0 a 1 en unos canales y a cientos en otros.

Su AUPRC de 0,6130 es por tanto una **cota inferior**, no su rendimiento. Y el
«+0,131 de AUPRC» que `docs/resultados_v2.md` §3 y el README presentan como *la
comparación que importa* podría encoger al reentrenarla bien.

**Es el hallazgo que más afecta a la memoria**, porque es exactamente el número
que sostiene la conclusión de que la estructura espacio-temporal aporta algo.

Arreglo: meter `StandardScaler` en el pipeline de la línea base y reejecutar.
Minutos de cómputo, pero lee los parches, así que necesita el volumen montado.

### Los 8 tests que no pueden ejecutarse sin el volumen

Con el disco desconectado la suite da 170 passed, 8 skipped. Los saltados:

- `test_offset_contra_datacubo.py:34` — necesita los 131.733 parches
- `test_spread_stats_coverage.py:31,40,52` — necesita `spread_stats.json`
- `test_train_serve_parity.py:241,269,307,354` — necesita el datacubo

Los cuatro últimos son los de paridad entrenamiento/servicio: no se pueden dar
por buenos a ojo.

### La corrida quedó en 6 épocas de 15

El disco se desconectó en la séptima. El modelo entregado es el de la época 1,
que fue el mejor AUPRC de las seis completadas. Queda sin responder si las
épocas 7-15, con el learning rate ya bajo por el coseno, lo habrían superado;
las épocas 5 y 6 repuntaban (0,7221 y 0,7227) tras el mínimo de la 4.

Repetirla exige un soporte fiable: el actual tiene el mapa de objetos de APFS
dañado y se desconectó **dos veces** el 23/09.

---

## No bloqueado: se puede cerrar sin disco

### La cabeza centrada no lee el píxel etiquetado durante el entrenamiento

Verificado ejecutando las 16 combinaciones de `augment_patch` con la forma real
`(3, 37, 64, 64)`:

| | |
|---|---|
| Combinaciones que dejan la etiqueta en (32,32) | **4 de 16 — el 25 %** |
| Combinaciones que la mueven | 12 de 16 |
| Desplazamiento | 1 celda de características = 2 km |

El parche es 64×64, **par**, así que no existe un píxel central único:
`torch.flip` manda el índice 32 al 31, y tras el `AvgPool2d(2,2)` eso es la
celda 15 en vez de la 16. `pool_centrado` lee siempre la 16.

Atenuante: el bloque `local` (radio 4) sí cubre la celda desplazada, así que se
pierde el «píxel exacto», no toda la señal.

Agravante: validación, test y API no aumentan, luego hay un desajuste
train/eval que la arquitectura anterior (pooling global, invariante a flip y
rotación) **no tenía**.

`offset_en_parche()` existe y está probado, pero **no lo llama nadie**: el
modelo no recibe `cy`/`cx`, así que no puede usarlo.

Opciones, por coste: (a) declararlo en `docs/resultados_v2.md` §6 con estos dos
números y matizar la frase «Ahora concatena el píxel exacto»; (b) desactivar
flip y rotación para ignición mientras la cabeza sea posicional; (c) pasar el
offset al `forward`. Las dos últimas exigen reentrenar.

### El guardia del soporte degradado tolera el 4 %, no el 1 %

`_sustituidos` cuenta **por worker** pero el umbral divide por el dataset
entero, así que con `num_workers=4` cada worker puede acumular el 1 % antes de
abortar. Y la docstring dice «se CUENTA y **se avisa**»: nadie lee ese conjunto
salvo un test, así que nunca se avisa.

Consecuencia concreta: **no se sabe exactamente sobre qué conjunto se entrenó**
el modelo que produjo `docs/resultados_v2.md`.

### Tests que no pueden fallar

Séptimo y octavo de la serie de esta sesión:

- `test_un_checkpoint_de_otro_numero_de_canales_falla_ruidosamente` salta por
  la guarda de `hidden_dims`, cuyo mensaje contiene la palabra «canales». Si se
  borra entera la comprobación de `n_channels`, el test sigue verde. El test
  viejo que sí la cubría lo eliminó este mismo diff.
- `test_lee_el_umbral_del_checkpoint` es un grep de una cadena.

### El resto del informe

3 críticos más, 6 graves y 10 medios. Los que conviene mirar primero:

- **G2** — el camino de test vuelve a elegir puntos de operación sobre test
- **G4** — el test de borde (contrato C5) no comprueba ninguna paridad
- **G6** — `celdas_desde_xy` no recorta al dominio y ningún llamante lo comprueba
- **M7** — `np.where(np.isnan(raw), 0.0, raw)` es `nan_to_num` renombrado, y
  esquiva la guarda que se puso precisamente para no tapar NaN
- **M8** — `torch.cuda.amp` entra en el repositorio con `src/models/prop.py`,
  contra la restricción global de sólo MPS

Y 13 de los 15 minors diferidos siguen presentes; el revisor recomienda
arreglar 8, menos de 40 líneas en total.

---

## Nota sobre el origen de tres hallazgos

La clave de la API, el segundo entrenador y el `torch.cuda.amp` de `prop.py`
entraron en control de versiones por el **mismo** arreglo: anclar `models/` y
`outputs/` en el `.gitignore` (commit original 97455d5, R5). Aquel arreglo
destapó 1.770 líneas de código de modelos que nunca habían estado versionadas,
y el escaneo que se hizo entonces buscó credenciales, `.env`, `.pth`, `.nc` y
`.csv` — pero no `.env.bak`, ni se preguntó qué código quedaba expuesto.

Lección para la auditoría de propagación: cuando un cambio de `.gitignore`
añade ficheros, revisar **lo que contienen**, no sólo su extensión.
