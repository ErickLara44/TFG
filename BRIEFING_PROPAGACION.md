# Briefing para la sesión de propagación

Pega esto entero como primer mensaje en el chat nuevo.

---

Vas a trabajar en el modelo de **propagación** de IberFire, un TFG sobre
predicción de incendios en España. Hay **otra sesión de Claude Code trabajando en
paralelo** en el mismo repositorio, sobre el modelo de ignición. Lee esto entero
antes de tocar nada.

## Regla dura: no leas el datacubo

La otra sesión está generando parches y lee `IberFire.nc` (28 GB) del disco
externo sin parar. Cuando dos procesos leen ese fichero a la vez, **los dos se
paran**: ya pasó, la CPU se quedó al 0 % esperando al disco y el trabajo pasó de
1.700 parches/minuto a uno cada varios segundos.

Antes de ejecutar **cualquier cosa** que abra `IberFire.nc`, comprueba:

```bash
ps aux | grep "[p]recompute_data"
```

Si devuelve algo, **no lo ejecutes**. Avisa y espera. Análisis, `xr.open_dataset`,
entrenamientos, scripts de estadísticas: todo lo que toque ese fichero.

Sí puedes sin problema: leer código, escribir código, correr los tests
(`pytest`), y usar los parches `.pt` ya generados.

## Reglas de convivencia en el repositorio

- Rama actual: `fix/audit-corrections`. **No cambies de rama ni hagas rebase.**
- **No toques** estos ficheros, son de la otra sesión:
  `src/features.py`, `src/firms.py`, `src/data/data_ignition_improved.py`,
  `scripts/precompute_data.py`, `scripts/compute_ignition_stats.py`,
  `src/api/data_fetcher.py`, `tests/conftest.py`
- Tuyos: `src/data/data_prop_improved.py`, `scripts/*spread*`, `src/models/`
  (la parte de propagación), y tests nuevos que crees.
- Commits pequeños y frecuentes, en español, explicando **por qué** y no solo
  qué. Si necesitas tocar un fichero de la lista prohibida, para y pregunta.

## Contexto imprescindible

Lee, por este orden:

1. `RETOMAR.md` — estado del proyecto y decisiones tomadas
2. `.superpowers/sdd/2026-08-26-correccion-iberfire/progress.md` — el registro
   con el razonamiento de cada decisión (busca R27, V-06, y la sección de
   propagación)
3. `docs/superpowers/plans/2026-08-26-correccion-iberfire.md` — tarea 15 y 18

## Lo que hay que resolver en propagación

### 1. El signo del viento no llegó a los parches cacheados (bloqueante)

Se corrigió la convención de `wind_u` / `wind_v` en `src/data/preprocessing.py`,
pero `train_spread_v3.py` y `train_spread_v4.py` no leen el datacubo: leen
parches `.pt` ya cocinados **con el signo viejo**. Reentrenar sin resolver esto
es entrenar con el viento invertido.

Además, `wind_u` y `wind_v` **no existen** en `IberFire.nc` (tiene 261 variables
y no están), así que `SpreadDataset._read_variable_smart` siempre toma la rama
que los calcula al vuelo — que era la que tenía el signo mal.

Primero **averigua dónde están esos parches**: no están en
`/Volumes/Crucial X9 Pro For Mac/TFG/iberfire/data/processed/`, donde solo hay
directorios de ignición. Búscalos antes de planificar nada.

Decisión pendiente del usuario: rehornearlos o documentarlo como limitación.
Pregúntale, no lo decidas tú.

### 2. Línea base de persistencia (tarea 15) — dejó de ser opcional

Medido sobre el datacubo: **el 60 % de las celdas que arden ya ardían el día
anterior**, y en algunos años llega al 71 %. Como el modelo de propagación recibe
el fuego actual como canal de entrada (`include_fire_state=True`), **copiar la
entrada a la salida ya acierta más de la mitad**.

Sin esa línea base comparativa, las métricas de propagación no significan nada:
no distinguen "aprendió a propagar" de "aprendió a copiar". Implementa la
comparación antes que cualquier mejora del modelo.

### 3. La etiqueta de propagación es inestable, y hay que declararlo

Propagación se queda con `is_fire` del datacubo — el modelo de ignición ya no lo
usa, pero aquí no hay alternativa: hace falta el *perímetro* del incendio y las
anomalías térmicas de FIRMS solo dan puntos sueltos, sin frente ni interior.

Lo que hay que saber, medido:

- La persistencia salta de ~0 % (2009-2014) a 31-71 % (2015-2024): cambia la
  fuente en 2015.
- Normalizando por hectáreas quemadas de EFFIS, la misma celda quemada permanece
  marcada **2-3 días antes de 2015 y 8-9,5 días después de 2020**.
- Consecuencia: el modelo entrena con incendios que "duran" poco y se evalúa con
  incendios que "duran" mucho. La persistencia de su objetivo cambia entre train
  y test.

Esto refuerza el punto 2: la línea base es el único instrumento que separa la
señal del artefacto.

### 4. Redundancia exacta en las variables

`SPREAD_FEATURES` incluye `wind_speed_mean`, `wind_u` y `wind_v` a la vez, y
`wind_u² + wind_v² = wind_speed²`. Es redundancia exacta. Decisión pendiente del
usuario.

### 5. Tarea 18 — el Swin V2 no coincide con su documento

`docs/` describe una arquitectura y el código implementa otra. Hay que
reconciliarlos: o el código se ajusta al documento, o el documento se corrige.

## Cómo trabajar

Empieza **investigando y proponiendo**, no implementando. Concretamente:

1. Localiza los parches de propagación y comprueba si tienen el viento invertido
2. Mira cómo están `train_spread_v3.py` y `v4.py` y qué leen exactamente
3. Propón un plan para la línea base de persistencia
4. Presenta al usuario las decisiones pendientes con datos, no con opiniones

Mide antes de afirmar. En este proyecto hemos encontrado varios fallos que
parecían correctos leyendo el código y solo aparecieron al ejecutar y comparar
números.
