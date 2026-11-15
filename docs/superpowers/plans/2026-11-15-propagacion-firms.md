# Propagación con el estado en t0 tomado de FIRMS

Fecha: 2026-11-15. Es la tarea A2 de `docs/plan_entrega_20_diciembre.md`.

**Objetivo:** rehacer la tarea de propagación de forma que el estado del fuego en `t0` salga de detecciones reales de satélite (`is_fire_firms`) y no de `is_fire` del cubo. Después, reentrenar y evaluar ConvLSTM, CNN y LSTM con 4 semillas cada una, junto con las líneas base (incluido el RF).

## Por qué

El 15-11 se midió que `is_fire` del cubo son los polígonos **finales** de EFFIS rasterizados por el centro de celda (`scripts/exploracion/a1_*.py`):
- el 99,2 % de las casillas nuevas de la etiqueta actual caen en el borde «toca sin cubrir el centro» del polígono de su propio incendio;
- el 99,5 % del interior del polígono ya está en `is_fire` en `t0`.

La etiqueta actual mide rasterización, no propagación.

Con FIRMS (`scripts/exploracion/a2_viabilidad_estado_firms.py`):
- 2.014 incendios con detección en la huella en `t0` (train 1.224, val 462, test 328);
- 14.817 casillas nuevas;
- distancia al fuego detectado: 56 % a 1 celda, 16 % a 2, 16 % a 3–5 y 11 % a más de 5.

## Decisiones (no se reabren)

- **D1. Estado del fuego:** `fire_state[t] = is_fire_firms[t] > 0` para cada día del contexto (`t0−2`, `t0−1`, `t0`). Fuente: `/Volumes/Erick /fireeye/data/is_fire_firms.nc`, variable `is_fire_firms`, de 2012-01-20 a 2024-12-31. El resto de canales sigue saliendo de `IberFire.nc`.
- **D2. Eje temporal.** `effis_fire_events.parquet` indexa `t_idx` sobre el eje del cubo completo (6.241 pasos, desde 2007-12-01). FIRMS tiene otro eje (4.730 pasos). **El cubo no se recorta:** `src.firms.abrir_con_etiqueta` lo hace, y desplazaría todos los `t_idx`. Para FIRMS se convierte por **fecha**, `fecha = cubo.time[t]` → índice en FIRMS. Si algún día del contexto queda antes del primer día de FIRMS, la muestra se descarta y se cuenta con un motivo propio, `fuera_del_periodo_firms`. No se mezcla con `sin_deteccion`.
- **D3. Centrado:** igual que hoy, en el centroide de las detecciones **dentro de la huella** en `t0`, pero con FIRMS. Un incendio sin detección de FIRMS en su huella en `t0` se descarta como `sin_deteccion`.
- **D4. Qué ya ardió.** Con FIRMS, una celda detectada en `t0−1` y no en `t0` ya ardió: no es casilla nueva. Así que `ya_ardio = OR de fire_state sobre los días del contexto`, y:
  - `etiqueta = huella & ~ya_ardio`;
  - `mascara = ~ya_ardio & ~sin_dato`.

  El camino de EFFIS conserva exactamente su comportamiento actual (solo `t0`) y sus tests.
- **D5. Variables:** `SPREAD_FEATURES` de HEAD (29) más `fire_state`, y `--rasgos v2 --augmentacion espejo` al entrenar. El `espejo_v1`, erróneo a propósito, solo tenía sentido para reproducir el modelo entregado, y aquí no hay nada que reproducir. Las comparaciones v1 frente a v2 de octubre eran sobre la etiqueta artefacto y no se trasladan.
- **D6. Salidas nuevas, nada se pisa:**
  - parches en `IBERFIRE_PROCESSED_DIR/patches/spread_firms/{train,val,test}` con su `manifiesto.json` (campo `fuente_estado: "firms"`);
  - líneas base en `outputs/baselines_spread_firms.json`;
  - resultados en `outputs/resultados_spread_firms_{arq}_s{s}.json`;
  - checkpoints en `$M/spread_firms_{arq}_s{s}.pth`, con `M="/Volumes/Erick /fireeye/data/modelos_ablaciones"`.

  Los ficheros del camino EFFIS se quedan como están: son la evidencia de la segunda auditoría.
- **D7. Hiperparámetros:** los mismos que en octubre: `--hidden 32 64 --epocas 40 --paciencia 8`, con semillas 42, 1, 2 y 3. La selección se hace en validación, y el test se mira una vez por corrida.

## Reglas

- **Un solo entrenamiento a la vez** en el equipo. La generación de parches y las evaluaciones también cargan el disco externo: nunca dos cosas de disco a la vez.
- `models/` y las salidas existentes no se pisan.
- **Suite:** `.venv/bin/python -m pytest -q`. Hay 2 fallos previos en `tests/test_contrato_tta.py` (un arreglo de otra sesión sin integrar). No cuentan como regresión, pero cualquier otro fallo sí.
- Comentarios en español sin tildes, explicando el porqué. Se hace `git add` solo de los ficheros de la tarea. Mensajes de commit en español, que terminan en `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

---

### Task 1: El generador lee el estado de FIRMS

**Ficheros:** `src/data/spread_effis.py`, `scripts/prepare_spread_patches.py`, `tests/test_spread_effis.py`.

**Interfaces:**
- `construir_muestra(datacube, muestra, canales, stats, contexto=3, radio=16, umbral_relleno=0.10, leer_fuego=None, ya_ardio="hoy")`.
  - `leer_fuego(t0, contexto, y1, y2, x1, x2) -> np.ndarray bool (T, h, w)`. Con `None`, se comporta como hoy: `leer_ventana(datacube, "is_fire", ...) > 0`.
  - `ya_ardio ∈ {"hoy", "contexto"}`. Con `"hoy"` se usa `fuego[-1]` (lo actual); con `"contexto"`, `fuego.any(axis=0)` (D4). Cualquier otro valor lanza `ValueError`.
- `LectorFirms(ruta_nc, tiempos_cubo)` en `src/data/spread_effis.py` (o en `src/firms.py` si encaja mejor):
  - `.indice(t_cubo) -> int | None`: el índice en FIRMS de la fecha `tiempos_cubo[t_cubo]`, o `None` si queda fuera de su periodo.
  - `.mascara(t_cubo) -> np.ndarray bool (y, x)`.
  - `.ventana(t0, contexto, y1, y2, x1, x2) -> np.ndarray bool (T, h, w)`, la firma de `leer_fuego`. Si algún día cae fuera, lanza `ValueError`.
  - `.cubre(t0, contexto) -> bool`.
- `construir_indice(..., cubre=None)`. Si se pasa `cubre(t0)` y devuelve `False`, la muestra se descarta con el motivo `"fuera_del_periodo_firms"`, que aparece en `descartes` siempre (con 0 en el camino EFFIS).
- `prepare_spread_patches.py --estado {effis,firms}` (por defecto `effis`).
  - Con `firms`: `--salida` por defecto `patches/spread_firms`; `--firms` por defecto `config.PROCESSED_DIR / "is_fire_firms.nc"`.
  - Las máscaras de centrado se leen de FIRMS por bloques, igual que `mascaras_de_fuego`. Hay que parametrizar la variable y el dataset. FIRMS no está troceado, así que leer día a día también vale si es más simple. Debe ser correcto y no releer bloques de 781 días.
  - El manifiesto añade `fuente_estado`, y `descartes_del_indice` incluye `fuera_del_periodo_firms`.

**Tests (TDD, sobre datos sintéticos; sin disco):**
1. Un `LectorFirms` sobre un `.nc` sintético en `tmp_path`, con un eje que empieza más tarde que el del cubo. La fecha correcta da el índice correcto, y antes del inicio devuelve `None`.
2. `construir_muestra` con un `leer_fuego` sintético y `ya_ardio="contexto"`: una celda de la huella que ardía en `t0−1` y no en `t0` NO está en la etiqueta ni en la máscara. Con `"hoy"`, sí lo estaría (eso fija la diferencia).
3. `construir_indice` con `cubre` que devuelve `False` para un incendio: se descarta con `fuera_del_periodo_firms == 1`, y no cuenta como `sin_deteccion`.
4. **Regresión:** los tests existentes de `tests/test_spread_effis.py` siguen pasando sin cambios. El camino EFFIS es idéntico.
5. `ya_ardio` inválido lanza `ValueError`.

**No ejecutar la generación real:** lee el disco durante horas y la lanza el controlador.

**Commit:** `feat: el generador de propagacion puede tomar el estado en t0 de FIRMS`

### Task 2: Las rutas de propagación aceptan un conjunto con nombre

**Ficheros:** `scripts/evaluate_spread.py`, `scripts/baselines_spread.py`, `scripts/resumen_ablaciones.py`, y sus tests.

- **`evaluate_spread.py --baselines RUTA`**, por defecto `outputs/baselines_spread.json`. Hoy la ruta está fija en la línea ~143. `--datos` ya existe.
- **`baselines_spread.py`:** `--datos` y `--out` ya existen. Comprobar que nada más esté fijo al conjunto EFFIS: rutas, nombres o la lista `CANALES`. Si algo lo está, parametrizarlo.
- **`resumen_ablaciones.py --variante {effis,firms}`**, por defecto `effis`, con el comportamiento actual intacto. Con `firms`, en propagación:
  - lee `outputs/resultados_spread_firms_{arq}_s{s}.json` y `{modelos_dir}/spread_firms_{arq}_s{s}.pth` para las tres arquitecturas y las semillas 42, 1, 2 y 3;
  - no hay modelo entregado especial;
  - escribe `outputs/ablaciones_propagacion_firms.json`;
  - si se pide `--tarea ignicion` con `--variante firms`, falla con `SystemExit`.

**Tests:**
- `evaluate_spread` lee las líneas base de la ruta pasada (monkeypatch o JSON sintético).
- `resumir_propagacion` con `variante="firms"` sobre ficheros sintéticos da n = 4 por arquitectura, y nombra el fichero que falte.

**Commit:** `feat: evaluacion, lineas base y resumen de propagacion por conjunto`

### Task 3: [disco] Generar los parches FIRMS

Lo ejecuta el controlador, con el disco libre:

```
.venv/bin/python scripts/prepare_spread_patches.py --estado firms
```

**Comprobación:** el manifiesto debe cuadrar con la viabilidad, salvo los descartes por ventana:
- ~2.014 incendios utilizables (train ~1.224, val ~462, test ~328);
- 0 NaN residual.

Una diferencia mayor del 5 % se investiga antes de seguir.

### Task 4: [disco] Líneas base sobre FIRMS

```
.venv/bin/python scripts/baselines_spread.py --datos "<PROCESSED>/patches/spread_firms" --out outputs/baselines_spread_firms.json
```

Incluye `random_forest_rico` (`5fa47e6`). Primero se revisa el código de B4. Con el RF, el pico de memoria estimado es de 4–7 GB: no correr con nada más en marcha.

### Task 5: [disco] ConvLSTM, CNN y LSTM, 4 semillas cada una

Para cada `arq` en convlstm, cnn y lstm, y cada semilla `s` en 42, 1, 2 y 3:

```
.venv/bin/python scripts/train_spread.py --arquitectura $arq --rasgos v2 --augmentacion espejo \
  --hidden 32 64 --epocas 40 --paciencia 8 --semilla $s \
  --datos "<PROCESSED>/patches/spread_firms" \
  --salida "$M/spread_firms_${arq}_s$s.pth" --historial outputs/historial_spread_firms_${arq}_s$s.json
.venv/bin/python scripts/evaluate_spread.py --checkpoint "$M/spread_firms_${arq}_s$s.pth" \
  --datos "<PROCESSED>/patches/spread_firms" --baselines outputs/baselines_spread_firms.json \
  --out outputs/resultados_spread_firms_${arq}_s$s.json
```

Comprobar antes que `train_spread.py` acepta `--datos`; si no, se añade en la Task 2.

### Task 6: Resumen

```
.venv/bin/python scripts/resumen_ablaciones.py --tarea propagacion --variante firms
```

Produce la tabla media ± σ, que va a la memoria en la semana 3.
