# El riesgo alrededor del punto — plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Al consultar un punto, la web pinta con el modelo las 121 celdas de 1 km de un cuadrado de 11 × 11 km alrededor y el panel lo resume; la cabecera pasa a llamarse PIRA.

**Architecture:** Una ruta nueva, `POST /predict/ignition/alrededor`, lee UNA ventana de 74 × 74 celdas con el mismo código que el parche de la consulta de celda (extraído a una función común), saca los 121 parches de 64 × 64 como vistas y los pasa al modelo en CPU fuera del bucle de eventos. La web la pide a la vez que la consulta de celda, pinta el cuadrado con la rejilla real cuando llega y resume reparto, máximo y media.

**Tech Stack:** FastAPI + PyTorch + xarray (`src/api`), pytest; Next.js 16 + React 19 + react-leaflet + proj4 (`src/web`), Vitest + Testing Library.

**Spec:** `docs/superpowers/specs/2026-12-03-riesgo-alrededor-design.md` (llega a esta rama con la fusión de la Tarea 0).

Todo se hace en el worktree `/Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire/.claude/worktrees/interfaz-prueba` (rama `feat/interfaz-prueba`). Python: `<raíz>/.venv/bin/python -m pytest` con `<raíz>` = `/Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire`. Web: `cd src/web && npm test`.

## Global Constraints

- Cuadrado de **11 × 11 celdas** (`RADIO = 5`), centrado en la celda consultada; ventana leída de **74 × 74** (64 + 10), filas `[cy-37, cy+37)`, columnas `[cx-37, cx+37)`.
- Una sola petición a Open-Meteo, la del punto consultado, difundida a toda la ventana.
- Se lee con `inference.contrato_del_modelo()`: nada de cifras del modelo actual en código ni tests (cortes, umbrales, probabilidades salen del checkpoint o de la respuesta).
- **CPU**, como la consulta de celda. La celda central se evalúa sola en un lote de 1; las otras 120 en lotes de 32.
- Celdas fuera de España (`is_spain` ≤ 0,5, o fuera del cubo): `probabilidad` y `nivel` a `null`, nunca a 0.
- La lectura y el modelo del cuadrado van fuera del bucle de eventos (`run_in_executor`).
- Textos exactos de la interfaz:
  - cargando: «Calculando el alrededor…»
  - título de sección: «Alrededor: N celdas de 1 km (11 × 11 km)»
  - fuera: «M celdas caen fuera de España y no se evalúan.» (singular: «1 celda cae fuera de España y no se evalúa.»)
  - fila de nivel: «Moderado, desde 0,325 · 94 celdas · 78 %» (el umbral sale de `escalones(cortes)`)
  - máximo: «La celda con más riesgo: 0,998, a 5 km al noreste.»; si es la consultada: «La celda con más riesgo es la consultada.»
  - media: «Media del cuadrado: 0,61.»
  - frase obligatoria: «La meteorología es la misma en todo el cuadrado (la del punto consultado): lo que cambia de una celda a otra es el terreno, la vegetación, la humedad del suelo, la temperatura de superficie y el FWI.»
  - rótulo del ratón: «0,831 · moderado, con el tiempo del punto consultado»
  - plegado: «Condiciones de la celda consultada (13 lecturas)» (13 = número de variables recibidas)
  - cabecera: «PIRA» y debajo «Predicción de Ignición y Riesgo de Avance»; `<title>` «PIRA».
- «IberFire» se queda donde nombra los datos («Datos del datacubo IberFire…», procedencias).
- No se toca el disco externo salvo en la Tarea 8, con consultas sueltas. No se instala nada en el `.venv`.
- No se tocan `docs/memoria/*` (los lleva otra sesión).

## Review Focus

1. **Dos clics seguidos o cambio de fecha con un cuadrado en cálculo:** el viejo no se pinta encima del nuevo, y el servidor deja de calcularlo. → test en la Tarea 7 y en la Tarea 2.
2. **Punto en la costa o en la frontera:** muchas celdas `null`; el reparto, la media y el máximo cuentan solo las evaluadas. → test en las Tareas 3 y 4.
3. **El disco se desconecta durante la lectura del cuadrado:** aviso como en la consulta de celda, y el resultado de la celda se queda en el panel. → test en las Tareas 3 y 7.
4. **Fecha de 2025-2026 (ruta en vivo):** el cuadrado sale de las estáticas locales y de `data/local/recorte` sin tocar el disco externo. → test en la Tarea 3.
5. **La consulta de celda da aviso (fuera de España, Open-Meteo caído):** no se pinta ningún cuadrado aunque llegue. → test en la Tarea 7.

---

### Tarea 0: Traer el spec a la rama

- [ ] **Paso 1:** `git merge --no-edit feat/ingesta-2025-2026` en el worktree. Esperado: fusión sin conflictos (los 7 commits no tocan `src/api` ni `src/web`), y `docs/superpowers/specs/2026-12-03-riesgo-alrededor-design.md` existe.
- [ ] **Paso 2:** `<raíz>/.venv/bin/python -m pytest -q tests/test_consulta.py tests/test_data_fetcher.py tests/test_parche_centrado_borde.py` y `cd src/web && npm test`. Esperado: todo pasa (anotar cualquier fallo previo antes de empezar).

### Tarea 1: Ventana normalizada común y bloque del cuadrado

**Files:**
- Modify: `src/api/data_fetcher.py` (`get_ignition_tensor`, ~líneas 778-910)
- Test: `tests/test_alrededor_bloque.py` (nuevo)

**Interfaces:**
- Produces:
  - `def ventana_normalizada(fuente, cy: int, cx: int, media: int, date: str, last_3: list[dict], T: int, relleno, clc: str, retardo_vegetacion: int) -> tuple[np.ndarray, dict, dict]` — devuelve `(raw, crudo_centro, bloques)`; `raw` tiene forma `(T, C, 2*media, 2*media)`, filas `[cy-media, cy+media)`, ya rellenado y normalizado. Es el cuerpo actual de `get_ignition_tensor` desde `half = 32` hasta la normalización, con `half` → `media`. Síncrona.
  - `get_ignition_tensor` la llama con `media=32` y no cambia de comportamiento.
  - `RADIO_ALREDEDOR = 5`
  - `async def get_ignition_bloque(lat: float, lon: float, date: str, fuente=None, radio: int = RADIO_ALREDEDOR, relleno=RELLENO_ACTUAL, clc: str = CLC_ACTUAL, retardo_vegetacion: int = RETARDO_VEGETACION) -> tuple[np.ndarray, dict]` — `situar`, una llamada a `fetch_climate_window(lat, lon, date, 3)`, y `ventana_normalizada(..., media=32 + radio, ...)` ejecutada con `run_in_executor`. Devuelve `(bloque, meta)` con `bloque` de forma `(T, C, 64+2r, 64+2r)` y `meta = {"centro": {"fil": cy, "col": cx}, "es_espanya": np.ndarray[bool] (2r+1, 2r+1), "ruta": fuente.ruta, "ultimo_dia": date}`. `es_espanya[i, j]` es la celda `(cy-r+i, cx-r+j)`; `False` fuera de la rejilla.
  - `def parche_de(bloque: np.ndarray, radio: int, dfil: int, dcol: int) -> np.ndarray` — vista `(T, C, 64, 64)` = `bloque[:, :, radio+dfil : radio+dfil+64, radio+dcol : radio+dcol+64]`.

- [ ] **Paso 1: tests que fallan**, con el cubo sintético (`tests/ayudas_api.py`: `preparar_fetcher`, celda (40, 40); el cubo es de 80 × 80, así que el bloque de 74 cabe):
  - `test_el_parche_central_del_bloque_es_el_de_get_ignition_tensor`: `np.array_equal(parche_de(bloque, 5, 0, 0), get_ignition_tensor(LAT, LON, ULTIMO_DIA)[0][0])`.
  - `test_un_parche_vecino_es_el_de_get_ignition_tensor_en_su_centro`, parametrizado en `(dfil, dcol)` ∈ `[(-5, -5), (2, -3), (5, 5)]`: el centro de la celda vecina en EPSG:3035 es `x = ds.x[col] + 500`, `y = ds.y[fil] - 500` (convención de borde), pasado a lat/lon con pyproj; su `get_ignition_tensor` es idéntico a `parche_de(bloque, 5, dfil, dcol)` (la meteo falsa de `preparar_fetcher` es la misma en todos los puntos).
  - `test_cerca_del_borde_el_centro_sigue_coincidiendo`: igual que el primero en la celda (10, 40), donde la ventana se sale del cubo.
  - `test_es_espanya_marca_las_celdas_fuera`: con `is_spain` a 0 en las columnas ≥ 43, `meta["es_espanya"][:, 8:]` es todo `False` y `[:, :8]` todo `True`.
  - `test_el_bloque_pide_una_sola_meteo`: un espía sobre `fetch_climate_window` cuenta 1 llamada.
- [ ] **Paso 2:** `pytest tests/test_alrededor_bloque.py -v` → FAIL (`get_ignition_bloque` no existe).
- [ ] **Paso 3:** extraer `ventana_normalizada` de `get_ignition_tensor` sin cambiar su resultado; escribir `get_ignition_bloque` y `parche_de`. `es_espanya` sale de `fuente.rejilla["is_spain"]` en la ventana 11 × 11, recortada al dominio y completada con `False`.
- [ ] **Paso 4:** `pytest tests/test_alrededor_bloque.py tests/test_data_fetcher.py tests/test_parche_centrado_borde.py tests/test_procedencia.py tests/test_consulta.py -q` → PASS (el test con sha256 del tensor de la ruta del cubo sigue verde: la extracción no cambia nada).
- [ ] **Paso 5:** commit `feat(api): ventana normalizada comun y bloque de 74 x 74 para el riesgo alrededor`.

### Tarea 2: El modelo sobre el cuadrado, en lotes y abandonable

**Files:**
- Modify: `src/api/inference.py`
- Create: `src/api/alrededor.py`
- Test: `tests/test_alrededor_calculo.py` (nuevo)

**Interfaces:**
- Consumes: `parche_de` y `RADIO_ALREDEDOR` (Tarea 1).
- Produces:
  - `inference.probabilidades_en_lote(parches: np.ndarray) -> np.ndarray` — `(N, T, C, 64, 64)` float32 → `(N,)` probabilidades, con el modelo servido, en su dispositivo, `torch.no_grad`.
  - `inference.nivel_servido(prob: float) -> str` — `nivel_de_riesgo(prob, _ignition_meta).lower()`; `predict_ignition` pasa a usarla.
  - `alrededor.LOTE = 32`
  - `class alrededor.Abandonado(Exception)`
  - `def alrededor.calcular(bloque: np.ndarray, es_espanya: np.ndarray, radio: int, sustituido: Callable[[], bool]) -> list[float | None]` — síncrona; lista de `(2r+1)²` en orden fila a fila desde `(-r, -r)`; `None` donde `es_espanya` es `False`; la central en su propio lote de 1 y antes que ninguna; el resto en lotes de `LOTE`; comprueba `sustituido()` antes de cada lote y lanza `Abandonado` si da `True`.

- [ ] **Paso 1: tests que fallan** (checkpoint sintético como el fixture `checkpoint` de `tests/test_consulta.py`; bloque aleatorio de forma `(3, N_IGNITION_CHANNELS, 74, 74)`):
  - `test_la_central_va_sola_y_coincide_con_predict_ignition`: con un espía sobre `probabilidades_en_lote`, la primera llamada recibe `N == 1`; el valor central es igual (`==`) a `predict_ignition(parche_de(bloque,5,0,0)[None], {})["probabilidad"]`.
  - `test_los_demas_van_en_lotes_de_32`: tamaños de llamada `[1, 32, 32, 32, 24]`.
  - `test_fuera_de_espanya_es_none_y_no_se_evalua`: con 3 celdas `False`, la lista tiene 3 `None` en esas posiciones y el modelo ve 118 parches en total.
  - `test_un_cuadrado_sustituido_se_abandona`: `sustituido` da `False` y luego `True` → `Abandonado` tras el primer lote.
- [ ] **Paso 2:** `pytest tests/test_alrededor_calculo.py -v` → FAIL.
- [ ] **Paso 3:** implementar. `predict_ignition` sigue con su lote de 1 (no cambia su cifra).
- [ ] **Paso 4:** `pytest tests/test_alrededor_calculo.py tests/test_consulta.py tests/test_inference_loading.py -q` → PASS.
- [ ] **Paso 5:** commit `feat(api): el modelo sobre las 121 celdas en lotes, con la central sola`.

### Tarea 3: La consulta del cuadrado y su ruta

**Files:**
- Modify: `src/api/consulta.py` (`_tensor_de`), `src/api/alrededor.py`, `src/api/main.py`
- Test: `tests/test_alrededor_consulta.py` (nuevo)

**Interfaces:**
- Consumes: `get_ignition_bloque` (Tarea 1), `calcular`, `probabilidades_en_lote`, `nivel_servido` (Tarea 2).
- Produces:
  - `consulta._tensor_de(fuente, lat, lon, ultimo, leer=None)` — `leer` por defecto `df.get_ignition_tensor`, resuelto al llamar (para que los tests lo puedan sustituir); misma traducción de fallos de lectura.
  - `async def alrededor.responder_alrededor(lat: float, lon: float, fecha: str, hoy: datetime.date | None = None) -> dict` — `validar`, `ventana_de`, `fuente_para`, `_tensor_de(..., leer=df.get_ignition_bloque)`, y `calcular` en `run_in_executor`; un contador de módulo `_vigente` decide `sustituido`. Respuesta:
    `{"lado": 11, "cortes": cortes_de(meta), "fecha_objetivo", "ultimo_dia_ventana", "ruta", "centro": {"fil", "col"}, "celdas": [{"fil", "col", "probabilidad": float|None, "nivel": str|None}, …121]}`; fallos previstos como `{"error": "..."}` igual que `responder_ignicion` (mismos textos: `SIN_METEO`, `LECTURA_FALLIDA`, el de fuera de España); `Abandonado` → `{"error": "Consulta sustituida por otra más reciente."}`.
  - `POST /predict/ignition/alrededor` en `main.py`, cuerpo `IgnitionRequest`, con la misma frontera de fallos imprevistos que `ignition` (`_registrar_imprevisto`, `FALLO_IMPREVISTO`) y una línea de registro con las celdas evaluadas.

- [ ] **Paso 1: tests que fallan** (fixtures `checkpoint`, `cubo` y `api` como en `tests/test_consulta.py`):
  - `test_la_respuesta_tiene_las_claves_y_121_celdas_en_orden`: claves exactas; `lado == 11`; `celdas[0]` es `(fil-5, col-5)`, `celdas[120]` es `(fil+5, col+5)`, `celdas[60]` es el centro.
  - `test_la_central_es_la_de_la_consulta_de_celda`: misma fecha y punto, `celdas[60]["probabilidad"] == responder_ignicion(...)["probabilidad"]` y mismo `nivel`; `cortes` iguales.
  - `test_la_costa_deja_celdas_sin_valor`: `is_spain` a 0 en una franja → esas celdas `None` y `nivel` `None`.
  - `test_fuera_de_espanya_el_mismo_aviso_que_la_celda` y `test_fuera_del_recuadro_es_un_aviso`.
  - `test_si_el_disco_falla_al_leer_el_aviso_es_el_de_la_celda`: `get_datacube` devuelve un cubo cuya lectura lanza `OSError` y `cubo_accesible` da `False` → `{"error": mensaje_sin_cubo()}`.
  - `test_una_fecha_en_vivo_sale_del_recorte_local`: fecha posterior al último día del cubo sintético, preparada como en `test_la_frontera_entre_rutas_es_el_ultimo_dia_del_cubo`; `ruta == "en vivo"` y 121 celdas, sin llamar a `get_datacube`.
  - `test_la_api_atiende_una_celda_mientras_calcula_un_cuadrado`: `probabilidades_en_lote` sustituida por una que hace `time.sleep(0.3)` por llamada; con `asyncio.gather` del cuadrado y de una consulta de celda lanzada 0,05 s después, la de celda termina primero.
  - `test_el_endpoint_devuelve_lo_que_devuelve_la_consulta`: con `TestClient`, como el de `test_consulta.py`.
- [ ] **Paso 2:** `pytest tests/test_alrededor_consulta.py -v` → FAIL.
- [ ] **Paso 3:** implementar.
- [ ] **Paso 4:** `pytest -q tests/` sin los marcados como del disco real → PASS (los dos de `tests/test_contrato_tta.py` que ya fallaban en la rama, si siguen fallando, se anotan y no se tocan).
- [ ] **Paso 5:** commit `feat(api): POST /predict/ignition/alrededor`.

### Tarea 4: Cliente, esquinas por índice y resumen del cuadrado (web)

**Files:**
- Modify: `src/web/lib/api.ts`, `src/web/lib/laea.ts`
- Create: `src/web/lib/alrededor.ts`
- Test: `src/web/lib/api.test.ts`, `src/web/lib/laea.test.ts`, `src/web/lib/alrededor.test.ts` (nuevo)

**Interfaces:**
- Produces:
  - `api.ts`: `interface CeldaAlrededor { fil: number; col: number; probabilidad: number | null; nivel: NombreNivel | null }`, `interface Alrededor { lado: number; cortes: Cortes; fecha_objetivo: string; ultimo_dia_ventana: string; ruta: Ruta; centro: { fil: number; col: number }; celdas: CeldaAlrededor[] }`, `function consultarAlrededor(lat: number, lon: number, fecha: string): Promise<Respuesta<Alrededor>>` (POST `/predict/ignition/alrededor`, mismo `pedir`, validador `esAlrededor`).
  - `laea.ts`: `bordesDeIndice(fil: number, col: number): [number, number][]` (anillo cerrado de 5 puntos, mismo orden que `bordesCelda`, que pasa a usarla); `centroDeIndice(fil: number, col: number): [number, number]` en `[lat, lon]`.
  - `alrededor.ts`: `rumbo(dfil: number, dcol: number): string` (ocho: norte, noreste, este, sureste, sur, suroeste, oeste, noroeste; `fil` crece hacia el sur); `intensidad(prob: number, nivel: NombreNivel, cortes: Cortes): number` (opacidad del relleno, de 0,35 al principio de la banda del nivel a 0,85 al final; la banda de «extremo» acaba en 1); `interface Resumen { evaluadas: number; fuera: number; reparto: Record<NombreNivel, number>; maxima: { probabilidad: number; distanciaKm: number; rumbo: string; esLaConsultada: boolean } | null; media: number | null }`; `resumir(a: Alrededor): Resumen` (solo celdas con valor; el máximo, el primero en orden fila a fila si hay empate; distancia `Math.round(Math.hypot(dfil, dcol))` desde `a.centro`).

- [ ] **Paso 1: tests que fallan:**
  - `laea.test.ts`: `bordesDeIndice(456, 361)` igual a `CELL_BOUNDS_API` (5 decimales); `centroDeIndice(456, 361)` cae en `indiceCelda` `{fil: 456, col: 361}`.
  - `alrededor.test.ts`: `rumbo(-3, 3) === "noreste"`, `rumbo(4, 0) === "sur"`, `rumbo(0, -2) === "oeste"`, `rumbo(2, -2) === "suroeste"`; `intensidad` en 0,35 en `cortes.moderado` y 0,85 justo bajo `cortes.alto` para «moderado»; `resumir` sobre 121 celdas hechas a mano con 3 `null`: `evaluadas 118`, `fuera 3`, reparto exacto, media de las 118, máximo con distancia y rumbo; caso en que el máximo es el centro → `esLaConsultada: true`.
  - `api.test.ts`: `consultarAlrededor` hace POST a `API_BASE + "/predict/ignition/alrededor"` con `{lat, lon, date}`; una respuesta sin `celdas` da `{ ok: false }`.
- [ ] **Paso 2:** `npm test -- lib` → FAIL.
- [ ] **Paso 3:** implementar.
- [ ] **Paso 4:** `npm test -- lib` → PASS.
- [ ] **Paso 5:** commit `feat(web): cliente del alrededor, esquinas por indice y resumen del cuadrado`.

### Tarea 5: La capa del cuadrado en el mapa

**Files:**
- Create: `src/web/components/CapaAlrededor.tsx`
- Modify: `src/web/components/MapaContainer.tsx`, `src/web/app/globals.css`
- Test: `src/web/components/MapaContainer.test.tsx`

**Interfaces:**
- Consumes: `Alrededor`, `bordesDeIndice`, `centroDeIndice`, `intensidad` (Tarea 4).
- Produces: `MapaProps` gana `alrededor: Alrededor | null` y `calculandoAlrededor: boolean`. `CapaAlrededor({ alrededor, onPunto })`.

- [ ] **Paso 1: tests que fallan** en `MapaContainer.test.tsx` (montar con un `Alrededor` de 121 celdas, 3 `null`):
  - 118 `path.alrededor-celda`, cada uno con la clase de su nivel (`alrededor-moderado`, …) y 1 `path.alrededor-borde`.
  - con `calculandoAlrededor` y sin `alrededor`: se ve «Calculando el alrededor…» (`role="status"`) y no hay `path.alrededor-celda`.
  - pinchar un `path.alrededor-celda` llama a `onPunto` con el centro de esa celda (`centroDeIndice`).
  - la celda consultada (`path.celda-trazo`) se dibuja después de las del cuadrado (queda encima).
  - con `alrededor`, una leyenda (`.leyenda-alrededor`) con los cuatro niveles y sus umbrales de `escalones(alrededor.cortes)` («Moderado, desde 0,325» con los cortes de la prueba); sin `alrededor`, no hay leyenda.
- [ ] **Paso 2:** `npm test -- MapaContainer` → FAIL.
- [ ] **Paso 3:** implementar. Un `Polygon` por celda con valor: `className` directa (nunca en `pathOptions`), `pathOptions={{ weight: 0.4, fillOpacity: intensidad(...) }}`, `Tooltip` sticky con el rótulo del ratón de Global Constraints (cifra con `numero(p, 3)`). El borde del cuadrado con las esquinas exteriores de `(c-5, c-5)` … `(c+5, c+5)`. Al llegar un `alrededor` nuevo, `fitBounds` al cuadrado si no se ve entero. En `globals.css`: `.alrededor-bajo { fill: var(--bajo); }` y las otras tres, trazo en tinta; sin `fill-opacity` en CSS.
- [ ] **Paso 4:** `npm test` → PASS.
- [ ] **Paso 5:** commit `feat(web): el cuadrado de 11 x 11 km pintado con la rejilla real`.

### Tarea 6: El panel: resumen del cuadrado, condiciones plegadas y PIRA

**Files:**
- Create: `src/web/components/ResumenAlrededor.tsx`, `src/web/components/ResumenAlrededor.test.tsx`
- Modify: `src/web/components/Collar.tsx`, `src/web/app/layout.tsx`, `src/web/README.md`, `src/web/components/Tablero.test.tsx` y cualquier test que fije «IberFire» como cabecera

**Interfaces:**
- Consumes: `Alrededor`, `resumir`, `escalones` (`lib/riesgo.ts`).
- Produces: `ResumenAlrededor({ alrededor, calculando, aviso })`. `CollarProps` gana `alrededor: Alrededor | null`, `calculandoAlrededor: boolean`, `avisoAlrededor: string | null`.

- [ ] **Paso 1: tests que fallan** (`ResumenAlrededor.test.tsx`, con el mismo `Alrededor` de la Tarea 5): aparecen exactamente los textos de Global Constraints para título, fuera (plural y singular), filas por nivel, máximo (con distancia y rumbo, y el caso «es la consultada»), media y la frase de la meteorología; con `calculando` sale «Calculando el alrededor…»; con `aviso` sale el aviso y nada más de la sección. En `Collar`: la cabecera dice «PIRA» y «Predicción de Ignición y Riesgo de Avance»; la hoja de condiciones va dentro de un `<details>` cerrado cuyo `<summary>` es «Condiciones de la celda consultada (13 lecturas)».
- [ ] **Paso 2:** `npm test` → FAIL.
- [ ] **Paso 3:** implementar. La sección va después de la frase de origen y del aviso de antigüedad, antes de la hoja plegada. `layout.tsx`: `title: "PIRA"` y la descripción con «PIRA» en vez de «IberFire». README: título y menciones del sistema a PIRA, una sección corta sobre el cuadrado y la ruta nueva; «IberFire» se queda donde nombra el datacubo.
- [ ] **Paso 4:** `npm test` → PASS.
- [ ] **Paso 5:** commit `feat(web): el panel resume el cuadrado y la web se llama PIRA`.

### Tarea 7: El tablero pide los dos y descarta lo viejo

**Files:**
- Modify: `src/web/components/Tablero.tsx`
- Test: `src/web/components/Tablero.test.tsx`

**Interfaces:**
- Consumes: `consultarAlrededor` (Tarea 4), props nuevas de `Collar` y `MapaContainer` (Tareas 5 y 6).

- [ ] **Paso 1: tests que fallan** (con `consultarIgnicion` y `consultarAlrededor` mockeadas con promesas controladas):
  - `test`: un clic llama a las dos antes de que ninguna responda.
  - con la celda resuelta y el cuadrado pendiente: el panel enseña la cifra y «Calculando el alrededor…».
  - dos clics seguidos, y el cuadrado del primero llega el último: no se pinta (no hay `path.alrededor-celda` del primero; se comprueba por la `fil` del centro o el número de celdas).
  - la celda da aviso y el cuadrado llega bien: no se pinta ningún cuadrado.
  - el cuadrado da aviso: la cifra de la celda sigue y el aviso sale en la sección.
  - cambiar la fecha con un punto lanza también un cuadrado nuevo.
- [ ] **Paso 2:** `npm test -- Tablero` → FAIL.
- [ ] **Paso 3:** implementar en `consultar`: lanzar las dos promesas a la vez; esperar la de celda y pintar como ahora; si no fue bien, apagar «calculando» y salir sin mirar el cuadrado; si fue bien, esperar la del cuadrado; en cada `await`, comparar con `consultaVigente` y salir si ya no es la vigente. Al empezar una consulta, `alrededor` a `null`.
- [ ] **Paso 4:** `npm test` y `npm run build` → PASS, sin errores de tipos.
- [ ] **Paso 5:** commit `feat(web): la celda y su alrededor se piden a la vez y lo viejo se descarta`.

### Tarea 8: Con datos reales: tiempos, color y servir

No hay código nuevo salvo lo que salga de aquí. Disco externo: consultas sueltas.

- [ ] **Paso 1:** arrancar la API desde el worktree con `IGNITION_MODEL_PATH=<raíz>/models/ignition_convlstm_v2.pth IBERFIRE_WEB_ORIGINS=http://localhost:3001,http://127.0.0.1:3001 <raíz>/.venv/bin/uvicorn src.api.main:app --host 127.0.0.1 --port 8000` (o el modelo que se sirva entonces, si Erick ha decidido otro) y la web con `npm run build && npx next start -p 3001`.
- [ ] **Paso 2:** con `curl`, medir el tiempo de `/predict/ignition/alrededor` en tres casos: un día de agosto del cubo en el interior (p. ej. 42,178, -6,0476 el 2024-08-10), un día de invierno del cubo, y un punto de costa en una fecha en vivo. Anotar tiempos, celdas evaluadas y reparto. Esperado: ≤ ~8 s en el cubo con el disco conectado.
- [ ] **Paso 3:** comprobar en el navegador que la celda central del cuadrado y la cifra del panel coinciden.
- [ ] **Paso 4: punto de control con Erick (color).** Capturas en modo producción de los tres casos con el color de partida (nivel + intensidad) y, al lado, solo el color del nivel. Erick elige. Si elige el plano, `intensidad` devuelve una constante (0,58) y se ajusta su test.
- [ ] **Paso 5:** actualizar la memoria del proyecto (`web_interfaz_prueba.md`) con la ruta nueva y el estado; avisar a iberfire-dc (si sigue abierta) de que hay capturas y una ruta nueva para `anexo_web.tex`.
- [ ] **Paso 6:** revisión final de la rama y commit de lo que quede.
