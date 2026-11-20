# La interfaz para probar el modelo de ignición — Plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Que cualquiera pueda pinchar un punto de España en el navegador, elegir un día hasta mañana, y ver la probabilidad de ignición que da el modelo y con qué datos la ha calculado, también para fechas posteriores al datacubo y sin el disco externo.

**Architecture:** El borde de la API pasa a un módulo propio (`src/api/consulta.py`) que desplaza la fecha un día (M6), elige la ruta y monta una respuesta con cortes y procedencia. El tensor se construye sobre una «fuente»: `FuenteCubo` (IberFire.nc, como siempre, byte a byte) o `FuenteEnVivo` (estáticas del repo, Open-Meteo y un recorte diario de satélite y FWI en el disco interno, cuyo ítem más antiguo es el último día del cubo). El frontend se reescribe sobre la base ya fusionada (Tasks 1-7 del plan del 21-09): collar a la izquierda, mapa oscuro a la derecha, escala y hoja dibujadas solo con lo que manda la API.

**Tech Stack:** FastAPI + httpx · xarray + netCDF4 · PyTorch (solo inferencia) · pytest · Next.js 16 (App Router) · React 19 · TypeScript 5 · Leaflet 1.9 + react-leaflet 5 · proj4 · Vitest + Testing Library. Ningún paquete nuevo, ni de Python ni de npm.

**Spec:** [docs/superpowers/specs/2026-11-20-interfaz-prueba-modelo-design.md](../specs/2026-11-20-interfaz-prueba-modelo-design.md). Sus decisiones U1-U7 y M1-M7 no se reabren. Reutiliza por referencia el plan anterior, [2026-09-21-rediseno-frontend.md](2026-09-21-rediseno-frontend.md), cuyas Tasks 1-7 están hechas y fusionadas.

**Cómo se ejecuta:** con subagentes, una tarea cada vez, cada uno con contexto nuevo y solo el texto de su tarea delante (más las secciones «Global Constraints» y «Contrato»). Cada tarea es autosuficiente: dice qué ficheros toca, con qué código y con qué tests. Los pasos marcados **[OPERATIVA — la ejecuta el controlador]** leen el disco externo o la red de verdad: el implementador los deja escritos y probados con datos sintéticos y **no los lanza**.

**De dónde sale el código de este plan:** todo el código de Python y de TypeScript de las tareas se escribió y se probó antes en una copia desechable del repo (20-11-2026): 207 tests de pytest (los de la API y los nuevos) y 65 de Vitest en verde, `tsc --noEmit` limpio. Si al aplicarlo un test no pasa, lo primero que hay que sospechar es de un paso saltado, no del código.

---

## Global Constraints

Obligan a TODAS las tareas. Los revisores de cada tarea reciben esta sección literal.

**Dónde y con qué**

- Se trabaja solo en `/Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire/.claude/worktrees/interfaz-prueba` (rama `feat/interfaz-prueba`). No se edita nada fuera: el árbol principal y el worktree `hibrido-xgb` son de otras sesiones.
- Python: `PY=/Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire/.venv/bin/python`. El worktree no tiene `.venv`. **No se instala nada** en ese entorno (lo comparte otro worktree): ni `pip install`, ni paquetes nuevos de npm. Si un paso parece necesitar un paquete, el paso está mal leído.
- Todos los comandos de Python se lanzan desde la raíz del worktree; los de la web, desde `src/web` (ya tiene `node_modules`).
- zsh en macOS: no existe `timeout`; un glob sin comillas que no casa da error (`'*.tsx'`, con comillas).

**Tests**

- Sin red y sin disco externo. Se usa el cubo sintético de `tests/conftest.py` (`synthetic_datacube`: 40 días, 2020-06-01 a 2020-07-10, 80 × 80 celdas, semilla 42) y dobles. Los ayudantes compartidos de la API viven en `tests/ayudas_api.py` (los crea la Task 1).
- **La suite entera se lanza siempre con `-m "not datacube"`.** El `.env` del árbol principal apunta al cubo real de 30 GB, y los tests marcados `datacube` lo leerían. Ninguna tarea añade tests con esa marca.
- Línea de partida, medida el 20-11-2026: `$PY -m pytest tests/test_api_ignicion.py tests/test_data_fetcher.py tests/test_grid.py tests/test_inference_loading.py tests/test_higiene_fetcher.py tests/test_api_propagacion_retirada.py -q` da **44 passed**; `npm test` en `src/web` da **36 passed**. La suite completa trae **2 fallos previos** que no son de este plan: `tests/test_contrato_tta.py::test_pedir_tta_a_un_checkpoint_que_no_lo_declara_falla` y `::test_el_valor_pedido_tiene_que_coincidir_con_el_declarado`. No se arreglan aquí; no puede aparecer ninguno más.

**Disco externo y datos**

- Nada masivo ni en bucle contra `IberFire.nc`. Lo único que lee el disco externo son los pasos **[OPERATIVA]**, y los ejecuta el controlador.
- Nada se escribe en el disco externo. Lo que la API necesita sin él vive en `local_dir()` (`data/local`, en `.gitignore`), y el recorte de satélite tiene un tope de **2 GB**.
- Toda escritura de datos es atómica: a un temporal y `replace`. Un corte a mitad no puede dejar un fichero truncado donde otro código mira.
- No se tocan: `outputs/xgb_offset_ignicion.*`, `src/train.py`, `src/data/data_ignition_improved.py`, ningún `.tex`. En `docs/plan_entrega_20_diciembre.md` solo se añaden líneas al final del Registro (Task 27).

**Reglas del proyecto que este código tiene que cumplir**

- **La celda, siempre con `src.grid.celda_desde_xy` / `celdas_desde_xy`** (convención de BORDE: `ds.x[col]` es el borde oeste y `ds.y[fil]` el norte). Nunca `.sel(method="nearest")` ni la coordenada más cercana. El guardia `tests/test_higiene_fetcher.py::test_usa_la_rejilla_unica` falla si en `src/api/data_fetcher.py` hay una línea con la palabra `argmin` y `ds.x` o `ds.y`, **también en un comentario**.
- **Ningún valor por defecto verosímil.** Un dato que falta es un error con mensaje o un `null`, nunca un número inventado. En `data_fetcher.py` no puede haber ninguna llamada `np.nan_to_num(` (otro guardia).
- **Qué día es «la fecha» (M6).** La fecha de la petición es el día PARA EL QUE se predice; la ventana de entrada (3 días) acaba la víspera. El desplazamiento se hace en `src/api/consulta.py` y solo ahí: `get_ignition_tensor(lat, lon, date)` sigue recibiendo el ÚLTIMO DÍA DE LA VENTANA.
- **Los errores de la API viajan como `{"error": "..."}` con HTTP 200.** El frontend solo habla con la API a través de `src/web/lib/api.ts`.
- Solo ignición (M1): no se construye `Avance.tsx` ni `lib/contorno.ts`, y `/predict/spread` no se toca.

**Valores exactos**

| Qué | Valor |
|---|---|
| Primera fecha consultable | `2008-01-02` |
| Última fecha consultable | mañana (`date.today() + 1`) |
| Último día del cubo | `2024-12-31`, leído del atributo `end_date` de `data/datacube_static.nc` |
| Recuadro válido | lat 35.0 a 44.0, lon −10.0 a 5.0 |
| Cortes del checkpoint servido | moderado `0.3247738182544708`, alto `0.9238260984420776`, extremo `0.9894728064537048` |
| Niveles | `bajo`, `moderado`, `alto`, `extremo` (en minúscula) |
| Rutas | `"cubo"` y `"en vivo"` |
| Fuentes de una lectura | `Open-Meteo · archivo`, `Open-Meteo · pronóstico`, `IberFire`, `CLMS`, `CEMS`, `CEMS · intermedio` |
| Antigüedad que se resalta | más de `10` días |
| Tensor | `(1, 3, 37, 64, 64)` float32; 35 variables, 37 canales |
| Rejilla | `ORIGEN_X = 2674734.3466`, `ORIGEN_Y = 2492195.9911`, `RES = 1000`; 920 × 1188 celdas |

**Interfaz** (del diseño del 21-09, que sigue vigente)

- Paleta: `--monte-hondo #0e2315` · `--monte #16341f` · `--monte-alto #1e4429` · `--linea #2f5c3c` · `--hueso #e5ece2` · `--apagado #93ad96` · `--tenue #6b8570` · `--bajo #6f9c78` · `--moderado #d2b34c` · `--alto #d4823a` · `--extremo #c2412c`.
- **Regla de color:** el color pertenece a la salida del modelo. Lo observado (focos, incendios registrados, antigüedad de un dato) se dibuja sin croma, en `--hueso`.
- Tipografía `Archivo` variable; rótulos de margen con `font-stretch: 75%` y en minúscula. Números siempre por `lib/formato.ts` (coma decimal, punto de millares); nunca `toFixed()` en un componente.
- Collar de 296 px, sin tarjetas, sin sombras, sin emoji, sin degradados. Sin consulta hecha, la mitad inferior del collar queda vacía.
- Leaflet pinta los trazos como atributos SVG, donde `var(--x)` no se resuelve: el color de una capa va por clase CSS (`className`), nunca por `pathOptions.color`.
- Teselas Esri World Dark Gray Canvas, con el orden `{z}/{y}/{x}`. La capa de FIRMS se rotula «anomalías térmicas 24 h», nunca «incendios activos».
- Todo el texto visible, los comentarios y los nombres nuevos, en español.

**Commits**

- Un commit por tarea, al final, solo con los ficheros de la tarea (`git add` de rutas concretas, nunca `-A`). Sin `git push`.
- El mensaje acaba con la línea `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`.

**Arranque** (lo usan las tareas con paso de navegador)

```bash
# API, desde la raíz del worktree. El checkpoint está en el árbol principal.
IGNITION_MODEL_PATH=/Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire/models/ignition_convlstm_v2.pth \
  /Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire/.venv/bin/uvicorn src.api.main:app --host 127.0.0.1 --port 8000

# Web
cd src/web && npm run dev      # http://localhost:3000
```

---

## Review Focus

Entradas y fallos que el diseño no nombra y que un usuario se va a encontrar. Cada uno tiene su test en la tarea dueña del código.

1. **Un clic que no es España** (el mar, Portugal, el Estrecho al sur de la rejilla). Se espera un aviso que lo diga, no una cifra de un modelo que nunca vio esa celda ni un 500 con «negative dimensions». → Task 1 (`situar`) y Task 3 (`en_espanya`).
2. **El disco externo se desconecta con la API en marcha.** Se espera el mismo aviso claro que si nunca hubiera estado, y que al reconectarlo la consulta siguiente funcione sin reiniciar. → Task 5.
3. **Open-Meteo contesta HTTP 200 con `null`** en un día de la ventana (es lo que hace cuando no tiene el dato). Se espera un aviso que nombre el día, no una predicción con 20 °C supuestos. → Task 4.
4. **La celda tiene un hueco de satélite** (nube, relleno de sensor). Se espera «sin dato» en la hoja y una respuesta que siga siendo JSON válido (`NaN` no lo es). → Tasks 1, 3 y 11.
5. **Un checkpoint sin cuantiles, o con cortes que no crecen.** Se espera un aviso, no una escala con una banda de ancho negativo. → Task 2.

Y uno de operación, no de usuario: **el portátil se va de la red a mitad del relleno.** No puede quedar un fichero truncado que se sirva como dato, ni volver a bajarse lo ya bajado. → Tasks 6, 23 y 24.

---

## Contrato de la respuesta de /predict/ignition

Backend (Task 3) y frontend (Task 9) se escriben contra esto. No se cambia en una tarea sin cambiarlo aquí.

**Petición:** `POST /predict/ignition` con `{"lat": 40.2534, "lon": -5.14, "date": "2026-11-20"}`. `date` es el día PARA EL QUE se predice.

**Respuesta buena** (HTTP 200). Ejemplo de la ruta en vivo, sin recorte de satélite todavía:

```json
{
  "probabilidad": 0.6712,
  "nivel": "moderado",
  "cortes": {
    "moderado": 0.3247738182544708,
    "alto": 0.9238260984420776,
    "extremo": 0.9894728064537048
  },
  "fecha_objetivo": "2026-11-20",
  "ultimo_dia_ventana": "2026-11-19",
  "ruta": "en vivo",
  "celda": {
    "fil": 456,
    "col": 361,
    "bordes": [[40.25229, -5.144188], [40.261137, -5.14632], [40.262935, -5.134788],
               [40.254087, -5.132658], [40.25229, -5.144188]]
  },
  "variables": [
    {"clave": "temperatura", "etiqueta": "temperatura", "valor": 11.8, "unidad": "°C",
     "decimales": 1, "grupo": "meteorología", "fuente": "Open-Meteo · archivo",
     "fecha_dato": "2026-11-19", "antiguedad_dias": 0, "respaldo": false},
    {"clave": "elevacion", "etiqueta": "elevación", "valor": 1240.0, "unidad": "m",
     "decimales": 0, "grupo": "terreno", "fuente": "IberFire",
     "fecha_dato": null, "antiguedad_dias": null, "respaldo": false},
    {"clave": "ndvi", "etiqueta": "NDVI", "valor": 0.41, "unidad": "",
     "decimales": 2, "grupo": "satélite e índices", "fuente": "IberFire",
     "fecha_dato": "2024-12-31", "antiguedad_dias": 688, "respaldo": true}
  ]
}
```

| Campo | Tipo | Qué es |
|---|---|---|
| `probabilidad` | número en [0, 1] | la salida del modelo |
| `nivel` | `"bajo"` \| `"moderado"` \| `"alto"` \| `"extremo"` | lo decide la API con los cortes; el frontend no lo recalcula |
| `cortes` | `{moderado, alto, extremo}` | dónde empieza cada nivel: `umbral`, `q90` y `q99` del checkpoint. Siempre `0 < moderado < alto < extremo < 1` |
| `fecha_objetivo` | ISO | el día para el que se predice: la fecha pedida |
| `ultimo_dia_ventana` | ISO | `fecha_objetivo − 1 día` (M6) |
| `ruta` | `"cubo"` \| `"en vivo"` | `"cubo"` si `ultimo_dia_ventana ≤ 2024-12-31` |
| `celda.fil`, `celda.col` | enteros | la celda de `src.grid.celda_desde_xy` |
| `celda.bordes` | 5 pares `[lat, lon]` | anillo cerrado, mismo orden que `bordesCelda` de `lib/laea.ts` |
| `variables` | lista de 13 | las lecturas de la hoja, en el orden en que se enseñan |

Cada elemento de `variables`:

| Campo | Tipo | Qué es |
|---|---|---|
| `clave` | texto | estable, para tests y `key`. En orden: `temperatura`, `humedad`, `viento`, `direccion`, `precipitacion`, `elevacion`, `bosque`, `fwi`, `ndvi`, `lai`, `swi_001`, `swi_020`, `lst` |
| `etiqueta` | texto | lo que se lee: `temperatura`, `humedad mín.`, `viento`, `dirección`, `precipitación`, `elevación`, `bosque`, `FWI`, `NDVI`, `LAI`, `SWI 1 d`, `SWI 20 d`, `LST` |
| `valor` | número \| `null` | ya en la unidad que se enseña (viento en km/h, bosque en %, LST en °C). `null` es un hueco: NaN en la celda, o un relleno de sensor fuera del rango físico |
| `unidad` | texto | `°C`, `%`, `km/h`, `°`, `mm`, `m`, `m²/m²` o vacío |
| `decimales` | entero | con cuántos se escribe |
| `grupo` | texto | `meteorología`, `terreno` o `satélite e índices` |
| `fuente` | texto | una de las fuentes de la tabla de valores exactos |
| `fecha_dato` | ISO \| `null` | de qué día es el dato usado. `null` en las estáticas |
| `antiguedad_dias` | entero \| `null` | `ultimo_dia_ventana − fecha_dato`. `null` en las estáticas |
| `respaldo` | booleano | `true` si el dato es el último día del cubo usado en la ruta en vivo porque no hay nada más nuevo (U2) |

Las cinco de meteorología y las dos de terreno llevan siempre `respaldo: false`. En la ruta del cubo, las seis de satélite e índices llevan `fuente: "IberFire"`, `fecha_dato` igual a `ultimo_dia_ventana` y `antiguedad_dias: 0`.

**Respuesta de aviso** (también HTTP 200): `{"error": "texto para el usuario"}`, y ninguna otra clave.

**Tipo TypeScript** (vive en `src/web/lib/api.ts`):

```ts
export type NombreNivel = "bajo" | "moderado" | "alto" | "extremo";
export type Ruta = "cubo" | "en vivo";

export interface Cortes {
    moderado: number;
    alto: number;
    extremo: number;
}

export interface Variable {
    clave: string;
    etiqueta: string;
    valor: number | null;
    unidad: string;
    decimales: number;
    grupo: string;
    fuente: string;
    fecha_dato: string | null;
    antiguedad_dias: number | null;
    respaldo: boolean;
}

export interface Celda {
    fil: number;
    col: number;
    bordes: [number, number][];
}

export interface Ignicion {
    probabilidad: number;
    nivel: NombreNivel;
    cortes: Cortes;
    fecha_objetivo: string;
    ultimo_dia_ventana: string;
    ruta: Ruta;
    celda: Celda;
    variables: Variable[];
}
```

---

## Decisiones del plan

Lo que el diseño deja al constructor, cerrado. Cada una con su porqué.

**Orden**

- **D1 · El contrato va antes que la ruta en vivo, y el almacén del recorte antes que ella.** Tasks 1-3 dejan la ruta del cubo con el contrato entero, que es contra lo que se escribe el frontend; la Task 6 (almacén) va antes de la 7 (ruta en vivo) porque el respaldo de U2 es un ítem de ese almacén y los tests de la ruta lo necesitan. La fase D solo añade al lector el relleno de huecos de pasada, que no hace falta hasta que haya ítems de CLMS.
- **D2 · Entre la Task 3 y la Task 13 la web vieja no funciona contra la API nueva.** Se acepta: U4 la descarta, y mantener las claves viejas de la respuesta sería código que hay que quitar después. En ese tramo lo que se puede enseñar es la API con `curl`.

**Backend**

- **D3 · M6 se aplica en el borde (`consulta.py`), no dentro de `get_ignition_tensor`.** Así «la ruta del cubo da el mismo tensor que antes» es cierto por construcción, y el test de paridad con el entrenamiento (`tests/test_train_serve_parity.py`, marcado `datacube`, no se puede ejecutar aquí) no hay que tocarlo.
- **D4 · El contrato va entero en español** y se retiran `probability`, `risk_level`, `umbral`, `features`, `cell_bounds`, `x_3035` e `y_3035` de la respuesta. Nadie más que esta web la consume; dos idiomas en un mismo JSON es una fuente de erratas.
- **D5 · La procedencia es una lista `variables` con el valor ya en la unidad que se lee.** La hoja no sabe qué variables hay: pinta lo que llega. Añadir una lectura no toca el frontend.
- **D6 · El FWI de la hoja es el que ve el modelo** (el de CEMS), no el que se calculaba con 7 días de Open-Meteo. Eran dos números distintos con el mismo nombre (M7).
- **D7 · Las lecturas salen de la celda del tensor.** Hoy salen de `.sel(method="nearest")`, que es la convención de CENTRO: en el punto de prueba se enseñaba la elevación de la celda (41, 40) y el modelo evaluaba la (40, 40). El guardia de rejilla no lo veía porque solo busca `argmin`.
- **D8 · El nivel lo dice la API y el frontend no lo recalcula;** de `cortes` solo saca el ancho de las bandas. Dos sitios decidiendo a qué nivel pertenece una probabilidad es el defecto que M4 quita.
- **D9 · Una celda fuera de `is_spain` devuelve un aviso.** Es la máscara con la que se muestreó el entrenamiento; fuera, la salida no significa nada.
- **D10 · Open-Meteo: primero el archivo; al pronóstico solo se le piden los días que el archivo no trae enteros, y solo si son de los últimos 92 días.** Medido el 20-11-2026 a las 18:30 sobre (40,0 N, 4,0 O): el archivo devolvió completos los 13 días pedidos, hasta el propio día 20 incluido; rechaza con HTTP 400 un `end_date` posterior a hoy; el pronóstico acepta `start_date` desde hoy − 93 días pero contesta HTTP 200 con `null` para agosto. Un día vale si trae los 7 campos diarios y al menos 6 horas de viento (el criterio de `FRACCION_MINIMA_DE_HORAS` de la ingesta). Lo que falte después es un error que nombra el día.
- **D11 · Se piden a Open-Meteo los 3 días de la ventana, no 7.** Los otros 4 solo servían para el FWI propio que D6 retira, y un hueco en ellos tumbaba la consulta sin motivo.
- **D12 · Las 14 estáticas NO se exportan: ya están en el repo.** `data/datacube_static.nc` (113 MB, versionado desde `c60c032`) trae las 14, más `is_spain` y `AutonomousCommunities`, con la rejilla y el `end_date` del cubo. La Task 8 comprueba una vez que coincide con `IberFire.nc`.
- **D13 · `local_dir()` es `data/local` dentro del repo** (en `.gitignore`), movible con `IBERFIRE_LOCAL_DIR`. Dentro: `ignition_stats.json`, `recorte/`, `crudos_fwi/` y `crudos_clms/`. Al fusionar la rama hay que mover ese directorio al árbol principal o fijar la variable (Task 27 lo deja escrito).
- **D14 · El recorte diario es un NetCDF por variable y fecha:** `data/local/recorte/<VARIABLE>/<AAAA-MM-DD>.nc`, con `NDVI`, `LAI`, `SWI_001`, `SWI_020`, `LST` y `FWI`. La fecha es la del dato (la decena en NDVI y LAI). Se guarda como int16 con escala, la diferencia con la celda de la izquierda, y deflate. Medido con campos sintéticos de la rejilla real, peores que los de verdad: SWI 0,50 MB, FWI 0,29, LST 1,22, NDVI 1,57; la ventana 2025-01-01 a 2026-09 suma 1,82 GB en el peor caso. Sin la diferencia un SWI ocupa 1,33 MB y no cabría.
- **D15 · El respaldo de U2 es un ítem más del almacén,** el del 2024-12-31 con `fuente: "IberFire"`. No hay un camino aparte para «no hay recorte»: es el mismo «último dato en o antes», que encuentra ese.
- **D16 · Las estadísticas de normalización: manda el fichero del entrenamiento mientras se pueda leer; si no, la copia local; y si están las dos y difieren, la API se para.** La copia existe para funcionar sin disco, y por eso mismo puede quedarse vieja en silencio.
- **D17 · Para arrancar sin el disco, `src/config.py` resuelve `PROCESSED_DIR` y `STATS_PATH` al usarlos** (`__getattr__` de módulo). Hoy `src/__init__.py` importa `config`, que llama a `processed_dir()` al importar, y con el disco desmontado no se puede importar nada de `src`.
- **D18 · El checkpoint se encuentra con `IGNITION_MODEL_PATH`.** Comprobado: `src/config.py` la lee y `src/api/inference.py` usa ese `MODEL_SAVE_PATH`. No se copia ni se versiona el binario.
- **D19 · `is_holiday` en la ruta en vivo se calcula con `src.ingesta.calendario.construir_is_holiday`,** la función con la que la ingesta reproduce el canal del cubo. En `src/features.py` es una variable dinámica que se lee del cubo, y después de 2024 no hay de dónde leerla.
- **D20 · En SWI y LST el lector tapa los huecos de pasada, celda a celda, con el dato válido más reciente de los 10 días anteriores** (Task 22). Un SWI_001 diario cubre el 46-73 % de las celdas; sin esto el hueco llegaría al modelo como 0, suelo seco. Es `rellenar_temporal` mirando solo hacia atrás. NDVI y LAI no se rellenan, como en el cubo.
- **D21 · LST se guarda por día y se reanuda por hora:** cada ítem horario se suma a un parcial que apunta su id. El último día del catálogo no se cierra, porque la fuente puede seguir publicándole horas. La media no exige un mínimo de horas: es lo que hace `proveer_mes`.
- **D22 · El FWI de CEMS se baja por meses con `fwi_ewds.proveer_mes`** y el crudo mensual se borra siempre. Si el EWDS no sirve un mes reciente con el producto consolidado, se repite ese mes con `--tipo intermediate_dataset` y sus ítems llevan `fuente: "CEMS · intermedio"`. Qué meses necesitan el intermedio solo se sabe pidiéndolos: lo mide el paso operativo de la Task 23.
- **D23 · La descarga de CLMS usa un token de usuario** (`grant_type=password`, cliente `cdse-public`). La lectura parcial por rangos de bytes no se intenta: sin credenciales no se puede medir, y bajar y recortar es el camino que se sabe que funciona.

**Frontend**

- **D24 · La fecha inicial es hoy.** Va por la ruta en vivo, que no necesita el disco. Como «hoy» no se puede prerenderizar, toda la interfaz se monta en el navegador: `app/page.tsx` carga `components/Tablero.tsx` con `ssr: false`, y el estado vive en `Tablero`.
- **D25 · La antigüedad se resalta a partir de 10 días,** la cadencia más lenta de las fuentes (la decena de NDVI y LAI). Se resalta con el color del texto principal y peso, sin croma.
- **D26 · La escala escribe los tres cortes debajo** («moderado desde 0,32 · alto desde 0,92 · extremo desde 0,99»). Con las bandas reales, «alto» y «extremo» miden 17 y 3 px y no les cabe ni el nombre.
- **D27 · `consultarAvance` y el tipo `Avance` se quedan en `lib/api.ts`.** Ya están y están probados; nada los usa. Quitarlos no es de este plan.
- **D28 · Una consulta se puede traer escrita en la dirección** (`/?lat=40.2534&lon=-5.14&fecha=2024-08-15`). El diseño no lo pide; hace que las capturas de la memoria se puedan repetir con la misma celda y el mismo día, también con un navegador sin cabeza.

**Capas**

- **D29 · Los incendios registrados van en `src/web/public/incendios_registrados.json`,** un fichero estático: la capa no necesita ni la API ni el disco. Medido: los 585 incendios de 2023-2024 del parquet cruzan con el GeoJSON por `id`; el GeoJSON está en EPSG:3035; con 50 m de tolerancia quedan 15.751 vértices y 0,41 MB (3,4 MB sin simplificar), con un error de área mediano del 2 %.
- **D30 · La celda que se consulta en un incendio es la quemada más cercana al centroide de las suyas, de entre las que son `is_spain`;** en empate, la de menor (fila, columna). Medido: cada incendio del parquet trae un solo día (`t_idx`), así que «las del primer día» son todas.
- **D31 · EFFIS reciente: se verifica antes de escribir una línea.** Medido el 20-11-2026: el WMS `https://maps.effis.emergency.copernicus.eu/effis` responde sin clave y anuncia `modis.ba.poly.2025` y `modis.ba.poly.season`, pero tres `GetMap` sobre el noroeste (donde estuvieron los grandes incendios de agosto de 2025) devolvieron un PNG vacío de 1.096 bytes, en EPSG:3857 y en EPSG:4326; y el WFS rechaza `application/json`. La Task 21 fija el criterio: si ninguna petición devuelve una imagen con contenido, la subcapa se retira y se declara.

---

## File Structure

### Se crean

| Fichero | Responsabilidad | Task |
|---|---|---|
| `src/api/consulta.py` | de la petición a la respuesta: validación, M6, ruta, contrato, avisos | 3 |
| `src/ingesta/recorte.py` | el almacén del recorte diario: escribir, listar, «último en o antes», leer | 6, 22 |
| `src/ingesta/recorte_clms.py` | la cadena de CLMS por ítem, sobre el almacén | 24 |
| `scripts/copia_local_api.py` | estadísticas y último día del cubo al disco interno; comprueba las estáticas | 8 |
| `scripts/exportar_incendios_registrados.py` | EFFIS 2023-2024 a un JSON ligero para la web | 15 |
| `scripts/export_fixed_sites.py` | la máscara de sitios fijos de FIRMS | 17 |
| `scripts/recorte_fwi.py` | el FWI de CEMS desde 2025-01, al recorte | 23 |
| `scripts/recorte_clms.py` | relleno y proceso diario de NDVI, LAI, SWI y LST | 25 |
| `src/api/firms_live.py` | proxy de FIRMS: descarga, filtrado, caché | 18 |
| `src/web/lib/procedencia.ts` | cómo se escribe la procedencia y cuándo se resalta | 11 |
| `src/web/lib/incendios.ts` | carga y rótulo de los incendios registrados | 16 |
| `src/web/components/Consulta.tsx` | fecha y coordenadas | 11 |
| `src/web/components/HojaCondiciones.tsx` | las lecturas con su procedencia | 11 |
| `src/web/components/Collar.tsx` | la columna izquierda | 12 |
| `src/web/components/Tablero.tsx` | el estado de la consulta; se monta solo en el navegador | 13 |
| `src/web/components/IncendiosRegistrados.tsx` | capa de perímetros de EFFIS, pinchable | 16 |
| `src/web/components/FocosActivos.tsx` | capa de anomalías térmicas | 19 |
| `src/web/components/MallaLAEA.tsx` | la rejilla EPSG:3035 | 20 |
| `src/web/components/EffisReciente.tsx` | área quemada reciente por WMS (si pasa la verificación) | 21 |
| `src/web/public/incendios_registrados.json` | los 585 incendios de 2023-2024 | 15 |
| `data/firms_sitios_fijos.json` | las 234 celdas de sitios fijos | 17 |
| `docs/memoria_ruta_en_vivo.md` | el texto para `desarrollo.tex`, fuera del `.tex` | 27 |
| `tests/ayudas_api.py` y 11 ficheros `tests/test_*.py` | ver cada tarea | — |

### Se modifican

| Fichero | Cambio | Task |
|---|---|---|
| `src/api/data_fetcher.py` | fuentes del tensor, procedencia, meteo sin relleno, arranque sin disco, ruta en vivo | 1, 3, 4, 5, 7, 22 |
| `src/api/inference.py` | `cortes_de`; la predicción lleva `probabilidad`, `nivel` y `cortes` | 2 |
| `src/api/main.py` | el endpoint de ignición delega en `consulta`; CORS; `GET /fires/active` | 3, 18 |
| `src/config.py` | `PROCESSED_DIR` y `STATS_PATH` perezosos | 5 |
| `src/paths.py` | `local_dir()` | 5 |
| `src/ingesta/fwi_ewds.py` | `dataset_type` como parámetro | 23 |
| `src/ingesta/cdse.py` | `token_cdse_usuario` | 24 |
| `src/firms.py` | `celdas_de_sitios_fijos` | 17 |
| `.gitignore` | `data/local/` | 5 |
| `src/web/lib/api.ts` | el contrato, `FECHA_MIN`, `fechaMaxima`, `fechaDeHoy`, `consultarFocos` | 9, 19 |
| `src/web/lib/riesgo.ts` | sin números: `bandas(cortes)` | 10 |
| `src/web/lib/formato.ts`, `lib/laea.ts` | `coordenadaDesde`; `pasoParaZoom` | 11, 20 |
| `src/web/components/EscalaRiesgo.tsx` | cortes y nivel de la respuesta | 10 |
| `src/web/components/MapaContainer.tsx` | renombrado desde `MapContainer.tsx` y reescrito; capas | 13, 16, 19, 20, 21 |
| `src/web/app/page.tsx`, `layout.tsx`, `globals.css` | reescrita; metadata; clases nuevas | 10-13, 16, 19, 21 |
| `src/web/package.json`, `README.md` | fuera `lucide-react` y `axios`; README propio | 26 |

### Se borran

| Fichero | Motivo | Task |
|---|---|---|
| `src/web/components/Sidebar.tsx` | lo sustituye el collar | 13 |
| `src/web/components/MapContainer.tsx` | pasa a `MapaContainer.tsx` | 13 |

---

## Qué se puede enseñar si la ejecución se corta

| Hecho hasta | Qué funciona |
|---|---|
| Task 3 | la API con el contrato nuevo y M6, por `curl`, para fechas del cubo |
| Task 8 (y su paso operativo) | la API responde a cualquier día hasta mañana, sin el disco externo |
| Task 13 | la web nueva entera: consulta, escala, hoja con procedencia, ruta |
| Task 14 | las dos capturas de la puerta de aspecto |
| Task 16 | probar el modelo sobre un incendio real de 2023-2024 con un clic |
| Tasks 17-21 | cada capa de contexto, por separado |
| Task 23 (y su paso operativo) | el FWI de la ruta en vivo deja de ser el del 31-12-2024 |
| Task 25 | el relleno de CLMS, listo para lanzarse el día que haya credenciales |

## Pasos operativos, de un vistazo

Los ejecuta el controlador, no el implementador.

| Task · Paso | Qué hace | Disco externo | Red | Credenciales |
|---|---|---|---|---|
| 4 · 9 | volver a medir el archivo de Open-Meteo | no | sí | no |
| 8 · 6 | la copia local (estadísticas y último día del cubo); comprueba las estáticas | **sí, libre** | no | no |
| 8 · 7 | probar la ruta en vivo sin disco | no | sí | no |
| 14 · 1-3 | arrancar, dos consultas reales, capturas | solo la del cubo | sí | no |
| 15 · 6 | exportar los incendios de 2023-2024 | **sí** (un parquet de 173 kB) | no | no |
| 17 · 6-7 | la máscara de sitios fijos | **sí, libre** | no | no |
| 18 · 6 | probar el proxy contra FIRMS | no | sí | `FIRMS_MAP_KEY` (está) |
| 21 · 1 | verificar el WMS de EFFIS | no | sí | no |
| 23 · 7 | bajar el FWI de CEMS | no | sí | `EWDS_API_*` (están) |
| 25 · 6 | listar lo pendiente de CLMS | no | sí | no |
| 25 · 7 | el relleno de CLMS | no | sí, horas | **`CDSE_USERNAME` / `CDSE_PASSWORD` (faltan)** |

---

## Fase A — Backend: lo que no se cae

## Task 1: Las fuentes del tensor y la procedencia de cada lectura

`get_ignition_tensor` deja de leer directamente del cubo y pasa a leer de una «fuente». Hoy solo hay una, `FuenteCubo`, y su código es el que ya había: un sha256 fija que el tensor no cambia ni un bit. De paso, la función empieza a devolver las 13 lecturas de la hoja con su procedencia, tomadas de la misma celda que entra al tensor.

Esta tarea solo AÑADE claves a los metadatos (`variables`, `celda`, `ruta`, `ultimo_dia`). Las viejas (`features`, `cell_bounds`) siguen hasta la Task 3, para que la API siga respondiendo igual mientras tanto.

**Files:**
- Modify: `src/api/data_fetcher.py`
- Create: `tests/ayudas_api.py`, `tests/test_procedencia.py`

**Interfaces:**
- Consumes: `src.grid.celda_desde_xy`; `REGISTRY`, `Kind`, `apply_transform` de `src.features`.
- Produces, en `src.api.data_fetcher`:
  - `@dataclass(frozen=True) class BloqueDinamico(valores: np.ndarray, fechas: list, fuentes: list)` — `(T, H, W)` crudo, y la fecha ISO y la fuente de cada frame.
  - `class FuenteCubo(ds, ultimo_dia: str)` con `ruta = "cubo"`, `.rejilla` (el Dataset) y `.dinamica(var, T, y_s, y_e, x_s, x_e) -> BloqueDinamico`. Lanza `ValueError("… fuera del datacubo …")` si `ultimo_dia` es posterior al cubo.
  - `situar(rejilla, lat, lon) -> (fil, col, x_3035, y_3035)`; `ValueError("… fuera de la rejilla …")` si no cae dentro.
  - `get_ignition_tensor(lat, lon, date, fuente=None) -> (tensor, meta)`, con `meta["variables"]` (lista de 13 dicts del Contrato), `meta["celda"] = {"fil", "col", "bordes"}`, `meta["ruta"]`, `meta["ultimo_dia"]`.
  - `FUENTE_CUBO = "IberFire"`.
- Produces, en `tests.ayudas_api`: `LAT`, `LON`, `FIL = 40`, `COL = 40`, `ULTIMO_DIA = "2020-06-15"`, `registros_de_clima(ultimo_dia, n=7, **cambios)`, `preparar_fetcher(monkeypatch, tmp_path, ds, registros=registros_de_clima)`.

- [ ] **Paso 1: Crear `tests/ayudas_api.py`**

```python
"""Dobles compartidos por los tests de la API: clima falso y fetcher sin disco ni red.

No es un conftest a proposito: son funciones que se importan por su nombre, asi
que un test dice de donde saca sus datos en vez de recibirlos por magia.
"""
import datetime
import json

from src import features as F
from src.api import data_fetcher as df

# Centro de la celda (fil 40, col 40) del cubo sintetico de tests/conftest.py:
# x = 3_040_500, y = 2_038_500 en EPSG:3035. Con media ventana de 32 celdas el
# parche de 64x64 cabe entero (filas y columnas 8..72), sin relleno.
LAT, LON = 40.2900811502625, -5.096254826536383
FIL, COL = 40, 40

# El cubo sintetico cubre 2020-06-01..2020-07-10. El 15 de junio es su indice 14.
ULTIMO_DIA = "2020-06-15"


def registros_de_clima(ultimo_dia: str, n: int = 7, **cambios) -> list[dict]:
    """`n` dias de meteo que terminan en `ultimo_dia`, todos iguales salvo `cambios`."""
    fin = datetime.date.fromisoformat(ultimo_dia)
    registros = []
    for i in range(n):
        dia = fin - datetime.timedelta(days=n - 1 - i)
        registro = {
            "date": dia.isoformat(),
            "t2m_mean": 18.0, "t2m_max": 24.0, "t2m_range": 9.0,
            "RH_min": 35.0, "RH_max": 70.0,
            "wind_speed_mean": 4.0, "wind_speed_max": 9.0,
            "wind_direction_mean": 45.0, "wind_direction_at_max_speed": 90.0,
            "surface_pressure_mean": 950.0, "total_precipitation_mean": 0.0,
        }
        registro.update(cambios)
        registros.append(registro)
    return registros


def preparar_fetcher(monkeypatch, tmp_path, ds, registros=registros_de_clima):
    """Deja `data_fetcher` leyendo `ds`, sin red y con estadisticas neutras.

    Con media 0 y desviacion 1 el tensor normalizado es el crudo, asi que un
    test puede comparar contra el valor del cubo sin deshacer nada.
    """
    stats = {nombre: {"mean": 0.0, "std": 1.0} for nombre in F.IGNITION_CHANNELS}
    ruta = tmp_path / "ignition_stats.json"
    ruta.write_text(json.dumps(stats))
    monkeypatch.setattr(df, "IGNITION_STATS_PATH", ruta)
    monkeypatch.setattr(df, "__ignition_stats_cache", None)
    monkeypatch.setattr(df, "get_datacube", lambda: ds)

    async def clima_falso(lat, lon, end_date, n_days=7):
        return registros(end_date, n_days)

    monkeypatch.setattr(df, "fetch_climate_window", clima_falso)
```

- [ ] **Paso 2: Escribir los tests, `tests/test_procedencia.py`**

```python
"""La hoja de condiciones dice de donde sale cada lectura, y la ruta del cubo no cambia.

Dos cosas que fija este fichero:

  1. Introducir las "fuentes" del tensor (`FuenteCubo`) es una refactorizacion:
     el tensor de la ruta del cubo tiene que ser el mismo, byte a byte.

  2. Las lecturas que ensenya la interfaz salian de `.sel(method="nearest")`,
     o sea de la coordenada mas cercana: media celda de desfase con el parche
     que evalua el modelo, el mismo defecto que `src/grid.py` existe para
     evitar. En el punto de prueba la elevacion ensenyada era la de la celda
     (41, 40) y el modelo evaluaba la (40, 40).
"""
import asyncio
import hashlib

import numpy as np
import pytest

from src.api import data_fetcher as df
from tests.ayudas_api import COL, FIL, LAT, LON, ULTIMO_DIA, preparar_fetcher

# sha256 del tensor (1, 3, 37, 64, 64) float32 que daba `get_ignition_tensor`
# ANTES de introducir las fuentes, medido el 20-11-2026 sobre el cubo sintetico
# de conftest.py (semilla 42) con el clima de `registros_de_clima`.
SHA_DE_ANTES = "d869c128dd35418286f6981059c64ba1b96e4a9c8c22d23abc54e144481ea4b0"
SUMA_DE_ANTES = 38111350.36704109


def _consulta(monkeypatch, tmp_path, ds, dia=ULTIMO_DIA):
    preparar_fetcher(monkeypatch, tmp_path, ds)
    return asyncio.run(df.get_ignition_tensor(LAT, LON, dia))


def _fila(meta, clave):
    return next(v for v in meta["variables"] if v["clave"] == clave)


def test_la_ruta_del_cubo_da_el_mismo_tensor_que_antes(
        monkeypatch, tmp_path, synthetic_datacube):
    tensor, _ = _consulta(monkeypatch, tmp_path, synthetic_datacube)

    assert float(tensor.astype(np.float64).sum()) == pytest.approx(SUMA_DE_ANTES, rel=1e-9)
    assert hashlib.sha256(np.ascontiguousarray(tensor).tobytes()).hexdigest() == SHA_DE_ANTES


def test_la_hoja_trae_las_trece_lecturas_en_orden(monkeypatch, tmp_path, synthetic_datacube):
    _, meta = _consulta(monkeypatch, tmp_path, synthetic_datacube)

    assert [v["clave"] for v in meta["variables"]] == [
        "temperatura", "humedad", "viento", "direccion", "precipitacion",
        "elevacion", "bosque",
        "fwi", "ndvi", "lai", "swi_001", "swi_020", "lst",
    ]
    for fila in meta["variables"]:
        assert set(fila) == {"clave", "etiqueta", "valor", "unidad", "decimales", "grupo",
                             "fuente", "fecha_dato", "antiguedad_dias", "respaldo"}


def test_las_lecturas_salen_de_la_celda_que_evalua_el_modelo(
        monkeypatch, tmp_path, synthetic_datacube):
    ds = synthetic_datacube
    _, meta = _consulta(monkeypatch, tmp_path, ds)

    de_la_celda = float(ds["elevation_mean"].values[FIL, COL])
    de_la_vecina = float(ds["elevation_mean"].values[FIL + 1, COL])
    assert de_la_celda != pytest.approx(de_la_vecina), "el test no distinguiria las dos"

    assert _fila(meta, "elevacion")["valor"] == pytest.approx(de_la_celda)
    assert meta["celda"]["fil"] == FIL and meta["celda"]["col"] == COL
    assert len(meta["celda"]["bordes"]) == 5


def test_las_unidades_son_las_que_se_leen(monkeypatch, tmp_path, synthetic_datacube):
    ds = synthetic_datacube
    _, meta = _consulta(monkeypatch, tmp_path, ds)

    # El clima falso da 4 m/s: 14,4 km/h.
    assert _fila(meta, "viento")["valor"] == pytest.approx(14.4)
    assert _fila(meta, "viento")["unidad"] == "km/h"
    # El bosque es una fraccion en el cubo y un porcentaje en la hoja.
    fraccion = float(ds["CLC_2018_forest_proportion"].values[FIL, COL])
    assert _fila(meta, "bosque")["valor"] == pytest.approx(100.0 * fraccion)
    # LST llega en kelvin y se lee en grados.
    kelvin = float(ds["LST"].values[14, FIL, COL])
    assert _fila(meta, "lst")["valor"] == pytest.approx(kelvin - 273.15, abs=1e-3)


def test_el_fwi_de_la_hoja_es_el_que_ve_el_modelo(monkeypatch, tmp_path, synthetic_datacube):
    """El FWI que se ensenyaba se calculaba con 7 dias de Open-Meteo arrancando
    de FFMC 85 / DMC 6 / DC 15; el que entra al modelo es el de CEMS, del cubo.
    Eran dos numeros distintos con el mismo nombre (M7 del diseno)."""
    ds = synthetic_datacube
    _, meta = _consulta(monkeypatch, tmp_path, ds)

    assert _fila(meta, "fwi")["valor"] == pytest.approx(float(ds["FWI"].values[14, FIL, COL]))
    assert _fila(meta, "fwi")["fuente"] == "IberFire"


def test_cada_lectura_dice_de_donde_sale_y_de_que_fecha(
        monkeypatch, tmp_path, synthetic_datacube):
    _, meta = _consulta(monkeypatch, tmp_path, synthetic_datacube)

    temperatura = _fila(meta, "temperatura")
    assert temperatura["fuente"] == "Open-Meteo · archivo"
    assert temperatura["fecha_dato"] == ULTIMO_DIA
    assert temperatura["antiguedad_dias"] == 0

    elevacion = _fila(meta, "elevacion")
    assert elevacion["fuente"] == "IberFire"
    assert elevacion["fecha_dato"] is None and elevacion["antiguedad_dias"] is None

    for clave in ("fwi", "ndvi", "lai", "swi_001", "swi_020", "lst"):
        fila = _fila(meta, clave)
        assert fila["fuente"] == "IberFire"
        assert fila["fecha_dato"] == ULTIMO_DIA
        assert fila["antiguedad_dias"] == 0
        assert fila["respaldo"] is False

    assert meta["ruta"] == "cubo"
    assert meta["ultimo_dia"] == ULTIMO_DIA


def test_un_hueco_se_manda_como_null_no_como_cero(monkeypatch, tmp_path, synthetic_datacube):
    """NaN no es JSON, y un cero seria un dato inventado: NDVI 0 es suelo desnudo."""
    ds = synthetic_datacube.copy(deep=True)
    ds["NDVI"].values[14, FIL, COL] = np.nan
    # Un relleno de sensor fuera del rango fisico de LST (170-350 K).
    ds["LST"].values[14, FIL, COL] = 0.0

    _, meta = _consulta(monkeypatch, tmp_path, ds)

    assert _fila(meta, "ndvi")["valor"] is None
    assert _fila(meta, "lst")["valor"] is None
    assert _fila(meta, "ndvi")["fecha_dato"] == ULTIMO_DIA, "el hueco sigue teniendo fecha"


def test_un_punto_fuera_de_la_rejilla_se_rechaza_con_un_mensaje(synthetic_datacube):
    """`celda_desde_xy` no recorta al dominio: sin esta guarda, un punto en el
    mar al sur de la rejilla daba un parche de alto negativo y numpy reventaba
    con "negative dimensions are not allowed", lejos de la causa."""
    with pytest.raises(ValueError, match="fuera de la rejilla"):
        df.situar(synthetic_datacube, 36.0, -5.096254826536383)
```

- [ ] **Paso 3: Ejecutarlos y ver qué falla**

Run: `$PY -m pytest tests/test_procedencia.py -q`
Expected: **1 passed, 7 failed.** El que pasa es `test_la_ruta_del_cubo_da_el_mismo_tensor_que_antes`: fija lo que NO puede cambiar, así que tiene que pasar antes y después. Si falla ya ahora, **parar**: el sha no corresponde a este código y hay que avisar antes de tocar nada. Los otros siete fallan con `KeyError: 'variables'` o `AttributeError: … 'situar'`.

- [ ] **Paso 4: Añadir el import de `dataclass` en `src/api/data_fetcher.py`**

Debajo de `import json`, al principio del fichero:

```python
from dataclasses import dataclass
```

- [ ] **Paso 5: Sustituir `_read_feature_block` por las fuentes y la hoja**

Borrar la función `_read_feature_block` entera (desde `def _read_feature_block(ds, var, feat, t_idx, …` hasta la línea anterior a `def _load_ignition_stats() -> dict:`) y poner en su sitio:

```python
@dataclass(frozen=True)
class BloqueDinamico:
    """Lo que una fuente devuelve para una variable dinamica que no es meteo.

    `fechas` y `fuentes` van por frame porque en la ruta en vivo cada dia de
    la ventana busca su propio "ultimo dato en o antes", y dos frames pueden
    salir de ficheros distintos.
    """
    valores: np.ndarray   # (T, H, W), unidades CRUDAS
    fechas: list          # ISO, la fecha del dato usado en cada frame
    fuentes: list         # de donde sale cada frame ("IberFire", "CLMS", "CEMS")


class FuenteCubo:
    """La ruta de siempre: estaticas y dinamicas salen de IberFire.nc.

    El codigo de `dinamica` es el que vivia en `_read_feature_block`, sin
    tocar: `tests/test_data_fetcher.py` fija con un sha256 que el tensor de
    esta ruta es identico al de antes de introducir las fuentes.
    """
    ruta = "cubo"

    def __init__(self, ds, ultimo_dia: str):
        target_dt = np.datetime64(ultimo_dia)
        if target_dt > ds.time.values[-1]:
            raise ValueError(
                f"La fecha {ultimo_dia} está fuera del datacubo (último día: "
                f"{str(ds.time.values[-1])[:10]}). Antes se remapeaba en silencio al "
                "mismo día de 2021, lo que servía predicciones con topografía y NDVI "
                "de otro año sin avisar. [F-07]"
            )
        self.rejilla = ds
        self._t_idx = int(np.abs(ds.time.values - target_dt).argmin())

    def dinamica(self, var, T, y_s, y_e, x_s, x_e) -> BloqueDinamico:
        ds, t_idx = self.rejilla, self._t_idx
        H, W = y_e - y_s, x_e - x_s
        if var not in ds.data_vars:
            raise KeyError(f"{var} (DYNAMIC) no está en el datacubo")
        if "time" not in ds[var].dims:
            spatial = ds[var].isel(y=slice(y_s, y_e), x=slice(x_s, x_e)).values
            valores = np.broadcast_to(spatial, (T, H, W)).astype(np.float32).copy()
            return BloqueDinamico(valores, [None] * T, ["IberFire"] * T)

        t_start = max(0, t_idx - (T - 1))
        pad_left = (T - 1) - (t_idx - t_start)
        slice_dc = ds[var].isel(
            time=slice(t_start, t_idx + 1), y=slice(y_s, y_e), x=slice(x_s, x_e)
        ).values.astype(np.float32)
        indices = list(range(t_start, t_idx + 1))
        if pad_left > 0:
            first = slice_dc[0:1]
            slice_dc = np.concatenate([np.repeat(first, pad_left, axis=0), slice_dc], axis=0)
            indices = [t_start] * pad_left + indices
        fechas = [str(ds.time.values[i])[:10] for i in indices]
        return BloqueDinamico(slice_dc, fechas, ["IberFire"] * T)


def situar(rejilla, lat: float, lon: float) -> tuple[int, int, float, float]:
    """(fil, col, x_3035, y_3035) del punto sobre la rejilla del cubo.

    La celda sale de `src.grid.celda_desde_xy`, que NO recorta al dominio: un
    punto dentro del recuadro que valida la API pero fuera de la rejilla (el
    mar al sur de 35,46 N, por ejemplo) daria un indice negativo o mayor que
    el tamanyo, y de ahi un parche de alto negativo que revienta lejos de la
    causa. Se para aqui, con un mensaje que el usuario entiende.
    """
    from src.grid import celda_desde_xy

    x_3035, y_3035 = __transformer_to_3035.transform(lon, lat)
    fil, col = celda_desde_xy(rejilla, x_3035, y_3035)
    if not (0 <= fil < rejilla.sizes["y"] and 0 <= col < rejilla.sizes["x"]):
        raise ValueError(
            "El punto cae fuera de la rejilla del datacubo, que cubre la "
            "Península y Baleares."
        )
    return fil, col, float(x_3035), float(y_3035)


def _read_feature_block(fuente, var, feat, y_s, y_e, x_s, x_e, last_3, date, T):
    """Bloque `(T, H, W)` en unidades CRUDAS (antes de `apply_transform`).

    Devuelve `(bloque, procedencia)`; `procedencia` es un `BloqueDinamico`
    para las variables que lee la fuente y `None` para el resto.

    El origen depende de `feat.kind`:
      - STATIC: de la rejilla de la fuente, replicada en T.
      - DYNAMIC: si `var` viene de Open-Meteo (`_CLIMATE_DYNAMIC_VARS`), de
        `last_3` (los 3 últimos días de climatología real); si no, de
        `fuente.dinamica` -- en la ruta del cubo, la ventana de T días que
        termina en `date`, igual que hace el entrenamiento en
        data_ignition_improved.py.
      - CALENDAR: un valor por frame vía `_calendar_block`, no uno solo
        replicado (ver su docstring).
    """
    H, W = y_e - y_s, x_e - x_s
    ds = fuente.rejilla

    if feat.kind is Kind.STATIC:
        if var not in ds.data_vars:
            raise KeyError(f"{var} (STATIC) no está en el datacubo")
        spatial = ds[var].isel(y=slice(y_s, y_e), x=slice(x_s, x_e)).values
        return np.broadcast_to(spatial, (T, H, W)).astype(np.float32).copy(), None

    if feat.kind is Kind.CALENDAR:
        values = _calendar_block(var, date, T)
        return np.broadcast_to(values[:, None, None], (T, H, W)).astype(np.float32).copy(), None

    # DYNAMIC
    if var in _CLIMATE_DYNAMIC_VARS:
        block = np.empty((T, H, W), dtype=np.float32)
        for t in range(T):
            value = last_3[t][var]
            if var == "t2m_range":
                # El registro declara t2m_range con Transform.OFFSET_K
                # porque el valor CRUDO del datacubo llega desplazado
                # -273.15 (una resta K-C mal hecha, ver src/features.py).
                # apply_transform espera ese mismo desplazamiento sin
                # importar la fuente, así que replicamos aquí el
                # desplazamiento aunque el valor de Open-Meteo
                # (t2m_max - t2m_min) ya sea físicamente correcto -- si no,
                # apply_transform le sumaría 273.15 de más.
                value = value - 273.15
            block[t] = value
        return block, None

    bloque = fuente.dinamica(var, T, y_s, y_e, x_s, x_e)
    return bloque.valores, bloque


# La hoja de condiciones: que se ensenya, en que unidad y de donde sale.
# (clave, etiqueta, unidad, decimales, grupo, origen, variable, factor, suma)
# `valor = crudo * factor + suma`. El viento llega en m/s y se lee en km/h; el
# bosque es una fraccion y se lee en %; LST llega en kelvin y se lee en grados.
_HOJA = (
    ("temperatura", "temperatura", "°C", 1, "meteorología", "clima", "t2m_mean", 1.0, 0.0),
    ("humedad", "humedad mín.", "%", 1, "meteorología", "clima", "RH_min", 1.0, 0.0),
    ("viento", "viento", "km/h", 1, "meteorología", "clima", "wind_speed_mean", 3.6, 0.0),
    ("direccion", "dirección", "°", 0, "meteorología", "clima", "wind_direction_mean", 1.0, 0.0),
    ("precipitacion", "precipitación", "mm", 1, "meteorología", "clima", "total_precipitation_mean", 1.0, 0.0),
    ("elevacion", "elevación", "m", 0, "terreno", "estatica", "elevation_mean", 1.0, 0.0),
    ("bosque", "bosque", "%", 1, "terreno", "estatica", "CLC_2018_forest_proportion", 100.0, 0.0),
    ("fwi", "FWI", "", 1, "satélite e índices", "dinamica", "FWI", 1.0, 0.0),
    ("ndvi", "NDVI", "", 2, "satélite e índices", "dinamica", "NDVI", 1.0, 0.0),
    ("lai", "LAI", "m²/m²", 2, "satélite e índices", "dinamica", "LAI", 1.0, 0.0),
    ("swi_001", "SWI 1 d", "%", 1, "satélite e índices", "dinamica", "SWI_001", 1.0, 0.0),
    ("swi_020", "SWI 20 d", "%", 1, "satélite e índices", "dinamica", "SWI_020", 1.0, 0.0),
    ("lst", "LST", "°C", 1, "satélite e índices", "dinamica", "LST", 1.0, -273.15),
)

FUENTE_CUBO = "IberFire"


def _variables_de_la_hoja(clima: dict, crudo: dict, bloques: dict,
                          ultimo_dia: str, en_vivo: bool) -> list[dict]:
    """Las lecturas del collar, cada una con de donde sale y de que fecha es.

    `crudo[var]` es el valor de la celda consultada en el ultimo frame, en
    las unidades del cubo y ANTES de transformar; `bloques[var]` trae la
    fecha y la fuente de cada variable dinamica que no es meteo.

    Un hueco se manda como `None`, no como cero: NaN no es JSON, y un cero
    seria un dato inventado. Lo mismo para un valor de relleno de sensor
    fuera del rango fisico (`clip_fill`): el modelo lo ve recortado al borde
    del rango, pero ensenyarlo como lectura seria presentar el relleno como
    medida.
    """
    fin = datetime.date.fromisoformat(ultimo_dia)
    salida = []
    for clave, etiqueta, unidad, decimales, grupo, origen, var, factor, suma in _HOJA:
        fila = {"clave": clave, "etiqueta": etiqueta, "unidad": unidad,
                "decimales": decimales, "grupo": grupo, "respaldo": False}
        if origen == "clima":
            valor = clima[var]
            fila.update(fuente="Open-Meteo · archivo", fecha_dato=clima["date"],
                        antiguedad_dias=(fin - datetime.date.fromisoformat(clima["date"])).days)
        elif origen == "estatica":
            valor = crudo[var]
            fila.update(fuente=FUENTE_CUBO, fecha_dato=None, antiguedad_dias=None)
        else:
            valor = crudo[var]
            feat = REGISTRY[var]
            if feat.clip_fill and not (feat.vmin <= valor <= feat.vmax):
                valor = float("nan")
            bloque = bloques[var]
            fecha, fuente = bloque.fechas[-1], bloque.fuentes[-1]
            fila.update(fuente=fuente, fecha_dato=fecha,
                        antiguedad_dias=(fin - datetime.date.fromisoformat(fecha)).days,
                        respaldo=en_vivo and fuente == FUENTE_CUBO)
        valor = float(valor)
        fila["valor"] = None if np.isnan(valor) else valor * factor + suma
        salida.append(fila)
    return salida
```

Ojo con `FuenteCubo.dinamica`: es el código que había en `_read_feature_block`, sin tocar. No lo «mejores».

- [ ] **Paso 6: Sustituir la cabecera de `get_ignition_tensor`**

Desde `async def get_ignition_tensor(` hasta la línea anterior a `    assert c == n_ch, f"se escribieron …`, poner:

```python
async def get_ignition_tensor(lat: float, lon: float, date: str,
                              fuente=None) -> tuple[np.ndarray, dict]:
    """Tensor de ignicion y metadatos de la consulta.

    `date` es el ULTIMO DIA DE LA VENTANA de entrada, no el dia para el que
    se predice: el modelo predice el dia siguiente (`t_target = t + 1` en
    data_ignition_improved.py). El desplazamiento entre la fecha que elige el
    usuario y esta lo hace `src/api/consulta.py`, en el borde de la API.

    `fuente` decide de donde salen estaticas y dinamicas. Sin ella, la ruta
    del cubo de siempre.
    """
    if fuente is None:
        fuente = FuenteCubo(get_datacube(), date)
    ds = fuente.rejilla
    cy, cx, x_3035, y_3035 = situar(ds, lat, lon)

    half = 32; y_s = max(0, cy-half); y_e = min(ds.sizes['y'], cy+half); x_s = max(0, cx-half); x_e = min(ds.sizes['x'], cx+half)

    climate_window = await fetch_climate_window(lat, lon, date, 7)
    today = climate_window[-1]
    fwi_val = compute_fwi_window(climate_window)

    T = 3
    n_ch = N_IGNITION_CHANNELS
    H, W = y_e - y_s, x_e - x_s
    raw = np.zeros((T, n_ch, H, W), dtype=np.float32)
    last_3 = climate_window[-3:]

    # Valor crudo de la celda consultada en el ultimo frame, y procedencia de
    # las dinamicas: lo que ensenya la hoja de condiciones. Se toma del MISMO
    # bloque que entra al tensor, asi que la lectura y lo que ve el modelo no
    # pueden ser de celdas distintas.
    py, px = cy - y_s, cx - x_s
    crudo_centro, bloques = {}, {}

    c = 0
    for var in IGNITION_FEATURES:
        feat = REGISTRY[var]
        block, procedencia = _read_feature_block(fuente, var, feat, y_s, y_e, x_s, x_e, last_3, date, T)
        crudo_centro[var] = float(block[T - 1, py, px])
        if procedencia is not None:
            bloques[var] = procedencia
        transformed = apply_transform(var, block)
        if feat.transform is Transform.CIRCULAR_DEG:
            raw[:, c] = transformed[0]
            raw[:, c + 1] = transformed[1]
            c += 2
        else:
            raw[:, c] = transformed
            c += 1
```

El resto de la función (relleno a 64 × 64, limpieza de NaN, normalización, `ext_feat`, `cell_bounds`, la guarda de NaN) no se toca.

- [ ] **Paso 7: Ampliar lo que devuelve `get_ignition_tensor`**

Sustituir su `return` final por:

```python
    return raw[np.newaxis, ...], {
        "features": ext_feat,
        "x_3035": float(x_3035),
        "y_3035": float(y_3035),
        "cell_bounds": cell_bounds,
        "variables": _variables_de_la_hoja(
            today, crudo_centro, bloques, date, en_vivo=fuente.ruta != "cubo"),
        "celda": {"fil": cy, "col": cx, "bordes": cell_bounds},
        "ruta": fuente.ruta,
        "ultimo_dia": date,
    }
```

- [ ] **Paso 8: Ejecutar los tests**

Run: `$PY -m pytest tests/test_procedencia.py -q`
Expected: 8 passed.

Run: `$PY -m pytest tests/test_api_ignicion.py tests/test_data_fetcher.py tests/test_grid.py tests/test_inference_loading.py tests/test_higiene_fetcher.py tests/test_api_propagacion_retirada.py tests/test_procedencia.py -q`
Expected: 52 passed (los 44 de partida y los 8 nuevos).

- [ ] **Paso 9: Commit**

```bash
git add src/api/data_fetcher.py tests/ayudas_api.py tests/test_procedencia.py
git commit -m "$(cat <<'EOF'
feat(api): las fuentes del tensor y la procedencia de cada lectura

get_ignition_tensor lee de una fuente en vez de leer del cubo a pelo. Hoy solo
hay FuenteCubo, con el codigo que ya habia: un sha256 fija que el tensor no
cambia. Los metadatos ganan las 13 lecturas de la hoja con su fuente y su
fecha, tomadas de la celda que entra al tensor y no de la coordenada mas
cercana, que era media celda de desfase.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```

---

## Task 2: Los cortes de la escala viajan en la predicción

**Files:**
- Modify: `src/api/inference.py`
- Test: `tests/test_api_ignicion.py`

**Interfaces:**
- Consumes: `nivel_de_riesgo(prob, meta) -> "Bajo" | "Moderado" | "Alto" | "Extremo"` (ya existe, no cambia).
- Produces, en `src.api.inference`:
  - `cortes_de(meta: dict) -> {"moderado": float, "alto": float, "extremo": float}`; `RuntimeError` si faltan `q90`/`q99` (mensaje con «cuantiles») o si los cortes no cumplen `0 < moderado < alto < extremo < 1` (mensaje con «no crecen»).
  - `predict_ignition(tensor_np, features) -> {"probabilidad": float, "nivel": str, "cortes": dict}`. Sustituye a `{"probability", "risk_level", "umbral"}`.

- [ ] **Paso 1: Escribir los tests que fallan**

Añadir al final de `tests/test_api_ignicion.py`:

```python
# --- M4: los cortes viajan en la respuesta ---

# Los del checkpoint servido, models/ignition_convlstm_v2.pth.
META_SERVIDO = {"umbral": 0.3247738182544708,
                "cuantiles": {"q90": 0.9238260984420776, "q99": 0.9894728064537048}}


def test_los_cortes_salen_del_checkpoint():
    assert inf.cortes_de(META_SERVIDO) == {
        "moderado": 0.3247738182544708,
        "alto": 0.9238260984420776,
        "extremo": 0.9894728064537048,
    }


def test_con_los_cortes_del_checkpoint_servido_un_0_67_es_moderado():
    """La consulta real del 16-11-2026: la API decia "Moderado" y el frontend,
    con sus 0,25 / 0,50 / 0,75, habria pintado "alto"."""
    assert inf.nivel_de_riesgo(0.67, META_SERVIDO) == "Moderado"


@pytest.mark.parametrize("cuantiles", [{}, {"q90": 0.9}, {"q90": None, "q99": 0.99}])
def test_sin_cuantiles_no_hay_escala_que_servir(cuantiles):
    with pytest.raises(RuntimeError, match="cuantiles"):
        inf.cortes_de({"umbral": 0.3, "cuantiles": cuantiles})


def test_unos_cortes_que_no_crecen_se_rechazan():
    """Con q90 por debajo del umbral la escala tendria una banda de ancho
    negativo. Mejor un error que una escala que parece una escala."""
    with pytest.raises(RuntimeError, match="no crecen"):
        inf.cortes_de({"umbral": 0.5, "cuantiles": {"q90": 0.4, "q99": 0.9}})


def test_la_prediccion_lleva_probabilidad_nivel_y_cortes(checkpoint):
    import asyncio

    import numpy as np

    tensor = np.zeros((1, 3, N_IGNITION_CHANNELS, 64, 64), dtype=np.float32)
    salida = asyncio.run(inf.predict_ignition(tensor, {}))

    assert set(salida) == {"probabilidad", "nivel", "cortes"}
    assert 0.0 <= salida["probabilidad"] <= 1.0
    assert salida["nivel"] in ("bajo", "moderado", "alto", "extremo")
    assert salida["cortes"] == {"moderado": 0.10, "alto": 0.30, "extremo": 0.70}
    # El nivel y los cortes no pueden contar cosas distintas.
    assert salida["nivel"] == inf.nivel_de_riesgo(salida["probabilidad"], META).lower()
```

- [ ] **Paso 2: Ejecutarlos y verificar que fallan**

Run: `$PY -m pytest tests/test_api_ignicion.py -q`
Expected: 13 passed, 6 failed — `AttributeError: module 'src.api.inference' has no attribute 'cortes_de'`, y el de la predicción por las claves. El de 0,67 ya pasa: `nivel_de_riesgo` ya usaba los cortes del checkpoint.

- [ ] **Paso 3: Añadir `cortes_de` a `src/api/inference.py`**

Justo antes de `async def predict_ignition(`:

```python
def cortes_de(meta: dict) -> dict:
    """Donde empieza cada nivel, en probabilidad. Salen del checkpoint.

    Es lo que la interfaz dibuja: `lib/riesgo.ts` no tiene numeros propios.
    El 16-11-2026 una consulta real dio 0,67; esta API dijo "Moderado" y el
    frontend, con sus 0,25 / 0,50 / 0,75 escritos a mano, habria pintado
    "alto". Dos opiniones sobre donde empieza un nivel son una de mas.

    Sin los dos cuantiles no hay escala que servir, y con cortes que no
    crecen la escala saldria con una banda de ancho negativo: en los dos
    casos se para, en vez de dibujar algo que parece una escala.
    """
    cuantiles = meta.get("cuantiles") or {}
    faltan = [k for k in ("q90", "q99") if cuantiles.get(k) is None]
    if faltan:
        raise RuntimeError(
            f"El checkpoint no trae los cuantiles {faltan} de validación, y sin "
            "ellos no se sabe dónde empiezan «alto» y «extremo». Vuelve a "
            "guardarlo con src/train.py, que los calcula."
        )
    cortes = {"moderado": float(meta["umbral"]),
              "alto": float(cuantiles["q90"]),
              "extremo": float(cuantiles["q99"])}
    if not (0.0 < cortes["moderado"] < cortes["alto"] < cortes["extremo"] < 1.0):
        raise RuntimeError(
            f"Los cortes del checkpoint no crecen entre 0 y 1: {cortes}. La "
            "escala de riesgo no se puede dibujar con ellos."
        )
    return cortes
```

- [ ] **Paso 4: Cambiar lo que devuelve `predict_ignition`**

Sustituir su `return` (el que lleva `"probability"`, `"risk_level"` y `"umbral"`) por:

```python
    return {
        "probabilidad": prob,
        # En minuscula: es el nombre que la interfaz usa tal cual, como
        # rotulo y como nombre del color (`--bajo`, `--moderado`...).
        "nivel": nivel_de_riesgo(prob, _ignition_meta).lower(),
        "cortes": cortes_de(_ignition_meta),
    }
```

- [ ] **Paso 5: Decir cómo se encuentra el checkpoint**

En `get_ignition_model`, el mensaje del `RuntimeError` de checkpoint ausente pasa a ser:

```python
        raise RuntimeError(
            f"No se encuentra el checkpoint de ignición en {MODEL_SAVE_PATH}. "
            "Genéralo con: python -m src.train, o apunta la variable de entorno "
            "IGNITION_MODEL_PATH al fichero si está en otro sitio."
        )
```

- [ ] **Paso 6: Ejecutar los tests**

Run: `$PY -m pytest tests/test_api_ignicion.py tests/test_inference_loading.py -q`
Expected: 20 passed.

- [ ] **Paso 7: Commit**

```bash
git add src/api/inference.py tests/test_api_ignicion.py
git commit -m "$(cat <<'EOF'
feat(api): la prediccion lleva los cortes de la escala

El 16-11 una consulta real dio 0,67: la API dijo "Moderado" y el frontend, con
0,25 / 0,50 / 0,75 escritos a mano, habria pintado "alto". Los cortes salen del
checkpoint y viajan en la respuesta; sin cuantiles, o con cortes que no crecen,
se para en vez de servir una escala que no lo es.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```

---

## Task 3: `consulta.py` — M6, fechas hasta mañana y el contrato de la respuesta

El borde de la API sale de `main.py` a un módulo que se puede probar sin levantar FastAPI. Aquí se hace el desplazamiento de M6, se valida el rango nuevo de fechas y se monta la respuesta del Contrato. Se retiran las claves viejas.

Todavía no hay ruta en vivo: una fecha cuya ventana acabe después del cubo devuelve el aviso «fuera del datacubo». La añade la Task 7.

**Files:**
- Create: `src/api/consulta.py`, `tests/test_consulta.py`
- Modify: `src/api/main.py`, `src/api/data_fetcher.py`, `tests/test_data_fetcher.py`

**Interfaces:**
- Consumes: `FuenteCubo`, `situar`, `get_ignition_tensor`, `get_datacube`, `fetch_climate_window` de `src.api.data_fetcher` (Task 1); `predict_ignition` de `src.api.inference` (Task 2).
- Produces, en `src.api.consulta`:
  - `FECHA_MIN = datetime.date(2008, 1, 2)`
  - `ventana_de(fecha_objetivo: date) -> date` (la víspera)
  - `validar(lat, lon, fecha: str, hoy: date) -> date`; `ValueError` con mensaje para el usuario
  - `async responder_ignicion(lat, lon, fecha: str, hoy: date | None = None) -> dict` — la respuesta del Contrato o `{"error": str}`. No lanza.
- Produces, en `src.api.data_fetcher`:
  - `en_espanya(rejilla, fil, col) -> bool`
  - `fuente_para(ultimo_dia: date)` — por ahora siempre `FuenteCubo`
  - `get_ignition_tensor` pide a la meteo solo los 3 días de la ventana, y sus metadatos pierden `features` y `cell_bounds`.

- [ ] **Paso 1: Escribir los tests, `tests/test_consulta.py`**

```python
"""La consulta de ignicion de punta a punta, sin red, sin disco y sin FastAPI.

Fija el contrato de la respuesta de `POST /predict/ignition` y las tres cosas
que el diseno del 20-11-2026 cambia en el borde de la API:

  M6  la fecha que llega es el dia PARA EL QUE se predice; la ventana de
      entrada acaba la vispera;
  M4  la respuesta lleva los cortes de la escala;
  el rango de fechas llega hasta manyana.
"""
import asyncio
import datetime

import numpy as np
import pytest
import torch

from src.api import consulta
from src.api import data_fetcher as df
from src.api import inference as inf
from src.features import N_IGNITION_CHANNELS
from src.models.ignition import RobustFireIgnitionModel
from tests.ayudas_api import COL, FIL, LAT, LON, preparar_fetcher

HOY = datetime.date(2026, 11, 20)
CORTES = {"moderado": 0.10, "alto": 0.30, "extremo": 0.70}


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    """Checkpoint sintetico con el contrato que escribe src/train.py."""
    modelo = RobustFireIgnitionModel(num_input_channels=N_IGNITION_CHANNELS,
                                     temporal_context=3, hidden_dims=[64, 128])
    ruta = tmp_path / "ignition_convlstm_v2.pth"
    torch.save({
        "model_state_dict": modelo.state_dict(),
        "umbral": CORTES["moderado"],
        "cuantiles": {"q90": CORTES["alto"], "q99": CORTES["extremo"]},
        "n_channels": N_IGNITION_CHANNELS, "temporal_context": 3,
        "hidden_dims": [64, 128],
    }, ruta)
    monkeypatch.setattr(inf, "MODEL_SAVE_PATH", ruta)
    monkeypatch.setattr(inf, "_ignition_model", None)
    monkeypatch.setattr(inf, "_ignition_meta", None)
    return ruta


@pytest.fixture
def cubo(synthetic_datacube):
    """El cubo sintetico, con la celda de prueba dentro de España."""
    ds = synthetic_datacube.copy(deep=True)
    ds["is_spain"].values[:] = 1.0
    return ds


@pytest.fixture
def api(monkeypatch, tmp_path, cubo, checkpoint):
    """Todo listo para llamar a `responder_ignicion`; devuelve los dias pedidos a la meteo."""
    pedidos = []
    preparar_fetcher(monkeypatch, tmp_path, cubo)
    original = df.fetch_climate_window

    async def espia(lat, lon, end_date, n_days=7):
        pedidos.append((end_date, n_days))
        return await original(lat, lon, end_date, n_days)

    monkeypatch.setattr(df, "fetch_climate_window", espia)
    return pedidos


def _pedir(fecha, lat=LAT, lon=LON, hoy=HOY):
    return asyncio.run(consulta.responder_ignicion(lat, lon, fecha, hoy=hoy))


# --- El contrato ---

def test_la_respuesta_tiene_exactamente_las_claves_del_contrato(api):
    r = _pedir("2020-06-16")

    assert set(r) == {"probabilidad", "nivel", "cortes", "fecha_objetivo",
                      "ultimo_dia_ventana", "ruta", "celda", "variables"}
    assert 0.0 <= r["probabilidad"] <= 1.0
    assert r["nivel"] in ("bajo", "moderado", "alto", "extremo")
    assert r["cortes"] == CORTES
    assert r["ruta"] == "cubo"
    assert r["celda"]["fil"] == FIL and r["celda"]["col"] == COL
    assert len(r["celda"]["bordes"]) == 5
    assert len(r["variables"]) == 13


def test_la_respuesta_se_puede_serializar_a_json_estricto(api, cubo):
    """NaN no es JSON: FastAPI lo escribiria como `NaN` y el navegador no lo
    sabria leer. Un hueco tiene que viajar como null."""
    import json

    cubo["NDVI"].values[14, FIL, COL] = np.nan
    r = _pedir("2020-06-16")

    texto = json.dumps(r, allow_nan=False)
    assert '"clave": "ndvi"' in texto
    assert next(v for v in r["variables"] if v["clave"] == "ndvi")["valor"] is None


# --- M6 ---

def test_la_ventana_acaba_la_vispera_de_la_fecha_pedida(api):
    r = _pedir("2020-06-16")

    assert r["fecha_objetivo"] == "2020-06-16"
    assert r["ultimo_dia_ventana"] == "2020-06-15"
    # La meteo se pide hasta la vispera, y solo los 3 dias de la ventana.
    assert api == [("2020-06-15", 3)]
    # Y las lecturas son de la vispera, no del dia pedido.
    assert all(v["fecha_dato"] in (None, "2020-06-15") for v in r["variables"])


def test_el_desplazamiento_es_de_un_dia_exacto():
    assert consulta.ventana_de(datetime.date(2024, 3, 1)) == datetime.date(2024, 2, 29)
    assert consulta.ventana_de(datetime.date(2025, 1, 1)) == datetime.date(2024, 12, 31)


# --- Rango de fechas ---

def test_la_primera_fecha_es_el_2_de_enero_de_2008():
    assert consulta.validar(LAT, LON, "2008-01-02", HOY) == datetime.date(2008, 1, 2)
    with pytest.raises(ValueError, match="02/01/2008"):
        consulta.validar(LAT, LON, "2008-01-01", HOY)


def test_la_ultima_fecha_es_manyana():
    assert consulta.validar(LAT, LON, "2026-11-21", HOY) == datetime.date(2026, 11, 21)
    with pytest.raises(ValueError, match="21/11/2026"):
        consulta.validar(LAT, LON, "2026-11-22", HOY)


@pytest.mark.parametrize("fecha", ["", "ayer", "2024-13-01", "15/08/2024", None])
def test_una_fecha_ilegible_es_un_aviso_no_un_500(fecha):
    with pytest.raises(ValueError, match="AAAA-MM-DD"):
        consulta.validar(LAT, LON, fecha, HOY)


@pytest.mark.parametrize("lat,lon", [(34.9, -5.0), (44.1, -5.0), (40.0, -10.1), (40.0, 5.1),
                                     (float("nan"), -5.0)])
def test_un_punto_fuera_del_recuadro_es_un_aviso(lat, lon):
    with pytest.raises(ValueError, match="Península"):
        consulta.validar(lat, lon, "2024-08-15", HOY)


# --- Avisos: nunca una excepcion, nunca una cifra ---

def test_un_fallo_de_validacion_vuelve_como_error(api):
    r = _pedir("2007-06-16")
    assert set(r) == {"error"}
    assert api == [], "y no se llega a pedir la meteo"


def test_una_celda_fuera_de_espanya_no_devuelve_una_cifra(api, cubo):
    cubo["is_spain"].values[FIL, COL] = 0.0
    r = _pedir("2020-06-16")

    assert set(r) == {"error"}
    assert "fuera de España" in r["error"]
    assert api == [], "se rechaza antes de gastar la peticion de meteo"


def test_si_open_meteo_no_responde_se_dice(api, monkeypatch):
    import httpx

    async def caido(lat, lon, end_date, n_days=7):
        raise httpx.ConnectError("sin red")

    monkeypatch.setattr(df, "fetch_climate_window", caido)
    r = _pedir("2020-06-16")
    assert set(r) == {"error"}
    assert "Open-Meteo" in r["error"]


def test_sin_checkpoint_el_aviso_dice_que_falta(api, monkeypatch, tmp_path):
    monkeypatch.setattr(inf, "MODEL_SAVE_PATH", tmp_path / "no_existe.pth")
    monkeypatch.setattr(inf, "_ignition_model", None)
    r = _pedir("2020-06-16")
    assert set(r) == {"error"}
    assert "IGNITION_MODEL_PATH" in r["error"]


def test_una_ventana_posterior_al_cubo_avisa_en_vez_de_inventar(api):
    """Hasta que exista la ruta en vivo, lo que no esta en el cubo no se sirve."""
    r = _pedir("2020-07-12")   # la ventana acabaria el 11-07; el cubo sintetico llega al 10
    assert set(r) == {"error"}
    assert "fuera del datacubo" in r["error"]


# --- El endpoint es un envoltorio fino ---

def test_el_endpoint_devuelve_lo_que_devuelve_la_consulta(api, monkeypatch):
    from fastapi.testclient import TestClient

    from src.api import main

    respuesta = TestClient(main.app).post(
        "/predict/ignition", json={"lat": LAT, "lon": LON, "date": "2020-06-16"})

    assert respuesta.status_code == 200
    assert respuesta.json()["fecha_objetivo"] == "2020-06-16"
    assert respuesta.json()["ultimo_dia_ventana"] == "2020-06-15"
```

- [ ] **Paso 2: Ejecutarlos y verificar que fallan**

Run: `$PY -m pytest tests/test_consulta.py -q`
Expected: FAIL al importar — `ImportError: cannot import name 'consulta' from 'src.api'`.

- [ ] **Paso 3: Crear `src/api/consulta.py`**

```python
"""Una consulta de ignicion, de la peticion a la respuesta.

Vive fuera de `main.py` para poder probarla sin levantar FastAPI, y para que
el contrato de la respuesta este en un solo sitio. Lo que entra es lo que
manda el navegador; lo que sale es `{"error": "..."}` o la respuesta completa
que documenta el plan (probabilidad, nivel, cortes, fechas, ruta, celda y
variables con su procedencia).

QUE DIA ES "LA FECHA" (M6)
--------------------------
La fecha que elige el usuario es el dia PARA EL QUE se predice. El modelo
predice el dia siguiente al ultimo de su ventana de entrada (`t_target = t + 1`
en src/data/data_ignition_improved.py), asi que la ventana acaba el dia
anterior. Hasta el 20-11-2026 la API metia la fecha del usuario como ultimo
dia de la ventana y la interfaz no lo decia: la cifra era la del dia siguiente
al que se leia en pantalla.

El desplazamiento se hace aqui y solo aqui. `get_ignition_tensor` sigue
recibiendo el ultimo dia de la ventana, que es lo que sus tests y el test de
paridad con el entrenamiento llevan fijando desde antes.
"""
from __future__ import annotations

import datetime

import httpx

from . import data_fetcher as df
from . import inference

# La ventana de entrada son 3 dias que acaban la vispera. Con el 2 de enero de
# 2008 como primera fecha, empieza el 30-12-2007, dentro del cubo (que arranca
# el 01-12-2007).
FECHA_MIN = datetime.date(2008, 1, 2)

# El recuadro de la Peninsula que ya validaba main.py.
LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = 35.0, 44.0, -10.0, 5.0

_SIN_METEO = (
    "El servicio meteorológico (Open-Meteo) no está disponible ahora mismo. "
    "Inténtalo de nuevo en unos minutos."
)


def _dia(fecha: datetime.date) -> str:
    return fecha.strftime("%d/%m/%Y")


def ventana_de(fecha_objetivo: datetime.date) -> datetime.date:
    """Ultimo dia de la ventana de entrada para predecir `fecha_objetivo`."""
    return fecha_objetivo - datetime.timedelta(days=1)


def validar(lat: float, lon: float, fecha: str, hoy: datetime.date) -> datetime.date:
    """La fecha objetivo, o `ValueError` con un mensaje para el usuario."""
    if not (LAT_MIN <= lat <= LAT_MAX) or not (LON_MIN <= lon <= LON_MAX):
        raise ValueError("Las coordenadas están fuera de la Península Ibérica.")
    try:
        objetivo = datetime.date.fromisoformat(fecha)
    except (TypeError, ValueError):
        raise ValueError("Formato de fecha inválido. Debe ser AAAA-MM-DD.") from None

    if objetivo < FECHA_MIN:
        raise ValueError(
            f"La primera fecha que se puede consultar es el {_dia(FECHA_MIN)}: "
            "la ventana de entrada tiene que empezar dentro del datacubo."
        )
    manyana = hoy + datetime.timedelta(days=1)
    if objetivo > manyana:
        raise ValueError(
            f"La última fecha que se puede consultar es mañana, {_dia(manyana)}: "
            "el modelo predice el día siguiente al último con datos, y ese es hoy."
        )
    return objetivo


async def responder_ignicion(lat: float, lon: float, fecha: str,
                             hoy: datetime.date | None = None) -> dict:
    """La respuesta de `POST /predict/ignition`. Nunca lanza: un fallo es un aviso."""
    hoy = hoy or datetime.date.today()
    try:
        objetivo = validar(lat, lon, fecha, hoy)
        ultimo = ventana_de(objetivo)
        fuente = df.fuente_para(ultimo)
        fil, col, _, _ = df.situar(fuente.rejilla, lat, lon)
        if not df.en_espanya(fuente.rejilla, fil, col):
            raise ValueError(
                "Esa celda está fuera de España. El modelo solo se entrenó con "
                "celdas españolas y fuera de ellas su salida no significa nada."
            )
        tensor, meta = await df.get_ignition_tensor(lat, lon, ultimo.isoformat(), fuente)
        prediccion = await inference.predict_ignition(tensor, meta)
    except ValueError as exc:
        return {"error": str(exc)}
    except httpx.HTTPError as exc:
        print(f"[API ERROR] Open-Meteo no respondió (ignición): {exc!r}")
        return {"error": _SIN_METEO}
    except RuntimeError as exc:
        # Falta el checkpoint, las estadisticas o los cuantiles: el mensaje ya
        # dice que falta y como se arregla. Un 500 lo taparia.
        return {"error": str(exc)}

    return {
        "probabilidad": prediccion["probabilidad"],
        "nivel": prediccion["nivel"],
        "cortes": prediccion["cortes"],
        "fecha_objetivo": objetivo.isoformat(),
        "ultimo_dia_ventana": ultimo.isoformat(),
        "ruta": meta["ruta"],
        "celda": meta["celda"],
        "variables": meta["variables"],
    }
```

- [ ] **Paso 4: Añadir `en_espanya` y `fuente_para` a `src/api/data_fetcher.py`**

Justo antes de `def _read_feature_block(`:

```python
def en_espanya(rejilla, fil: int, col: int) -> bool:
    """True si la celda es de España segun `is_spain`, la mascara del cubo.

    Es la misma mascara con la que se muestrearon los positivos y los
    negativos del entrenamiento: fuera de ella el modelo no vio nada.
    """
    return bool(float(rejilla["is_spain"].isel(y=fil, x=col).values) > 0.5)


def fuente_para(ultimo_dia: datetime.date):
    """La fuente del tensor para una ventana que acaba en `ultimo_dia`."""
    return FuenteCubo(get_datacube(), ultimo_dia.isoformat())
```

- [ ] **Paso 5: Pedir a la meteo solo los días de la ventana**

En `get_ignition_tensor`, sustituir desde `    climate_window = await fetch_climate_window(lat, lon, date, 7)` hasta `    last_3 = climate_window[-3:]` (las dos incluidas: son el `fetch`, `today`, `fwi_val`, `T`, `n_ch`, `H, W`, `raw` y `last_3`) por:

```python
    # Solo los T dias que entran al tensor. Antes se pedian 7 para calcular un
    # FWI propio que ya no se ensenya (el de la hoja es el que ve el modelo):
    # pedir de mas hacia fallar la consulta por un hueco en un dia que el
    # tensor ni usa.
    T = 3
    climate_window = await fetch_climate_window(lat, lon, date, T)
    today = climate_window[-1]

    n_ch = N_IGNITION_CHANNELS
    H, W = y_e - y_s, x_e - x_s
    raw = np.zeros((T, n_ch, H, W), dtype=np.float32)
    last_3 = climate_window[-T:]
```

- [ ] **Paso 6: Quitar las lecturas viejas**

En `get_ignition_tensor`, borrar el bloque `ext_feat` entero: desde el comentario `    # --- METADATA FOR FRONTEND ---` hasta la llave que cierra el diccionario `ext_feat = { … }`, incluida. La línea `    cell_bounds = _bordes_celda(ds, x_3035, y_3035)` que viene después se queda.

Y el `return` final de la función pasa a ser:

```python
    return raw[np.newaxis, ...], {
        "x_3035": float(x_3035),
        "y_3035": float(y_3035),
        "variables": _variables_de_la_hoja(
            today, crudo_centro, bloques, date, en_vivo=fuente.ruta != "cubo"),
        "celda": {"fil": cy, "col": cx, "bordes": cell_bounds},
        "ruta": fuente.ruta,
        "ultimo_dia": date,
    }
```

`compute_fwi_window` no se borra: lo sigue usando `get_spread_tensor`, que es el camino heredado de propagación y no se toca.

- [ ] **Paso 7: Dejar el endpoint como un envoltorio fino**

En `src/api/main.py`, sustituir todo desde la primera línea (`import httpx`) hasta la línea anterior a `@app.post("/predict/spread")` por:

```python
import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from . import consulta
from .data_fetcher import get_spread_tensor_for_point
from .inference import predict_spread

# Mensaje devuelto cuando Open-Meteo falla (timeout, caído, error HTTP).
# fetch_climate_window ya no absorbe estos fallos en un registro plausible
# (eso era el propio patrón que este proyecto está eliminando); el punto
# donde SÍ deben convertirse en algo legible para el frontend es aquí, en
# el borde de la API -- no antes. [F-07]
_WEATHER_UNAVAILABLE = "El servicio meteorológico (Open-Meteo) no está disponible ahora mismo. Inténtalo de nuevo en unos minutos."

app = FastAPI(title="IberFire API", description="API para predicción de ignición y propagación de incendios en España.")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    # Los dos nombres del mismo servidor de desarrollo de Next.js: quien abre
    # 127.0.0.1:3000 en vez de localhost:3000 tiene otro origen, y sin el
    # segundo el navegador bloquea la respuesta y la web dice que la API no
    # responde.
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class IgnitionRequest(BaseModel):
    lat: float
    lon: float
    date: str

class SpreadRequest(BaseModel):
    lat: float
    lon: float
    date: str

@app.get("/")
def read_root():
    return {"message": "Welcome to IberFire API"}

@app.post("/predict/ignition")
async def ignition(req: IgnitionRequest):
    """`date` es el dia PARA EL QUE se predice. Ver src/api/consulta.py."""
    print(f"\n[API REQUEST] Modelo Ignición -> Fecha: {req.date} | Lat: {req.lat:.4f} | Lon: {req.lon:.4f}")
    respuesta = await consulta.responder_ignicion(req.lat, req.lon, req.date)
    if "error" in respuesta:
        print(f"[API RESPONSE] aviso: {respuesta['error']}")
    else:
        print(f"[API RESPONSE] p={respuesta['probabilidad']:.4f} ({respuesta['nivel']}) | "
              f"ruta: {respuesta['ruta']} | ventana hasta {respuesta['ultimo_dia_ventana']} | "
              f"celda ({respuesta['celda']['fil']}, {respuesta['celda']['col']})")
    return respuesta
```

El endpoint `/predict/spread` que queda debajo no se toca.

- [ ] **Paso 8: Actualizar el test que leía `features`**

En `tests/test_data_fetcher.py`, al final de `test_get_ignition_tensor_reports_todays_precipitation`, las dos últimas líneas:

```python
    n_dias_ventana = 7  # el que pasa get_ignition_tensor a fetch_climate_window
    assert meta["features"]["precipitation"] == pytest.approx(12.5 * n_dias_ventana)
```

pasan a ser:

```python
    n_dias_ventana = 3  # el que pasa get_ignition_tensor a fetch_climate_window
    precipitacion = next(v for v in meta["variables"] if v["clave"] == "precipitacion")
    assert precipitacion["valor"] == pytest.approx(12.5 * n_dias_ventana)
```

- [ ] **Paso 9: Ejecutar los tests**

Run: `$PY -m pytest tests/test_consulta.py -q`
Expected: 22 passed.

Run: `$PY -m pytest tests/test_api_ignicion.py tests/test_data_fetcher.py tests/test_grid.py tests/test_inference_loading.py tests/test_higiene_fetcher.py tests/test_api_propagacion_retirada.py tests/test_procedencia.py tests/test_consulta.py -q`
Expected: 81 passed. El sha del tensor (`tests/test_procedencia.py`) sigue pasando: los 3 días que se piden ahora son los mismos 3 que ya se usaban.

- [ ] **Paso 10: Commit**

```bash
git add src/api/consulta.py src/api/main.py src/api/data_fetcher.py \
        tests/test_consulta.py tests/test_data_fetcher.py
git commit -m "$(cat <<'EOF'
feat(api): la fecha es el dia para el que se predice, y llega hasta mañana

El modelo predice el dia siguiente al ultimo de su ventana y la API metia la
fecha del usuario como ese ultimo dia, sin decirlo. Ahora la fecha es el dia
objetivo y la ventana acaba la vispera; el desplazamiento vive en
src/api/consulta.py, junto con la validacion y el contrato de la respuesta
(probabilidad, nivel, cortes, fechas, ruta, celda y variables con procedencia).

Una celda fuera de España devuelve un aviso, no una cifra. La meteo se pide
solo para los 3 dias de la ventana.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```

---

## Task 4: Open-Meteo sin relleno silencioso y con respaldo de pronóstico

`fetch_climate_window` sustituye hoy cada hueco por un valor verosímil: 20 °C de media, 25 de máxima, 40 % de humedad, 5 m/s de viento, 1013,25 hPa. El archivo de Open-Meteo contesta HTTP 200 con `null` cuando no tiene un día, así que eso no es una rareza. Se quita, y los días que el archivo no tenga se piden al pronóstico, diciéndolo.

**Lo medido** (20-11-2026, 18:30, punto 40,0 N 4,0 O), para no repetirlo: el archivo devolvió completos los 13 días pedidos, incluido el propio día 20; con `end_date` de mañana contesta `HTTP 400 "Parameter 'end_date' is out of allowed range from 1940-01-01 to 2026-11-20"`; el pronóstico acepta `start_date` desde hoy − 93 días (`"… out of allowed range from 2026-08-19 to 2026-12-05"`), pero para el 20-08 devolvió HTTP 200 con todo en `null`.

**Files:**
- Modify: `src/api/data_fetcher.py`, `tests/ayudas_api.py`, `tests/test_data_fetcher.py`, `tests/test_higiene_fetcher.py`
- Create: `tests/test_meteo_reciente.py`

**Interfaces:**
- Produces, en `src.api.data_fetcher`:
  - `URL_ARCHIVO`, `URL_PRONOSTICO`, `DIAS_ATRAS_PRONOSTICO = 92`, `HORAS_MINIMAS_DE_VIENTO = 6`
  - `class MeteoIncompleta(ValueError)`
  - `async _pedir_open_meteo(url, lat, lon, inicio: date, fin: date) -> dict` (la única función que toca la red; los tests la sustituyen)
  - `async fetch_climate_window(lat, lon, end_date: str, n_days=7, hoy: date | None = None) -> list[dict]` — un registro por día, con las claves de siempre más `"fuente": "archivo" | "pronóstico"`. Lanza `MeteoIncompleta` si falta un día.
- Se retira `_coalesce`.

- [ ] **Paso 1: Escribir los tests, `tests/test_meteo_reciente.py`**

```python
"""La meteo de Open-Meteo: sin relleno silencioso y con respaldo de pronostico.

Defecto que fija este fichero: `fetch_climate_window` sustituia cada hueco por
un valor verosimil -- 20 grados de media, 25 de maxima, 40 % de humedad, 5 m/s
de viento -- y la prediccion salia igual, con datos que nadie habia medido. El
archivo de Open-Meteo contesta HTTP 200 con `null` cuando no tiene un dia, asi
que ese camino no era una rareza: era lo que pasaba con los dias recientes.

Nada de esto toca la red: `_pedir_open_meteo` se sustituye por un doble.
"""
import asyncio
import datetime

import pytest

from src.api import data_fetcher as df

HOY = datetime.date(2026, 11, 20)


def _carga(dias, sin_dato=(), horas=24, **cambios):
    """Respuesta de Open-Meteo para `dias` (ISO). Los de `sin_dato` llegan en null."""
    def serie(valor):
        return [None if d in sin_dato else valor for d in dias]

    diario = {
        "time": list(dias),
        "temperature_2m_mean": serie(12.0), "temperature_2m_max": serie(17.0),
        "temperature_2m_min": serie(7.0),
        "relative_humidity_2m_min": serie(55.0), "relative_humidity_2m_max": serie(90.0),
        "precipitation_sum": serie(0.0), "surface_pressure_mean": serie(955.0),
    }
    for campo, valores in cambios.items():
        diario[campo] = valores
    marcas, velocidad, direccion = [], [], []
    for d in dias:
        for h in range(horas):
            marcas.append(f"{d}T{h:02d}:00")
            velocidad.append(None if d in sin_dato else 3.0)
            direccion.append(None if d in sin_dato else 180.0)
    return {"daily": diario,
            "hourly": {"time": marcas, "wind_speed_10m": velocidad,
                       "wind_direction_10m": direccion}}


def _doble(monkeypatch, respuestas):
    """Sustituye la peticion: `respuestas[url]` es una funcion `(inicio, fin) -> carga`."""
    llamadas = []

    async def pedir(url, lat, lon, inicio, fin):
        llamadas.append((url, inicio.isoformat(), fin.isoformat()))
        return respuestas[url](inicio, fin)

    monkeypatch.setattr(df, "_pedir_open_meteo", pedir)
    return llamadas


def _dias(inicio, fin):
    n = (fin - inicio).days + 1
    return [(inicio + datetime.timedelta(days=i)).isoformat() for i in range(n)]


def _ventana(fin="2026-11-19", n=3):
    return asyncio.run(df.fetch_climate_window(40.0, -4.0, fin, n, hoy=HOY))


def test_con_el_archivo_completo_no_se_pide_nada_mas(monkeypatch):
    llamadas = _doble(monkeypatch, {
        df.URL_ARCHIVO: lambda a, b: _carga(_dias(a, b)),
    })

    registros = _ventana()

    assert llamadas == [(df.URL_ARCHIVO, "2026-11-17", "2026-11-19")]
    assert [r["date"] for r in registros] == ["2026-11-17", "2026-11-18", "2026-11-19"]
    assert {r["fuente"] for r in registros} == {"archivo"}


def test_lo_que_el_archivo_no_tiene_se_pide_al_pronostico_y_se_dice(monkeypatch):
    llamadas = _doble(monkeypatch, {
        df.URL_ARCHIVO: lambda a, b: _carga(_dias(a, b), sin_dato={"2026-11-18", "2026-11-19"}),
        df.URL_PRONOSTICO: lambda a, b: _carga(_dias(a, b), temperature_2m_mean=[30.0, 31.0]),
    })

    registros = _ventana()

    # Al pronostico solo se le piden los dias que faltan.
    assert llamadas[1] == (df.URL_PRONOSTICO, "2026-11-18", "2026-11-19")
    assert [r["fuente"] for r in registros] == ["archivo", "pronóstico", "pronóstico"]
    assert [r["t2m_mean"] for r in registros] == [12.0, 30.0, 31.0]


def test_si_tampoco_esta_en_el_pronostico_se_para_nombrando_el_dia(monkeypatch):
    _doble(monkeypatch, {
        df.URL_ARCHIVO: lambda a, b: _carga(_dias(a, b), sin_dato={"2026-11-19"}),
        df.URL_PRONOSTICO: lambda a, b: _carga(_dias(a, b), sin_dato={"2026-11-19"}),
    })

    with pytest.raises(df.MeteoIncompleta, match="19/11/2026"):
        _ventana()


def test_un_hueco_antiguo_no_se_pide_al_pronostico(monkeypatch):
    """Medido el 20-11-2026: el pronostico acepta fechas de hace tres meses y
    las contesta con HTTP 200 y todo en null. Pedirlas es gastar una peticion
    para llegar al mismo error."""
    llamadas = _doble(monkeypatch, {
        df.URL_ARCHIVO: lambda a, b: _carga(_dias(a, b), sin_dato={"2025-03-10"}),
    })

    with pytest.raises(df.MeteoIncompleta, match="10/03/2025"):
        _ventana(fin="2025-03-10")
    assert [url for url, _, _ in llamadas] == [df.URL_ARCHIVO]


def test_un_cero_de_verdad_no_es_un_hueco(monkeypatch):
    """0,0 grados y 0,0 mm son datos. `x or defecto` los convertia en 20 grados. [V-D]"""
    _doble(monkeypatch, {
        df.URL_ARCHIVO: lambda a, b: _carga(_dias(a, b),
                                            temperature_2m_mean=[0.0, 0.0, 0.0]),
    })

    registros = _ventana()

    assert [r["t2m_mean"] for r in registros] == [0.0, 0.0, 0.0]
    assert [r["total_precipitation_mean"] for r in registros] == [0.0, 0.0, 0.0]


def test_un_solo_campo_en_null_descalifica_el_dia_entero(monkeypatch):
    """Antes una presion ausente se convertia en 1013,25 hPa, el nivel del mar,
    para una celda que puede estar a 1.500 m."""
    llamadas = _doble(monkeypatch, {
        df.URL_ARCHIVO: lambda a, b: _carga(_dias(a, b),
                                            surface_pressure_mean=[955.0, 955.0, None]),
        df.URL_PRONOSTICO: lambda a, b: _carga(_dias(a, b), surface_pressure_mean=[940.0]),
    })

    registros = _ventana()

    assert llamadas[1] == (df.URL_PRONOSTICO, "2026-11-19", "2026-11-19")
    assert registros[-1]["surface_pressure_mean"] == 940.0
    assert registros[-1]["fuente"] == "pronóstico"


def test_un_dia_con_cinco_horas_de_viento_no_vale(monkeypatch):
    _doble(monkeypatch, {
        df.URL_ARCHIVO: lambda a, b: _carga(_dias(a, b), horas=5),
        df.URL_PRONOSTICO: lambda a, b: _carga(_dias(a, b), horas=5),
    })

    with pytest.raises(df.MeteoIncompleta):
        _ventana()


def test_el_viento_se_agrupa_por_fecha_no_por_bloques_de_24(monkeypatch):
    """El dia del cambio de hora no tiene 24 horas. Cortando a ciegas de 24 en
    24, la hora que sobra o que falta desplaza todos los dias siguientes."""
    def archivo(a, b):
        carga = _carga(_dias(a, b))
        horas = carga["hourly"]
        # Al primer dia se le quita su ultima hora: quedan 23.
        del horas["time"][23], horas["wind_speed_10m"][23], horas["wind_direction_10m"][23]
        # El segundo dia sopla a 9 m/s todo el dia.
        for i, marca in enumerate(horas["time"]):
            if marca.startswith("2026-11-18"):
                horas["wind_speed_10m"][i] = 9.0
        return carga

    _doble(monkeypatch, {df.URL_ARCHIVO: archivo})

    registros = _ventana()

    assert [r["wind_speed_mean"] for r in registros] == [3.0, 9.0, 3.0]


def test_el_rango_termico_es_maxima_menos_minima(monkeypatch):
    _doble(monkeypatch, {df.URL_ARCHIVO: lambda a, b: _carga(_dias(a, b))})
    assert _ventana()[0]["t2m_range"] == 10.0


def test_una_ventana_que_acaba_hoy_no_pide_al_archivo_mas_alla_de_hoy(monkeypatch):
    """El archivo contesta HTTP 400 si `end_date` pasa de hoy (medido)."""
    llamadas = _doble(monkeypatch, {df.URL_ARCHIVO: lambda a, b: _carga(_dias(a, b))})

    _ventana(fin="2026-11-20")

    assert llamadas == [(df.URL_ARCHIVO, "2026-11-18", "2026-11-20")]
```

- [ ] **Paso 2: Ejecutarlos y verificar que fallan**

Run: `$PY -m pytest tests/test_meteo_reciente.py -q`
Expected: 10 failed — `AttributeError: … has no attribute '_pedir_open_meteo'` (o `URL_ARCHIVO`).

- [ ] **Paso 3: Borrar `_coalesce` de `src/api/data_fetcher.py`**

La función entera, con su docstring (`def _coalesce(value, default):` … `return default if value is None else value`).

- [ ] **Paso 4: Sustituir `fetch_climate_window`**

Desde `async def fetch_climate_window(` hasta la línea anterior a `def compute_fwi_window(`, poner:

```python
URL_ARCHIVO = "https://archive-api.open-meteo.com/v1/archive"
URL_PRONOSTICO = "https://api.open-meteo.com/v1/forecast"

# Hasta donde llega hacia atras el endpoint de pronostico. Medido el
# 20-11-2026: acepta `start_date` desde hoy - 93 dias, pero mas alla de las
# ultimas semanas contesta HTTP 200 con todos los valores en null. Por eso el
# limite no basta y cada dia se comprueba campo a campo.
DIAS_ATRAS_PRONOSTICO = 92

_DIARIAS = (
    "temperature_2m_mean", "temperature_2m_max", "temperature_2m_min",
    "relative_humidity_2m_min", "relative_humidity_2m_max",
    "precipitation_sum", "surface_pressure_mean",
)

# Horas con velocidad Y direccion que hacen falta para dar por bueno el viento
# de un dia. Es el mismo criterio que `FRACCION_MINIMA_DE_HORAS` de
# src/ingesta/clms.py (un cuarto del dia): una media de una sola hora tiene la
# misma pinta que la de 24 y no significa lo mismo.
HORAS_MINIMAS_DE_VIENTO = 6


class MeteoIncompleta(ValueError):
    """Open-Meteo no tiene todos los datos de algun dia de la ventana.

    Hereda de `ValueError` porque es lo que la API ya convierte en un aviso
    para el usuario. Antes este caso no existia: cada hueco se sustituia por
    un valor verosimil (20 grados, 40 % de humedad, 5 m/s) y la prediccion
    salia con datos que nadie habia medido.
    """


async def _pedir_open_meteo(url: str, lat: float, lon: float,
                            inicio: datetime.date, fin: datetime.date) -> dict:
    """Una peticion a Open-Meteo. Separada para poder sustituirla en los tests."""
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": inicio.isoformat(), "end_date": fin.isoformat(),
        "daily": list(_DIARIAS),
        "hourly": ["wind_speed_10m", "wind_direction_10m"],
        "wind_speed_unit": "ms", "timezone": "Europe/Madrid",
    }
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(url, params=params)
        resp.raise_for_status()
        return resp.json()


def _registros_completos(data: dict, fuente: str) -> dict:
    """`{dia ISO: registro}` solo para los dias que llegan ENTEROS.

    Un dia al que le falta cualquier campo diario, o que no llega a
    `HORAS_MINIMAS_DE_VIENTO` horas de viento emparejadas, no sale: quien
    llama decide si lo pide a otro endpoint o si se para.
    """
    daily = data.get("daily") or {}
    hourly = data.get("hourly") or {}
    dias = daily.get("time") or []

    # El viento se agrupa por la fecha de cada hora, no por bloques de 24: un
    # dia de cambio de hora no tiene 24, y cortar a ciegas desplazaria todos
    # los dias siguientes.
    viento = {}
    for marca, vel, direccion in zip(hourly.get("time") or [],
                                     hourly.get("wind_speed_10m") or [],
                                     hourly.get("wind_direction_10m") or []):
        viento.setdefault(marca[:10], ([], []))
        viento[marca[:10]][0].append(vel)
        viento[marca[:10]][1].append(direccion)

    salida = {}
    for i, dia in enumerate(dias):
        diario = {}
        for campo in _DIARIAS:
            serie = daily.get(campo) or []
            diario[campo] = serie[i] if i < len(serie) else None
        if any(valor is None for valor in diario.values()):
            continue
        spd, dirs = _paired_hourly(*viento.get(dia, ([], [])))
        if len(spd) < HORAS_MINIMAS_DE_VIENTO:
            continue
        tmax, tmin = diario["temperature_2m_max"], diario["temperature_2m_min"]
        salida[dia] = {
            "date": dia,
            # "archivo" o "pronóstico": viaja hasta la hoja de condiciones.
            "fuente": fuente,
            "t2m_mean": diario["temperature_2m_mean"],
            "t2m_max": tmax,
            "t2m_range": tmax - tmin,
            "RH_min": diario["relative_humidity_2m_min"],
            "RH_max": diario["relative_humidity_2m_max"],
            "wind_speed_mean": float(np.mean(spd)),
            "wind_speed_max": float(np.max(spd)),
            "wind_direction_mean": _circular_mean_deg(dirs),
            "wind_direction_at_max_speed": float(dirs[int(np.argmax(spd))]),
            # Open-Meteo devuelve hPa. El datacubo también: ver
            # surface_pressure_mean en src/features.py (mediana medida
            # 947.4 hPa). Ya coinciden en unidades -- NO multiplicar por
            # 100 aquí, eso convertiría hPa en Pa y desalinearía el canal
            # respecto a lo que el entrenamiento vio. [F-07, Amendment 2]
            "surface_pressure_mean": diario["surface_pressure_mean"],
            "total_precipitation_mean": diario["precipitation_sum"],
        }
    return salida


async def fetch_climate_window(lat: float, lon: float, end_date: str, n_days: int = 7,
                               hoy: datetime.date | None = None) -> list[dict]:
    """La meteo de los `n_days` dias que acaban en `end_date`, uno por dia.

    Primero el archivo (reanalisis). Los dias que el archivo no tenga enteros
    se piden al endpoint de pronostico, y cada registro dice de cual de los
    dos sale. Si despues de eso falta algo, se lanza `MeteoIncompleta`: aqui
    no se rellena nada con un valor supuesto.

    Medido el 20-11-2026 a las 18:30 sobre (40,0 N, 4,0 O): el archivo
    devolvia los 13 dias pedidos completos, hasta el propio dia 20 incluido,
    y rechaza con HTTP 400 un `end_date` posterior a hoy. O sea que el
    respaldo de pronostico casi nunca hara falta, pero cuando haga falta el
    fallo del archivo es silencioso (HTTP 200 con null), y por eso se mira.
    """
    hoy = hoy or datetime.date.today()
    fin = datetime.date.fromisoformat(end_date)
    inicio = fin - datetime.timedelta(days=n_days - 1)
    dias = [(inicio + datetime.timedelta(days=i)).isoformat() for i in range(n_days)]

    por_dia = {}
    if inicio <= hoy:
        datos = await _pedir_open_meteo(URL_ARCHIVO, lat, lon, inicio, min(fin, hoy))
        por_dia.update(_registros_completos(datos, "archivo"))

    faltan = [d for d in dias if d not in por_dia]
    limite = hoy - datetime.timedelta(days=DIAS_ATRAS_PRONOSTICO)
    if faltan and datetime.date.fromisoformat(faltan[0]) >= limite:
        datos = await _pedir_open_meteo(
            URL_PRONOSTICO, lat, lon,
            datetime.date.fromisoformat(faltan[0]), datetime.date.fromisoformat(faltan[-1]))
        for dia, registro in _registros_completos(datos, "pronóstico").items():
            por_dia.setdefault(dia, registro)

    faltan = [d for d in dias if d not in por_dia]
    if faltan:
        legibles = ", ".join(datetime.date.fromisoformat(d).strftime("%d/%m/%Y") for d in faltan)
        raise MeteoIncompleta(
            f"Open-Meteo no tiene la meteorología completa del {legibles}. "
            "No se rellena con un valor supuesto: sin esos días no hay predicción."
        )
    return [por_dia[d] for d in dias]
```

- [ ] **Paso 5: Que la hoja diga de cuál de los dos sale**

En `_variables_de_la_hoja`, la línea

```python
            fila.update(fuente="Open-Meteo · archivo", fecha_dato=clima["date"],
```

pasa a ser

```python
            fila.update(fuente="Open-Meteo · " + clima["fuente"], fecha_dato=clima["date"],
```

- [ ] **Paso 6: Poner la `fuente` en los tres climas falsos de los tests**

En `tests/ayudas_api.py`, dentro de `registros_de_clima`:

```python
            "date": dia.isoformat(), "fuente": "archivo",
```

En `tests/test_data_fetcher.py` y en `tests/test_higiene_fetcher.py`, dentro de sus `_fake_climate_records`:

```python
            "date": d.isoformat(), "fuente": "archivo",
```

- [ ] **Paso 7: Quitar el test de `_coalesce`**

En `tests/test_data_fetcher.py`, la línea de import pasa a ser

```python
from src.api.data_fetcher import _circular_mean_deg, _paired_hourly, _calendar_block
```

y se borra `test_coalesce_keeps_a_real_zero` entero. Lo que protegía (un 0,0 real no es un hueco) lo cubre ahora `test_un_cero_de_verdad_no_es_un_hueco`.

- [ ] **Paso 8: Ejecutar los tests**

Run: `$PY -m pytest tests/test_meteo_reciente.py -q`
Expected: 10 passed.

Run: `$PY -m pytest tests/test_api_ignicion.py tests/test_data_fetcher.py tests/test_grid.py tests/test_inference_loading.py tests/test_higiene_fetcher.py tests/test_api_propagacion_retirada.py tests/test_procedencia.py tests/test_consulta.py tests/test_meteo_reciente.py -q`
Expected: 90 passed (`test_data_fetcher.py` baja de 19 a 18).

Run: `grep -n "_coalesce" -r src tests`
Expected: sin resultados.

- [ ] **Paso 9: [OPERATIVA — la ejecuta el controlador] Volver a medir el archivo**

Una sola petición, para saber si hoy el archivo sigue llegando al día (necesita red; no toca el disco):

```bash
curl -s "https://archive-api.open-meteo.com/v1/archive?latitude=40.0&longitude=-4.0&start_date=$(date -v-6d +%F)&end_date=$(date +%F)&daily=temperature_2m_mean,surface_pressure_mean&timezone=Europe%2FMadrid" \
  | $PY -c "import json,sys; d=json.load(sys.stdin)['daily']; print(list(zip(d['time'], d['temperature_2m_mean'], d['surface_pressure_mean'])))"
```

Expected: siete días con valores. Si alguno sale `None`, no hay que cambiar nada: es el caso para el que existe el respaldo de pronóstico. Se apunta en el ledger qué días faltaban.

- [ ] **Paso 10: Commit**

```bash
git add src/api/data_fetcher.py tests/test_meteo_reciente.py tests/ayudas_api.py \
        tests/test_data_fetcher.py tests/test_higiene_fetcher.py
git commit -m "$(cat <<'EOF'
fix(api): la meteo que falta no se inventa

fetch_climate_window sustituia cada hueco de Open-Meteo por un valor
verosimil (20 grados, 40 % de humedad, 5 m/s, 1013 hPa) y la prediccion salia
igual. Ahora un dia vale solo si llega entero; lo que el archivo no tenga se
pide al pronostico, cada registro dice de cual de los dos sale, y si aun asi
falta algo se para nombrando el dia.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```

---

## Task 5: La API arranca y avisa sin el disco externo

Hoy, con el disco externo desmontado, no se puede importar nada de `src`: `src/__init__.py` importa `src.config`, que hace `PROCESSED_DIR = processed_dir()` al importar, y `processed_dir()` lanza si el volumen de `IBERFIRE_PROCESSED_DIR` no está. `data_fetcher` resuelve además la ruta de las estadísticas al importar, y `get_datacube` se traga el fallo y devuelve `None`.

Después de esta tarea la API arranca sin el disco, y una consulta que necesite el cubo devuelve un aviso que lo dice.

**Files:**
- Modify: `src/paths.py`, `src/config.py`, `src/api/data_fetcher.py`, `src/api/consulta.py`, `.gitignore`
- Create: `tests/test_sin_disco.py`

**Interfaces:**
- Produces, en `src.paths`: `LOCAL_DIR_ENV = "IBERFIRE_LOCAL_DIR"` y `local_dir() -> Path` (`data/local` por defecto; lo crea).
- Produces, en `src.config`: `PROCESSED_DIR` y `STATS_PATH` siguen existiendo, pero se resuelven al pedirlos.
- Produces, en `src.api.data_fetcher`:
  - `IGNITION_STATS_PATH = None` (los tests la fijan a una ruta) y `_ruta_de_estadisticas() -> Path`
  - `class CuboNoDisponible(RuntimeError)`, `mensaje_sin_cubo() -> str`, `cubo_accesible() -> bool`, `olvidar_cubo() -> None`
  - `get_datacube()` lanza `CuboNoDisponible` en vez de devolver `None`.
- Produces, en `src.api.consulta`: `async _tensor_de(fuente, lat, lon, ultimo: date)`, que traduce un fallo de lectura del cubo a `CuboNoDisponible`.

- [ ] **Paso 1: Escribir los tests, `tests/test_sin_disco.py`**

```python
"""La API tiene que arrancar, y decir lo que pasa, con el disco externo desmontado.

El disco externo de este proyecto se desconecta cuando va cargado y otras
sesiones entrenan sobre el. Hasta el 20-11-2026 eso tumbaba la API entera:

  - `src/__init__.py` importa `src.config`, que hacia `PROCESSED_DIR =
    processed_dir()` al importar, y `processed_dir()` lanza si el volumen no
    esta. No se podia importar nada de `src`.
  - `data_fetcher` resolvia la ruta de las estadisticas tambien al importar.
  - `get_datacube` se tragaba el fallo y devolvia `None`.
"""
import asyncio
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src import features as F
from src.api import consulta
from src.api import data_fetcher as df
from src.paths import LOCAL_DIR_ENV, PROCESSED_DIR_ENV, PROJECT_ROOT, local_dir
from tests.ayudas_api import LAT, LON

SIN_MONTAR = "/Volumes/DiscoQueNoExiste"


def _stats(valor=1.0):
    return json.dumps({n: {"mean": 0.0, "std": valor} for n in F.IGNITION_CHANNELS})


# --- Arranque ---

def test_la_api_se_importa_con_el_disco_externo_desmontado(tmp_path):
    """En un proceso aparte: lo que se prueba es el IMPORT, y en este proceso
    `src` ya esta importado."""
    entorno = {**os.environ,
               PROCESSED_DIR_ENV: f"{SIN_MONTAR}/datos",
               "DATACUBE_PATH": f"{SIN_MONTAR}/IberFire.nc",
               LOCAL_DIR_ENV: str(tmp_path)}
    r = subprocess.run([sys.executable, "-c", "import src.api.main"],
                       cwd=PROJECT_ROOT, env=entorno, capture_output=True,
                       text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]


def _config_sin_materializar(monkeypatch):
    """`src.config` sin `PROCESSED_DIR` ni `STATS_PATH` como atributos reales.

    Otros tests de la suite hacen `monkeypatch.setattr(config, "PROCESSED_DIR",
    ...)`. Al deshacerlo, monkeypatch restaura el valor anterior CON `setattr`,
    y el nombre deja de pasar por `__getattr__` para el resto del proceso. Sin
    quitarlo aqui, estos tests dependerian del orden en que corre la suite.
    """
    from src import config

    for nombre in ("PROCESSED_DIR", "STATS_PATH"):
        monkeypatch.delitem(vars(config), nombre, raising=False)
    return config


def test_processed_dir_sigue_fallando_para_quien_lo_usa(monkeypatch):
    """Lo que se aplaza es el momento del fallo, no el fallo: un script de
    entrenamiento con el disco desmontado tiene que seguir parandose."""
    config = _config_sin_materializar(monkeypatch)

    monkeypatch.setenv(PROCESSED_DIR_ENV, f"{SIN_MONTAR}/datos")
    with pytest.raises(RuntimeError, match="montado"):
        config.PROCESSED_DIR
    with pytest.raises(RuntimeError, match="montado"):
        config.STATS_PATH


def test_processed_dir_y_stats_path_siguen_existiendo(monkeypatch, tmp_path):
    config = _config_sin_materializar(monkeypatch)

    monkeypatch.setenv(PROCESSED_DIR_ENV, str(tmp_path / "datos"))
    assert config.PROCESSED_DIR == tmp_path / "datos"
    assert config.STATS_PATH == tmp_path / "datos" / "iberfire_normalization_stats.pkl"
    with pytest.raises(AttributeError):
        config.NO_EXISTE


# --- local_dir ---

def test_local_dir_esta_dentro_del_repo_por_defecto(monkeypatch):
    monkeypatch.delenv(LOCAL_DIR_ENV, raising=False)
    assert local_dir() == PROJECT_ROOT / "data" / "local"


def test_local_dir_se_puede_mover_y_se_crea(monkeypatch, tmp_path):
    monkeypatch.setenv(LOCAL_DIR_ENV, str(tmp_path / "otro" / "sitio"))
    assert local_dir() == tmp_path / "otro" / "sitio"
    assert local_dir().is_dir()


def test_local_dir_no_sigue_a_processed_dir(monkeypatch, tmp_path):
    """Existe para NO depender del volumen de los datos pesados."""
    monkeypatch.delenv(LOCAL_DIR_ENV, raising=False)
    monkeypatch.setenv(PROCESSED_DIR_ENV, f"{SIN_MONTAR}/datos")
    assert local_dir() == PROJECT_ROOT / "data" / "local"


# --- Estadisticas ---

@pytest.fixture
def rutas(monkeypatch, tmp_path):
    """Un 'disco externo' y un directorio local, los dos en tmp_path."""
    externo, interno = tmp_path / "externo", tmp_path / "interno"
    externo.mkdir()
    interno.mkdir()
    monkeypatch.setenv(PROCESSED_DIR_ENV, str(externo))
    monkeypatch.setenv(LOCAL_DIR_ENV, str(interno))
    monkeypatch.setattr(df, "IGNITION_STATS_PATH", None)
    monkeypatch.setattr(df, "__ignition_stats_cache", None)
    return externo, interno


def test_con_el_disco_montado_mandan_las_estadisticas_del_entrenamiento(rutas):
    externo, _ = rutas
    (externo / "ignition_stats.json").write_text(_stats())
    assert df._ruta_de_estadisticas() == externo / "ignition_stats.json"


def test_sin_el_disco_se_usa_la_copia_local(rutas, monkeypatch):
    _, interno = rutas
    (interno / "ignition_stats.json").write_text(_stats())
    monkeypatch.setenv(PROCESSED_DIR_ENV, f"{SIN_MONTAR}/datos")

    assert df._ruta_de_estadisticas() == interno / "ignition_stats.json"
    assert len(df._load_ignition_stats()) == len(F.IGNITION_CHANNELS)


def test_una_copia_que_no_coincide_con_el_original_para_la_api(rutas):
    """Normalizar con unas cifras y haber entrenado con otras no da ningun
    error: da probabilidades distintas, en silencio."""
    externo, interno = rutas
    (externo / "ignition_stats.json").write_text(_stats(1.0))
    (interno / "ignition_stats.json").write_text(_stats(2.0))

    with pytest.raises(RuntimeError, match="no coinciden"):
        df._ruta_de_estadisticas()


def test_sin_disco_y_sin_copia_el_error_dice_como_arreglarlo(rutas, monkeypatch):
    monkeypatch.setenv(PROCESSED_DIR_ENV, f"{SIN_MONTAR}/datos")
    with pytest.raises(RuntimeError, match="copia_local_api"):
        df._load_ignition_stats()


# --- El cubo ---

def test_sin_el_cubo_get_datacube_lo_dice(monkeypatch):
    monkeypatch.setattr(df, "__datacube", None)
    monkeypatch.setattr(df, "DATACUBE_PATH", f"{SIN_MONTAR}/IberFire.nc")

    with pytest.raises(df.CuboNoDisponible, match="disco externo"):
        df.get_datacube()


def test_una_consulta_del_cubo_sin_disco_es_un_aviso_claro(monkeypatch):
    monkeypatch.setattr(df, "__datacube", None)
    monkeypatch.setattr(df, "DATACUBE_PATH", f"{SIN_MONTAR}/IberFire.nc")

    r = asyncio.run(consulta.responder_ignicion(
        LAT, LON, "2024-08-15", hoy=datetime.date(2026, 11, 20)))

    assert set(r) == {"error"}
    assert "disco externo" in r["error"]
    assert "NoneType" not in r["error"]


def test_si_el_disco_se_va_con_el_cubo_abierto_se_dice_y_se_suelta(
        monkeypatch, synthetic_datacube):
    """El `Dataset` abierto sobrevive a la desconexion y cada lectura falla
    con un error de netCDF que no nombra el disco."""
    class CuboRoto:
        """Se deja situar y falla al leer, como un fichero que ya no esta."""
        sizes = synthetic_datacube.sizes
        x, y = synthetic_datacube.x, synthetic_datacube.y
        time = synthetic_datacube.time
        cerrado = False

        def __getitem__(self, nombre):
            raise OSError("NetCDF: HDF error")

        def close(self):
            CuboRoto.cerrado = True

    roto = CuboRoto()
    monkeypatch.setattr(df, "__datacube", roto)
    monkeypatch.setattr(df, "DATACUBE_PATH", f"{SIN_MONTAR}/IberFire.nc")

    r = asyncio.run(consulta.responder_ignicion(
        LAT, LON, "2020-06-16", hoy=datetime.date(2026, 11, 20)))

    assert set(r) == {"error"}
    assert "disco externo" in r["error"]
    assert "HDF" not in r["error"]
    assert CuboRoto.cerrado, "el cubo roto se cierra"
    assert getattr(df, "__datacube") is None, "y se olvida, para reabrirlo al volver el disco"
```

- [ ] **Paso 2: Ejecutarlos y verificar que fallan**

Run: `$PY -m pytest tests/test_sin_disco.py -q`
Expected: FAIL al importar — `ImportError: cannot import name 'LOCAL_DIR_ENV' from 'src.paths'`.

- [ ] **Paso 3: Añadir `local_dir()` a `src/paths.py`**

Justo antes de `def require_free_space(`:

```python
LOCAL_DIR_ENV = "IBERFIRE_LOCAL_DIR"


def local_dir() -> Path:
    """Datos pequenyos que la API necesita SIN el disco externo. Siempre interno.

    Es lo contrario de `processed_dir()`: aquel puede irse a otro volumen
    porque guarda decenas de GB; este guarda megas y existe justo para no
    depender de ese volumen. Aqui viven la copia de `ignition_stats.json` y
    el recorte diario de satelite y FWI (ver src/ingesta/recorte.py).

    Por defecto `data/local` dentro del repo, que esta en .gitignore. Se puede
    mover con IBERFIRE_LOCAL_DIR, por ejemplo para que un worktree y el arbol
    principal compartan el mismo recorte.
    """
    raw = os.getenv(LOCAL_DIR_ENV)
    path = Path(raw) if raw else PROJECT_ROOT / "data" / "local"
    path.mkdir(parents=True, exist_ok=True)
    return path
```

- [ ] **Paso 4: Hacer perezosos `PROCESSED_DIR` y `STATS_PATH` en `src/config.py`**

Sustituir el bloque `# Rutas específicas` (las cinco líneas que van de `DATACUBE_PATH = …` a `MODEL_SAVE_PATH = …`) por:

```python
# Rutas específicas
DATACUBE_PATH = os.getenv("DATACUBE_PATH", str(DATA_DIR / "IberFire.nc"))
MODEL_SAVE_PATH = Path(os.getenv("IGNITION_MODEL_PATH",
                                 MODELS_DIR / "ignition_convlstm_v2.pth"))


def __getattr__(nombre):
    """`PROCESSED_DIR` y `STATS_PATH`, resueltos al USARLOS y no al importar.

    Eran dos constantes de modulo: `PROCESSED_DIR = processed_dir()`. Como
    `src/__init__.py` importa este fichero, y `processed_dir()` lanza si
    IBERFIRE_PROCESSED_DIR apunta a un volumen sin montar, con el disco
    externo desconectado no se podia importar NADA de `src` -- tampoco la
    API, que para las fechas posteriores al cubo no necesita ese disco.

    Con `__getattr__` de modulo (PEP 562) los dos nombres siguen existiendo
    para quien los pide (`config.PROCESSED_DIR`, `from src.config import
    STATS_PATH`) y siguen fallando igual de alto si el disco no esta, pero
    solo le fallan a quien de verdad los usa.
    """
    if nombre == "PROCESSED_DIR":
        return processed_dir()
    if nombre == "STATS_PATH":
        return processed_dir() / 'iberfire_normalization_stats.pkl'
    raise AttributeError(f"module {__name__!r} has no attribute {nombre!r}")
```

El `from src.paths import processed_dir` del principio del fichero se queda: lo usa `__getattr__`.

- [ ] **Paso 5: Ignorar `data/local/`**

En `.gitignore`, debajo de la línea `data/processed/`:

```
data/local/
```

- [ ] **Paso 6: `data_fetcher.py` deja de resolver rutas al importar**

El import de `src.paths` pasa a ser:

```python
from src.paths import local_dir, processed_dir
```

Y se sustituye todo desde `SCALER_PATH = processed_dir() / "scaler.pkl"` hasta la línea anterior a `# --- CLIMATE FETCHING ---` (son `SCALER_PATH`, `IGNITION_STATS_PATH` con su comentario, `__ignition_stats_cache`, `get_scaler` y `get_datacube`) por:

```python
# Estadísticas de normalización de ignición: el mismo archivo que usa el
# entrenamiento (scripts/compute_ignition_stats.py). `None` significa "resolver
# al usarlas" (ver `_ruta_de_estadisticas`); los tests la fijan a mano.
#
# Antes era `processed_dir() / "ignition_stats.json"` evaluado AL IMPORTAR, y
# `processed_dir()` lanza si el disco externo no esta montado: la API no
# arrancaba sin el disco ni siquiera para las fechas que no lo necesitan. [F-07]
IGNITION_STATS_PATH = None
NOMBRE_DE_ESTADISTICAS = "ignition_stats.json"

# `SPREAD_CHANNELS` y `SPREAD_STATS` (arriba) son del modelo de propagación
# heredado, no del registro: ver src/api/legacy_spread_config.py.

__ignition_stats_cache = None


class CuboNoDisponible(RuntimeError):
    """IberFire.nc no se puede abrir. Casi siempre: el disco externo no esta montado.

    Es un `RuntimeError` para que el borde de la API lo convierta en un aviso
    con su propio texto. Antes `get_datacube` se tragaba el fallo, devolvia
    `None`, y la consulta moria mas abajo con un `AttributeError` sobre `None`
    que no decia nada del disco.
    """


def mensaje_sin_cubo() -> str:
    return (
        "El datacubo está en el disco externo y ahora no está conectado "
        f"({DATACUBE_PATH}). Conecta el disco y repite la consulta."
    )


def cubo_accesible() -> bool:
    return Path(DATACUBE_PATH).exists()


def olvidar_cubo() -> None:
    """Suelta el cubo abierto, para volver a abrirlo cuando el disco regrese.

    El disco externo se desconecta con la API en marcha. El `Dataset` que
    quedaba abierto apunta a un fichero que ya no esta: cada lectura falla, y
    seguiria fallando despues de reconectar el disco si no se tirase.
    """
    global __datacube
    if __datacube is not None:
        try:
            __datacube.close()
        except Exception:   # noqa: BLE001 -- cerrar un fichero que ya no esta
            pass
    __datacube = None


def get_scaler():
    global __scaler
    if __scaler is None:
        ruta = processed_dir() / "scaler.pkl"
        if ruta.exists():
            with open(ruta, "rb") as f:
                __scaler = pickle.load(f)
        else:
            print(f"⚠️ Scaler not found at {ruta}")
    return __scaler

def get_datacube():
    global __datacube
    if __datacube is None:
        if not cubo_accesible():
            raise CuboNoDisponible(mensaje_sin_cubo())
        try:
            __datacube = xr.open_dataset(DATACUBE_PATH)
        except OSError as exc:
            raise CuboNoDisponible(mensaje_sin_cubo()) from exc
    return __datacube
```

- [ ] **Paso 7: Las estadísticas se buscan al usarlas**

Sustituir `_load_ignition_stats` entera (desde `def _load_ignition_stats() -> dict:` hasta la línea anterior a `async def get_ignition_tensor(`) por:

```python
def _ruta_de_estadisticas() -> Path:
    """De donde se leen las estadisticas: el disco externo si esta, la copia si no.

    El original (el que usa el entrenamiento) manda mientras se pueda leer.
    La copia de `local_dir()` existe para que la API funcione sin el disco
    externo, y por eso mismo puede quedarse vieja: si alguien recalcula las
    estadisticas y no repite la copia, la API normalizaria con unas cifras y
    el entrenamiento con otras. Cuando estan las dos se comparan, y si
    difieren se para nombrando las dos rutas.
    """
    if IGNITION_STATS_PATH is not None:
        return Path(IGNITION_STATS_PATH)

    copia = local_dir() / NOMBRE_DE_ESTADISTICAS
    try:
        original = processed_dir() / NOMBRE_DE_ESTADISTICAS
    except RuntimeError:
        return copia          # el volumen de IBERFIRE_PROCESSED_DIR no esta montado
    if not original.exists():
        return copia
    if copia.exists() and copia.read_bytes() != original.read_bytes():
        raise RuntimeError(
            f"Las estadísticas de normalización de {original} y su copia local "
            f"{copia} no coinciden. Una de las dos está vieja. Repite la copia "
            "con scripts/copia_local_api.py, o bórrala si ya no hace falta."
        )
    return original


def _load_ignition_stats() -> dict:
    """Las mismas estadísticas que usó el entrenamiento. Si faltan, es un error."""
    global __ignition_stats_cache
    if __ignition_stats_cache is not None:
        return __ignition_stats_cache
    ruta = _ruta_de_estadisticas()
    if not ruta.exists():
        raise RuntimeError(
            f"No están las estadísticas de normalización en {ruta}. "
            "Sin ellas el modelo recibe valores crudos (elevación ~1000, presión "
            "~1013) y satura a p≈0,99 para cualquier punto. [F-07] "
            "Genera con: python scripts/compute_ignition_stats.py --end-year 2020. "
            "Si existen pero están en el disco externo y no está conectado, hay "
            "que copiarlas antes con scripts/copia_local_api.py."
        )
    with open(ruta) as fh:
        __ignition_stats_cache = json.load(fh)
    return __ignition_stats_cache
```

- [ ] **Paso 8: Traducir un fallo de lectura del cubo, en `src/api/consulta.py`**

Sustituir `responder_ignicion` entera (desde `async def responder_ignicion(` hasta el final del fichero) por:

```python
async def _tensor_de(fuente, lat: float, lon: float, ultimo: datetime.date):
    """Situa la celda y construye el tensor: lo unico de la consulta que LEE datos.

    Va aparte para poder traducir un fallo de lectura. El disco externo se
    desconecta con la API en marcha, y la lectura que falla entonces sale de
    las tripas de netCDF ("NetCDF: HDF error") sin nombrar el disco. Si la
    fuente es el cubo y el cubo ya no esta, eso es lo que ha pasado: se dice,
    y se suelta el cubo abierto para que la consulta siguiente lo reabra si el
    disco ha vuelto. Cualquier otro fallo sigue su camino sin tocar.
    """
    try:
        fil, col, _, _ = df.situar(fuente.rejilla, lat, lon)
        if not df.en_espanya(fuente.rejilla, fil, col):
            raise ValueError(
                "Esa celda está fuera de España. El modelo solo se entrenó con "
                "celdas españolas y fuera de ellas su salida no significa nada."
            )
        return await df.get_ignition_tensor(lat, lon, ultimo.isoformat(), fuente)
    except (OSError, RuntimeError) as exc:
        if isinstance(fuente, df.FuenteCubo) and not df.cubo_accesible():
            df.olvidar_cubo()
            raise df.CuboNoDisponible(df.mensaje_sin_cubo()) from exc
        raise


async def responder_ignicion(lat: float, lon: float, fecha: str,
                             hoy: datetime.date | None = None) -> dict:
    """La respuesta de `POST /predict/ignition`. Nunca lanza: un fallo es un aviso."""
    hoy = hoy or datetime.date.today()
    try:
        objetivo = validar(lat, lon, fecha, hoy)
        ultimo = ventana_de(objetivo)
        fuente = df.fuente_para(ultimo)
        tensor, meta = await _tensor_de(fuente, lat, lon, ultimo)
        prediccion = await inference.predict_ignition(tensor, meta)
    except ValueError as exc:
        return {"error": str(exc)}
    except httpx.HTTPError as exc:
        print(f"[API ERROR] Open-Meteo no respondió (ignición): {exc!r}")
        return {"error": _SIN_METEO}
    except (RuntimeError, OSError) as exc:
        # Falta el cubo, el checkpoint, las estadisticas o los cuantiles: el
        # mensaje ya dice que falta y como se arregla. Un 500 lo taparia.
        return {"error": str(exc)}

    return {
        "probabilidad": prediccion["probabilidad"],
        "nivel": prediccion["nivel"],
        "cortes": prediccion["cortes"],
        "fecha_objetivo": objetivo.isoformat(),
        "ultimo_dia_ventana": ultimo.isoformat(),
        "ruta": meta["ruta"],
        "celda": meta["celda"],
        "variables": meta["variables"],
    }
```

- [ ] **Paso 9: Ejecutar los tests**

Run: `$PY -m pytest tests/test_sin_disco.py -q`
Expected: 13 passed. El primero tarda unos segundos: importa la API en un proceso aparte.

Run: `$PY -m pytest tests/test_api_ignicion.py tests/test_data_fetcher.py tests/test_grid.py tests/test_inference_loading.py tests/test_higiene_fetcher.py tests/test_api_propagacion_retirada.py tests/test_procedencia.py tests/test_consulta.py tests/test_meteo_reciente.py tests/test_sin_disco.py tests/test_paths.py -q`
Expected: 110 passed.

- [ ] **Paso 10: Comprobar que `config` no ha roto a nadie más**

`src/config.py` lo importan el entrenamiento y una treintena de guiones. La suite entera, sin los tests del cubo real:

Run: `$PY -m pytest -q -m "not datacube" 2>&1 | tail -5`
Expected: los 2 fallos previos de `tests/test_contrato_tta.py` y ninguno más.

- [ ] **Paso 11: Commit**

```bash
git add src/paths.py src/config.py src/api/data_fetcher.py src/api/consulta.py \
        .gitignore tests/test_sin_disco.py
git commit -m "$(cat <<'EOF'
fix(api): arrancar y avisar sin el disco externo

Con el disco desmontado no se podia importar nada de src: config resolvia
PROCESSED_DIR al importar, data_fetcher la ruta de las estadisticas tambien, y
get_datacube devolvia None. Ahora esas rutas se resuelven al usarlas, las
estadisticas tienen copia local (y si difiere del original, se para), y una
consulta que necesita el cubo devuelve un aviso que lo dice -- tambien si el
disco se va con la API en marcha.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```

---

## Task 6: El almacén del recorte diario

Lo que la API necesita después del 2024-12-31 para las cinco variables de satélite y el FWI: un fichero por variable y fecha, en la rejilla del cubo, en el disco interno. Esta tarea es el almacén y nada más: escribir, listar, «el último en o antes» y leer. Quién lo llena viene después (Task 8 con el último día del cubo; fase D con CLMS y CEMS).

El formato y sus números están en la decisión D14. Lo que hay que saber para no «simplificarlo»: sin guardar la diferencia con la celda de la izquierda, el relleno no cabe en el disco interno.

**Files:**
- Create: `src/ingesta/recorte.py`, `tests/test_recorte.py`

**Interfaces:**
- Consumes: `src.paths.local_dir` (Task 5).
- Produces, en `src.ingesta.recorte`:
  - `VARIABLES = ("NDVI", "LAI", "SWI_001", "SWI_020", "LST", "FWI")`, `EMPAQUETADO: dict[str, (escala, desplazamiento)]`, `SIN_DATO = -32768`, `FUENTE_CUBO = "IberFire"`
  - `directorio_por_defecto() -> Path` (`local_dir() / "recorte"`)
  - `ruta_item(raiz, variable, fecha) -> Path` (`<raiz>/<variable>/<AAAA-MM-DD>.nc`); `KeyError` si la variable no es del recorte
  - `escribir_item(raiz, variable, fecha, valores, y, x, fuente: str) -> Path` — atómico; `ValueError` si `valores.shape != (len(y), len(x))`
  - `fechas_disponibles(raiz, variable) -> list[date]` (ordenadas)
  - `ultimo_en_o_antes(raiz, variable, dia) -> date | None`
  - `leer_item(raiz, variable, fecha, y_s=None, y_e=None, x_s=None, x_e=None) -> (np.ndarray float32, fuente: str)`; `FileNotFoundError` si no existe
  - `tamanyo_total(raiz) -> int` (bytes)
  - `empaquetar(variable, valores) -> int16`, `desempaquetar(enteros, escala, desplazamiento) -> float32`
- `fecha` y `dia` admiten `date`, `datetime` o texto ISO.

- [ ] **Paso 1: Escribir los tests, `tests/test_recorte.py`**

```python
"""El almacen del recorte diario: un fichero por variable y fecha, en int16.

Nada de esto toca la red ni el disco externo: todo va a `tmp_path`.
"""
import datetime

import numpy as np
import pytest

from src.ingesta import recorte as R

Y = 2_079_000.0 - np.arange(8, dtype=np.float64) * 1000.0
X = 3_000_000.0 + np.arange(10, dtype=np.float64) * 1000.0


def _campo(valor=0.5):
    return np.full((len(Y), len(X)), valor, dtype=np.float32)


def _guardar(raiz, variable, fecha, valor=0.5, fuente="CLMS"):
    return R.escribir_item(raiz, variable, fecha, _campo(valor), Y, X, fuente)


# --- Ida y vuelta ---

@pytest.mark.parametrize("variable,valores", [
    ("NDVI", [-0.2, 0.0, 0.41237, 1.0]),
    ("LAI", [0.0, 2.7541, 7.999]),
    ("SWI_001", [0.0, 55.4547, 100.0]),
    ("SWI_020", [12.33]),
    ("LST", [258.6359, 300.2066, 329.0758]),
    ("FWI", [0.0, 14.457, 90.234, 150.0]),
])
def test_el_error_de_guardar_es_media_escala_como_mucho(tmp_path, variable, valores):
    escala, _ = R.EMPAQUETADO[variable]
    campo = np.resize(np.array(valores, dtype=np.float32), (len(Y), len(X)))

    R.escribir_item(tmp_path, variable, "2025-03-01", campo, Y, X, "CLMS")
    leido, _ = R.leer_item(tmp_path, variable, "2025-03-01")

    assert leido.dtype == np.float32
    assert np.abs(leido - campo).max() <= escala / 2 + 1e-6


def test_un_hueco_vuelve_como_nan_no_como_un_numero(tmp_path):
    campo = _campo(0.3)
    campo[2, 3] = np.nan
    R.escribir_item(tmp_path, "NDVI", "2025-03-01", campo, Y, X, "CLMS")

    leido, _ = R.leer_item(tmp_path, "NDVI", "2025-03-01")

    assert np.isnan(leido[2, 3])
    assert np.isnan(leido).sum() == 1


def test_lo_que_no_cabe_satura_fuera_del_rango_fisico(tmp_path):
    """Un relleno de sensor no puede dar la vuelta y aparecer como un valor
    plausible. Satura en el extremo de lo que cabe, que para todas las
    variables cae fuera del rango fisico: `clip_fill` lo recorta igual al leer."""
    from src.features import REGISTRY

    campo = _campo(300.0)
    campo[0, 0], campo[0, 1] = -8000.0, 9999.0
    R.escribir_item(tmp_path, "LST", "2025-03-01", campo, Y, X, "CLMS")

    leido, _ = R.leer_item(tmp_path, "LST", "2025-03-01")

    assert leido[0, 0] < REGISTRY["LST"].vmin
    assert leido[0, 1] > REGISTRY["LST"].vmax
    assert not np.isnan(leido[0, :2]).any(), "saturar no es lo mismo que perder el dato"


@pytest.mark.parametrize("variable", R.VARIABLES)
def test_los_extremos_de_cada_variable_caen_fuera_de_su_rango_fisico(variable):
    from src.features import REGISTRY

    escala, desplazamiento = R.EMPAQUETADO[variable]
    assert -32767 * escala + desplazamiento < REGISTRY[variable].vmin
    assert 32767 * escala + desplazamiento > REGISTRY[variable].vmax


def test_se_puede_leer_solo_una_ventana(tmp_path):
    campo = np.arange(len(Y) * len(X), dtype=np.float32).reshape(len(Y), len(X)) / 100.0
    R.escribir_item(tmp_path, "FWI", "2025-03-01", campo, Y, X, "CEMS")

    ventana, _ = R.leer_item(tmp_path, "FWI", "2025-03-01", y_s=2, y_e=5, x_s=1, x_e=4)

    assert ventana.shape == (3, 3)
    assert ventana == pytest.approx(campo[2:5, 1:4], abs=0.0501)
    entero, _ = R.leer_item(tmp_path, "FWI", "2025-03-01")
    assert np.array_equal(ventana, entero[2:5, 1:4]), "la ventana es un trozo del entero"


def test_las_diferencias_se_deshacen_bit_a_bit():
    """Tambien con saltos que desbordan 16 bits: de `SIN_DATO` al maximo y vuelta."""
    rng = np.random.default_rng(3)
    enteros = rng.integers(-32768, 32768, (6, 9)).astype(np.int16)
    enteros[2, 3:6] = R.SIN_DATO
    enteros[2, 6] = 32767

    assert np.array_equal(R._de_diferencias(R._a_diferencias(enteros)), enteros)


def test_el_item_recuerda_de_donde_sale(tmp_path):
    _guardar(tmp_path, "FWI", "2025-03-01", 12.0, fuente="CEMS")
    _guardar(tmp_path, "FWI", "2024-12-31", 12.0, fuente=R.FUENTE_CUBO)

    assert R.leer_item(tmp_path, "FWI", "2025-03-01")[1] == "CEMS"
    assert R.leer_item(tmp_path, "FWI", "2024-12-31")[1] == "IberFire"


# --- El ultimo dato en o antes ---

def test_el_ultimo_en_o_antes_nunca_es_posterior(tmp_path):
    for fecha in ("2024-12-31", "2025-03-01", "2025-03-11", "2025-03-21"):
        _guardar(tmp_path, "NDVI", fecha)

    d = datetime.date
    assert R.ultimo_en_o_antes(tmp_path, "NDVI", "2025-03-10") == d(2025, 3, 1)
    assert R.ultimo_en_o_antes(tmp_path, "NDVI", "2025-03-11") == d(2025, 3, 11)
    assert R.ultimo_en_o_antes(tmp_path, "NDVI", d(2025, 3, 20)) == d(2025, 3, 11)
    assert R.ultimo_en_o_antes(tmp_path, "NDVI", "2026-11-19") == d(2025, 3, 21)
    assert R.ultimo_en_o_antes(tmp_path, "NDVI", "2025-01-15") == d(2024, 12, 31)


def test_sin_nada_anterior_no_hay_ultimo(tmp_path):
    _guardar(tmp_path, "NDVI", "2025-03-01")

    assert R.ultimo_en_o_antes(tmp_path, "NDVI", "2025-02-28") is None
    assert R.ultimo_en_o_antes(tmp_path, "LAI", "2025-03-01") is None, "cada variable es suya"
    assert R.fechas_disponibles(tmp_path / "no_existe", "NDVI") == []


def test_un_temporal_de_una_escritura_cortada_no_cuenta(tmp_path):
    """Lo que deja un corte a mitad de escritura no puede servirse como dato."""
    _guardar(tmp_path, "NDVI", "2025-03-01")
    (tmp_path / "NDVI" / "2025-03-11.nc.tmp-4242").write_bytes(b"medio fichero")
    (tmp_path / "NDVI" / "notas.nc").write_bytes(b"no es una fecha")

    assert R.fechas_disponibles(tmp_path, "NDVI") == [datetime.date(2025, 3, 1)]


def test_si_la_escritura_falla_no_queda_ni_el_item_ni_el_temporal(tmp_path, monkeypatch):
    import xarray as xr

    def revienta(self, *args, **kwargs):
        raise OSError("disco lleno")

    monkeypatch.setattr(xr.Dataset, "to_netcdf", revienta)
    with pytest.raises(OSError):
        _guardar(tmp_path, "NDVI", "2025-03-01")

    assert list((tmp_path / "NDVI").iterdir()) == []


# --- Guardas ---

def test_una_variable_que_no_es_del_recorte_se_rechaza(tmp_path):
    with pytest.raises(KeyError, match="EMPAQUETADO"):
        R.ruta_item(tmp_path, "t2m_mean", "2025-03-01")


def test_un_campo_que_no_es_de_la_rejilla_no_se_guarda(tmp_path):
    with pytest.raises(ValueError, match="rejilla"):
        R.escribir_item(tmp_path, "NDVI", "2025-03-01", np.zeros((3, 3)), Y, X, "CLMS")


def test_leer_un_item_que_no_existe_lo_dice(tmp_path):
    with pytest.raises(FileNotFoundError, match="NDVI"):
        R.leer_item(tmp_path, "NDVI", "2025-03-01")


# --- Tamanyo: el tope de ~2 GB del diseno ---
#
# Campos sinteticos del tamanyo de la rejilla real, hechos para ser PEORES que
# los de verdad: nodos independientes entre si (un SWI real varia mucho menos
# de un nodo al vecino) y sin mar (un tercio de la rejilla real es NaN y no
# ocupa). Medido el 20-11-2026 con estos mismos campos:
#
#     SWI 0,50 MB   FWI 0,29 MB   LST 1,22 MB   NDVI (ruido puro) 1,57 MB
#
# Con los ficheros que caben en 2025-01-01..2026-09 (64 decenas de NDVI y de
# LAI, 640 dias de SWI_001, SWI_020 y LST, 690 de FWI), el peor caso suma
# 128 x 1,57 + 1280 x 0,50 + 640 x 1,22 + 690 x 0,29 = 1,82 GB. Cabe en el
# tope de 2 GB incluso asi; el guion del relleno vuelve a medirlo con los
# datos reales antes de seguir (scripts/recorte_clms.py).

N_Y, N_X = 920, 1188   # la rejilla real


def _suave(rng, celdas_por_lado, minimo, maximo):
    """Un campo de resolucion gruesa llevado a 1 km por interpolacion bilineal:
    lo que es un SWI de 12,5 km, un FWI de 0,25 grados o un LST de 3 km."""
    from scipy.ndimage import zoom

    grueso = rng.uniform(minimo, maximo, (N_Y // celdas_por_lado + 2, N_X // celdas_por_lado + 2))
    return zoom(grueso, celdas_por_lado, order=1)[:N_Y, :N_X].astype(np.float32)


@pytest.mark.parametrize("variable,celdas,rango,tope_mb", [
    ("SWI_001", 12, (0.0, 100.0), 0.60),
    ("FWI", 25, (0.0, 90.0), 0.40),
    ("LST", 3, (270.0, 330.0), 1.35),
])
def test_un_campo_interpolado_cabe_en_su_tope(tmp_path, variable, celdas, rango, tope_mb):
    rng = np.random.default_rng(7)
    y = np.arange(N_Y, dtype=np.float64)
    x = np.arange(N_X, dtype=np.float64)

    ruta = R.escribir_item(tmp_path, variable, "2025-03-01",
                           _suave(rng, celdas, *rango), y, x, "CLMS")

    assert ruta.stat().st_size / 1e6 <= tope_mb


def test_el_peor_caso_de_vegetacion_cabe_en_su_tope(tmp_path):
    """NDVI y LAI vienen de 300 m promediados a 1 km: no son rampas, y la
    diferencia no les ayuda. El peor caso es ruido puro."""
    rng = np.random.default_rng(7)
    y = np.arange(N_Y, dtype=np.float64)
    x = np.arange(N_X, dtype=np.float64)
    ruido = rng.uniform(-0.2, 1.0, (N_Y, N_X)).astype(np.float32)

    ruta = R.escribir_item(tmp_path, "NDVI", "2025-03-01", ruido, y, x, "CLMS")

    assert ruta.stat().st_size / 1e6 <= 1.80
    assert R.tamanyo_total(tmp_path) == ruta.stat().st_size


def test_guardar_las_diferencias_ahorra_de_verdad(tmp_path):
    """Sin la diferencia, este mismo SWI ocupa 1,33 MB. Si alguien la quita
    "para simplificar", el relleno deja de caber en el disco interno."""
    import xarray as xr

    rng = np.random.default_rng(7)
    y = np.arange(N_Y, dtype=np.float64)
    x = np.arange(N_X, dtype=np.float64)
    campo = _suave(rng, 12, 0.0, 100.0)

    con = R.escribir_item(tmp_path, "SWI_001", "2025-03-01", campo, y, x, "CLMS")
    sin = tmp_path / "sin_diferencias.nc"
    xr.Dataset({"v": (("y", "x"), R.empaquetar("SWI_001", campo))}).to_netcdf(
        sin, encoding={"v": {"zlib": True, "complevel": 5, "shuffle": True}})

    assert con.stat().st_size < 0.6 * sin.stat().st_size
```

- [ ] **Paso 2: Ejecutarlos y verificar que fallan**

Run: `$PY -m pytest tests/test_recorte.py -q`
Expected: FAIL al importar — `ImportError: cannot import name 'recorte' from 'src.ingesta'`.

- [ ] **Paso 3: Crear `src/ingesta/recorte.py`**

```python
"""El recorte diario: satelite y FWI posteriores al cubo, en la rejilla del cubo.

IberFire.nc acaba el 2024-12-31. Lo que la API necesita despues de esa fecha
para las cinco variables de satelite y el FWI vive aqui, en el disco INTERNO,
como un fichero por variable y fecha:

    <raiz>/<VARIABLE>/<AAAA-MM-DD>.nc

La fecha es la del DATO: la decena para NDVI y LAI (dias 1, 11 y 21), el dia
para SWI, LST y FWI. La API busca "el ultimo dato en o antes" de cada dia de
la ventana y dice de que fecha es; nunca descarga nada al vuelo.

POR QUE ENTEROS DE 16 BITS Y DIFERENCIAS
----------------------------------------
Medido en el diseno: guardar float32 sin comprimir son ~4,4 MB por fichero y
10-12 GB para la ventana 2025-2026, y el disco interno tiene entre 4 y 13 GB
libres. El tope son ~2 GB. Tres cosas lo consiguen:

  1. int16 con escala y desplazamiento (`EMPAQUETADO`). El error es media
     escala: 0,0005 de NDVI, 0,05 K de LST, 0,05 puntos de SWI y de FWI.
     Entre 0,002 y 0,005 desviaciones tipicas del canal; el SWI V4 ya difiere
     del del cubo en 0,4-0,7.
  2. Antes de comprimir se guarda la DIFERENCIA con la celda de la izquierda.
     SWI (12,5 km), FWI (0,25 grados) y LST (3 km) llegan a la rejilla de 1 km
     interpolados, o sea en rampas: el valor cambia en cada celda y deflate no
     encuentra nada que repetir, pero la diferencia es casi constante.
  3. deflate con shuffle.

La diferencia se hace en aritmetica de 16 bits con desbordamiento, que es
exacta: la suma acumulada la deshace bit a bit.

Un valor fuera de lo que cabe en 16 bits SATURA en el extremo. Los extremos
caen fuera del rango fisico de todas las variables (ver src/features.py), asi
que solo satura un valor de relleno de sensor, que `apply_transform` recorta
igualmente al leer (`clip_fill`).

Cada fichero lleva su `fuente` ("CLMS", "CEMS" o "IberFire"). La ultima es la
copia del ultimo dia del cubo, que hace de respaldo cuando no hay nada mas
nuevo: asi el respaldo no es un camino aparte, es el item mas antiguo del
mismo almacen.
"""
from __future__ import annotations

import bisect
import datetime
import os
from pathlib import Path

import numpy as np

VARIABLES = ("NDVI", "LAI", "SWI_001", "SWI_020", "LST", "FWI")

# variable -> (escala, desplazamiento). valor = entero * escala + desplazamiento.
EMPAQUETADO = {
    "NDVI": (0.001, 0.0),       # cabe -32,8 .. 32,8      (fisico: -1 .. 1)
    "LAI": (0.01, 0.0),         # cabe -327,7 .. 327,7    (fisico: 0 .. 8)
    "SWI_001": (0.1, 0.0),      # cabe -3276,7 .. 3276,7  (fisico: 0 .. 100)
    "SWI_020": (0.1, 0.0),
    "LST": (0.1, 273.15),       # cabe -3003 .. 3550 K    (fisico: 170 .. 350)
    "FWI": (0.1, 0.0),          # cabe -3276,7 .. 3276,7  (fisico: 0 .. 200)
}
SIN_DATO = -32768
_ENTERO_MIN, _ENTERO_MAX = -32767, 32767

FUENTE_CUBO = "IberFire"


def directorio_por_defecto() -> Path:
    from src.paths import local_dir
    return local_dir() / "recorte"


def _como_fecha(fecha) -> datetime.date:
    if isinstance(fecha, datetime.datetime):
        return fecha.date()
    if isinstance(fecha, datetime.date):
        return fecha
    return datetime.date.fromisoformat(str(fecha)[:10])


def _exigir_variable(variable: str) -> None:
    if variable not in EMPAQUETADO:
        raise KeyError(
            f"{variable} no es una variable del recorte. Las que hay: {VARIABLES}. "
            "Para anyadir una hay que darle su escala en EMPAQUETADO."
        )


def ruta_item(raiz, variable: str, fecha) -> Path:
    _exigir_variable(variable)
    return Path(raiz) / variable / f"{_como_fecha(fecha).isoformat()}.nc"


def empaquetar(variable: str, valores) -> np.ndarray:
    """float -> int16. NaN pasa a `SIN_DATO`; lo que no cabe, satura."""
    _exigir_variable(variable)
    escala, desplazamiento = EMPAQUETADO[variable]
    valores = np.asarray(valores, dtype=np.float64)
    enteros = np.rint((valores - desplazamiento) / escala)
    enteros = np.clip(enteros, _ENTERO_MIN, _ENTERO_MAX)
    return np.where(np.isnan(valores), SIN_DATO, enteros).astype(np.int16)


def desempaquetar(enteros, escala: float, desplazamiento: float) -> np.ndarray:
    """int16 -> float32, con NaN donde no habia dato."""
    enteros = np.asarray(enteros)
    valores = enteros.astype(np.float64) * escala + desplazamiento
    return np.where(enteros == SIN_DATO, np.nan, valores).astype(np.float32)


def _a_diferencias(enteros: np.ndarray) -> np.ndarray:
    """Cada celda menos la de su izquierda, modulo 2^16. La primera columna, tal cual."""
    salida = enteros.copy()
    salida[:, 1:] = (enteros[:, 1:].astype(np.int32)
                     - enteros[:, :-1].astype(np.int32)).astype(np.int16)
    return salida


def _de_diferencias(diferencias: np.ndarray) -> np.ndarray:
    """La inversa exacta de `_a_diferencias`: la suma acumulada desborda igual."""
    return np.cumsum(diferencias, axis=1, dtype=np.int16)


def escribir_item(raiz, variable: str, fecha, valores, y, x, fuente: str) -> Path:
    """Guarda un campo (y, x) en la rejilla del cubo. Escritura atomica.

    Se escribe a un temporal y se renombra: un corte a mitad -- ya paso con
    este disco y con este portatil -- no puede dejar un fichero truncado
    justo donde `fechas_disponibles` mira, porque la reanudacion lo daria
    por bueno y la API lo serviria.
    """
    import xarray as xr

    valores = np.asarray(valores)
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if valores.shape != (len(y), len(x)):
        raise ValueError(
            f"{variable} {fecha}: el campo tiene forma {valores.shape} y la "
            f"rejilla ({len(y)}, {len(x)}). No se guarda un campo que no es "
            "de la rejilla del cubo."
        )
    escala, desplazamiento = EMPAQUETADO[variable]
    ruta = ruta_item(raiz, variable, fecha)
    ruta.parent.mkdir(parents=True, exist_ok=True)

    ds = xr.Dataset(
        {variable: (("y", "x"), _a_diferencias(empaquetar(variable, valores)))},
        coords={"y": y, "x": x},
        attrs={"fuente": fuente, "fecha": _como_fecha(fecha).isoformat(),
               "escala": escala, "desplazamiento": desplazamiento,
               "prediccion": "diferencia_en_x"},
    )
    codificacion = {variable: {"dtype": "int16", "zlib": True, "complevel": 5,
                               "shuffle": True}}

    temporal = ruta.with_name(f"{ruta.name}.tmp-{os.getpid()}")
    temporal.unlink(missing_ok=True)
    try:
        ds.to_netcdf(temporal, encoding=codificacion)
    except BaseException:
        temporal.unlink(missing_ok=True)
        raise
    temporal.replace(ruta)
    return ruta


def fechas_disponibles(raiz, variable: str) -> list[datetime.date]:
    """Fechas con item de `variable`, ordenadas. Los temporales no cuentan."""
    _exigir_variable(variable)
    carpeta = Path(raiz) / variable
    if not carpeta.is_dir():
        return []
    fechas = []
    for entrada in carpeta.glob("*.nc"):
        try:
            fechas.append(datetime.date.fromisoformat(entrada.stem))
        except ValueError:
            continue
    return sorted(fechas)


def ultimo_en_o_antes(raiz, variable: str, dia) -> datetime.date | None:
    """La fecha del item mas reciente que NO es posterior a `dia`, o None."""
    fechas = fechas_disponibles(raiz, variable)
    i = bisect.bisect_right(fechas, _como_fecha(dia))
    return fechas[i - 1] if i else None


def leer_item(raiz, variable: str, fecha, y_s=None, y_e=None,
              x_s=None, x_e=None) -> tuple[np.ndarray, str]:
    """`(valores float32, fuente)` de un item, entero o solo una ventana.

    La escala se lee del propio fichero, no de `EMPAQUETADO`: si algun dia
    cambia la tabla, los ficheros ya escritos se siguen leyendo bien.
    """
    import xarray as xr

    ruta = ruta_item(raiz, variable, fecha)
    if not ruta.exists():
        raise FileNotFoundError(f"No hay item de {variable} para {fecha} en {ruta.parent}")
    with xr.open_dataset(ruta, mask_and_scale=False) as ds:
        # Las filas se leen enteras: deshacer la diferencia necesita todo lo
        # que hay a la izquierda de la ventana. Son 2 MB como mucho.
        filas = ds[variable].isel(y=slice(y_s, y_e)).values
        enteros = _de_diferencias(filas)[:, slice(x_s, x_e)]
        return (desempaquetar(enteros, float(ds.attrs["escala"]),
                              float(ds.attrs["desplazamiento"])),
                str(ds.attrs["fuente"]))


def tamanyo_total(raiz) -> int:
    """Bytes que ocupa el recorte entero, parciales y temporales incluidos."""
    raiz = Path(raiz)
    if not raiz.is_dir():
        return 0
    return sum(p.stat().st_size for p in raiz.rglob("*") if p.is_file())
```

- [ ] **Paso 4: Ejecutar los tests**

Run: `$PY -m pytest tests/test_recorte.py -q`
Expected: 29 passed.

Si falla alguno de los cuatro de tamaño (`…cabe_en_su_tope`, `…ahorra_de_verdad`), no se sube el tope: se mira qué ha cambiado en `escribir_item`. Los topes están medidos con este mismo código.

- [ ] **Paso 5: Commit**

```bash
git add src/ingesta/recorte.py tests/test_recorte.py
git commit -m "$(cat <<'EOF'
feat(ingesta): el almacen del recorte diario

Un NetCDF por variable y fecha en el disco interno, para lo que la API
necesita despues del cubo. int16 con escala, diferencia con la celda de la
izquierda y deflate: un SWI de la rejilla real baja de 1,33 MB a 0,50, y la
ventana 2025-2026 cabe en el tope de 2 GB incluso en el peor caso sintetico.
Escritura atomica; cada fichero recuerda de que fuente sale.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```

---

## Task 7: La ruta en vivo

Una ventana que acaba después del 2024-12-31 ya no devuelve «fuera del datacubo»: se construye con las estáticas del repo, la meteo de Open-Meteo, el recorte diario y un `is_holiday` calculado. No toca el disco externo.

Para cada día de la ventana y cada variable de satélite se usa **el último dato en o antes de ese día, nunca uno posterior** (U2). Mientras el recorte solo tenga la copia del último día del cubo (Task 8), ese es el dato, y la respuesta lo dice: `fuente: "IberFire"`, `fecha_dato: "2024-12-31"`, `respaldo: true`.

**Files:**
- Modify: `src/api/data_fetcher.py`, `tests/ayudas_api.py`, `tests/test_consulta.py`, `tests/test_sin_disco.py`
- Create: `tests/test_ruta_en_vivo.py`

**Interfaces:**
- Consumes: `recorte.ultimo_en_o_antes`, `recorte.leer_item`, `recorte.directorio_por_defecto` (Task 6); `src.ingesta.calendario.construir_is_holiday(dias, comunidades) -> uint8 (len(dias), alto, ancho)` (ya existe); `BloqueDinamico`, `FuenteCubo` (Task 1).
- Produces, en `src.api.data_fetcher`:
  - `RUTA_ESTATICAS` (`data/datacube_static.nc`), `get_estaticas() -> xr.Dataset`, `ultimo_dia_cubo() -> date`
  - `class FuenteEnVivo(estaticas, almacen, ultimo_dia: str)` con `ruta = "en vivo"`, `.rejilla`, `.dinamica(var, T, y_s, y_e, x_s, x_e) -> BloqueDinamico`. `RuntimeError` (mensaje con `copia_local_api`) si una variable no tiene ningún ítem en o antes del día.
  - `fuente_para(ultimo_dia: date)` devuelve `FuenteCubo` si `ultimo_dia <= ultimo_dia_cubo()`, y `FuenteEnVivo` si no.
  - `mensaje_sin_cubo()` añade desde qué fecha no hace falta el cubo.
- Produces, en `tests.ayudas_api`: `estaticas_de(ds) -> xr.Dataset`, `sembrar(almacen, ds, variable, fecha, valor, fuente="CLMS") -> Path`.

- [ ] **Paso 1: Ampliar `tests/ayudas_api.py`**

Añadir al final:

```python
def estaticas_de(ds):
    """Lo que seria `data/datacube_static.nc` para el cubo sintetico `ds`.

    Las variables sin eje temporal, con el atributo `end_date` del que la API
    saca el ultimo dia del cubo para decidir la ruta.
    """
    sin_tiempo = [v for v in ds.data_vars if "time" not in ds[v].dims]
    estaticas = ds[sin_tiempo].drop_vars("time", errors="ignore")
    estaticas.attrs["end_date"] = str(ds.time.values[-1])[:10]
    return estaticas


def sembrar(almacen, ds, variable, fecha, valor, fuente="CLMS"):
    """Un item del recorte sobre la rejilla de `ds`, con el mismo `valor` en todas las celdas."""
    import numpy as np

    from src.ingesta import recorte

    campo = np.full((ds.sizes["y"], ds.sizes["x"]), valor, dtype=np.float32)
    return recorte.escribir_item(almacen, variable, fecha, campo,
                                 ds.y.values, ds.x.values, fuente)
```

- [ ] **Paso 2: Escribir los tests, `tests/test_ruta_en_vivo.py`**

```python
"""La ruta en vivo: dias posteriores al cubo, sin el disco externo.

El cubo sintetico acaba el 2020-07-10. Todo lo de aqui pregunta por dias
posteriores, con las estaticas "locales", un recorte en `tmp_path` y el cubo
deliberadamente inaccesible: si algo de esta ruta lo tocara, el test fallaria.
"""
import asyncio
import datetime

import numpy as np
import pytest

from src import features as F
from src.api import consulta
from src.api import data_fetcher as df
from src.ingesta import recorte
from src.paths import LOCAL_DIR_ENV
from tests.ayudas_api import COL, FIL, LAT, LON, estaticas_de, preparar_fetcher, sembrar

FIN_DEL_CUBO = "2020-07-10"
SATELITE_Y_FWI = ("NDVI", "LAI", "SWI_001", "SWI_020", "LST", "FWI")
# Valores del respaldo, dentro del rango fisico de cada variable.
RESPALDO = {"NDVI": 0.4, "LAI": 2.0, "SWI_001": 30.0, "SWI_020": 40.0,
            "LST": 300.0, "FWI": 12.0}


@pytest.fixture
def vivo(monkeypatch, tmp_path, synthetic_datacube):
    """Estaticas locales, recorte con el respaldo del ultimo dia del cubo, y sin cubo."""
    ds = synthetic_datacube.copy(deep=True)
    ds["is_spain"].values[:] = 1.0
    preparar_fetcher(monkeypatch, tmp_path, ds)

    monkeypatch.setenv(LOCAL_DIR_ENV, str(tmp_path / "local"))
    almacen = recorte.directorio_por_defecto()
    for variable, valor in RESPALDO.items():
        sembrar(almacen, ds, variable, FIN_DEL_CUBO, valor, fuente=recorte.FUENTE_CUBO)

    monkeypatch.setattr(df, "get_estaticas", lambda: estaticas_de(ds))

    def sin_cubo():
        raise df.CuboNoDisponible("este test no puede tocar el cubo")

    monkeypatch.setattr(df, "get_datacube", sin_cubo)
    return ds, almacen


def _tensor(dia):
    fuente = df.fuente_para(datetime.date.fromisoformat(dia))
    return asyncio.run(df.get_ignition_tensor(LAT, LON, dia, fuente))


def _canal(tensor, nombre):
    """Los 3 frames del canal en la celda consultada (el centro del parche)."""
    return [float(v) for v in tensor[0, :, F.IGNITION_CHANNELS.index(nombre), 32, 32]]


def _fila(meta, clave):
    return next(v for v in meta["variables"] if v["clave"] == clave)


# --- Que ruta toca ---

def test_la_ventana_que_acaba_el_ultimo_dia_del_cubo_va_por_el_cubo(vivo, monkeypatch):
    ds, _ = vivo
    monkeypatch.setattr(df, "get_datacube", lambda: ds)

    assert isinstance(df.fuente_para(datetime.date(2020, 7, 10)), df.FuenteCubo)
    assert isinstance(df.fuente_para(datetime.date(2020, 7, 11)), df.FuenteEnVivo)


def test_el_ultimo_dia_del_cubo_sale_de_las_estaticas_no_del_cubo(vivo):
    assert df.ultimo_dia_cubo() == datetime.date(2020, 7, 10)


# --- Sin recorte nuevo: el respaldo, y dicho ---

def test_sin_nada_mas_nuevo_se_usa_el_ultimo_dia_del_cubo_y_se_dice(vivo):
    tensor, meta = _tensor("2020-09-28")

    assert tensor.shape == (1, 3, F.N_IGNITION_CHANNELS, 64, 64)
    assert meta["ruta"] == "en vivo"
    for variable, valor in RESPALDO.items():
        assert _canal(tensor, variable) == pytest.approx([valor] * 3, abs=0.06)

    for clave in ("fwi", "ndvi", "lai", "swi_001", "swi_020", "lst"):
        fila = _fila(meta, clave)
        assert fila["fuente"] == "IberFire"
        assert fila["fecha_dato"] == FIN_DEL_CUBO
        assert fila["antiguedad_dias"] == 80          # del 10-07 al 28-09
        assert fila["respaldo"] is True

    # Las estaticas son las del cubo, y la meteo no tiene antigüedad.
    assert _fila(meta, "elevacion")["valor"] == pytest.approx(
        float(vivo[0]["elevation_mean"].values[FIL, COL]))
    assert _fila(meta, "elevacion")["respaldo"] is False
    assert _fila(meta, "temperatura")["antiguedad_dias"] == 0


def test_sin_la_copia_del_cubo_el_error_dice_como_hacerla(vivo):
    _, almacen = vivo
    for fichero in (almacen / "NDVI").glob("*.nc"):
        fichero.unlink()

    with pytest.raises(RuntimeError, match="copia_local_api"):
        _tensor("2020-09-28")


# --- Con recorte: el ultimo dato en o antes, nunca uno posterior ---

def test_nunca_se_usa_un_dato_posterior_al_dia(vivo):
    ds, almacen = vivo
    sembrar(almacen, ds, "NDVI", "2020-07-21", 0.22)
    sembrar(almacen, ds, "NDVI", "2020-08-01", 0.33)

    tensor, meta = _tensor("2020-07-25")        # ventana 23, 24 y 25 de julio

    assert _canal(tensor, "NDVI") == pytest.approx([0.22] * 3, abs=1e-3)
    fila = _fila(meta, "ndvi")
    assert (fila["fuente"], fila["fecha_dato"], fila["antiguedad_dias"]) == ("CLMS", "2020-07-21", 4)
    assert fila["respaldo"] is False


def test_cada_dia_de_la_ventana_busca_su_propio_ultimo_dato(vivo):
    ds, almacen = vivo
    sembrar(almacen, ds, "FWI", "2020-07-24", 20.0, fuente="CEMS")
    sembrar(almacen, ds, "FWI", "2020-07-25", 30.0, fuente="CEMS")

    tensor, meta = _tensor("2020-07-25")

    # El 23 no tiene nada mas nuevo que el respaldo; el 24 y el 25, lo suyo.
    assert _canal(tensor, "FWI") == pytest.approx([12.0, 20.0, 30.0], abs=0.06)
    fila = _fila(meta, "fwi")
    assert (fila["fuente"], fila["fecha_dato"], fila["antiguedad_dias"]) == ("CEMS", "2020-07-25", 0)


def test_la_hoja_ensenya_el_valor_de_la_celda_no_una_media(vivo):
    ds, almacen = vivo
    campo = np.full((ds.sizes["y"], ds.sizes["x"]), 50.0, dtype=np.float32)
    campo[FIL, COL] = 73.5
    recorte.escribir_item(almacen, "SWI_001", "2020-07-20", campo,
                          ds.y.values, ds.x.values, "CLMS")

    _, meta = _tensor("2020-07-25")

    assert _fila(meta, "swi_001")["valor"] == pytest.approx(73.5, abs=0.06)


# --- is_holiday se calcula ---

def test_is_holiday_se_calcula_con_el_calendario_de_cada_comunidad(vivo):
    """Navidad de 2025 cae en jueves: festivo en toda España, y los dos dias
    de antes son laborables. Fuera de España (codigo 0) no es festivo."""
    ds, _ = vivo
    ds["AutonomousCommunities"].values[:] = 13.0          # Madrid
    ds["AutonomousCommunities"].values[FIL, COL + 1] = 0.0  # una celda de fuera

    tensor, _ = _tensor("2025-12-25")

    assert _canal(tensor, "is_holiday") == [0.0, 0.0, 1.0]
    i = F.IGNITION_CHANNELS.index("is_holiday")
    assert float(tensor[0, 2, i, 32, 33]) == 0.0


def test_un_fin_de_semana_cuenta_como_festivo_igual_que_en_el_cubo(vivo):
    tensor, _ = _tensor("2020-08-10")        # sabado 8, domingo 9, lunes 10
    assert _canal(tensor, "is_holiday") == [1.0, 1.0, 0.0]
    assert _canal(tensor, "is_weekend") == [1.0, 1.0, 0.0]


# --- La consulta entera, sin disco ---

def test_la_consulta_en_vivo_funciona_con_el_disco_externo_desmontado(vivo, monkeypatch, tmp_path):
    import torch

    from src.api import inference as inf
    from src.models.ignition import RobustFireIgnitionModel

    modelo = RobustFireIgnitionModel(num_input_channels=F.N_IGNITION_CHANNELS,
                                     temporal_context=3, hidden_dims=[64, 128])
    ruta = tmp_path / "modelo.pth"
    torch.save({"model_state_dict": modelo.state_dict(), "umbral": 0.1,
                "cuantiles": {"q90": 0.3, "q99": 0.7},
                "n_channels": F.N_IGNITION_CHANNELS, "temporal_context": 3,
                "hidden_dims": [64, 128]}, ruta)
    monkeypatch.setattr(inf, "MODEL_SAVE_PATH", ruta)
    monkeypatch.setattr(inf, "_ignition_model", None)
    monkeypatch.setattr(inf, "_ignition_meta", None)

    r = asyncio.run(consulta.responder_ignicion(
        LAT, LON, "2026-11-20", hoy=datetime.date(2026, 11, 20)))

    assert "error" not in r, r
    assert r["ruta"] == "en vivo"
    assert r["fecha_objetivo"] == "2026-11-20"
    assert r["ultimo_dia_ventana"] == "2026-11-19"
    assert 0.0 <= r["probabilidad"] <= 1.0
    assert _fila(r, "ndvi")["respaldo"] is True


def test_el_aviso_de_que_falta_el_cubo_dice_desde_cuando_no_hace_falta(vivo):
    """El ultimo dia del cubo sintetico es el 10-07-2020: la primera fecha que
    ya no lo necesita es la del 12, cuya ventana acaba el 11."""
    aviso = df.mensaje_sin_cubo()

    assert "disco externo" in aviso
    assert "12/07/2020" in aviso
```

- [ ] **Paso 3: Ejecutarlos y verificar que fallan**

Run: `$PY -m pytest tests/test_ruta_en_vivo.py -q`
Expected: 11 errors/failed — `AttributeError: … has no attribute 'get_estaticas'`.

- [ ] **Paso 4: Importar el almacén en `src/api/data_fetcher.py`**

Debajo de `from src.paths import local_dir, processed_dir`:

```python
from src.ingesta import recorte
```

- [ ] **Paso 5: Las estáticas locales y el último día del cubo**

Sustituir la función `mensaje_sin_cubo` (las cinco líneas desde `def mensaje_sin_cubo() -> str:` hasta la anterior a `def cubo_accesible() -> bool:`) por:

```python
# Las estaticas del cubo, en el repo: 113 MB versionados desde c60c032, con la
# misma rejilla que IberFire.nc (x[0] = 2674734.3466, y[0] = 2492195.9911) y
# sus atributos globales. De aqui salen las 14 estaticas del modelo,
# `is_spain` y `AutonomousCommunities` cuando el disco externo no esta.
RUTA_ESTATICAS = Path(__file__).resolve().parents[2] / "data" / "datacube_static.nc"
__estaticas = None


def get_estaticas():
    global __estaticas
    if __estaticas is None:
        if not RUTA_ESTATICAS.exists():
            raise RuntimeError(
                f"No está {RUTA_ESTATICAS}. Es un fichero versionado: recupéralo "
                "con `git checkout -- data/datacube_static.nc`."
            )
        __estaticas = xr.open_dataset(RUTA_ESTATICAS)
    return __estaticas


def ultimo_dia_cubo() -> datetime.date:
    """El ultimo dia de IberFire.nc, leido del atributo `end_date` de las estaticas.

    Decide la ruta de una consulta, y por eso no puede salir del cubo: hay
    que poder decidir que NO hace falta el cubo sin abrirlo.
    """
    return datetime.date.fromisoformat(str(get_estaticas().attrs["end_date"])[:10])


def mensaje_sin_cubo() -> str:
    primer_dia_en_vivo = ultimo_dia_cubo() + datetime.timedelta(days=2)
    return (
        "El datacubo está en el disco externo y ahora no está conectado "
        f"({DATACUBE_PATH}). Conecta el disco y repite la consulta, o elige una "
        f"fecha a partir del {primer_dia_en_vivo.strftime('%d/%m/%Y')}: esas se "
        "calculan con datos en vivo y no lo necesitan."
    )
```

- [ ] **Paso 6: `FuenteEnVivo`**

Justo antes de `def situar(`:

```python
class FuenteEnVivo:
    """Dias posteriores al cubo. No toca el disco externo.

    Las estaticas salen de `data/datacube_static.nc`: son una foto fija sin
    eje temporal (CLC 2018, poblacion 2020, relieve), asi que el modelo las
    vio identicas en 2008 y en 2024.

    Las cinco de satelite y el FWI salen del recorte diario: para cada dia de
    la ventana, el ultimo dato EN O ANTES de ese dia, nunca uno posterior
    (decision U2 del diseno). Si no hay nada mas nuevo, ese ultimo dato es la
    copia del ultimo dia del cubo, y la procedencia lo dice.

    `is_holiday` no se puede leer de ningun sitio despues de 2024: se calcula
    con la misma funcion con la que la ingesta reproduce el canal del cubo.
    """
    ruta = "en vivo"

    def __init__(self, estaticas, almacen, ultimo_dia: str):
        self.rejilla = estaticas
        self._almacen = Path(almacen)
        self._ultimo = datetime.date.fromisoformat(ultimo_dia)

    def dinamica(self, var, T, y_s, y_e, x_s, x_e) -> BloqueDinamico:
        dias = [self._ultimo - datetime.timedelta(days=T - 1 - t) for t in range(T)]

        if var == "is_holiday":
            from src.ingesta.calendario import construir_is_holiday

            comunidades = self.rejilla["AutonomousCommunities"].isel(
                y=slice(y_s, y_e), x=slice(x_s, x_e)).values
            festivo = construir_is_holiday(dias, comunidades).astype(np.float32)
            return BloqueDinamico(festivo, [d.isoformat() for d in dias], ["calendario"] * T)

        valores = np.empty((T, y_e - y_s, x_e - x_s), dtype=np.float32)
        fechas, fuentes = [], []
        for t, dia in enumerate(dias):
            fecha = recorte.ultimo_en_o_antes(self._almacen, var, dia)
            if fecha is None:
                raise RuntimeError(
                    f"No hay ningún dato de {var} en o antes del "
                    f"{dia.strftime('%d/%m/%Y')} en {self._almacen}. Falta la copia "
                    "del último día del cubo: se hace una vez, con el disco externo "
                    "conectado, con scripts/copia_local_api.py."
                )
            valores[t], fuente = recorte.leer_item(
                self._almacen, var, fecha, y_s, y_e, x_s, x_e)
            fechas.append(fecha.isoformat())
            fuentes.append(fuente)
        return BloqueDinamico(valores, fechas, fuentes)
```

- [ ] **Paso 7: Elegir la ruta**

Sustituir `fuente_para` por:

```python
def fuente_para(ultimo_dia: datetime.date):
    """La fuente del tensor para una ventana que acaba en `ultimo_dia`.

    Si la ventana acaba dentro del cubo, todo sale del cubo, como siempre. Si
    acaba despues, la ruta en vivo.
    """
    if ultimo_dia <= ultimo_dia_cubo():
        return FuenteCubo(get_datacube(), ultimo_dia.isoformat())
    return FuenteEnVivo(get_estaticas(), recorte.directorio_por_defecto(),
                        ultimo_dia.isoformat())
```

- [ ] **Paso 8: Poner al día los tests que suponían una sola ruta**

En `tests/test_consulta.py`, tres cambios.

El import de los ayudantes pasa a ser:

```python
from src.paths import LOCAL_DIR_ENV
from tests.ayudas_api import COL, FIL, LAT, LON, estaticas_de, preparar_fetcher
```

En el fixture `api`, después de `preparar_fetcher(monkeypatch, tmp_path, cubo)`:

```python
    # El ultimo dia del cubo sale de las estaticas: las del cubo sintetico,
    # para que la frontera entre rutas sea la suya (2020-07-10) y no la real.
    monkeypatch.setattr(df, "get_estaticas", lambda: estaticas_de(cubo))
    monkeypatch.setenv(LOCAL_DIR_ENV, str(tmp_path / "local"))
```

Y `test_una_ventana_posterior_al_cubo_avisa_en_vez_de_inventar` se sustituye por:

```python
def test_la_frontera_entre_rutas_es_el_ultimo_dia_del_cubo(api):
    """El cubo sintetico llega al 10-07-2020. La fecha del 11 tiene la ventana
    hasta el 10: cubo. La del 12 la tiene hasta el 11: en vivo -- y aqui no
    hay recorte, asi que avisa de que falta, en vez de inventar."""
    assert _pedir("2020-07-11")["ruta"] == "cubo"

    r = _pedir("2020-07-12")
    assert set(r) == {"error"}
    assert "copia_local_api" in r["error"]
```

En `tests/test_sin_disco.py`, al final de `test_una_consulta_del_cubo_sin_disco_es_un_aviso_claro`, añadir:

```python
    # Y ofrece la salida: el cubo real acaba el 31-12-2024, asi que desde el
    # 02-01-2025 (ventana hasta el 01-01) la consulta ya no lo necesita.
    assert "02/01/2025" in r["error"]
```

Ese test lee `end_date` de `data/datacube_static.nc`, que está en el repo: no es el disco externo.

- [ ] **Paso 9: Ejecutar los tests**

Run: `$PY -m pytest tests/test_ruta_en_vivo.py -q`
Expected: 11 passed.

Run: `$PY -m pytest tests/test_api_ignicion.py tests/test_data_fetcher.py tests/test_grid.py tests/test_inference_loading.py tests/test_higiene_fetcher.py tests/test_api_propagacion_retirada.py tests/test_procedencia.py tests/test_consulta.py tests/test_meteo_reciente.py tests/test_sin_disco.py tests/test_paths.py tests/test_recorte.py tests/test_ruta_en_vivo.py -q`
Expected: 150 passed.

- [ ] **Paso 10: Commit**

```bash
git add src/api/data_fetcher.py tests/ayudas_api.py tests/test_ruta_en_vivo.py \
        tests/test_consulta.py tests/test_sin_disco.py
git commit -m "$(cat <<'EOF'
feat(api): la ruta en vivo, para fechas posteriores al cubo

Una ventana que acaba despues del 2024-12-31 se construye sin el disco
externo: estaticas de data/datacube_static.nc, meteo de Open-Meteo, satelite
y FWI del recorte diario e is_holiday calculado como en la ingesta. De cada
variable se usa el ultimo dato en o antes del dia, nunca uno posterior, y la
respuesta dice de que fecha es; si es la copia del ultimo dia del cubo, lo
marca como respaldo.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```

---

## Task 8: La copia local para funcionar sin el disco

El guion que deja en el disco interno lo que la ruta en vivo necesita y solo está en el externo: `ignition_stats.json` y el último día del cubo (2024-12-31) de las cinco de satélite y del FWI, como ítems del recorte con fuente «IberFire». Las 14 estáticas no se exportan: ya están en el repo (D12), y el guion comprueba que coinciden con las del cubo.

**Files:**
- Create: `scripts/copia_local_api.py`, `tests/test_copia_local_api.py`

**Interfaces:**
- Consumes: `recorte.escribir_item`, `recorte.leer_item`, `recorte.ruta_item`, `recorte.VARIABLES`, `recorte.FUENTE_CUBO` (Task 6); `local_dir`, `processed_dir`; `estaticas_de` de `tests.ayudas_api` (Task 7).
- Produces, en `scripts.copia_local_api`:
  - `copiar_estadisticas(origen: Path, destino: Path) -> bool` (False si ya estaba idéntico)
  - `leer_ultimo_dia(ds, variable) -> np.ndarray (y, x)` — bloque a bloque del troceado
  - `copiar_ultimo_dia(ds, almacen, variables=recorte.VARIABLES, avisar=print) -> list[str]` — reanudable por variable
  - `comprobar_estaticas(ds, estaticas, variables=ESTATICAS_QUE_SE_USAN) -> list[str]` (vacía si coinciden)
  - `ESTATICAS_QUE_SE_USAN` (16 nombres)

- [ ] **Paso 1: Escribir los tests, `tests/test_copia_local_api.py`**

```python
"""El guion que deja en el disco interno lo que la API necesita sin el externo.

Se prueba con el cubo sintetico escrito a un NetCDF troceado, como el real. El
guion de verdad lo lanza el controlador una vez, con el disco conectado.
"""
import datetime
import json

import numpy as np
import pytest
import xarray as xr

from scripts import copia_local_api as C
from src.ingesta import recorte
from tests.ayudas_api import estaticas_de

FIN = "2020-07-10"


@pytest.fixture
def cubo_troceado(synthetic_datacube, tmp_path):
    """El cubo sintetico en disco, con las dinamicas troceadas en (10, 30, 30)."""
    ruta = tmp_path / "cubo.nc"
    codificacion = {v: {"chunksizes": (10, 30, 30), "zlib": True}
                    for v in recorte.VARIABLES}
    synthetic_datacube.to_netcdf(ruta, encoding=codificacion)
    with xr.open_dataset(ruta) as ds:
        yield ds


def test_copia_el_ultimo_dia_de_las_seis_variables(cubo_troceado, synthetic_datacube, tmp_path):
    almacen = tmp_path / "recorte"

    copiadas = C.copiar_ultimo_dia(cubo_troceado, almacen, avisar=lambda _: None)

    assert copiadas == list(recorte.VARIABLES)
    for variable in recorte.VARIABLES:
        assert recorte.fechas_disponibles(almacen, variable) == [datetime.date(2020, 7, 10)]
        leido, fuente = recorte.leer_item(almacen, variable, FIN)
        escala, _ = recorte.EMPAQUETADO[variable]
        esperado = synthetic_datacube[variable].values[-1]
        assert fuente == "IberFire"
        assert np.abs(leido - esperado).max() <= escala / 2 + 1e-4


def test_el_troceado_se_lee_del_fichero_y_los_bloques_cubren_la_rejilla(cubo_troceado):
    assert C._troceado_espacial(cubo_troceado["NDVI"]) == (30, 30)

    cubierto = np.zeros((80, 80), dtype=int)
    for y0, y1, x0, x1 in C._bloques(80, 80, 30, 30):
        cubierto[y0:y1, x0:x1] += 1
    assert (cubierto == 1).all(), "cada celda, una vez y solo una"


def test_volver_a_lanzarlo_no_relee_lo_que_ya_esta(cubo_troceado, tmp_path, monkeypatch):
    almacen = tmp_path / "recorte"
    C.copiar_ultimo_dia(cubo_troceado, almacen, avisar=lambda _: None)

    leidas = []
    original = C.leer_ultimo_dia
    monkeypatch.setattr(C, "leer_ultimo_dia",
                        lambda ds, v: leidas.append(v) or original(ds, v))
    # Como si el disco se hubiera caido antes de terminar LST.
    recorte.ruta_item(almacen, "LST", FIN).unlink()

    copiadas = C.copiar_ultimo_dia(cubo_troceado, almacen, avisar=lambda _: None)

    assert copiadas == ["LST"]
    assert leidas == ["LST"]


def test_un_item_truncado_se_rehace(cubo_troceado, tmp_path):
    almacen = tmp_path / "recorte"
    C.copiar_ultimo_dia(cubo_troceado, almacen, avisar=lambda _: None)
    recorte.ruta_item(almacen, "FWI", FIN).write_bytes(b"medio fichero")

    assert C.copiar_ultimo_dia(cubo_troceado, almacen, avisar=lambda _: None) == ["FWI"]
    recorte.leer_item(almacen, "FWI", FIN)


def test_las_estadisticas_se_copian_byte_a_byte(tmp_path):
    origen, destino = tmp_path / "externo" / "ignition_stats.json", tmp_path / "local" / "ignition_stats.json"
    origen.parent.mkdir()
    origen.write_text(json.dumps({"NDVI": {"mean": 0.5, "std": 0.2}}))

    assert C.copiar_estadisticas(origen, destino) is True
    assert destino.read_bytes() == origen.read_bytes()
    assert C.copiar_estadisticas(origen, destino) is False, "la segunda vez no hay nada que hacer"

    origen.write_text(json.dumps({"NDVI": {"mean": 0.6, "std": 0.2}}))
    assert C.copiar_estadisticas(origen, destino) is True, "si el original cambia, se actualiza"
    assert list(destino.parent.iterdir()) == [destino], "y no queda ningun temporal"


def test_sin_estadisticas_que_copiar_se_para(tmp_path):
    with pytest.raises(FileNotFoundError, match="compute_ignition_stats"):
        C.copiar_estadisticas(tmp_path / "no_existe.json", tmp_path / "destino.json")


def test_las_estaticas_del_repo_se_comprueban_contra_el_cubo(synthetic_datacube):
    ds = synthetic_datacube
    assert C.comprobar_estaticas(ds, estaticas_de(ds)) == []

    otras = estaticas_de(ds).copy(deep=True)
    otras["elevation_mean"].values[3, 3] += 1.0
    otras.attrs["end_date"] = "2019-12-31"
    diferencias = C.comprobar_estaticas(ds, otras)
    assert "elevation_mean" in diferencias
    assert any("end_date" in d for d in diferencias)

    desplazadas = estaticas_de(ds).assign_coords(x=ds.x.values + 500.0)
    assert "eje x" in C.comprobar_estaticas(ds, desplazadas)


def test_se_comprueban_las_estaticas_que_usa_la_ruta_en_vivo():
    assert len(C.ESTATICAS_QUE_SE_USAN) == 16
    assert {"is_spain", "AutonomousCommunities", "elevation_mean",
            "popdens_2020"} <= set(C.ESTATICAS_QUE_SE_USAN)


def test_con_la_copia_hecha_la_ruta_en_vivo_lee_el_ultimo_dia_del_cubo(
        cubo_troceado, synthetic_datacube, tmp_path):
    from src.api import data_fetcher as df

    almacen = tmp_path / "recorte"
    C.copiar_ultimo_dia(cubo_troceado, almacen, avisar=lambda _: None)

    fuente = df.FuenteEnVivo(estaticas_de(synthetic_datacube), almacen, "2026-11-19")
    bloque = fuente.dinamica("NDVI", 3, 8, 72, 8, 72)

    assert bloque.fechas == [FIN] * 3
    assert bloque.fuentes == ["IberFire"] * 3
    esperado = synthetic_datacube["NDVI"].values[-1, 8:72, 8:72]
    assert np.abs(bloque.valores[2] - esperado).max() <= 0.0005 + 1e-4
```

- [ ] **Paso 2: Ejecutarlos y verificar que fallan**

Run: `$PY -m pytest tests/test_copia_local_api.py -q`
Expected: FAIL al importar — `ImportError: cannot import name 'copia_local_api' from 'scripts'`.

- [ ] **Paso 3: Crear `scripts/copia_local_api.py`**

```python
#!/usr/bin/env python3
"""Copia al disco interno lo poco que la API necesita para funcionar sin el externo.

La ruta en vivo (fechas posteriores al cubo) no puede depender del disco
externo: se desconecta cuando va cargado, otras sesiones entrenan sobre el, y
en la defensa no va a estar. Este guion se lanza UNA vez, con el disco
conectado, y deja en `local_dir()` (data/local por defecto):

  1. `ignition_stats.json`, byte a byte;
  2. el ultimo dia del cubo de las cinco variables de satelite y del FWI, como
     items del recorte diario con fuente "IberFire". Es el respaldo de la
     decision U2: cuando no hay dato mas nuevo se usa ese, y la interfaz dice
     de que fecha es.

Y comprueba que `data/datacube_static.nc`, que ya esta en el repo, es de
verdad una copia de las estaticas del cubo. No las vuelve a exportar.

CUANTO LEE DEL DISCO
--------------------
Las dinamicas del cubo estan troceadas en bloques de (521, 77, 99). Un dia
entero de una variable toca los 144 bloques espaciales del ultimo tramo
temporal, y hay que descomprimirlos enteros: unos 85 MB comprimidos por
variable, medio giga para las seis. Es una lectura unica y pequenya, pero no
gratis: se lanza con el disco libre.

Se lee bloque a bloque, siguiendo el troceado, y cada variable se escribe de
forma atomica en cuanto esta completa. Si el disco se cae a mitad, se vuelve
a lanzar y las variables ya copiadas no se releen.

Uso:
    python scripts/copia_local_api.py
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config
from src.features import IGNITION_FEATURES, REGISTRY, Kind
from src.ingesta import recorte
from src.paths import local_dir, processed_dir

NOMBRE_DE_ESTADISTICAS = "ignition_stats.json"
RUTA_ESTATICAS = Path(__file__).resolve().parents[1] / "data" / "datacube_static.nc"

# Lo que la ruta en vivo lee de las estaticas: los 14 canales estaticos del
# modelo, la mascara de España y las comunidades (para calcular is_holiday).
ESTATICAS_QUE_SE_USAN = tuple(
    v for v in IGNITION_FEATURES if REGISTRY[v].kind is Kind.STATIC
) + ("is_spain", "AutonomousCommunities")

# Troceado de las dinamicas de IberFire.nc, por si el fichero no lo declara.
TROCEADO_POR_DEFECTO = (77, 99)


def copiar_estadisticas(origen: Path, destino: Path) -> bool:
    """Copia `ignition_stats.json`. Devuelve False si ya estaba identico."""
    origen, destino = Path(origen), Path(destino)
    if not origen.exists():
        raise FileNotFoundError(
            f"No está {origen}. Sin las estadísticas del entrenamiento no hay "
            "nada que copiar: genera primero con scripts/compute_ignition_stats.py."
        )
    if destino.exists() and destino.read_bytes() == origen.read_bytes():
        return False
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporal = destino.with_name(destino.name + ".tmp")
    shutil.copyfile(origen, temporal)
    temporal.replace(destino)
    return True


def _bloques(n_y: int, n_x: int, alto: int, ancho: int):
    """Ventanas (y0, y1, x0, x1) que cubren la rejilla siguiendo el troceado."""
    for y0 in range(0, n_y, alto):
        for x0 in range(0, n_x, ancho):
            yield y0, min(y0 + alto, n_y), x0, min(x0 + ancho, n_x)


def _troceado_espacial(variable: xr.DataArray) -> tuple[int, int]:
    trozos = variable.encoding.get("chunksizes")
    if trozos and len(trozos) == 3:
        return int(trozos[1]), int(trozos[2])
    return TROCEADO_POR_DEFECTO


def leer_ultimo_dia(ds: xr.Dataset, variable: str) -> np.ndarray:
    """El campo (y, x) del ultimo dia, leido bloque a bloque del troceado."""
    da = ds[variable]
    campo = np.empty((ds.sizes["y"], ds.sizes["x"]), dtype=np.float32)
    alto, ancho = _troceado_espacial(da)
    for y0, y1, x0, x1 in _bloques(ds.sizes["y"], ds.sizes["x"], alto, ancho):
        campo[y0:y1, x0:x1] = da.isel(time=-1, y=slice(y0, y1), x=slice(x0, x1)).values
    return campo


def copiar_ultimo_dia(ds: xr.Dataset, almacen: Path, variables=recorte.VARIABLES,
                      avisar=print) -> list[str]:
    """Escribe el ultimo dia del cubo en el recorte. Devuelve las variables copiadas.

    Reanudable por variable: la que ya tiene su item legible no se vuelve a
    leer del disco externo.
    """
    fecha = str(ds.time.values[-1])[:10]
    copiadas = []
    for variable in variables:
        if recorte.ruta_item(almacen, variable, fecha).exists():
            try:
                recorte.leer_item(almacen, variable, fecha)
                avisar(f"  {variable}: ya estaba")
                continue
            except Exception:   # noqa: BLE001 -- un item ilegible se rehace
                avisar(f"  {variable}: el item que habia no se lee; se rehace")
        campo = leer_ultimo_dia(ds, variable)
        ruta = recorte.escribir_item(almacen, variable, fecha, campo,
                                     ds.y.values, ds.x.values, recorte.FUENTE_CUBO)
        avisar(f"  {variable}: {ruta.stat().st_size / 1e6:.2f} MB")
        copiadas.append(variable)
    return copiadas


def comprobar_estaticas(ds: xr.Dataset, estaticas: xr.Dataset,
                        variables=ESTATICAS_QUE_SE_USAN) -> list[str]:
    """Lo que NO coincide entre el cubo y `datacube_static.nc`. Vacio si todo va bien."""
    diferencias = []
    for eje in ("x", "y"):
        if not np.array_equal(ds[eje].values, estaticas[eje].values):
            diferencias.append(f"eje {eje}")
    fin_cubo = str(ds.time.values[-1])[:10]
    if str(estaticas.attrs.get("end_date", ""))[:10] != fin_cubo:
        diferencias.append(
            f"end_date ({estaticas.attrs.get('end_date')!r} frente a {fin_cubo})")
    for variable in variables:
        if variable not in estaticas.data_vars:
            diferencias.append(f"{variable} (falta en las estaticas)")
        elif not np.array_equal(ds[variable].values, estaticas[variable].values,
                                equal_nan=True):
            diferencias.append(variable)
    return diferencias


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datacube", default=config.DATACUBE_PATH)
    args = ap.parse_args()

    if not Path(args.datacube).exists():
        print(f"No está el datacubo en {args.datacube}. ¿El disco externo está conectado?")
        return 1

    print("1/3 estadísticas de normalización")
    destino = local_dir() / NOMBRE_DE_ESTADISTICAS
    nueva = copiar_estadisticas(processed_dir() / NOMBRE_DE_ESTADISTICAS, destino)
    print(f"  {'copiadas a' if nueva else 'ya estaban en'} {destino}")

    with xr.open_dataset(args.datacube) as ds:
        print(f"2/3 último día del cubo ({str(ds.time.values[-1])[:10]}) -> "
              f"{recorte.directorio_por_defecto()}")
        copiar_ultimo_dia(ds, recorte.directorio_por_defecto())

        print(f"3/3 {RUTA_ESTATICAS.name} frente al cubo")
        with xr.open_dataset(RUTA_ESTATICAS) as estaticas:
            diferencias = comprobar_estaticas(ds, estaticas)

    if diferencias:
        print("  NO COINCIDEN: " + ", ".join(diferencias))
        print("  data/datacube_static.nc no es una copia de las estáticas de este "
              "cubo. La ruta en vivo las usaría distintas de las que vio el modelo: "
              "no se puede dar por buena hasta entender por qué.")
        return 1
    print(f"  coinciden las {len(ESTATICAS_QUE_SE_USAN)} variables, los ejes y end_date")
    print(f"Listo. El recorte ocupa {recorte.tamanyo_total(recorte.directorio_por_defecto()) / 1e6:.1f} MB.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Paso 4: Ejecutar los tests**

Run: `$PY -m pytest tests/test_copia_local_api.py -q`
Expected: 9 passed.

- [ ] **Paso 5: Commit**

```bash
git add scripts/copia_local_api.py tests/test_copia_local_api.py
git commit -m "$(cat <<'EOF'
feat(scripts): la copia local para servir la ruta en vivo sin el disco

Copia ignition_stats.json y el ultimo dia del cubo de las cinco de satelite y
del FWI al recorte del disco interno, bloque a bloque del troceado y
reanudable por variable. Las 14 estaticas no se exportan: ya estan en
data/datacube_static.nc, y el guion comprueba que coinciden con las del cubo.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```

- [ ] **Paso 6: [OPERATIVA — la ejecuta el controlador] Hacer la copia de verdad**

Necesita: el **disco externo montado y libre** (otras sesiones entrenan sobre él: preguntar antes). Lee del cubo las 16 estáticas (~64 MB) y el último tramo temporal de seis dinámicas (~0,5 GB comprimidos, una vez). No usa la red. Escribe ~10 MB en `data/local/` del worktree.

```bash
cd /Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire/.claude/worktrees/interfaz-prueba
/Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire/.venv/bin/python scripts/copia_local_api.py
```

Expected: tres bloques (`1/3`, `2/3`, `3/3`), seis variables con su tamaño, `coinciden las 16 variables, los ejes y end_date` y `Listo.`, con código de salida 0.

Si imprime `NO COINCIDEN`, **parar**: `data/datacube_static.nc` no es una copia de las estáticas de este cubo, y la ruta en vivo las usaría distintas de las que vio el modelo. No se sigue con las fases B a D hasta entender por qué; el controlador lo apunta en el ledger con la lista de variables que difieren.

Si el disco se cae a mitad, se vuelve a lanzar: lo ya copiado no se relee.

- [ ] **Paso 7: [OPERATIVA — la ejecuta el controlador] Probar la ruta en vivo SIN el disco**

Con la copia hecha, la API tiene que responder a una fecha de hoy aunque no vea el disco externo. Se simula sin desmontarlo, apuntando las dos rutas a un volumen que no existe (necesita red para Open-Meteo):

```bash
cd /Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire/.claude/worktrees/interfaz-prueba
IBERFIRE_PROCESSED_DIR=/Volumes/NoMontado/datos DATACUBE_PATH=/Volumes/NoMontado/IberFire.nc \
IGNITION_MODEL_PATH=/Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire/models/ignition_convlstm_v2.pth \
  /Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire/.venv/bin/uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Y en otra terminal:

```bash
curl -s -X POST http://127.0.0.1:8000/predict/ignition -H 'Content-Type: application/json' \
  -d "{\"lat\": 40.2534, \"lon\": -5.14, \"date\": \"$(date +%F)\"}" | python3 -m json.tool | head -30
curl -s -X POST http://127.0.0.1:8000/predict/ignition -H 'Content-Type: application/json' \
  -d '{"lat": 40.2534, "lon": -5.14, "date": "2024-08-15"}'
```

Expected: la primera, una respuesta con `"ruta": "en vivo"`, `"celda": {"fil": 456, "col": 361, …}` y las seis de satélite e índices con `"fecha_dato": "2024-12-31"` y `"respaldo": true`. La segunda, `{"error": "El datacubo está en el disco externo y ahora no está conectado … a partir del 02/01/2025 …"}`.

---

## Fase B — Frontend: lo que no se cae

Todo en `src/web`. La base (Tasks 1-7 del plan del 21-09) ya está: `lib/laea.ts`, `lib/formato.ts`, `lib/api.ts`, `lib/riesgo.ts`, `components/EscalaRiesgo.tsx`, `components/Aviso.tsx`, `app/globals.css` con los tokens y `app/layout.tsx` con la fuente. Lo que falta son las pantallas, y antes ponerlas al día con el Contrato.

## Task 9: `lib/api.ts` — el contrato y las fechas

**Files:**
- Modify: `src/web/lib/api.ts`, `src/web/lib/api.test.ts`

**Interfaces:**
- Produces, en `@/lib/api`:
  - `FECHA_MIN = "2008-01-02"`; `isoLocal(dia: Date): string`; `fechaDeHoy(ahora?: Date): string`; `fechaMaxima(ahora?: Date): string` (mañana). **Desaparece `FECHA_MAX`.**
  - los tipos `NombreNivel`, `Ruta`, `Cortes`, `Variable`, `Celda`, `Ignicion` del Contrato. **Desaparece `Condiciones`.**
  - `consultarIgnicion(lat, lon, fecha): Promise<Respuesta<Ignicion>>`, que rechaza con «incompleta» una respuesta 200 a la que le falte cualquier campo que se pinta.
- No cambian: `API_BASE`, `Respuesta<T>`, `Avance`, `consultarAvance` (D27).

- [ ] **Paso 1: Sustituir `src/web/lib/api.test.ts` entero**

```ts
import { afterEach, describe, expect, it, vi } from "vitest";
import {
    FECHA_MIN,
    consultarAvance,
    consultarIgnicion,
    fechaDeHoy,
    fechaMaxima,
} from "./api";

/** Una respuesta buena, con la forma del contrato del plan del 20-11-2026. */
const RESPUESTA = {
    probabilidad: 0.67,
    nivel: "moderado",
    cortes: { moderado: 0.3247738182544708, alto: 0.9238260984420776, extremo: 0.9894728064537048 },
    fecha_objetivo: "2024-08-15",
    ultimo_dia_ventana: "2024-08-14",
    ruta: "cubo",
    celda: { fil: 456, col: 361, bordes: [[40.25229, -5.144188]] },
    variables: [
        {
            clave: "temperatura", etiqueta: "temperatura", valor: 34.2, unidad: "°C",
            decimales: 1, grupo: "meteorología", fuente: "Open-Meteo · archivo",
            fecha_dato: "2024-08-14", antiguedad_dias: 0, respaldo: false,
        },
    ],
};

function respondeCon(cuerpo: unknown, status = 200) {
    vi.stubGlobal(
        "fetch",
        vi.fn(async () => new Response(JSON.stringify(cuerpo), { status })),
    );
}

afterEach(() => {
    vi.unstubAllGlobals();
});

describe("consultarIgnicion", () => {
    it('trata {"error": ...} con HTTP 200 como aviso, no como resultado', async () => {
        // La API contesta 200 con un objeto de error. Antes ese objeto entraba
        // en el estado y se pintaba "undefined%".
        respondeCon({ error: "No se pueden predecir igniciones en fechas futuras no modeladas." });
        const r = await consultarIgnicion(40.25, -5.14, "2025-08-14");
        expect(r.ok).toBe(false);
        if (!r.ok) expect(r.aviso).toContain("fechas futuras");
    });

    it("no inventa una prediccion cuando la red falla", async () => {
        // page.tsx rellenaba probability: 0.12, risk_level: "Low" y lo pintaba
        // como si fuera del modelo.
        vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("Failed to fetch"); }));
        const r = await consultarIgnicion(40.25, -5.14, "2024-08-14");
        expect(r.ok).toBe(false);
        if (!r.ok) expect(r.aviso).toMatch(/no responde|no est/i);
    });

    it("trata un HTTP 500 como aviso", async () => {
        respondeCon({ detail: "boom" }, 500);
        const r = await consultarIgnicion(40.25, -5.14, "2024-08-14");
        expect(r.ok).toBe(false);
        if (!r.ok) expect(r.aviso).toContain("500");
    });

    it("devuelve el resultado cuando la respuesta es buena", async () => {
        respondeCon(RESPUESTA);
        const r = await consultarIgnicion(40.25, -5.14, "2024-08-15");
        expect(r.ok).toBe(true);
        if (r.ok) {
            expect(r.datos.probabilidad).toBe(0.67);
            expect(r.datos.nivel).toBe("moderado");
            expect(r.datos.cortes.alto).toBe(0.9238260984420776);
            expect(r.datos.variables[0].fuente).toBe("Open-Meteo · archivo");
        }
    });

    it("manda la fecha tal cual: es el dia para el que se predice", async () => {
        // El desplazamiento a la vispera lo hace la API (M6), no el frontend.
        const espia = vi.fn(async (_url: string, _init: RequestInit) =>
            new Response(JSON.stringify(RESPUESTA)),
        );
        vi.stubGlobal("fetch", espia);
        await consultarIgnicion(40.25, -5.14, "2024-08-15");
        const cuerpo = JSON.parse(espia.mock.calls[0][1].body as string);
        expect(cuerpo).toEqual({ lat: 40.25, lon: -5.14, date: "2024-08-15" });
    });

    it.each([
        ["sin probabilidad", { probabilidad: undefined }],
        ["sin cortes", { cortes: undefined }],
        ["con un corte que no es numero", { cortes: { moderado: 0.3, alto: null, extremo: 0.9 } }],
        ["con un nivel desconocido", { nivel: "Extreme" }],
        ["sin variables", { variables: undefined }],
        ["sin celda", { celda: null }],
        ["con una ruta desconocida", { ruta: "otra" }],
    ])("rechaza una respuesta 200 %s", async (_caso, cambio) => {
        // Un 200 con el cuerpo a medias no puede convertirse en "undefined"
        // en pantalla, ni en una escala sin cortes.
        respondeCon({ ...RESPUESTA, ...cambio });
        const r = await consultarIgnicion(40.25, -5.14, "2024-08-15");
        expect(r.ok).toBe(false);
        if (!r.ok) expect(r.aviso).toContain("incompleta");
    });

    it("rechaza un cuerpo null sin lanzar excepcion", async () => {
        // Si respuesta.json() resuelve a null, leer datos.error lanzaria TypeError.
        // Eso dejaria al caller (que espera Promise<Respuesta>) colgando sin try/catch.
        vi.stubGlobal(
            "fetch",
            vi.fn(async () => new Response("null", { status: 200 })),
        );
        const r = await consultarIgnicion(40.25, -5.14, "2024-08-14");
        expect(r.ok).toBe(false);
    });
});

describe("consultarAvance", () => {
    it("no manda duration_hours", async () => {
        // El campo no existe en SpreadRequest: el backend lo ignoraba y el
        // boton anunciaba 48 h sobre un modelo de horizonte 1 dia.
        const espia = vi.fn(async (url: string, init: RequestInit) =>
            new Response(JSON.stringify({
                geojson_polygon: [], area_hectares: 1842, ros_m_min: 2.4, horizon_days: 1,
            })),
        );
        vi.stubGlobal("fetch", espia);
        await consultarAvance(40.25, -5.14, "2024-08-14");
        const cuerpo = JSON.parse(espia.mock.calls[0][1].body as string);
        expect(cuerpo).toEqual({ lat: 40.25, lon: -5.14, date: "2024-08-14" });
    });

    it("propaga el error del modelo sin cargar", async () => {
        respondeCon({ error: "Spread model not loaded. Weights may be missing." });
        const r = await consultarAvance(40.25, -5.14, "2024-08-14");
        expect(r.ok).toBe(false);
        if (!r.ok) expect(r.aviso).toContain("Spread model not loaded");
    });
});

describe("el rango de fechas", () => {
    it("empieza el 2 de enero de 2008", () => {
        expect(FECHA_MIN).toBe("2008-01-02");
    });

    it("acaba mañana, no el ultimo dia del datacubo", () => {
        const hoy = new Date(2026, 10, 20, 18, 30); // 20 de noviembre de 2026
        expect(fechaDeHoy(hoy)).toBe("2026-11-20");
        expect(fechaMaxima(hoy)).toBe("2026-11-21");
    });

    it("cruza bien el fin de mes y el fin de año", () => {
        expect(fechaMaxima(new Date(2026, 10, 30))).toBe("2026-12-01");
        expect(fechaMaxima(new Date(2026, 11, 31))).toBe("2027-01-01");
        expect(fechaMaxima(new Date(2028, 1, 28))).toBe("2028-02-29");
    });

    it("usa la fecha local, no la UTC", () => {
        // A las 00:30 de España todavia es "ayer" en UTC. `toISOString()`
        // daria el 19 y el selector no dejaria elegir mañana.
        const madrugada = new Date(2026, 10, 20, 0, 30);
        expect(fechaDeHoy(madrugada)).toBe("2026-11-20");
    });
});
```

- [ ] **Paso 2: Ejecutar los tests y verificar que fallan**

Run: `cd src/web && npm test`
Expected: FAIL en `lib/api.test.ts` — `fechaDeHoy` y `fechaMaxima` no existen.

- [ ] **Paso 3: Sustituir en `lib/api.ts` las fechas y los tipos de ignición**

Desde el comentario `/** Primer día con datos climáticos y topográficos. … */` (encima de `FECHA_MIN`) hasta la línea anterior a `export interface Avance {` — son `FECHA_MIN`, `FECHA_MAX`, `Condiciones` e `Ignicion` — poner:

```ts
/**
 * Primera fecha que se puede consultar. La valida src/api/consulta.py.
 *
 * La fecha de una consulta es el día PARA EL QUE se predice, y la ventana de
 * entrada del modelo son los tres días anteriores: con el 2 de enero de 2008
 * empieza el 30-12-2007, dentro del datacubo.
 */
export const FECHA_MIN = "2008-01-02";

/**
 * Fecha local en ISO (`2026-11-20`).
 *
 * No `toISOString()`: esa da la fecha en UTC, y entre medianoche y la una o
 * las dos de la madrugada en España todavía es "ayer". La API compara contra
 * `date.today()`, que es hora local, y las dos tienen que contar igual.
 */
export function isoLocal(dia: Date): string {
    const mes = String(dia.getMonth() + 1).padStart(2, "0");
    const d = String(dia.getDate()).padStart(2, "0");
    return `${dia.getFullYear()}-${mes}-${d}`;
}

export function fechaDeHoy(ahora: Date = new Date()): string {
    return isoLocal(ahora);
}

/**
 * Última fecha que se puede consultar: mañana.
 *
 * El modelo predice el día siguiente al último con datos, y el último con
 * datos es hoy. Hasta el 20-11-2026 esto era la constante `2024-12-31`, el
 * final del datacubo; después de esa fecha la API usa la ruta en vivo.
 */
export function fechaMaxima(ahora: Date = new Date()): string {
    return isoLocal(new Date(ahora.getFullYear(), ahora.getMonth(), ahora.getDate() + 1));
}

export type NombreNivel = "bajo" | "moderado" | "alto" | "extremo";
const NIVELES: readonly string[] = ["bajo", "moderado", "alto", "extremo"];

/** Dónde empieza cada nivel, en probabilidad. Los fija el checkpoint y los manda la API. */
export interface Cortes {
    moderado: number;
    alto: number;
    extremo: number;
}

/** Una lectura de la hoja de condiciones, con su procedencia. */
export interface Variable {
    clave: string;
    etiqueta: string;
    /** En la unidad que se enseña. `null` es un hueco en el dato, no un cero. */
    valor: number | null;
    unidad: string;
    decimales: number;
    grupo: string;
    /** `Open-Meteo · archivo`, `Open-Meteo · pronóstico`, `IberFire`, `CLMS`, `CEMS`… */
    fuente: string;
    /** ISO. `null` en las estáticas, que no tienen fecha. */
    fecha_dato: string | null;
    /** Días entre el dato y el último día de la ventana. `null` en las estáticas. */
    antiguedad_dias: number | null;
    /** El dato es el último día del datacubo, usado porque no hay nada más nuevo. */
    respaldo: boolean;
}

export interface Celda {
    fil: number;
    col: number;
    /** Anillo cerrado de 5 puntos `[lat, lon]`, como `bordesCelda` de lib/laea. */
    bordes: [number, number][];
}

export type Ruta = "cubo" | "en vivo";

/** La respuesta de `POST /predict/ignition`. El contrato está en el plan del 20-11-2026. */
export interface Ignicion {
    probabilidad: number;
    nivel: NombreNivel;
    cortes: Cortes;
    /** El día para el que se predice: la fecha que se pidió. */
    fecha_objetivo: string;
    /** El último día de la ventana de entrada: la víspera. */
    ultimo_dia_ventana: string;
    ruta: Ruta;
    celda: Celda;
    variables: Variable[];
}

function esNumero(valor: unknown): valor is number {
    return typeof valor === "number" && Number.isFinite(valor);
}

/**
 * ¿Es esto una respuesta de ignición entera?
 *
 * Se comprueba campo a campo lo que la interfaz va a pintar. Un 200 con el
 * cuerpo a medias no puede llegar a un componente: saldría `undefined` donde
 * va una cifra, o una escala sin cortes.
 */
function esIgnicion(d: Record<string, unknown>): boolean {
    const cortes = d.cortes as Record<string, unknown> | null | undefined;
    const celda = d.celda as Record<string, unknown> | null | undefined;
    return (
        esNumero(d.probabilidad) &&
        typeof d.nivel === "string" &&
        NIVELES.includes(d.nivel) &&
        typeof cortes === "object" &&
        cortes !== null &&
        esNumero(cortes.moderado) &&
        esNumero(cortes.alto) &&
        esNumero(cortes.extremo) &&
        typeof d.fecha_objetivo === "string" &&
        typeof d.ultimo_dia_ventana === "string" &&
        (d.ruta === "cubo" || d.ruta === "en vivo") &&
        typeof celda === "object" &&
        celda !== null &&
        Array.isArray(celda.bordes) &&
        Array.isArray(d.variables)
    );
}
```

- [ ] **Paso 4: Usar el validador en `consultarIgnicion`**

El tercer argumento de `pedir`, `(d) => typeof d.probability === "number"`, pasa a ser `esIgnicion`:

```ts
    return pedir<Ignicion>(
        "/predict/ignition",
        envio({ lat, lon, date: fecha }),
        esIgnicion,
    );
```

- [ ] **Paso 5: Ejecutar tests y compilador**

Run: `cd src/web && npm test && npx tsc --noEmit`
Expected: 46 passed (19 en `lib/api.test.ts`), y `tsc` sin errores.

- [ ] **Paso 6: Commit**

```bash
git add src/web/lib/api.ts src/web/lib/api.test.ts
git commit -m "$(cat <<'EOF'
feat(web): el contrato nuevo de la API y fechas hasta mañana

lib/api.ts tipa la respuesta de /predict/ignition tal como la fija el plan
(probabilidad, nivel, cortes, fechas, ruta, celda y variables con
procedencia) y rechaza un 200 al que le falte algo de lo que se pinta.
FECHA_MAX deja de ser el final del datacubo: la ultima fecha es mañana, en
hora local.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```

---

## Task 10: `riesgo.ts` sin números y `EscalaRiesgo` con los cortes de la respuesta

`lib/riesgo.ts` tiene 0,25 / 0,50 / 0,75 escritos a mano y decide por su cuenta a qué nivel pertenece una probabilidad. Deja de hacer las dos cosas: las bandas se construyen con los `cortes` de la respuesta y el nivel es el que dice la API.

Con el modelo servido las bandas salen muy desiguales (moderado va de 0,32 a 0,92; extremo es el último 1 %). Se dibujan así: es la forma real de la salida del modelo.

**Files:**
- Modify (reescritos): `src/web/lib/riesgo.ts`, `src/web/lib/riesgo.test.ts`, `src/web/components/EscalaRiesgo.tsx`, `src/web/components/EscalaRiesgo.test.tsx`
- Modify: `src/web/app/globals.css`

**Interfaces:**
- Consumes: `Cortes`, `NombreNivel` de `@/lib/api` (Task 9); `numero`, `fecha` de `@/lib/formato`.
- Produces:
  - en `@/lib/riesgo`: `interface Banda { nombre; corto; token; desde; hasta }`, `bandas(cortes: Cortes): Banda[]` (cuatro, de 0 a 1), `tokenDe(nivel: NombreNivel): string`. **Desaparecen `NIVELES` y `nivelDe`.**
  - `<EscalaRiesgo probabilidad nivel cortes fechaObjetivo />`

- [ ] **Paso 1: Sustituir los dos ficheros de test**

`src/web/lib/riesgo.test.ts`:

```ts
import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { bandas, tokenDe } from "./riesgo";

// Los cortes del checkpoint servido, models/ignition_convlstm_v2.pth.
const CORTES = { moderado: 0.3247738182544708, alto: 0.9238260984420776, extremo: 0.9894728064537048 };

describe("bandas", () => {
    it("usa los cortes que se le dan, no unos propios", () => {
        const b = bandas(CORTES);
        expect(b.map((x) => x.nombre)).toEqual(["bajo", "moderado", "alto", "extremo"]);
        expect(b.map((x) => x.desde)).toEqual([0, CORTES.moderado, CORTES.alto, CORTES.extremo]);
        expect(b.map((x) => x.hasta)).toEqual([CORTES.moderado, CORTES.alto, CORTES.extremo, 1]);
    });

    it("cubre [0,1] sin huecos ni solapes", () => {
        const b = bandas(CORTES);
        expect(b[0].desde).toBe(0);
        expect(b[b.length - 1].hasta).toBe(1);
        for (let i = 1; i < b.length; i++) expect(b[i].desde).toBe(b[i - 1].hasta);
    });

    it("con otros cortes salen otras bandas", () => {
        const b = bandas({ moderado: 0.1, alto: 0.3, extremo: 0.7 });
        expect(b[1].hasta - b[1].desde).toBeCloseTo(0.2, 10);
    });

    it("da el token de color de cada nivel", () => {
        expect(tokenDe("extremo")).toBe("--extremo");
        expect(bandas(CORTES)[0].token).toBe("--bajo");
    });
});

describe("riesgo.ts", () => {
    it("no tiene ningun numero con decimales: los cortes son de la API", () => {
        // Si alguien vuelve a escribir aqui un 0,25 o un 0,5, la cifra y el
        // color pueden volver a contar cosas distintas sin que nada falle.
        const fuente = readFileSync(path.resolve(import.meta.dirname, "riesgo.ts"), "utf8");
        const codigo = fuente
            .replace(/\/\*[\s\S]*?\*\//g, "")
            .replace(/\/\/.*$/gm, "");
        expect(codigo).not.toMatch(/\d[.,]\d/);
        expect(codigo).not.toMatch(/nivelDe/);
    });
});
```

`src/web/components/EscalaRiesgo.test.tsx`:

```tsx
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import EscalaRiesgo from "./EscalaRiesgo";

afterEach(cleanup);

// Los cortes del checkpoint servido, models/ignition_convlstm_v2.pth.
const CORTES = { moderado: 0.3247738182544708, alto: 0.9238260984420776, extremo: 0.9894728064537048 };

function escala(probabilidad = 0.67, nivel: "bajo" | "moderado" | "alto" | "extremo" = "moderado") {
    return render(
        <EscalaRiesgo
            probabilidad={probabilidad}
            nivel={nivel}
            cortes={CORTES}
            fechaObjetivo="2024-08-15"
        />,
    );
}

describe("EscalaRiesgo", () => {
    it("con 0,67 y los cortes del checkpoint sale «moderado»", () => {
        // La consulta real del 16-11-2026. Con 0,25 / 0,50 / 0,75 escritos en
        // el frontend esto habria salido «alto» mientras la API decia moderado.
        const { container } = escala();
        expect(screen.getByText("0,67")).not.toBeNull();
        expect(container.querySelector(".lectura-nivel")?.textContent).toBe("moderado");
        const opacidades = Array.from(container.querySelectorAll(".escala-banda")).map(
            (b) => (b as HTMLElement).style.opacity,
        );
        expect(opacidades).toEqual(["0.18", "1", "0.18", "0.18"]);
    });

    it("dibuja las bandas con el ancho que dan los cortes de la respuesta", () => {
        const { container } = escala();
        const anchos = Array.from(container.querySelectorAll(".escala-banda")).map((b) =>
            Number((b as HTMLElement).style.flexGrow),
        );
        expect(anchos[0]).toBeCloseTo(0.3248, 4);
        expect(anchos[1]).toBeCloseTo(0.9238 - 0.3248, 3);
        expect(anchos[2]).toBeCloseTo(0.9895 - 0.9238, 3);
        expect(anchos[3]).toBeCloseTo(1 - 0.9895, 3);
    });

    it("el nivel es el que dice la API, aunque la cifra este en el borde", () => {
        // El frontend no recalcula el nivel: si lo hiciera, un redondeo en el
        // corte podria pintar un color y escribir otro nombre.
        const { container } = escala(0.9238260984420776, "alto");
        expect(container.querySelector(".lectura-nivel")?.textContent).toBe("alto");
    });

    it("dice para que dia es la probabilidad", () => {
        const { container } = escala();
        expect(container.textContent).toContain("probabilidad de ignición el 15/08/2024");
    });

    it("escribe los tres cortes, que en las bandas estrechas no caben", () => {
        const { container } = escala();
        expect(container.querySelector(".escala-cortes")?.textContent).toBe(
            "moderado desde 0,32 · alto desde 0,92 · extremo desde 0,99",
        );
        const pie = Array.from(container.querySelectorAll(".escala-pie span")).map(
            (s) => s.textContent,
        );
        expect(pie).toEqual(["bajo", "mod", "", ""]);
    });

    it("nunca escribe un porcentaje: la lectura es la probabilidad", () => {
        const { container } = escala();
        expect(container.textContent).not.toContain("%");
    });

    it("coloca la aguja donde cae la probabilidad", () => {
        const { container } = escala();
        const aguja = container.querySelector(".escala-aguja") as HTMLElement;
        expect(aguja.style.left).toBe("67%");
    });
});
```

- [ ] **Paso 2: Ejecutar los tests y verificar que fallan**

Run: `cd src/web && npm test`
Expected: FAIL — `bandas` y `tokenDe` no existen; `EscalaRiesgo` no acepta `nivel` ni `cortes`.

- [ ] **Paso 3: Sustituir `src/web/lib/riesgo.ts` entero**

```ts
import type { Cortes, NombreNivel } from "./api";

/**
 * Los niveles de peligro: nombre, forma corta y color. NINGÚN número.
 *
 * Dónde empieza cada nivel lo dice la respuesta de la API (`cortes`), que lo
 * saca del checkpoint: el umbral de máximo F1 y los cuantiles 90 y 99 de la
 * probabilidad en validación. Este fichero tuvo 0,25 / 0,50 / 0,75 escritos a
 * mano, y el 16-11-2026 una consulta real dio 0,67: la API dijo «moderado» y
 * aquí habría salido «alto». Dos opiniones sobre dónde empieza un nivel son
 * una de más, así que el frontend dejó de tener la suya. Tampoco decide a qué
 * nivel pertenece una probabilidad: eso también viene en la respuesta.
 *
 * `token` es el nombre de la variable CSS, sin `var()`, para que quien pinte
 * decida si la usa como color de texto, de trazo o de relleno.
 */
export interface Banda {
    nombre: NombreNivel;
    /** Forma corta para el pie de la escala, donde no cabe la larga. */
    corto: string;
    token: string;
    desde: number;
    hasta: number;
}

const ORDEN: readonly { nombre: NombreNivel; corto: string }[] = [
    { nombre: "bajo", corto: "bajo" },
    { nombre: "moderado", corto: "mod" },
    { nombre: "alto", corto: "alto" },
    { nombre: "extremo", corto: "extr" },
];

export function tokenDe(nivel: NombreNivel): string {
    return `--${nivel}`;
}

/**
 * Las cuatro bandas de la escala, de 0 a 1, con los cortes de la respuesta.
 *
 * Salen muy desiguales con el modelo servido (moderado va de 0,32 a 0,92 y
 * extremo ocupa el último 1 %). Es la forma real de la salida del modelo y se
 * dibuja así: no se reparten en cuartos para que quede más bonito.
 */
export function bandas(cortes: Cortes): Banda[] {
    const limites = [0, cortes.moderado, cortes.alto, cortes.extremo, 1];
    return ORDEN.map((nivel, i) => ({
        ...nivel,
        token: tokenDe(nivel.nombre),
        desde: limites[i],
        hasta: limites[i + 1],
    }));
}
```

- [ ] **Paso 4: Sustituir `src/web/components/EscalaRiesgo.tsx` entero**

```tsx
import type { Cortes, NombreNivel } from "@/lib/api";
import { fecha, numero } from "@/lib/formato";
import { bandas, tokenDe } from "@/lib/riesgo";

/** Por debajo de este ancho (en probabilidad) el nombre de la banda no cabe en el pie. */
const ANCHO_MINIMO_DEL_ROTULO = 0.12;

interface EscalaProps {
    probabilidad: number;
    /** Lo dice la API. Aquí no se decide a qué nivel pertenece una probabilidad. */
    nivel: NombreNivel;
    cortes: Cortes;
    /** El día para el que se predice, en ISO. */
    fechaObjetivo: string;
}

/**
 * El foco de atencion del collar.
 *
 * No es un numero grande: es la lectura situada sobre una escala bandeada. Se
 * ve `0,67`, se ve que cae en *moderado*, y se ve a que distancia esta del
 * corte -- que es la informacion que un numero suelto esconde.
 *
 * Las bandas se dibujan con los cortes de la respuesta, que son los del
 * checkpoint, y salen muy desiguales. Es la forma real de la salida del
 * modelo. Los tres cortes se escriben debajo, porque en las bandas estrechas
 * no cabe ni el nombre.
 *
 * Solo la banda del nivel lleva color pleno; las otras tres quedan al 18%
 * sobre el fondo del panel.
 */
export default function EscalaRiesgo({ probabilidad, nivel, cortes, fechaObjetivo }: EscalaProps) {
    const lectura = numero(probabilidad, 2);
    const escala = bandas(cortes);

    return (
        <section className="bloque">
            <p className="rotulo">probabilidad de ignición el {fecha(fechaObjetivo)}</p>
            <p className="lectura">
                <span className="lectura-cifra">{lectura}</span>
                <span className="lectura-nivel" style={{ color: `var(${tokenDe(nivel)})` }}>
                    {nivel}
                </span>
            </p>

            <div
                className="escala"
                role="img"
                aria-label={`probabilidad ${lectura}, nivel ${nivel}`}
            >
                {escala.map((banda) => (
                    <div
                        key={banda.nombre}
                        className="escala-banda"
                        style={{
                            flexGrow: banda.hasta - banda.desde,
                            flexBasis: 0,
                            background: `var(${banda.token})`,
                            opacity: banda.nombre === nivel ? 1 : 0.18,
                        }}
                    />
                ))}
                <span className="escala-aguja" style={{ left: `${probabilidad * 100}%` }} />
            </div>

            <div className="escala-pie" aria-hidden="true">
                {escala.map((banda) => (
                    <span
                        key={banda.nombre}
                        className="rotulo"
                        style={{ flexGrow: banda.hasta - banda.desde, flexBasis: 0 }}
                    >
                        {banda.hasta - banda.desde >= ANCHO_MINIMO_DEL_ROTULO ? banda.corto : ""}
                    </span>
                ))}
            </div>

            <p className="rotulo escala-cortes">
                moderado desde {numero(cortes.moderado, 2)} · alto desde {numero(cortes.alto, 2)} ·
                extremo desde {numero(cortes.extremo, 2)}
            </p>
        </section>
    );
}
```

- [ ] **Paso 5: Ajustar `app/globals.css`**

En `:root`, el comentario de la escala de peligro pasa a ser:

```css
    /* Escala de peligro. Los cortes los fija el checkpoint y llegan en la
       respuesta de la API (`cortes`). Aqui solo estan los colores. */
```

Y debajo de la regla `.escala-pie { … }`:

```css
/* Las bandas estrechas no tienen rotulo, pero conservan su hueco. */
.escala-pie span {
    min-width: 0;
    overflow: hidden;
    white-space: nowrap;
}

.escala-cortes {
    margin-top: 2px;
}
```

- [ ] **Paso 6: Ejecutar tests y compilador**

Run: `cd src/web && npm test && npx tsc --noEmit`
Expected: 42 passed (5 en `riesgo.test.ts`, 7 en `EscalaRiesgo.test.tsx`), `tsc` sin errores.

- [ ] **Paso 7: Commit**

```bash
git add src/web/lib/riesgo.ts src/web/lib/riesgo.test.ts \
        src/web/components/EscalaRiesgo.tsx src/web/components/EscalaRiesgo.test.tsx \
        src/web/app/globals.css
git commit -m "$(cat <<'EOF'
fix(web): la escala se dibuja con los cortes de la respuesta

riesgo.ts tenia 0,25 / 0,50 / 0,75 escritos a mano mientras la API usa los
cortes del checkpoint: con 0,67 la API decia moderado y aqui habria salido
alto. El frontend deja de tener numeros propios y de decidir el nivel; las
bandas salen de `cortes` y el nivel es el de la respuesta.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```

---

## Task 11: `Consulta.tsx` y `HojaCondiciones.tsx` con procedencia

La hoja ya no conoce ocho variables fijas: pinta las que manda la API, cada una con su procedencia debajo, y resalta la antigüedad cuando el dato tiene más de 10 días (D25).

**Files:**
- Create: `src/web/lib/procedencia.ts`, `src/web/lib/procedencia.test.ts`, `src/web/components/HojaCondiciones.tsx`, `src/web/components/HojaCondiciones.test.tsx`, `src/web/components/Consulta.tsx`
- Modify: `src/web/lib/formato.ts`, `src/web/lib/formato.test.ts`, `src/web/app/globals.css`

**Interfaces:**
- Consumes: `Variable`, `FECHA_MIN`, `fechaMaxima` de `@/lib/api` (Task 9); `numero`, `fecha` de `@/lib/formato`.
- Produces:
  - `coordenadaDesde(texto: string): number | null` en `@/lib/formato`
  - `UMBRAL_ANTIGUEDAD_DIAS = 10` y `procedencia(variable: Variable): { texto: string; antigua: boolean }` en `@/lib/procedencia`
  - `<HojaCondiciones variables={Variable[]} />`
  - `<Consulta fecha onFecha punto onPunto />` con `punto: { lat: number; lon: number } | null` y `onPunto: (lat, lon) => void`

- [ ] **Paso 1: Escribir los tests que fallan**

En `src/web/lib/formato.test.ts`, ampliar el import que ya existe a `import { coordenadaDesde, fecha, numero } from "./formato";` y añadir al final:

```ts
describe("coordenadaDesde", () => {
    it("acepta coma decimal, que es como se escribe aqui", () => {
        expect(coordenadaDesde("40,2534")).toBe(40.2534);
    });

    it("acepta punto decimal, que es lo que pega quien copia de un mapa", () => {
        expect(coordenadaDesde("-5.14")).toBe(-5.14);
    });

    it("devuelve null en vez de NaN cuando no hay numero", () => {
        expect(coordenadaDesde("")).toBeNull();
        expect(coordenadaDesde("norte")).toBeNull();
    });
});
```

Crear `src/web/lib/procedencia.test.ts`:

```ts
import { describe, expect, it } from "vitest";
import type { Variable } from "./api";
import { UMBRAL_ANTIGUEDAD_DIAS, procedencia } from "./procedencia";

const BASE: Variable = {
    clave: "ndvi", etiqueta: "NDVI", valor: 0.41, unidad: "", decimales: 2,
    grupo: "satélite e índices", fuente: "CLMS", fecha_dato: "2026-09-01",
    antiguedad_dias: 79, respaldo: false,
};

describe("procedencia", () => {
    it("un dato viejo dice de que fecha es y cuanto tiene, y se resalta", () => {
        expect(procedencia(BASE)).toEqual({
            texto: "CLMS · 01/09/2026 · 79 días antes",
            antigua: true,
        });
    });

    it("un dato del dia no lleva antigüedad", () => {
        const meteo = { ...BASE, fuente: "Open-Meteo · archivo", fecha_dato: "2026-11-19", antiguedad_dias: 0 };
        expect(procedencia(meteo)).toEqual({ texto: "Open-Meteo · archivo · 19/11/2026", antigua: false });
    });

    it("hasta el umbral no se resalta: una decena es la cadencia normal de NDVI", () => {
        expect(UMBRAL_ANTIGUEDAD_DIAS).toBe(10);
        expect(procedencia({ ...BASE, antiguedad_dias: 10 }).antigua).toBe(false);
        expect(procedencia({ ...BASE, antiguedad_dias: 11 }).antigua).toBe(true);
    });

    it("el respaldo del datacubo se nombra como tal", () => {
        const respaldo = { ...BASE, fuente: "IberFire", fecha_dato: "2024-12-31", antiguedad_dias: 688, respaldo: true };
        expect(procedencia(respaldo).texto).toBe("IberFire, último día · 31/12/2024 · 688 días antes");
    });

    it("una estatica no tiene fecha y no se resalta", () => {
        const estatica = { ...BASE, fuente: "IberFire", fecha_dato: null, antiguedad_dias: null };
        expect(procedencia(estatica)).toEqual({ texto: "IberFire · dato fijo", antigua: false });
    });
});
```

Crear `src/web/components/HojaCondiciones.test.tsx`:

```tsx
import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import type { Variable } from "@/lib/api";
import HojaCondiciones from "./HojaCondiciones";

afterEach(cleanup);

function variable(cambios: Partial<Variable>): Variable {
    return {
        clave: "temperatura", etiqueta: "temperatura", valor: 34.2, unidad: "°C", decimales: 1,
        grupo: "meteorología", fuente: "Open-Meteo · archivo", fecha_dato: "2026-11-19",
        antiguedad_dias: 0, respaldo: false, ...cambios,
    };
}

const VARIABLES: Variable[] = [
    variable({}),
    variable({ clave: "viento", etiqueta: "viento", valor: 1041.5, unidad: "km/h" }),
    variable({ clave: "elevacion", etiqueta: "elevación", valor: 1240, unidad: "m", decimales: 0,
               grupo: "terreno", fuente: "IberFire", fecha_dato: null, antiguedad_dias: null }),
    variable({ clave: "ndvi", etiqueta: "NDVI", valor: 0.41, unidad: "", decimales: 2,
               grupo: "satélite e índices", fuente: "CLMS", fecha_dato: "2026-09-01",
               antiguedad_dias: 79 }),
    variable({ clave: "lst", etiqueta: "LST", valor: null, unidad: "°C",
               grupo: "satélite e índices", fuente: "CLMS", fecha_dato: "2026-09-21",
               antiguedad_dias: 59 }),
];

describe("HojaCondiciones", () => {
    it("escribe cada lectura con coma decimal y punto de millares", () => {
        const { container } = render(<HojaCondiciones variables={VARIABLES} />);
        const valores = Array.from(container.querySelectorAll(".pareja-valor")).map((v) => v.textContent);
        expect(valores).toEqual(["34,2", "1.041,5", "1.240", "0,41", "sin dato"]);
    });

    it("pone al lado de cada lectura de donde sale", () => {
        const { container } = render(<HojaCondiciones variables={VARIABLES} />);
        const origenes = Array.from(container.querySelectorAll(".procedencia")).map((p) => p.textContent);
        expect(origenes[0]).toBe("Open-Meteo · archivo · 19/11/2026");
        expect(origenes[2]).toBe("IberFire · dato fijo");
        expect(origenes[3]).toBe("CLMS · 01/09/2026 · 79 días antes");
    });

    it("resalta solo los datos viejos", () => {
        const { container } = render(<HojaCondiciones variables={VARIABLES} />);
        const antiguas = Array.from(container.querySelectorAll(".procedencia-antigua")).map(
            (p) => p.textContent,
        );
        expect(antiguas).toHaveLength(2);
        expect(antiguas[0]).toContain("79 días antes");
    });

    it("un hueco se escribe «sin dato», sin unidad y sin cero", () => {
        const { container } = render(<HojaCondiciones variables={VARIABLES} />);
        const filas = Array.from(container.querySelectorAll(".lectura-fila"));
        const lst = filas[filas.length - 1];
        expect(lst.querySelector(".pareja-valor")?.textContent).toBe("sin dato");
        expect(lst.querySelector(".pareja-unidad")?.textContent).toBe("");
        // Y sigue diciendo de que fecha es el fichero en el que falta.
        expect(lst.querySelector(".procedencia")?.textContent).toContain("21/09/2026");
    });

    it("agrupa las lecturas bajo el rotulo que manda la API, en su orden", () => {
        const { container } = render(<HojaCondiciones variables={VARIABLES} />);
        const rotulos = Array.from(container.querySelectorAll(".hoja-grupo > .rotulo")).map(
            (r) => r.textContent,
        );
        expect(rotulos).toEqual(["meteorología", "terreno", "satélite e índices"]);
    });
});
```

- [ ] **Paso 2: Ejecutar los tests y verificar que fallan**

Run: `cd src/web && npm test`
Expected: FAIL — no existen `coordenadaDesde`, `./procedencia` ni `./HojaCondiciones`.

- [ ] **Paso 3: Añadir `coordenadaDesde` al final de `lib/formato.ts`**

```ts
/**
 * Texto de un campo a coordenada.
 *
 * Acepta coma —que es como se escribe un decimal en español— y punto, que es
 * lo que pega quien copia de otro mapa. Devuelve `null` y no `NaN`: un `NaN`
 * viaja callado hasta la petición y vuelve como un error del backend sobre
 * coordenadas fuera de la Península, que no es lo que ha pasado.
 */
export function coordenadaDesde(texto: string): number | null {
    const valor = Number.parseFloat(texto.trim().replace(",", "."));
    return Number.isFinite(valor) ? valor : null;
}
```

- [ ] **Paso 4: Crear `lib/procedencia.ts`**

```ts
import type { Variable } from "./api";
import { fecha } from "./formato";

/**
 * A partir de cuántos días se resalta la antigüedad de un dato.
 *
 * Diez, porque es la cadencia más lenta de las fuentes: NDVI y LAI se
 * publican por decenas, así que un dato de hasta diez días es el último que
 * existe. Más de diez ya no es cadencia: es que la fuente va con retraso o
 * que se está usando un respaldo, y eso tiene que verse sin buscarlo.
 */
export const UMBRAL_ANTIGUEDAD_DIAS = 10;

export interface Procedencia {
    texto: string;
    /** El dato tiene más de `UMBRAL_ANTIGUEDAD_DIAS` días: se resalta. */
    antigua: boolean;
}

/**
 * La procedencia corta que va al lado de cada lectura.
 *
 * No calcula nada: la fuente, la fecha y la antigüedad vienen en la respuesta.
 * Aquí solo se decide cómo se escribe y cuándo se resalta.
 */
export function procedencia(variable: Variable): Procedencia {
    if (variable.fecha_dato === null || variable.antiguedad_dias === null) {
        return { texto: `${variable.fuente} · dato fijo`, antigua: false };
    }
    const fuente = variable.respaldo ? `${variable.fuente}, último día` : variable.fuente;
    const base = `${fuente} · ${fecha(variable.fecha_dato)}`;
    const dias = variable.antiguedad_dias;
    if (dias <= UMBRAL_ANTIGUEDAD_DIAS) return { texto: base, antigua: false };
    return { texto: `${base} · ${dias} días antes`, antigua: true };
}
```

- [ ] **Paso 5: Crear `components/HojaCondiciones.tsx`**

```tsx
import type { Variable } from "@/lib/api";
import { numero } from "@/lib/formato";
import { procedencia } from "@/lib/procedencia";

/**
 * La hoja de condiciones: cada lectura con su procedencia al lado.
 *
 * Valores alineados por la coma y unidades en columna propia, para escanearla
 * en vertical como un parte de observacion. Debajo de cada lectura, de donde
 * sale y de que fecha es; cuando el dato tiene mas de unos dias, la antigüedad
 * se ve sin buscarla.
 *
 * La hoja no sabe que variables hay ni en que unidad van: pinta lo que manda
 * la API, en el orden en que lo manda. Un hueco (`valor: null`) se escribe
 * «sin dato»: no se rellena con un cero ni se esconde la fila, porque el
 * modelo tambien ha visto ese hueco.
 */
export default function HojaCondiciones({ variables }: { variables: Variable[] }) {
    const grupos: { nombre: string; filas: Variable[] }[] = [];
    for (const variable of variables) {
        const ultimo = grupos[grupos.length - 1];
        if (ultimo && ultimo.nombre === variable.grupo) ultimo.filas.push(variable);
        else grupos.push({ nombre: variable.grupo, filas: [variable] });
    }

    return (
        <section className="bloque hoja">
            {grupos.map((grupo) => (
                <div className="hoja-grupo" key={grupo.nombre}>
                    <p className="rotulo">{grupo.nombre}</p>
                    {grupo.filas.map((variable) => {
                        const origen = procedencia(variable);
                        return (
                            <div className="lectura-fila" key={variable.clave}>
                                <div className="pareja">
                                    <span className="pareja-nombre">{variable.etiqueta}</span>
                                    <span className="pareja-valor">
                                        {variable.valor === null
                                            ? "sin dato"
                                            : numero(variable.valor, variable.decimales)}
                                    </span>
                                    <span className="pareja-unidad">
                                        {variable.valor === null ? "" : variable.unidad}
                                    </span>
                                </div>
                                <p
                                    className={
                                        origen.antigua ? "procedencia procedencia-antigua" : "procedencia"
                                    }
                                >
                                    {origen.texto}
                                </p>
                            </div>
                        );
                    })}
                </div>
            ))}
        </section>
    );
}
```

- [ ] **Paso 6: Crear `components/Consulta.tsx`**

```tsx
"use client";

import { useEffect, useState } from "react";
import { FECHA_MIN, fechaMaxima } from "@/lib/api";
import { coordenadaDesde, numero } from "@/lib/formato";

interface ConsultaProps {
    fecha: string;
    onFecha: (fecha: string) => void;
    punto: { lat: number; lon: number } | null;
    onPunto: (lat: number, lon: number) => void;
}

/**
 * Fecha y coordenadas: lo que fija la consulta.
 *
 * La fecha es el dia PARA EL QUE se predice. El selector llega hasta mañana:
 * el modelo predice el dia siguiente al ultimo con datos, y ese es hoy. Hasta
 * el 31-12-2024 la API responde con el datacubo; despues, con datos en vivo, y
 * el collar dice con cual de las dos.
 */
export default function Consulta({ fecha, onFecha, punto, onPunto }: ConsultaProps) {
    const [lat, setLat] = useState("");
    const [lon, setLon] = useState("");

    // El click en el mapa es la via principal; los campos le siguen.
    useEffect(() => {
        if (!punto) return;
        setLat(numero(punto.lat, 4));
        setLon(numero(punto.lon, 4));
    }, [punto]);

    function enviar(evento: React.FormEvent) {
        evento.preventDefault();
        const valorLat = coordenadaDesde(lat);
        const valorLon = coordenadaDesde(lon);
        if (valorLat === null || valorLon === null) return;
        onPunto(valorLat, valorLon);
    }

    return (
        <form className="bloque" onSubmit={enviar}>
            <label className="consulta-fila">
                <span className="pareja-nombre">fecha</span>
                <input
                    className="campo"
                    type="date"
                    value={fecha}
                    min={FECHA_MIN}
                    max={fechaMaxima()}
                    onChange={(e) => {
                        // Al borrar el campo el navegador manda "": no es una fecha.
                        if (e.target.value) onFecha(e.target.value);
                    }}
                />
            </label>

            <div className="consulta-fila">
                <span className="pareja-nombre">celda</span>
                <div className="consulta-coords">
                    <input
                        className="campo"
                        inputMode="decimal"
                        aria-label="latitud"
                        value={lat}
                        onChange={(e) => setLat(e.target.value)}
                    />
                    <input
                        className="campo"
                        inputMode="decimal"
                        aria-label="longitud"
                        value={lon}
                        onChange={(e) => setLon(e.target.value)}
                    />
                </div>
            </div>

            {/* El envio va por Enter; el boton existe para que el formulario
                sea usable con teclado y lector de pantalla. */}
            <button className="accion" type="submit">
                consultar
            </button>
        </form>
    );
}
```

- [ ] **Paso 7: Añadir las clases de la hoja a `app/globals.css`**

Justo antes del comentario `/* --- Consulta: fecha y coordenadas --- */`:

```css
/* Cada lectura lleva debajo su procedencia: de donde sale y de que fecha es.
   Sin `text-transform`, al contrario que `.rotulo`: CLMS, CEMS e IberFire son
   nombres propios. */
.hoja {
    gap: 12px;
}

.hoja-grupo {
    display: flex;
    flex-direction: column;
    gap: 3px;
}

.lectura-fila {
    padding: 1px 0 3px;
}

.procedencia {
    margin: 0;
    font-stretch: 75%;
    font-size: 10.5px;
    line-height: 1.35;
    letter-spacing: 0.02em;
    color: var(--tenue);
}

/* Un dato viejo se ve sin buscarlo. Sin croma: el color es de la salida del
   modelo, y la antigüedad de un dato es algo observado. Se resalta con el
   valor del texto principal y con peso. */
.procedencia-antigua {
    font-weight: 600;
    color: var(--hueso);
}
```

- [ ] **Paso 8: Ejecutar tests y compilador**

Run: `cd src/web && npm test && npx tsc --noEmit`
Expected: 55 passed (13 nuevos: 3 en `formato`, 5 en `procedencia`, 5 en `HojaCondiciones`), `tsc` sin errores.

- [ ] **Paso 9: Commit**

```bash
git add src/web/lib/formato.ts src/web/lib/formato.test.ts \
        src/web/lib/procedencia.ts src/web/lib/procedencia.test.ts \
        src/web/components/HojaCondiciones.tsx src/web/components/HojaCondiciones.test.tsx \
        src/web/components/Consulta.tsx src/web/app/globals.css
git commit -m "$(cat <<'EOF'
feat(web): la hoja de condiciones dice de donde sale cada lectura

Pinta las variables que manda la API, cada una con su fuente y su fecha
debajo, y resalta la antigüedad a partir de diez dias (la cadencia mas lenta
de las fuentes). Un hueco se escribe "sin dato", no cero. El selector de
fecha llega hasta mañana.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```

---

## Task 12: `Collar.tsx`

La columna izquierda, montada. Sin bloque de avance (M1): el collar acaba en la hoja de condiciones, y un bloque más iría debajo, tras otro filete, sin tocar nada de lo de arriba.

**Files:**
- Create: `src/web/components/Collar.tsx`, `src/web/components/Collar.test.tsx`
- Modify: `src/web/app/globals.css`

**Interfaces:**
- Consumes: `Ignicion` de `@/lib/api`; `Aviso` (existe), `Consulta` y `HojaCondiciones` (Task 11), `EscalaRiesgo` (Task 10).
- Produces: `<Collar fecha onFecha punto onPunto ignicion aviso consultando />`, con `ignicion: Ignicion | null`, `aviso: string | null`, `consultando: boolean`.

- [ ] **Paso 1: Escribir el test que falla, `components/Collar.test.tsx`**

```tsx
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Ignicion } from "@/lib/api";
import Collar from "./Collar";

afterEach(cleanup);

const BASE = {
    fecha: "2024-08-15",
    onFecha: vi.fn(),
    punto: { lat: 40.2534, lon: -5.14 },
    onPunto: vi.fn(),
    ignicion: null,
    aviso: null,
    consultando: false,
};

const IGNICION: Ignicion = {
    probabilidad: 0.67,
    nivel: "moderado",
    cortes: { moderado: 0.3247738182544708, alto: 0.9238260984420776, extremo: 0.9894728064537048 },
    fecha_objetivo: "2024-08-15",
    ultimo_dia_ventana: "2024-08-14",
    ruta: "cubo",
    celda: { fil: 456, col: 361, bordes: [] },
    variables: [
        {
            clave: "temperatura", etiqueta: "temperatura", valor: 34.2, unidad: "°C",
            decimales: 1, grupo: "meteorología", fuente: "Open-Meteo · archivo",
            fecha_dato: "2024-08-14", antiguedad_dias: 0, respaldo: false,
        },
    ],
};

describe("Collar", () => {
    it("un aviso no trae ninguna lectura consigo", () => {
        const { container } = render(
            <Collar {...BASE} aviso="La última fecha que se puede consultar es mañana." />,
        );
        expect(screen.getByRole("alert")).not.toBeNull();
        expect(container.querySelector(".lectura-cifra")).toBeNull();
        expect(container.querySelector(".escala")).toBeNull();
    });

    it("sin consulta hecha, la mitad inferior queda vacia", () => {
        // No se rellena con ceros ni con guiones: no hay nada que decir.
        const { container } = render(<Collar {...BASE} />);
        expect(container.querySelector(".escala")).toBeNull();
        expect(container.querySelector(".pareja-unidad")).toBeNull();
        expect(screen.queryByRole("alert")).toBeNull();
    });

    it("con resultado enseña la escala, la ruta y la hoja", () => {
        const { container } = render(<Collar {...BASE} ignicion={IGNICION} />);
        expect(container.querySelector(".lectura-cifra")?.textContent).toBe("0,67");
        expect(container.querySelector(".ruta")?.textContent).toBe(
            "datos del cubo · ventana hasta el 14/08/2024",
        );
        expect(container.querySelector(".procedencia")?.textContent).toBe(
            "Open-Meteo · archivo · 14/08/2024",
        );
    });

    it("dice cuando la respuesta sale de datos en vivo", () => {
        const { container } = render(
            <Collar {...BASE} ignicion={{ ...IGNICION, ruta: "en vivo" }} />,
        );
        expect(container.querySelector(".ruta")?.textContent).toContain("datos en vivo");
    });

    it("mientras consulta lo dice, y no enseña una cifra vieja", () => {
        const { container } = render(<Collar {...BASE} consultando />);
        expect(container.textContent).toContain("consultando el modelo");
        expect(container.querySelector(".lectura-cifra")).toBeNull();
    });

    it("no tiene bloque de avance", () => {
        const { container } = render(<Collar {...BASE} ignicion={IGNICION} />);
        expect(container.textContent).not.toMatch(/avance|simular/i);
        // El unico boton es el de consultar.
        expect(screen.getAllByRole("button").map((b) => b.textContent)).toEqual(["consultar"]);
    });
});
```

- [ ] **Paso 2: Ejecutarlo y verificar que falla**

Run: `cd src/web && npm test`
Expected: FAIL — `Failed to resolve import "./Collar"`.

- [ ] **Paso 3: Crear `components/Collar.tsx`**

```tsx
import type { Ignicion } from "@/lib/api";
import { fecha as fechaLegible } from "@/lib/formato";
import Aviso from "./Aviso";
import Consulta from "./Consulta";
import EscalaRiesgo from "./EscalaRiesgo";
import HojaCondiciones from "./HojaCondiciones";

interface CollarProps {
    fecha: string;
    onFecha: (fecha: string) => void;
    punto: { lat: number; lon: number } | null;
    onPunto: (lat: number, lon: number) => void;
    ignicion: Ignicion | null;
    aviso: string | null;
    consultando: boolean;
}

/**
 * El collar de una hoja cartografica lleva leyenda, escala, proyeccion y
 * fuente en el margen. Esta columna es ese collar.
 *
 * Cuando no hay consulta hecha, la mitad inferior queda vacia. Es correcto y
 * no se rellena: no hay nada que decir todavia.
 *
 * Solo ignicion. El bloque de avance del diseno del 21-09 no esta (decision
 * M1 del 20-11-2026): iria debajo de la hoja de condiciones, tras otro filete,
 * sin tocar nada de lo de arriba.
 */
export default function Collar(props: CollarProps) {
    const { ignicion } = props;

    return (
        <aside className="collar">
            <header className="marca">
                <h1>IberFire</h1>
                <p className="rotulo">riesgo de ignición</p>
            </header>

            <hr className="filete" />

            <Consulta
                fecha={props.fecha}
                onFecha={props.onFecha}
                punto={props.punto}
                onPunto={props.onPunto}
            />

            <hr className="filete" />

            {props.consultando && <p className="rotulo">consultando el modelo…</p>}

            {props.aviso && <Aviso mensaje={props.aviso} />}

            {ignicion && (
                <>
                    <EscalaRiesgo
                        probabilidad={ignicion.probabilidad}
                        nivel={ignicion.nivel}
                        cortes={ignicion.cortes}
                        fechaObjetivo={ignicion.fecha_objetivo}
                    />
                    {/* Qué ruta ha usado la API, y hasta qué día llegan los
                        datos: la predicción es para el día siguiente. */}
                    <p className="rotulo ruta">
                        {ignicion.ruta === "cubo" ? "datos del cubo" : "datos en vivo"} · ventana
                        hasta el {fechaLegible(ignicion.ultimo_dia_ventana)}
                    </p>
                    <hr className="filete" />
                    <HojaCondiciones variables={ignicion.variables} />
                </>
            )}

            <div className="vacio" />
        </aside>
    );
}
```

- [ ] **Paso 4: Añadir la clase del rótulo de ruta a `app/globals.css`**

Debajo de `.procedencia-antigua { … }`:

```css
.ruta {
    margin-top: 2px;
    color: var(--apagado);
}
```

- [ ] **Paso 5: Ejecutar tests y compilador**

Run: `cd src/web && npm test && npx tsc --noEmit`
Expected: 61 passed (6 nuevos), `tsc` sin errores.

- [ ] **Paso 6: Commit**

```bash
git add src/web/components/Collar.tsx src/web/components/Collar.test.tsx src/web/app/globals.css
git commit -m "$(cat <<'EOF'
feat(web): el collar, con la ruta que ha usado la API

Consulta, escala y hoja de condiciones en una columna, mas un rotulo que dice
si la respuesta sale del cubo o de datos en vivo y hasta que dia llega la
ventana. Solo ignicion: sin bloque de avance.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```

---

## Task 13: `MapaContainer.tsx`, `Tablero.tsx` y `page.tsx` — la interfaz montada

Aquí desaparece la página vieja. `Sidebar.tsx` y `MapContainer.tsx` se van; entran el mapa oscuro con la celda dibujada y el `Tablero`, que es el único sitio con estado.

El mapa es el de la Task 10 del plan del 21-09 sin nada de avance. Lo nuevo es el `Tablero`: la fecha inicial es hoy (D24), y por eso toda la interfaz se monta solo en el navegador.

**Files:**
- Create: `src/web/components/MapaContainer.tsx` (renombrado desde `MapContainer.tsx` y reescrito), `src/web/components/Tablero.tsx`
- Modify (reescrito): `src/web/app/page.tsx`
- Modify: `src/web/app/layout.tsx`, `src/web/app/globals.css`
- Delete: `src/web/components/Sidebar.tsx`

**Interfaces:**
- Consumes: `bordesCelda` de `@/lib/laea`; `consultarIgnicion`, `fechaDeHoy`, `Ignicion` de `@/lib/api`; `coordenadaDesde` de `@/lib/formato`; `Collar` (Task 12).
- Produces:
  - `export default function MapaContainer({ punto, onPunto })` con `punto: { lat: number; lon: number } | null` y `onPunto: (lat: number, lon: number) => void`
  - `export default function Tablero()` — sin props. Acepta una consulta en la dirección: `/?lat=40.2534&lon=-5.14&fecha=2024-08-15`.

- [ ] **Paso 1: Renombrar el mapa conservando el historial y borrar `Sidebar.tsx`**

```bash
git mv src/web/components/MapContainer.tsx src/web/components/MapaContainer.tsx
git rm --quiet src/web/components/Sidebar.tsx
```

- [ ] **Paso 2: Reescribir `components/MapaContainer.tsx`**

```tsx
"use client";

import { useEffect } from "react";
import { MapContainer, Polygon, TileLayer, useMap, useMapEvent } from "react-leaflet";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { bordesCelda } from "@/lib/laea";

/**
 * Teselas Esri World Dark Gray Canvas.
 *
 * Ojo al orden `{z}/{y}/{x}`: es el de ArcGIS REST (nivel/fila/columna) y no
 * el `{z}/{x}/{y}` de OSM. Con el orden cambiado las teselas cargan igual,
 * pero el mapa sale reflejado en la diagonal y cuesta darse cuenta.
 *
 * CARTO Dark Matter queda descartado: devuelve HTTP 200 y estampa
 * "API KEY REQUIRED" en diagonal sobre cada tesela.
 */
const TESELAS =
    "https://services.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}";
const ROTULOS =
    "https://services.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}";
const ATRIBUCION =
    "Esri, HERE, Garmin, &copy; OpenStreetMap contributors, and the GIS user community";

const CENTRO: [number, number] = [40.0, -3.7];
const LIMITES: [[number, number], [number, number]] = [
    [35.0, -10.0],
    [44.0, 5.0],
];

interface MapaProps {
    punto: { lat: number; lon: number } | null;
    onPunto: (lat: number, lon: number) => void;
}

function Clicks({ onPunto }: { onPunto: (lat: number, lon: number) => void }) {
    useMapEvent("click", (evento) => onPunto(evento.latlng.lat, evento.latlng.lng));
    return null;
}

/**
 * Encuadre.
 *
 * El mapa NO persigue al raton: si la celda ya se ve, no se mueve nada. El
 * `flyTo` incondicional que habia antes reencuadraba en cada click, de modo
 * que comparar dos celdas vecinas obligaba a reorientarse cada vez.
 */
function Encuadre({ punto }: { punto: MapaProps["punto"] }) {
    const mapa = useMap();
    useEffect(() => {
        if (!punto) return;
        const destino = L.latLng(punto.lat, punto.lon);
        if (!mapa.getBounds().pad(-0.15).contains(destino)) {
            mapa.panTo(destino, { animate: true, duration: 0.6 });
        }
    }, [mapa, punto]);
    return null;
}

export default function MapaContainer({ punto, onPunto }: MapaProps) {
    // La celda se dibuja con lib/laea, sin esperar a la API: aparece al
    // pinchar y es, por construccion, la casilla que evalua el modelo.
    const celda = punto ? bordesCelda(punto.lat, punto.lon) : null;

    return (
        <div className="mapa">
            <MapContainer
                center={CENTRO}
                zoom={6}
                minZoom={5}
                maxZoom={16}
                maxBounds={LIMITES}
                maxBoundsViscosity={1}
                scrollWheelZoom
                zoomControl={false}
                style={{ height: "100%", width: "100%" }}
            >
                <TileLayer url={TESELAS} attribution={ATRIBUCION} maxNativeZoom={16} />
                <TileLayer url={ROTULOS} maxNativeZoom={16} />

                <Clicks onPunto={onPunto} />
                <Encuadre punto={punto} />

                {celda && (
                    <Polygon
                        positions={celda}
                        pathOptions={{
                            className: "celda-trazo",
                            weight: 1.5,
                            fill: false,
                        }}
                    />
                )}
            </MapContainer>

            <div className="margen-mapa">
                <span className="rotulo">proyección EPSG:3035 · LAEA</span>
            </div>
        </div>
    );
}
```

- [ ] **Paso 3: Crear `components/Tablero.tsx`**

```tsx
"use client";

import { useEffect, useRef, useState } from "react";
import Collar from "@/components/Collar";
import MapaContainer from "@/components/MapaContainer";
import { consultarIgnicion, fechaDeHoy, type Ignicion } from "@/lib/api";
import { coordenadaDesde } from "@/lib/formato";

/**
 * El único sitio con estado: qué se consulta y qué ha contestado la API.
 *
 * Se carga solo en el navegador (ver app/page.tsx), y por eso puede arrancar
 * con la fecha de hoy y traer Leaflet con un import normal. Con la fecha de
 * hoy la primera consulta va por la ruta en vivo, que no necesita el disco
 * externo.
 */
export default function Tablero() {
    const [fecha, setFecha] = useState(fechaDeHoy);
    const [punto, setPunto] = useState<{ lat: number; lon: number } | null>(null);
    const [ignicion, setIgnicion] = useState<Ignicion | null>(null);
    const [aviso, setAviso] = useState<string | null>(null);
    const [consultando, setConsultando] = useState(false);

    // Dos clicks seguidos en el mapa lanzan dos peticiones; la primera puede
    // volver despues de la segunda y pisar el resultado bueno. El contador
    // descarta las respuestas que ya no corresponden a la consulta vigente.
    const consultaVigente = useRef(0);

    async function consultar(lat: number, lon: number, cuando: string) {
        const mia = ++consultaVigente.current;
        setPunto({ lat, lon });
        setIgnicion(null);
        setAviso(null);
        setConsultando(true);

        const respuesta = await consultarIgnicion(lat, lon, cuando);
        if (mia !== consultaVigente.current) return;

        setConsultando(false);
        if (respuesta.ok) setIgnicion(respuesta.datos);
        else setAviso(respuesta.aviso);
    }

    // Una consulta se puede traer escrita en la dirección:
    // `/?lat=40.2534&lon=-5.14&fecha=2024-08-15`. Sirve para repetir una
    // captura de la memoria con la misma celda y el mismo día, y para pasarle
    // a alguien un caso concreto. Solo se mira al cargar.
    useEffect(() => {
        const pedido = new URLSearchParams(window.location.search);
        const lat = coordenadaDesde(pedido.get("lat") ?? "");
        const lon = coordenadaDesde(pedido.get("lon") ?? "");
        if (lat === null || lon === null) return;
        const dia = pedido.get("fecha") ?? "";
        const cuando = /^\d{4}-\d{2}-\d{2}$/.test(dia) ? dia : fechaDeHoy();
        setFecha(cuando);
        void consultar(lat, lon, cuando);
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    function cambiarFecha(nueva: string) {
        setFecha(nueva);
        if (punto) void consultar(punto.lat, punto.lon, nueva);
    }

    return (
        <main className="tablero">
            <Collar
                fecha={fecha}
                onFecha={cambiarFecha}
                punto={punto}
                onPunto={(lat, lon) => void consultar(lat, lon, fecha)}
                ignicion={ignicion}
                aviso={aviso}
                consultando={consultando}
            />
            <MapaContainer punto={punto} onPunto={(lat, lon) => void consultar(lat, lon, fecha)} />
        </main>
    );
}
```

- [ ] **Paso 4: Reescribir `app/page.tsx`**

```tsx
"use client";

import dynamic from "next/dynamic";

/**
 * Toda la interfaz se monta en el navegador, nunca en el servidor.
 *
 * Dos motivos. Leaflet toca `window` al importarse. Y la fecha inicial es la
 * de hoy: prerenderizada, quedaria fijada al dia en que se construyo la pagina
 * y no coincidiria con la del navegador al hidratar.
 */
const Tablero = dynamic(() => import("@/components/Tablero"), {
    ssr: false,
    loading: () => <main className="tablero" />,
});

export default function Pagina() {
    return <Tablero />;
}
```

- [ ] **Paso 5: Corregir la descripción en `app/layout.tsx`**

La `description` de `metadata` prometía «avance a 24 h». Pasa a ser:

```tsx
    description:
        "Consulta de la probabilidad de ignición que da el modelo de IberFire para una celda de 1 km y un día, con los datos que ha usado.",
```

- [ ] **Paso 6: Quitar el estilo del avance de `app/globals.css`**

Borrar la regla `.avance-trazo { stroke: var(--extremo); fill: var(--extremo); }`. Nada la usa.

- [ ] **Paso 7: Comprobar que no queda nada de la página vieja**

Run: `grep -rn "Sidebar\|RiskIndicator\|IgnitionResult\|explanation\|axios\|lucide\|avance-trazo" src/web/app src/web/components src/web/lib`
Expected: una sola línea, el comentario de `lib/api.ts` que nombra `axios` para explicar por qué `fetch` no lanza. Los paquetes `axios` y `lucide-react` se desinstalan en la Task 26.

- [ ] **Paso 8: Tests, compilador y construcción**

Run: `cd src/web && npm test && npx tsc --noEmit && npm run build`
Expected: 61 passed, `tsc` sin errores y `next build` correcto (necesita red para la fuente de Google la primera vez).

- [ ] **Paso 9: Verlo en el navegador**

Con la API levantada como dice «Arranque» en Global Constraints y `npm run dev` en `src/web`, abrir `http://localhost:3000`:

- el mapa es oscuro y queda por debajo del collar en valor; ninguna tesela dice «API KEY REQUIRED»;
- el selector de fecha trae la de hoy y deja elegir hasta mañana;
- al pinchar sale un cuadrado de hueso, sin relleno y sin chincheta, y el collar dice «consultando el modelo…»;
- al pinchar una celda vecina el mapa **no** se mueve;
- con la API parada sale un aviso con filete rojo, nunca una cifra.

Si la copia local de la Task 8 aún no se ha hecho, una fecha de hoy devuelve el aviso «No hay ningún dato de NDVI … copia_local_api.py». Es lo correcto: con el disco conectado, una fecha de 2024 sí responde.

- [ ] **Paso 10: Commit**

```bash
git add src/web/components/MapaContainer.tsx src/web/components/Tablero.tsx \
        src/web/app/page.tsx src/web/app/layout.tsx src/web/app/globals.css
git commit -m "$(cat <<'EOF'
feat(web): la interfaz nueva sustituye a la pagina vieja

Mapa oscuro de Esri con la celda dibujada sobre la rejilla del cubo, y el
Tablero como unico sitio con estado: fecha inicial de hoy, un contador para
que una respuesta lenta no pise a la siguiente, y consulta por la direccion
(?lat=&lon=&fecha=) para repetir una captura. Fuera Sidebar, la chincheta, el
flyTo en cada click y la prediccion inventada cuando la API no respondia.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```

---

## Task 14: Puerta de aspecto

El usuario rechazó la página vieja y no ha visto nunca el rediseño. Antes de construir las capas se le enseña el collar con una consulta real. **Esta tarea no escribe código.**

**Files:**
- Create (sin versionar: `*.png` está en `.gitignore`): `reports/figures/web/01-en-vivo.png`, `reports/figures/web/02-cubo.png`

- [ ] **Paso 1: [OPERATIVA — la ejecuta el controlador] Arrancar la API y la web**

Necesita: red (Open-Meteo y teselas de Esri), la copia local de la Task 8 hecha, y el checkpoint del árbol principal. El disco externo solo hace falta para la segunda captura.

```bash
# terminal 1, desde la raíz del worktree
IGNITION_MODEL_PATH=/Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire/models/ignition_convlstm_v2.pth \
  /Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire/.venv/bin/uvicorn src.api.main:app --host 127.0.0.1 --port 8000

# terminal 2
cd src/web && npm run dev
```

- [ ] **Paso 2: [OPERATIVA — la ejecuta el controlador] Dos consultas reales y sus capturas**

Cada consulta tarda unos 6 s. Las dos direcciones llevan la consulta escrita:

- en vivo (sin disco): `http://localhost:3000/?lat=40.2534&lon=-5.14`
- cubo (con disco): `http://localhost:3000/?lat=42.0874&lon=-6.1428&fecha=2024-08-10` — Uña de Quintana, el día de un incendio real del periodo de test; la ventana acaba la víspera.

Con la herramienta de navegador que haya, a 1440 × 900, se guarda una captura de cada una cuando el collar ya enseña la escala y la hoja. Si no hay navegador con el que interactuar, Chrome sin cabeza espera a que acabe la consulta:

```bash
mkdir -p reports/figures/web
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new \
  --window-size=1440,900 --virtual-time-budget=30000 \
  --screenshot=reports/figures/web/01-en-vivo.png "http://localhost:3000/?lat=40.2534&lon=-5.14"
```

- [ ] **Paso 3: [OPERATIVA — la ejecuta el controlador] Revisar contra lo que se pidió**

En las capturas:

- [ ] la cifra y el nivel se leen de un vistazo, y el nivel coincide con la banda encendida
- [ ] las bandas son desiguales (moderado ocupa más de la mitad) y debajo están los tres cortes
- [ ] el rótulo dice «probabilidad de ignición el dd/mm/aaaa» y «datos en vivo» o «datos del cubo»
- [ ] cada lectura tiene debajo su fuente y su fecha
- [ ] en la captura en vivo, las seis de satélite e índices dicen «IberFire, último día · 31/12/2024 · N días antes», resaltadas
- [ ] no hay tarjetas, sombras, emoji ni degradados; los números llevan coma decimal

**Criterio.** Si algo de la lista falla, es un defecto de una tarea anterior: se arregla ahí antes de seguir. Si todo se cumple pero el lenguaje visual no convence, **se para aquí**: se apunta en el ledger qué no convence y no se construyen las capas de la fase C hasta decidir. El usuario delegó la aprobación en el controlador, que deja las dos capturas guardadas para cuando vuelva.

---

## Fase C — Capas de contexto

Ninguna entra en la predicción, y cada una es prescindible: si falta tiempo se caen en este orden, de la primera a la última: EFFIS reciente (Task 21), la malla (Task 20), los focos de FIRMS (Tasks 17-19). Los incendios registrados (Tasks 15-16) van primero porque son la forma de probar el modelo sobre un caso real.

Las capas se enchufan todas en `components/MapaContainer.tsx`, cada una con su conmutador en el `<div className="margen-mapa">`. Las instrucciones de cada tarea dicen «añadir», no «sustituir»: valen esté o no hecha cualquiera de las otras.

## Task 15: Incendios registrados — la exportación

Los 585 incendios de EFFIS de 2023-2024 (el periodo de test), con su fecha de inicio, su polígono y la celda en la que se consulta el modelo, en un JSON de menos de medio mega dentro de `src/web/public/`. Qué celda se elige y por qué está en D30; los números medidos, en D29.

**Files:**
- Create: `scripts/exportar_incendios_registrados.py`, `tests/test_incendios_registrados.py`
- Create (lo genera el paso operativo): `src/web/public/incendios_registrados.json`

**Interfaces:**
- Consumes: `src.grid.resolucion`, `src.grid.celda_desde_xy`; `estaticas_de` de `tests.ayudas_api` (Task 7); `data/datacube_static.nc` (la rejilla y `is_spain`).
- Produces, en `scripts.exportar_incendios_registrados`:
  - `celda_de_consulta(celdas, es_espanya) -> (fil, col) | None`
  - `centro_de_celda(rejilla, fil, col) -> (lat, lon)`
  - `geometria_en_grados(geometria_3035: dict, tolerancia_m=50.0, decimales=5) -> dict`
  - `construir(eventos: DataFrame, poligonos: dict, rejilla, anyos=(2023, 2024)) -> (coleccion, recuento)`
  - `escribir(coleccion, salida: Path, tope_bytes=1_000_000) -> int`
- El fichero: un `FeatureCollection` cuyas `properties` son `{id, inicio, area_ha, fil, col, lat, lon}` (`inicio` ISO; `lat`/`lon` el centro de la celda de consulta) y cuya geometría va en grados, `[lon, lat]`.

- [ ] **Paso 1: Escribir los tests, `tests/test_incendios_registrados.py`**

```python
"""La exportacion de los incendios de EFFIS de 2023-2024 para la web.

Sin disco externo: una tabla de celdas y unos poligonos inventados sobre el
cubo sintetico. La exportacion de verdad la lanza el controlador.
"""
import json

import numpy as np
import pandas as pd
import pyproj
import pytest

from scripts import exportar_incendios_registrados as E
from src.grid import celda_desde_xy
from tests.ayudas_api import estaticas_de

A_3035 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)


@pytest.fixture
def rejilla(synthetic_datacube):
    ds = synthetic_datacube.copy(deep=True)
    ds["is_spain"].values[:] = 1.0
    return estaticas_de(ds)


def _eventos(filas):
    """filas: (fire_id, t_idx, y_idx, x_idx, fecha, area)."""
    return pd.DataFrame({
        "fire_id": [f[0] for f in filas], "t_idx": [f[1] for f in filas],
        "y_idx": [f[2] for f in filas], "x_idx": [f[3] for f in filas],
        "date": pd.to_datetime([f[4] for f in filas]),
        "area_ha": [f[5] for f in filas],
        "year": [int(f[4][:4]) for f in filas],
    })


def _poligono(rejilla, fid, fil, col, lado=2):
    """Un cuadrado de `lado` celdas con la esquina NO en (fil, col), en EPSG:3035,
    con un escalon de 20 m en un lado: lo que la simplificacion tiene que quitar."""
    x0, y0 = float(rejilla.x.values[col]), float(rejilla.y.values[fil])
    x1, y1 = x0 + lado * 1000.0, y0 - lado * 1000.0
    anillo = [[x0, y0], [x0 + 500.0, y0 + 20.0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
    return {"type": "Feature", "properties": {"id": fid},
            "geometry": {"type": "MultiPolygon", "coordinates": [[anillo]]}}


def _poligonos(*features):
    return {"type": "FeatureCollection", "features": list(features)}


# --- Que celda se consulta ---

def test_la_celda_de_consulta_es_la_mas_centrica_de_las_quemadas():
    todas = np.ones((80, 80), dtype=bool)
    en_cruz = [(10, 11), (11, 10), (11, 11), (11, 12), (12, 11)]
    assert E.celda_de_consulta(en_cruz, todas) == (11, 11)
    # En una L el centroide (10,6; 10,6) cae FUERA del incendio: se consulta
    # la celda quemada mas cercana a el, no el centroide.
    en_ele = [(10, 10), (10, 11), (10, 12), (11, 10), (12, 10)]
    assert E.celda_de_consulta(en_ele, todas) in en_ele
    assert E.celda_de_consulta([(5, 5)], todas) == (5, 5)


def test_un_empate_se_resuelve_siempre_igual():
    todas = np.ones((80, 80), dtype=bool)
    cuadrado = [(11, 11), (10, 11), (11, 10), (10, 10)]     # las cuatro, a la misma distancia
    assert E.celda_de_consulta(cuadrado, todas) == (10, 10)
    assert E.celda_de_consulta(cuadrado[::-1], todas) == (10, 10)


def test_no_se_elige_una_celda_que_no_es_de_espanya():
    """La API rechaza las celdas de fuera de `is_spain`: elegir una dejaria un
    incendio en el mapa que al pincharlo da un aviso."""
    mascara = np.ones((80, 80), dtype=bool)
    mascara[10, 10] = False
    assert E.celda_de_consulta([(10, 10), (10, 11), (11, 10)], mascara) in {(10, 11), (11, 10)}
    mascara[:] = False
    assert E.celda_de_consulta([(10, 10)], mascara) is None


def test_el_centro_exportado_vuelve_a_caer_en_la_misma_celda(rejilla):
    """Es lo que une el fichero con la API: la web manda lat/lon, y
    `celda_desde_xy` tiene que devolver la celda que se eligio aqui."""
    for fil, col in [(0, 0), (40, 40), (79, 79), (12, 67)]:
        lat, lon = E.centro_de_celda(rejilla, fil, col)
        x, y = A_3035.transform(lon, lat)
        assert celda_desde_xy(rejilla, x, y) == (fil, col)


# --- El fichero ---

def test_solo_salen_los_incendios_del_periodo_de_test(rejilla):
    eventos = _eventos([
        (1, 100, 10, 10, "2022-08-01", 50.0),
        (2, 200, 20, 20, "2023-07-15", 120.0),
        (3, 300, 30, 30, "2024-09-02", 75.0),
    ])
    poligonos = _poligonos(*(_poligono(rejilla, i, 10 * i, 10 * i) for i in (1, 2, 3)))

    coleccion, recuento = E.construir(eventos, poligonos, rejilla)

    assert [f["properties"]["id"] for f in coleccion["features"]] == [2, 3]
    assert recuento == {"incendios": 2, "sin_poligono": 0, "sin_celda_en_espanya": 0}


def test_cada_incendio_lleva_su_fecha_su_area_y_su_celda(rejilla):
    eventos = _eventos([(7, 200, 20, 20, "2023-07-15", 120.0),
                        (7, 200, 20, 21, "2023-07-15", 120.0),
                        (7, 200, 21, 20, "2023-07-15", 120.0)])

    coleccion, _ = E.construir(eventos, _poligonos(_poligono(rejilla, 7, 20, 20)), rejilla)
    p = coleccion["features"][0]["properties"]

    assert set(p) == {"id", "inicio", "area_ha", "fil", "col", "lat", "lon"}
    assert (p["id"], p["inicio"], p["area_ha"]) == (7, "2023-07-15", 120.0)
    assert (p["fil"], p["col"]) == (20, 20)
    x, y = A_3035.transform(p["lon"], p["lat"])
    assert celda_desde_xy(rejilla, x, y) == (20, 20)


def test_el_poligono_sale_en_grados_y_simplificado(rejilla):
    eventos = _eventos([(7, 200, 20, 20, "2023-07-15", 120.0)])

    coleccion, _ = E.construir(eventos, _poligonos(_poligono(rejilla, 7, 20, 20)), rejilla)
    geometria = coleccion["features"][0]["geometry"]
    anillo = geometria["coordinates"][0]
    if geometria["type"] == "MultiPolygon":
        anillo = anillo[0]

    assert len(anillo) == 5, "el escalon de 20 m desaparece: quedan las 4 esquinas y el cierre"
    lon, lat = anillo[0]
    assert -11.0 < lon < 5.0 and 35.0 < lat < 46.0, "grados, y en orden [lon, lat]"
    assert all(len(str(c).split(".")[-1]) <= 5 for punto in anillo for c in punto)


def test_un_incendio_sin_poligono_se_cuenta_y_no_sale(rejilla):
    eventos = _eventos([(7, 200, 20, 20, "2023-07-15", 120.0),
                        (8, 210, 30, 30, "2023-07-25", 60.0)])

    coleccion, recuento = E.construir(eventos, _poligonos(_poligono(rejilla, 7, 20, 20)), rejilla)

    assert len(coleccion["features"]) == 1
    assert recuento["sin_poligono"] == 1


def test_el_fichero_es_json_compacto_y_tiene_tope(rejilla, tmp_path):
    eventos = _eventos([(7, 200, 20, 20, "2023-07-15", 120.0)])
    coleccion, _ = E.construir(eventos, _poligonos(_poligono(rejilla, 7, 20, 20)), rejilla)

    salida = tmp_path / "publico" / "incendios_registrados.json"
    tamanyo = E.escribir(coleccion, salida)

    assert salida.stat().st_size == tamanyo
    assert json.loads(salida.read_text(encoding="utf-8"))["features"][0]["properties"]["id"] == 7
    assert ", " not in salida.read_text(encoding="utf-8").split('"features"')[1][:200]
    with pytest.raises(RuntimeError, match="tope"):
        E.escribir(coleccion, tmp_path / "otro.json", tope_bytes=10)
    assert not (tmp_path / "otro.json").exists()
```

- [ ] **Paso 2: Ejecutarlos y verificar que fallan**

Run: `$PY -m pytest tests/test_incendios_registrados.py -q`
Expected: FAIL al importar — `ImportError: cannot import name 'exportar_incendios_registrados' from 'scripts'`.

- [ ] **Paso 3: Crear `scripts/exportar_incendios_registrados.py`**

```python
#!/usr/bin/env python3
"""Exporta los incendios de EFFIS de 2023-2024 a un fichero ligero para la web.

La web dibuja los incendios registrados del periodo de TEST (2023-2024: el
modelo no los vio al entrenar) y, al pinchar uno, consulta el modelo en su
celda y en su fecha de inicio. Esa consulta es la forma de "probar el modelo"
sobre un caso real: con la ventana acabada la vispera, la pregunta es si lo
veia venir el dia antes.

DE DONDE SALE CADA COSA
  - Fecha de inicio, area y celdas: `effis_fire_events.parquet` (disco
    externo). Es una tabla de CELDAS, una fila por celda quemada, con
    `fire_id, t_idx, y_idx, x_idx, area_ha, date, year`. Medido el 20-11-2026:
    31.169 filas, 1.420 incendios, y cada incendio trae un solo dia.
  - Poligono: el GeoJSON de EFFIS de `~/Erick/Uni/TFG/EFIIS BUENI/`, cruzado
    por `properties.id == fire_id` (los 585 de 2023-2024 cruzan). Esta en
    EPSG:3035, no en grados: se simplifica en metros y se reproyecta.

QUE CELDA SE CONSULTA
  El incendio ocupa varias celdas (mediana 4, hasta 150). Se consulta la mas
  cercana al centroide de las suyas que sea de España segun `is_spain`: es
  una celda quemada, es la mas central, y el modelo solo se entreno dentro
  de esa mascara. En caso de empate, la de menor (fila, columna). La web
  recibe el centro de esa celda en grados, que `celda_desde_xy` devuelve a
  la misma (fila, columna).

TAMANYO. Los poligonos son escalones de pixel MODIS de 250 m: 166.413 vertices
y 3,4 MB sin simplificar. Con 50 m de tolerancia quedan 15.751 vertices y
0,41 MB, con un error de area mediano del 2 % (medido). Son contexto sobre
una rejilla de 1 km: 50 m sobran.

Uso (con el disco externo conectado):
    python scripts/exportar_incendios_registrados.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.grid import resolucion
from src.paths import processed_dir

RAIZ = Path(__file__).resolve().parents[1]
RUTA_REJILLA = RAIZ / "data" / "datacube_static.nc"
RUTA_POLIGONOS = Path.home() / "Erick/Uni/TFG/EFIIS BUENI/beac5b0981234e8c9d3109bb549a36cc.json"
RUTA_SALIDA = RAIZ / "src" / "web" / "public" / "incendios_registrados.json"

ANYOS_DE_TEST = (2023, 2024)
TOLERANCIA_M = 50.0
DECIMALES = 5              # ~1 m en grados
TOPE_BYTES = 1_000_000     # si pasa de 1 MB, algo ha cambiado: se para

_A_4326 = pyproj.Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)


def celda_de_consulta(celdas, es_espanya) -> tuple[int, int] | None:
    """La celda (fil, col) del incendio en la que se consulta el modelo, o None.

    `celdas` es (n, 2) con (fil, col). Ver la cabecera del guion.
    """
    celdas = np.unique(np.asarray(celdas, dtype=np.int64), axis=0)   # ordena por (fil, col)
    validas = celdas[[bool(es_espanya[f, c]) for f, c in celdas]]
    if len(validas) == 0:
        return None
    centro = celdas.mean(axis=0)
    distancia = ((validas - centro) ** 2).sum(axis=1)
    fil, col = validas[int(np.argmin(distancia))]   # argmin se queda con el primero
    return int(fil), int(col)


def centro_de_celda(rejilla, fil: int, col: int) -> tuple[float, float]:
    """(lat, lon) del centro de la celda. Convencion de BORDE de src/grid.py."""
    res = resolucion(rejilla)
    x = float(rejilla.x.values[col]) + res / 2.0
    y = float(rejilla.y.values[fil]) - res / 2.0
    lon, lat = _A_4326.transform(x, y)
    return lat, lon


def _redondear(coordenadas, decimales):
    if coordenadas and isinstance(coordenadas[0], (int, float)):
        return [round(coordenadas[0], decimales), round(coordenadas[1], decimales)]
    return [_redondear(c, decimales) for c in coordenadas]


def geometria_en_grados(geometria_3035: dict, tolerancia_m: float = TOLERANCIA_M,
                        decimales: int = DECIMALES) -> dict:
    """Simplifica en metros (EPSG:3035) y reproyecta a grados, [lon, lat] como GeoJSON."""
    from shapely.geometry import mapping, shape
    from shapely.ops import transform

    forma = shape(geometria_3035).simplify(tolerancia_m, preserve_topology=True)
    en_grados = mapping(transform(_A_4326.transform, forma))
    return {"type": en_grados["type"],
            "coordinates": _redondear(en_grados["coordinates"], decimales)}


def construir(eventos: pd.DataFrame, poligonos: dict, rejilla,
              anyos=ANYOS_DE_TEST) -> tuple[dict, dict]:
    """`(coleccion GeoJSON, recuento)` de los incendios de `anyos`."""
    por_id = {f["properties"]["id"]: f["geometry"] for f in poligonos["features"]}
    es_espanya = rejilla["is_spain"].values > 0.5
    eventos = eventos[eventos["year"].isin(anyos)]

    features = []
    recuento = {"incendios": 0, "sin_poligono": 0, "sin_celda_en_espanya": 0}
    for fire_id, grupo in eventos.groupby("fire_id"):
        recuento["incendios"] += 1
        if fire_id not in por_id:
            recuento["sin_poligono"] += 1
            continue
        primer_dia = grupo[grupo["t_idx"] == grupo["t_idx"].min()]
        celda = celda_de_consulta(primer_dia[["y_idx", "x_idx"]].values, es_espanya)
        if celda is None:
            recuento["sin_celda_en_espanya"] += 1
            continue
        lat, lon = centro_de_celda(rejilla, *celda)
        features.append({
            "type": "Feature",
            "properties": {
                "id": int(fire_id),
                "inicio": pd.Timestamp(primer_dia["date"].iloc[0]).date().isoformat(),
                "area_ha": float(primer_dia["area_ha"].iloc[0]),
                "fil": celda[0], "col": celda[1],
                "lat": round(lat, 6), "lon": round(lon, 6),
            },
            "geometry": geometria_en_grados(por_id[fire_id]),
        })
    features.sort(key=lambda f: (f["properties"]["inicio"], f["properties"]["id"]))
    coleccion = {
        "type": "FeatureCollection",
        "descripcion": (
            "Incendios de EFFIS (>= 30 ha) de 2023-2024, el periodo de test del "
            "modelo de ignicion. lat/lon es el centro de la celda del datacubo "
            "en la que se consulta el modelo. Generado por "
            "scripts/exportar_incendios_registrados.py."),
        "fuente": "EFFIS/WILDFIRE Database, © European Union",
        "features": features,
    }
    return coleccion, recuento


def escribir(coleccion: dict, salida: Path, tope_bytes: int = TOPE_BYTES) -> int:
    texto = json.dumps(coleccion, ensure_ascii=False, separators=(",", ":"))
    tamanyo = len(texto.encode("utf-8"))
    if tamanyo > tope_bytes:
        raise RuntimeError(
            f"El fichero saldría de {tamanyo / 1e6:.2f} MB y el tope es "
            f"{tope_bytes / 1e6:.1f}. Medido el 20-11-2026 eran 0,45 MB: o han "
            "cambiado los datos de entrada o la simplificación no se está aplicando.")
    salida = Path(salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    temporal = salida.with_name(salida.name + ".tmp")
    temporal.write_text(texto, encoding="utf-8")
    temporal.replace(salida)
    return tamanyo


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eventos", default=None,
                    help="por defecto <IBERFIRE_PROCESSED_DIR>/effis_fire_events.parquet")
    ap.add_argument("--poligonos", default=RUTA_POLIGONOS)
    ap.add_argument("--salida", default=RUTA_SALIDA)
    args = ap.parse_args()

    eventos = pd.read_parquet(args.eventos or processed_dir() / "effis_fire_events.parquet")
    poligonos = json.loads(Path(args.poligonos).read_text(encoding="utf-8"))
    crs = poligonos.get("crs", {}).get("properties", {}).get("name", "")
    if "3035" not in crs:
        print(f"El GeoJSON declara el CRS {crs!r} y este guion espera EPSG:3035. "
              "Simplificar 50 'metros' sobre grados borraría los polígonos.")
        return 1

    with xr.open_dataset(RUTA_REJILLA) as rejilla:
        coleccion, recuento = construir(eventos, poligonos, rejilla)
    tamanyo = escribir(coleccion, Path(args.salida))

    print(f"{len(coleccion['features'])} incendios de {recuento['incendios']} "
          f"({recuento['sin_poligono']} sin polígono, "
          f"{recuento['sin_celda_en_espanya']} sin celda en España) -> "
          f"{args.salida} ({tamanyo / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Paso 4: Ejecutar los tests**

Run: `$PY -m pytest tests/test_incendios_registrados.py -q`
Expected: 9 passed.

- [ ] **Paso 5: Commit**

```bash
git add scripts/exportar_incendios_registrados.py tests/test_incendios_registrados.py
git commit -m "$(cat <<'EOF'
feat(scripts): exportar los incendios de EFFIS de 2023-2024 para la web

Cruza la tabla de celdas quemadas con los poligonos de EFFIS, simplifica en
metros (el GeoJSON esta en EPSG:3035), reproyecta a grados y elige para cada
incendio la celda en la que se consultara el modelo: la quemada mas centrica
que sea de España.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```

- [ ] **Paso 6: [OPERATIVA — la ejecuta el controlador] Generar el fichero**

Necesita: el **disco externo montado** (lee `effis_fire_events.parquet`, 173 kB) y el GeoJSON de `~/Erick/Uni/TFG/EFIIS BUENI/` (92 MB, disco interno). No usa la red ni abre el cubo.

```bash
cd /Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire/.claude/worktrees/interfaz-prueba
/Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire/.venv/bin/python scripts/exportar_incendios_registrados.py
```

Expected: `585 incendios de 585 (0 sin polígono, N sin celda en España) -> …/src/web/public/incendios_registrados.json (0,4x MB)`. Si salen muchos menos de 585 o el fichero pasa de 1 MB, el guion se para o hay que **parar**: los datos de entrada no son los medidos el 20-11.

```bash
git add src/web/public/incendios_registrados.json
git commit -m "$(cat <<'EOF'
data(web): los incendios de EFFIS de 2023-2024

Generado con scripts/exportar_incendios_registrados.py.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```

---

## Task 16: Incendios registrados — la capa y el clic

Perímetros de hueso, sin croma, apagados por defecto. Al contrario que el resto de capas de contexto, esta se pincha: un clic sobre un incendio pone su fecha de inicio en el selector y consulta el modelo en su celda. Con M6, la ventana acaba la víspera: la pregunta es si el modelo lo veía venir el día antes.

Funciona también sin el fichero de la Task 15: el conmutador dice entonces cómo se genera.

**Files:**
- Create: `src/web/lib/incendios.ts`, `src/web/lib/incendios.test.ts`, `src/web/components/IncendiosRegistrados.tsx`
- Modify: `src/web/components/MapaContainer.tsx`, `src/web/components/Tablero.tsx`, `src/web/app/globals.css`

**Interfaces:**
- Consumes: `Respuesta` de `@/lib/api`; `fecha`, `numero` de `@/lib/formato`; `/incendios_registrados.json` (Task 15).
- Produces:
  - en `@/lib/incendios`: `RUTA_INCENDIOS = "/incendios_registrados.json"`, `interface Incendio { id; inicio; area_ha; fil; col; lat; lon }`, `type Incendios = FeatureCollection<Polygon | MultiPolygon, Incendio>`, `rotuloIncendio(i: Incendio): string`, `cargarIncendios(): Promise<Respuesta<Incendios>>`
  - `<IncendiosRegistrados incendios onIncendio />`
  - `MapaContainer` gana la prop `onIncendio: (incendio: Incendio) => void`.

- [ ] **Paso 1: Escribir el test que falla, `lib/incendios.test.ts`**

```ts
import { afterEach, describe, expect, it, vi } from "vitest";
import { RUTA_INCENDIOS, cargarIncendios, rotuloIncendio } from "./incendios";

afterEach(() => {
    vi.unstubAllGlobals();
});

const INCENDIO = { id: 7, inicio: "2023-07-15", area_ha: 1842.4, fil: 20, col: 20, lat: 40.1, lon: -5.2 };

describe("rotuloIncendio", () => {
    it("dice la fecha de inicio y el area, con el formato de la interfaz", () => {
        expect(rotuloIncendio(INCENDIO)).toBe("incendio del 15/07/2023 · 1.842 ha");
    });
});

describe("cargarIncendios", () => {
    it("lee el fichero estatico de public/, no la API", async () => {
        const espia = vi.fn(async (_url: string) =>
            new Response(JSON.stringify({ type: "FeatureCollection", features: [] })),
        );
        vi.stubGlobal("fetch", espia);
        const r = await cargarIncendios();
        expect(espia.mock.calls[0][0]).toBe(RUTA_INCENDIOS);
        expect(RUTA_INCENDIOS).toBe("/incendios_registrados.json");
        expect(r.ok).toBe(true);
    });

    it("si el fichero no esta, dice como se genera", async () => {
        vi.stubGlobal("fetch", vi.fn(async () => new Response("Not found", { status: 404 })));
        const r = await cargarIncendios();
        expect(r.ok).toBe(false);
        if (!r.ok) expect(r.aviso).toContain("exportar_incendios_registrados");
    });

    it("un fichero con otra forma es un aviso, no una capa vacia", async () => {
        vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ incendios: [] }))));
        const r = await cargarIncendios();
        expect(r.ok).toBe(false);
    });
});
```

- [ ] **Paso 2: Ejecutarlo y verificar que falla**

Run: `cd src/web && npm test`
Expected: FAIL — `Failed to resolve import "./incendios"`.

- [ ] **Paso 3: Crear `lib/incendios.ts`**

```ts
import type { FeatureCollection, MultiPolygon, Polygon } from "geojson";
import type { Respuesta } from "./api";
import { fecha, numero } from "./formato";

/**
 * Los incendios registrados por EFFIS en 2023-2024, el periodo de test.
 *
 * Es un fichero estático de `public/`, generado una vez por
 * scripts/exportar_incendios_registrados.py: la web no depende del disco
 * externo ni de la API para dibujarlos.
 */
export const RUTA_INCENDIOS = "/incendios_registrados.json";

export interface Incendio {
    id: number;
    /** Fecha de inicio, ISO. Es la fecha con la que se consulta el modelo. */
    inicio: string;
    area_ha: number;
    fil: number;
    col: number;
    /** Centro de la celda del datacubo en la que se consulta el modelo. */
    lat: number;
    lon: number;
}

export type Incendios = FeatureCollection<Polygon | MultiPolygon, Incendio>;

/** Lo que se lee al pasar por encima de un incendio. */
export function rotuloIncendio(incendio: Incendio): string {
    return `incendio del ${fecha(incendio.inicio)} · ${numero(incendio.area_ha, 0)} ha`;
}

export async function cargarIncendios(): Promise<Respuesta<Incendios>> {
    const SIN_FICHERO =
        "No está el fichero de incendios registrados. Se genera con " +
        "scripts/exportar_incendios_registrados.py.";
    let respuesta: Response;
    try {
        respuesta = await fetch(RUTA_INCENDIOS);
    } catch {
        return { ok: false, aviso: SIN_FICHERO };
    }
    if (!respuesta.ok) return { ok: false, aviso: SIN_FICHERO };

    let datos: unknown;
    try {
        datos = await respuesta.json();
    } catch {
        return { ok: false, aviso: "El fichero de incendios registrados no es JSON." };
    }
    const features = (datos as { features?: unknown } | null)?.features;
    if (!Array.isArray(features)) {
        return { ok: false, aviso: "El fichero de incendios registrados no tiene la forma esperada." };
    }
    return { ok: true, datos: datos as Incendios };
}
```

- [ ] **Paso 4: Crear `components/IncendiosRegistrados.tsx`**

```tsx
"use client";

import { useEffect, useRef } from "react";
import { useMap } from "react-leaflet";
import L from "leaflet";
import { rotuloIncendio, type Incendio, type Incendios } from "@/lib/incendios";

interface IncendiosProps {
    incendios: Incendios;
    onIncendio: (incendio: Incendio) => void;
}

/**
 * Los perímetros de EFFIS de 2023-2024, dibujados sin croma.
 *
 * Es lo observado, y lo observado no compite con lo predicho: trazo y relleno
 * de hueso, nunca rojos. El color de la interfaz es el de la escala de
 * peligro, que sale del modelo.
 *
 * Al contrario que los focos de FIRMS, esta capa SÍ se pincha: un click sobre
 * un incendio consulta el modelo en su celda y en su fecha de inicio. Por eso
 * el click se para aquí y no llega al mapa, que consultaría el punto pinchado
 * con la fecha que hubiera en el selector.
 */
export default function IncendiosRegistrados({ incendios, onIncendio }: IncendiosProps) {
    const mapa = useMap();

    // El manejador cambia en cada render del padre; la capa (585 polígonos)
    // no puede reconstruirse por eso. Se guarda en una referencia y la capa
    // solo depende del mapa y de los datos.
    const alPinchar = useRef(onIncendio);
    useEffect(() => {
        alPinchar.current = onIncendio;
    }, [onIncendio]);

    useEffect(() => {
        const capa = L.geoJSON(incendios, {
            style: () => ({ className: "incendio", weight: 1, fillOpacity: 0.14 }),
            onEachFeature: (feature, trazo) => {
                const incendio = feature.properties as Incendio;
                trazo.bindTooltip(rotuloIncendio(incendio), { sticky: true, className: "rotulo-mapa" });
                trazo.on("click", (evento) => {
                    L.DomEvent.stopPropagation(evento);
                    alPinchar.current(incendio);
                });
            },
        });
        capa.addTo(mapa);
        return () => {
            mapa.removeLayer(capa);
        };
    }, [mapa, incendios]);

    return null;
}
```

- [ ] **Paso 5: Enchufar la capa en `components/MapaContainer.tsx`**

Imports. El de React tiene que traer `useState` además de `useEffect` (`import { useEffect, useState } from "react";`), y se añaden:

```tsx
import { cargarIncendios, type Incendio, type Incendios } from "@/lib/incendios";
import IncendiosRegistrados from "./IncendiosRegistrados";
```

En `interface MapaProps`, una prop más:

```tsx
    /** Click sobre un incendio registrado: se consulta su celda y su fecha de inicio. */
    onIncendio: (incendio: Incendio) => void;
```

La firma del componente pasa a desestructurarla: `export default function MapaContainer({ punto, onPunto, onIncendio }: MapaProps) {`.

Dentro del componente, antes del `return`:

```tsx
    const [verIncendios, setVerIncendios] = useState(false);
    const [incendios, setIncendios] = useState<Incendios | null>(null);
    const [avisoIncendios, setAvisoIncendios] = useState<string | null>(null);

    // Apagada por defecto. El fichero (0,4 MB) se pide la primera vez que se
    // enciende y se queda en memoria.
    useEffect(() => {
        if (!verIncendios || incendios) return;
        let vigente = true;
        void cargarIncendios().then((r) => {
            if (!vigente) return;
            if (r.ok) setIncendios(r.datos);
            else setAvisoIncendios(r.aviso);
        });
```

Dentro del `<MapContainer>`, después de `<Encuadre punto={punto} />`:

```tsx
                {verIncendios && incendios && (
                    <IncendiosRegistrados incendios={incendios} onIncendio={onIncendio} />
                )}
```

Y dentro del `<div className="margen-mapa">`, al final:

```tsx
                <button
                    className="conmutador"
                    aria-pressed={verIncendios}
                    onClick={() => setVerIncendios((v) => !v)}
                >
                    {verIncendios && avisoIncendios
                        ? avisoIncendios
                        : "incendios registrados 2023-2024"}
                </button>
```

- [ ] **Paso 6: Consultar al pinchar, en `components/Tablero.tsx`**

El `<MapaContainer … />` pasa a ser:

```tsx
            <MapaContainer
                punto={punto}
                onPunto={(lat, lon) => void consultar(lat, lon, fecha)}
                onIncendio={(incendio) => {
                    // La fecha de inicio pasa al selector, y se consulta con
                    // ella: la ventana acaba la vispera del incendio.
                    setFecha(incendio.inicio);
                    void consultar(incendio.lat, incendio.lon, incendio.inicio);
                }}
            />
```

- [ ] **Paso 7: Las clases de la capa, en `app/globals.css`**

Justo antes del comentario `/* El margen de la hoja: proyeccion, paso de la rejilla y capas conmutables. */`:

```css
/* Incendios registrados (EFFIS). Sin croma: lo observado no compite con lo
   predicho. El cursor avisa de que esta capa si se pincha. */
.incendio {
    stroke: var(--hueso);
    fill: var(--hueso);
    cursor: pointer;
}

/* El rotulo que sigue al raton sobre un incendio, con la voz del collar. */
.leaflet-tooltip.rotulo-mapa {
    padding: 3px 7px;
    font-family: var(--font-archivo), system-ui, sans-serif;
    font-stretch: 75%;
    font-size: 11px;
    color: var(--hueso);
    background: var(--monte-hondo);
    border: 1px solid var(--linea);
    border-radius: 0;
    box-shadow: none;
}

.leaflet-tooltip.rotulo-mapa::before {
    display: none;
}
```

- [ ] **Paso 8: Tests y compilador**

Run: `cd src/web && npm test && npx tsc --noEmit`
Expected: PASS con 4 tests nuevos (`lib/incendios.test.ts`), `tsc` sin errores.

- [ ] **Paso 9: Verlo en el navegador**

Con la API y la web levantadas, y el fichero de la Task 15 generado:

- el conmutador «incendios registrados 2023-2024» está apagado al cargar;
- al encenderlo salen polígonos de **hueso, nunca rojos**; al pasar por encima, «incendio del dd/mm/aaaa · N ha»;
- al pinchar uno, el selector de fecha pasa a su fecha de inicio, se dibuja una celda dentro del polígono y el collar enseña la probabilidad para ese día con «datos del cubo · ventana hasta el» día anterior (necesita el disco externo);
- al pinchar fuera de los polígonos se consulta ese punto con la fecha que hay en el selector, como siempre.

- [ ] **Paso 10: Commit**

```bash
git add src/web/lib/incendios.ts src/web/lib/incendios.test.ts \
        src/web/components/IncendiosRegistrados.tsx src/web/components/MapaContainer.tsx \
        src/web/components/Tablero.tsx src/web/app/globals.css
git commit -m "$(cat <<'EOF'
feat(web): los incendios registrados de 2023-2024, pinchables

Perimetros de EFFIS del periodo de test, sin croma. Un click sobre uno
consulta el modelo en su celda y en su fecha de inicio: con la ventana
acabada la vispera, es preguntarle si lo veia venir.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```

---

## Task 17: La máscara de sitios fijos

**El cuerpo de esta tarea es `docs/superpowers/plans/2026-09-21-rediseno-frontend.md`, líneas 3152-3389 (Task 13). Léelas enteras y aplícalas con estos cambios:**

1. **Comandos.** Donde dice `python -m pytest …`, es `$PY -m pytest …` (ver Global Constraints). Los pasos 2 y 4 no cambian en nada más.

2. **`scripts/export_fixed_sites.py` (Paso 5), dos cambios.** La resolución sale de `src.grid`, que es quien la comprueba, y la escritura es atómica. El import `from src.firms import …` gana una línea encima:

   ```python
   from src.grid import resolucion
   ```

   La línea `res = abs(float(ds.x[1]) - float(ds.x[0]))` pasa a ser `res = resolucion(ds)`. Y las dos últimas líneas de `main()` (el `write_text` y su `print`) pasan a ser:

   ```python
       salida_final = Path(args.output)
       temporal = salida_final.with_name(salida_final.name + ".tmp")
       temporal.write_text(json.dumps(salida, indent=1), encoding="utf-8")
       temporal.replace(salida_final)
       print(f"💾 {salida_final}")
   ```

3. **El Paso 6 («Generarla») y el Paso 7 («Comprobar el fichero») son operativos.** El implementador NO los ejecuta. Quedan así:

   **[OPERATIVA — la ejecuta el controlador]** Necesita el **disco externo montado y libre**: lee los CSV históricos de FIRMS (`<IBERFIRE_PROCESSED_DIR>/firms`, 52 MB) y, del cubo, solo los ejes, el tiempo e `is_spain`. No usa la red.

   ```bash
   cd /Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire/.claude/worktrees/interfaz-prueba
   /Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire/.venv/bin/python scripts/export_fixed_sites.py
   /Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire/.venv/bin/python -c "
   import json; d = json.load(open('data/firms_sitios_fijos.json'))
   print(d['origen_x'], d['origen_y'], d['res'], d['anyos_min'], len(d['celdas']))
   "
   ```

   Expected: `sitios fijos: 234 celdas` y después `2674734.3466 2492195.9911 1000.0 8 234`. Si sale otro número de celdas, **parar**, como dice el texto original. Después el controlador hace `git add data/firms_sitios_fijos.json` y un commit `data(firms): la máscara de sitios fijos` con la línea de coautoría.

4. **El commit del implementador (Paso 8)** no incluye `data/firms_sitios_fijos.json` (todavía no existe) y lleva este mensaje:

   ```bash
   git add src/firms.py scripts/export_fixed_sites.py tests/test_firms_live.py
   git commit -m "$(cat <<'EOF'
   feat(firms): exportar la mascara de sitios fijos para el proxy en vivo

   celdas_de_sitios_fijos sale de quitar_sitios_fijos para que definir y aplicar
   compartan implementacion. El proxy no puede abrir los CSV historicos ni el
   datacubo, asi que las 234 celdas se versionan con su convencion de rejilla
   escrita al lado: la de borde de src/grid.py, la misma que usan la inferencia
   y el frontend.

   Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
   EOF
   )"
   ```

Nada más cambia. `src/firms.py:98-108` sigue siendo `quitar_sitios_fijos` (comprobado el 20-11-2026).

---

## Task 18: `GET /fires/active` — el proxy de FIRMS

**El cuerpo de esta tarea es `docs/superpowers/plans/2026-09-21-rediseno-frontend.md`, líneas 3392-3795 (Task 14). Léelas enteras y aplícalas con estos cambios:**

1. **Comandos.** `python -m pytest …` es `$PY -m pytest …`.

2. **El docstring de `src/api/firms_live.py` (Paso 3) está desfasado en un párrafo.** Se escribió antes de que la inferencia y el frontend pasaran a la convención de borde (C5 del plan del 21-09). El apartado `CONVENCION DE REJILLA` del docstring del módulo pasa a ser:

   ```
   CONVENCION DE REJILLA
   ---------------------
   `indice_celda` usa `floor` desde el origen tratado como BORDE de la celda 0.
   Es la convencion de src/grid.py: la misma con la que `src.firms.a_rejilla`
   indexo la mascara de sitios fijos, con la que la inferencia elige el parche y
   con la que el frontend dibuja la celda. Aqui no se usa `celda_desde_xy`
   porque no hay Dataset: la mascara trae su origen y su resolucion en el JSON.
   ```

   El código de `indice_celda` y `centro_celda` no cambia.

3. **`src/api/main.py` (Paso 5).** El fichero ya no es el que el plan viejo tenía delante: la Task 3 lo reescribió. El import va junto a `from . import consulta`, y el endpoint, al final del fichero, tal como están escritos:

   ```python
   from . import firms_live
   ```

4. **El Paso 6 («Probarlo contra FIRMS de verdad») es operativo** y el implementador no lo ejecuta:

   **[OPERATIVA — la ejecuta el controlador]** Necesita red, `FIRMS_MAP_KEY` (está en el `.env` del árbol principal) y `data/firms_sitios_fijos.json` (Task 17). No toca el disco externo. Con la API levantada como dice «Arranque»:

   ```bash
   curl -s http://127.0.0.1:8000/fires/active | python3 -c "
   import json, sys
   d = json.load(sys.stdin)
   print(d.get('error') or f\"{len(d['focos'])} focos · {d['rotulo']} · {d['sensor']}\")
   "
   ```

   Expected: un recuento y el rótulo `anomalías térmicas 24 h`. En noviembre el recuento puede ser 0: no es un fallo. Si sale `error`, leerlo: o falta la clave o falta el JSON de la máscara.

5. **El commit (Paso 7)** acaba con `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>` en vez de la línea que trae.

Lo demás, tal cual: los tests del Paso 1 (el recuento final del fichero son 11 tests), `filtrar`, `Mascara`, la caché de 15 minutos y el rótulo.

---

## Task 19: `FocosActivos.tsx` — la capa de anomalías térmicas

**El cuerpo de esta tarea es `docs/superpowers/plans/2026-09-21-rediseno-frontend.md`, líneas 3798-4034 (Task 15). Léelas enteras y aplícalas con estos cambios:**

1. **Paso 3 (`consultarFocos` en `lib/api.ts`).** Sin cambios: `pedir` y `Respuesta` siguen igual que entonces. Se añade al final del fichero.

2. **Paso 6 («Enchufarlo en `MapaContainer.tsx`»).** El texto supone que la malla ya está montada («junto a `zoom` y `malla`», «después del conmutador de la rejilla»). Aquí puede no estarlo. Se aplica así:
   - el import de React tiene que traer `useState` además de `useEffect`;
   - el bloque de estado y el `useEffect` van dentro de `MapaContainer`, antes del `return`, tal como están escritos;
   - `{verFocos && <FocosActivos focos={focos} />}` va dentro del `<MapContainer>`, después de `<Encuadre punto={punto} />`;
   - el `<button className="conmutador" …>` va **al final** del `<div className="margen-mapa">`.

3. **Paso 5 (CSS).** La regla `.foco` va justo antes del comentario `/* El margen de la hoja: … */`.

4. **Paso 7.** `Expected: PASS` con 2 tests nuevos en `lib/api.test.ts` (21 en total en ese fichero), y `tsc` sin errores.

5. **El commit (Paso 9)** acaba con `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`.

El componente, el rótulo que decide el backend y la verificación en el navegador, tal cual. Comprobado el 20-11-2026: el código de `FocosActivos.tsx` y de `consultarFocos` compila contra el `MapaContainer.tsx` de la Task 13.

---

## Task 20: `MallaLAEA.tsx` — la rejilla real sobre el mapa

**El cuerpo de esta tarea es `docs/superpowers/plans/2026-09-21-rediseno-frontend.md`, líneas 2861-3149 (Task 12). Léelas enteras y aplícalas con estos cambios:**

1. **Paso 5 («Enchufarla en `MapaContainer.tsx`»), los imports.** No se sustituye ninguna línea por las cuatro del texto: el fichero ya tiene las suyas. Se deja así:
   - el import de React trae `useState` además de `useEffect`;
   - el import de `@/lib/laea` pasa a `import { bordesCelda, pasoParaZoom } from "@/lib/laea";`;
   - se añaden `import { numero } from "@/lib/formato";` e `import MallaLAEA from "./MallaLAEA";`.

2. **Paso 5, el margen.** No se sustituye el `<div className="margen-mapa">` entero: puede tener ya los conmutadores de otras capas. Solo se añade el botón de la rejilla **justo después** del `<span className="rotulo">proyección EPSG:3035 · LAEA</span>`:

   ```tsx
                   <button
                       className="conmutador"
                       aria-pressed={malla}
                       onClick={() => setMalla((v) => !v)}
                   >
                       {paso === null
                           ? "rejilla — acerca para verla"
                           : `rejilla ${numero(paso / 1000, 0)} km`}
                   </button>
   ```

   El componente `Zoom`, las tres líneas de estado y `<Zoom onZoom={setZoom} />` y `<MallaLAEA visible={malla} />`, tal como están escritos.

3. **Paso 6.** `Expected: PASS` con 9 tests nuevos en `lib/laea.test.ts`, y `tsc` sin errores.

4. **El commit (Paso 8)** acaba con `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`.

`MallaLAEA.tsx` y `pasoParaZoom` van tal cual: ya siguen la convención de borde (el texto lo dice en su comentario sobre `ORIGEN_X`). Comprobado el 20-11-2026: compilan contra el `MapaContainer.tsx` de la Task 13. La verificación del Paso 7 en el navegador es la que importa: **la celda consultada tiene que encajar exactamente en una casilla de la malla.**

---

## Task 21: EFFIS reciente — verificar, y construir o retirar

El área quemada de 2025-2026 por el servicio público de mapas de EFFIS. Es la primera capa que se cae. No se escribe nada hasta que el Paso 1 diga que el servicio devuelve algo.

**Lo medido el 20-11-2026** (D31): `GetCapabilities` responde sin clave (`Fees: none`, `AccessConstraints: None`) y anuncia `modis.ba.poly.2025`, `modis.ba.poly.season` («Current Season Burned Areas») y `modis.ba.poly`. Tres `GetMap` sobre el noroeste peninsular devolvieron un PNG transparente de 1.096 bytes: `modis.ba.poly.2025` en EPSG:3857, la misma en EPSG:4326, y `modis.ba.poly` con `time=2025-01-01/2025-12-31`. El WFS conoce la capa pero rechaza `outputFormat=application/json`.

**Files (solo si el Paso 1 sale bien):**
- Create: `src/web/components/EffisReciente.tsx`
- Modify: `src/web/components/MapaContainer.tsx`, `src/web/app/globals.css`

**Files (si el Paso 1 sale mal):**
- Create: `docs/superpowers/notas/2026-11-20-effis-reciente.md`

- [ ] **Paso 1: [OPERATIVA — la ejecuta el controlador] Verificar el servicio**

Necesita red. No toca el disco externo. El recuadro es el noroeste (Ourense, León, Zamora), donde estuvieron los grandes incendios de agosto de 2025: si la capa tiene datos de 2025, ahí se ven.

```bash
mkdir -p /tmp/effis && cd /tmp/effis
B=https://maps.effis.emergency.copernicus.eu/effis
G="service=WMS&version=1.3.0&request=GetMap&styles=&format=image%2Fpng&transparent=true&width=512&height=512"
curl -s -o a.png -w "2025  3857: %{http_code} %{size_download} bytes\n" "$B?$G&layers=modis.ba.poly.2025&crs=EPSG%3A3857&bbox=-890555,5130000,-667916,5352639"
curl -s -o b.png -w "season 3857: %{http_code} %{size_download} bytes\n" "$B?$G&layers=modis.ba.poly.season&crs=EPSG%3A3857&bbox=-890555,5130000,-667916,5352639"
curl -s -o c.png -w "2025  1.1.1: %{http_code} %{size_download} bytes\n" "$B?service=WMS&version=1.1.1&request=GetMap&styles=&format=image%2Fpng&transparent=true&width=512&height=512&layers=modis.ba.poly.2025&srs=EPSG%3A4326&bbox=-8,41.8,-6,43.2"
curl -s -o d.png -w "nrt   3857: %{http_code} %{size_download} bytes\n" "$B?$G&layers=effis.nrt.ba.poly&crs=EPSG%3A3857&bbox=-890555,5130000,-667916,5352639&time=2025-08-01%2F2025-08-31"
```

**Criterio.** Un PNG de 512 × 512 vacío pesa unos 1.100 bytes; con polígonos, varios miles.

- Si **alguna** petición devuelve HTTP 200 y más de **3.000 bytes**, y al abrir el PNG se ven manchas, la subcapa se construye (Pasos 2-5) con ESA capa y esos parámetros. Si la que funciona es la de la versión 1.1.1, en `EffisReciente.tsx` se pone `version: "1.1.1"`.
- Si **ninguna** pasa de 3.000 bytes, la subcapa **se retira** (Paso 6). No se prueban más variantes: el diseño dice que si no hay vía estable se cae y se declara, y no se rellena con otra fuente.

- [ ] **Paso 2: (si se construye) Crear `components/EffisReciente.tsx`**

```tsx
"use client";

import { useEffect } from "react";
import { useMap } from "react-leaflet";
import L from "leaflet";

/** El servicio público de mapas de EFFIS. Sin clave; verificado el 20-11-2026. */
export const EFFIS_WMS = "https://maps.effis.emergency.copernicus.eu/effis";

/**
 * Área quemada reciente de EFFIS (2025-2026), servida por su WMS.
 *
 * Es una imagen que pinta el servidor, con sus colores. Para que cumpla la
 * regla de color -- lo observado va sin croma -- la capa vive en un panel
 * propio de Leaflet al que el CSS le quita el color (`.capa-effis`).
 *
 * No se pincha: es contexto. Solo los incendios de 2023-2024 se ofrecen como
 * prueba, porque son el periodo de test.
 */
export default function EffisReciente({ capa }: { capa: string }) {
    const mapa = useMap();

    useEffect(() => {
        if (!mapa.getPane("effis")) {
            const panel = mapa.createPane("effis");
            panel.classList.add("capa-effis");
            panel.style.zIndex = "350";
            panel.style.pointerEvents = "none";
        }
        const wms = L.tileLayer.wms(EFFIS_WMS, {
            layers: capa,
            format: "image/png",
            transparent: true,
            version: "1.3.0",
            pane: "effis",
            attribution: "EFFIS © European Union",
        });
        wms.addTo(mapa);
        return () => {
            mapa.removeLayer(wms);
        };
    }, [mapa, capa]);

    return null;
}
```

- [ ] **Paso 3: (si se construye) Enchufarla en `MapaContainer.tsx`**

El import de React trae `useState`; se añade `import EffisReciente from "./EffisReciente";`. Antes del `return`:

```tsx
    const [verEffis, setVerEffis] = useState(false);
```

Dentro del `<MapContainer>`, después de `<Encuadre punto={punto} />`, con el nombre de la capa que pasó el Paso 1:

```tsx
                {verEffis && <EffisReciente capa="modis.ba.poly.2025" />}
```

Y al final del `<div className="margen-mapa">`:

```tsx
                <button
                    className="conmutador"
                    aria-pressed={verEffis}
                    onClick={() => setVerEffis((v) => !v)}
                >
                    área quemada 2025 · EFFIS
                </button>
```

- [ ] **Paso 4: (si se construye) Quitarle el color, en `app/globals.css`**

Justo antes del comentario `/* El margen de la hoja: … */`:

```css
/* El WMS de EFFIS pinta con sus colores. Lo observado va sin croma: el
   panel entero de esa capa se pasa a gris y se aclara. */
.capa-effis {
    filter: grayscale(1) brightness(1.7);
    opacity: 0.6;
}
```

- [ ] **Paso 5: (si se construye) Comprobar y commit**

Run: `cd src/web && npm test && npx tsc --noEmit`
Expected: los mismos tests que antes, `tsc` sin errores.

En el navegador: al encender la capa aparecen manchas **grises, no de color**, sobre el noroeste; pinchar encima consulta la celda (la capa no captura el clic).

```bash
git add src/web/components/EffisReciente.tsx src/web/components/MapaContainer.tsx src/web/app/globals.css
git commit -m "$(cat <<'EOF'
feat(web): area quemada reciente de EFFIS, por su WMS y sin croma

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```

- [ ] **Paso 6: (si se retira) Declararlo**

Crear `docs/superpowers/notas/2026-11-20-effis-reciente.md` con este texto, rellenando la tabla con lo que haya devuelto el Paso 1:

```markdown
La subcapa de EFFIS reciente (2025-2026) no se construye
========================================================

El diseño de la interfaz de prueba (2026-11-20) pedía el área quemada de
2025-2026 por el servicio público de mapas de EFFIS «si lo permite sin clave»,
y decía que si no había vía estable la subcapa se caía y se declaraba.

Se cae. El servicio `https://maps.effis.emergency.copernicus.eu/effis`
responde sin clave y anuncia las capas, pero no devuelve geometrías:

| Petición | Fecha | Resultado |
|---|---|---|
| `GetCapabilities` | 20-11-2026 | 200; anuncia `modis.ba.poly.2025` y `modis.ba.poly.season` |
| `GetMap modis.ba.poly.2025`, EPSG:3857, noroeste | 20-11-2026 | 200, PNG vacío de 1.096 bytes |
| `GetMap modis.ba.poly.2025`, EPSG:4326, noroeste | 20-11-2026 | 200, PNG vacío de 1.096 bytes |
| `GetMap modis.ba.poly`, `time=2025`, noroeste | 20-11-2026 | 200, PNG vacío de 1.096 bytes |
| `GetFeature modis.ba.poly.season`, JSON | 20-11-2026 | 502, `application/json` no permitido |
| (las cuatro del Paso 1 de la Task 21) | | |

El recuadro es el de los incendios de agosto de 2025 en Ourense, León y
Zamora: si la capa tuviera datos de 2025, ahí se verían.

No se rellena con otra fuente. La interfaz enseña los incendios registrados de
2023-2024 (el periodo de test) y las anomalías térmicas de las últimas 24 h.
```

```bash
git add docs/superpowers/notas/2026-11-20-effis-reciente.md
git commit -m "$(cat <<'EOF'
docs: la subcapa de EFFIS reciente se retira, con lo medido

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```

---

## Fase D — Datos posteriores al cubo

Hasta aquí la ruta en vivo responde con el último día del cubo para las cinco de satélite y el FWI, y lo dice. Esta fase llena el recorte con lo publicado desde el 2025-01-01. El FWI se puede lanzar ya (hay credenciales de EWDS). CLMS no: faltan las credenciales de descarga de CDSE, que solo puede poner el usuario; su tarea deja el guion escrito, probado con dobles y listo.

Nada de esta fase toca el disco externo.

## Task 22: El lector con relleno de huecos de pasada

Antes de meter ítems de CLMS en el recorte, el lector tiene que saber leerlos. Un SWI_001 diario cubre entre el 46 y el 73 % de las celdas de España (medido en la ingesta): lo que una pasada de ASCAT no cubre llega como NaN, y un NaN de SWI se rellena al construir el tensor con 0 en unidades crudas, o sea suelo completamente seco. El cubo no tiene esos huecos porque su autor los rellenó en el tiempo; la ingesta lo reproduce con `rellenar_temporal`. La API hace la mitad que puede hacer: mirar hacia atrás (D20).

**Files:**
- Modify: `src/ingesta/recorte.py`, `src/api/data_fetcher.py`
- Create: `tests/test_recorte_relleno.py`

**Interfaces:**
- Consumes: `fechas_disponibles`, `leer_item` (Task 6); `MAXIMO_DIAS_DE_RELLENO = 10` de `src.ingesta.clms`.
- Produces, en `src.ingesta.recorte`:
  - `CON_HUECOS_DE_PASADA = ("SWI_001", "SWI_020", "LST")`
  - `leer_con_relleno(raiz, variable, dia, y_s=None, y_e=None, x_s=None, x_e=None, maximo_dias=None) -> (valores, fecha: date, fuente: str) | None` — el último ítem en o antes de `dia`; `None` si no hay ninguno.
- `FuenteEnVivo.dinamica` pasa a leer con `leer_con_relleno`. Su interfaz no cambia.

- [ ] **Paso 1: Escribir los tests, `tests/test_recorte_relleno.py`**

```python
"""El lector que usa la ruta en vivo: el ultimo item, con los huecos de pasada tapados.

Un SWI_001 diario cubre entre el 46 y el 73 % de las celdas de España (medido
en la ingesta). Lo que no cubre llega como NaN, y un NaN de SWI se rellena al
construir el tensor con 0 en unidades crudas: suelo completamente seco.
"""
import datetime

import numpy as np
import pytest

from src.ingesta import recorte as R

Y = 2_079_000.0 - np.arange(4, dtype=np.float64) * 1000.0
X = 3_000_000.0 + np.arange(5, dtype=np.float64) * 1000.0


def _item(raiz, variable, fecha, valor, huecos=(), fuente="CLMS"):
    campo = np.full((len(Y), len(X)), valor, dtype=np.float32)
    for fil, col in huecos:
        campo[fil, col] = np.nan
    R.escribir_item(raiz, variable, fecha, campo, Y, X, fuente)


def test_un_hueco_de_pasada_se_tapa_con_el_dato_valido_mas_reciente(tmp_path):
    _item(tmp_path, "SWI_001", "2025-06-07", 10.0)
    _item(tmp_path, "SWI_001", "2025-06-09", 20.0, huecos=[(1, 1)])
    _item(tmp_path, "SWI_001", "2025-06-10", 30.0, huecos=[(1, 1), (2, 2)])

    valores, fecha, fuente = R.leer_con_relleno(tmp_path, "SWI_001", "2025-06-10")

    assert fecha == datetime.date(2025, 6, 10) and fuente == "CLMS"
    assert valores[0, 0] == pytest.approx(30.0)      # lo que el dia trae, manda
    assert valores[2, 2] == pytest.approx(20.0)      # tapado con la vispera
    assert valores[1, 1] == pytest.approx(10.0)      # tapado con el de tres dias antes
    assert not np.isnan(valores).any()


def test_no_se_cruzan_mas_de_diez_dias(tmp_path):
    """Un hueco mas largo no es una pasada perdida: es que ahi no hay producto."""
    _item(tmp_path, "LST", "2025-06-01", 290.0)
    _item(tmp_path, "LST", "2025-06-12", 300.0, huecos=[(0, 0)])

    valores, _, _ = R.leer_con_relleno(tmp_path, "LST", "2025-06-12")

    assert np.isnan(valores[0, 0]), "el 1 de junio queda a 11 dias"
    _item(tmp_path, "LST", "2025-06-02", 291.0)
    valores, _, _ = R.leer_con_relleno(tmp_path, "LST", "2025-06-12")
    assert valores[0, 0] == pytest.approx(291.0, abs=0.06), "el 2 de junio queda a 10: entra"


def test_el_relleno_tampoco_usa_nada_posterior(tmp_path):
    _item(tmp_path, "SWI_020", "2025-06-10", 30.0, huecos=[(1, 1)])
    _item(tmp_path, "SWI_020", "2025-06-11", 99.0)

    valores, fecha, _ = R.leer_con_relleno(tmp_path, "SWI_020", "2025-06-10")

    assert fecha == datetime.date(2025, 6, 10)
    assert np.isnan(valores[1, 1])
    assert np.nanmax(valores) == pytest.approx(30.0)


def test_ndvi_y_lai_no_se_rellenan(tmp_path):
    """El cubo tampoco lo hace: a LAI le falta el 15 % dentro de España, y por
    eso su hueco se rellena con la media del canal y no con un dato viejo."""
    for variable in ("NDVI", "LAI"):
        _item(tmp_path, variable, "2025-06-01", 0.5)
        _item(tmp_path, variable, "2025-06-11", 0.6, huecos=[(1, 1)])

        valores, _, _ = R.leer_con_relleno(tmp_path, variable, "2025-06-15")

        assert np.isnan(valores[1, 1])


def test_deja_de_leer_en_cuanto_no_quedan_huecos(tmp_path, monkeypatch):
    for dia in range(1, 11):
        _item(tmp_path, "SWI_001", f"2025-06-{dia:02d}", float(dia))
    leidos = []
    original = R.leer_item

    def espia(raiz, variable, fecha, *args):
        leidos.append(str(fecha))
        return original(raiz, variable, fecha, *args)

    monkeypatch.setattr(R, "leer_item", espia)
    R.leer_con_relleno(tmp_path, "SWI_001", "2025-06-10")

    assert leidos == ["2025-06-10"], "sin huecos no se abre ningun fichero mas"


def test_la_ventana_se_respeta_al_rellenar(tmp_path):
    _item(tmp_path, "SWI_001", "2025-06-09", 20.0)
    _item(tmp_path, "SWI_001", "2025-06-10", 30.0, huecos=[(1, 1)])

    valores, _, _ = R.leer_con_relleno(tmp_path, "SWI_001", "2025-06-10", 1, 3, 1, 4)

    assert valores.shape == (2, 3)
    assert valores[0, 0] == pytest.approx(20.0)


def test_sin_ningun_item_anterior_devuelve_none(tmp_path):
    _item(tmp_path, "SWI_001", "2025-06-10", 30.0)
    assert R.leer_con_relleno(tmp_path, "SWI_001", "2025-06-09") is None
```

- [ ] **Paso 2: Ejecutarlos y verificar que fallan**

Run: `$PY -m pytest tests/test_recorte_relleno.py -q`
Expected: 7 failed — `AttributeError: module 'src.ingesta.recorte' has no attribute 'leer_con_relleno'`.

- [ ] **Paso 3: Añadir `leer_con_relleno` a `src/ingesta/recorte.py`**

Justo antes de `def tamanyo_total(raiz) -> int:`:

```python
# Productos diarios de satelite: una pasada no cubre toda la Peninsula y el
# fichero de un dia trae agujeros. Medido en la ingesta (src/ingesta/clms.py,
# `rellenar_temporal`): sin rellenar, SWI_001 se queda en el 46-73 % de las
# celdas de España y LST en el 94 %; el cubo publicado esta al 99 %.
CON_HUECOS_DE_PASADA = ("SWI_001", "SWI_020", "LST")


def leer_con_relleno(raiz, variable: str, dia, y_s=None, y_e=None, x_s=None, x_e=None,
                     maximo_dias: int | None = None):
    """`(valores, fecha, fuente)` del ultimo item en o antes de `dia`, o None si no hay.

    Para SWI y LST, los huecos de ese item se tapan celda a celda con el dato
    valido mas reciente de los `maximo_dias` anteriores (los 10 de
    `MAXIMO_DIAS_DE_RELLENO` de la ingesta). Es la mitad de `rellenar_temporal`:
    aquella mira a los dos lados porque construye un mes cerrado; una consulta
    en vivo solo puede mirar hacia atras. Sin esto, la mitad de las celdas de
    un SWI_001 diario llegarian al modelo como hueco, y el hueco se rellena con
    0 en unidades crudas: suelo completamente seco.

    NDVI y LAI no se rellenan: el cubo tampoco lo hace (a LAI le falta el 15 %
    y por eso es `nan_neutral`). El FWI de CEMS no tiene huecos de pasada.

    `fecha` es la del item mas reciente, que es como fecha el cubo un valor
    rellenado. Nunca se lee un item posterior a `dia`.
    """
    if maximo_dias is None:
        from src.ingesta.clms import MAXIMO_DIAS_DE_RELLENO
        maximo_dias = MAXIMO_DIAS_DE_RELLENO

    fechas = fechas_disponibles(raiz, variable)
    i = bisect.bisect_right(fechas, _como_fecha(dia))
    if i == 0:
        return None
    fecha = fechas[i - 1]
    valores, fuente = leer_item(raiz, variable, fecha, y_s, y_e, x_s, x_e)

    if variable in CON_HUECOS_DE_PASADA:
        limite = fecha - datetime.timedelta(days=maximo_dias)
        for anterior in reversed(fechas[:i - 1]):
            if anterior < limite or not np.isnan(valores).any():
                break
            previo, _ = leer_item(raiz, variable, anterior, y_s, y_e, x_s, x_e)
            valores = np.where(np.isnan(valores), previo, valores)
    return valores, fecha, fuente
```

- [ ] **Paso 4: Usarlo en la ruta en vivo**

En `src/api/data_fetcher.py`, dentro de `FuenteEnVivo.dinamica`, sustituir desde `        valores = np.empty((T, y_e - y_s, x_e - x_s), dtype=np.float32)` hasta el final del método (el `return BloqueDinamico(valores, fechas, fuentes)`) por:

```python
        valores = np.empty((T, y_e - y_s, x_e - x_s), dtype=np.float32)
        fechas, fuentes = [], []
        for t, dia in enumerate(dias):
            leido = recorte.leer_con_relleno(self._almacen, var, dia, y_s, y_e, x_s, x_e)
            if leido is None:
                raise RuntimeError(
                    f"No hay ningún dato de {var} en o antes del "
                    f"{dia.strftime('%d/%m/%Y')} en {self._almacen}. Falta la copia "
                    "del último día del cubo: se hace una vez, con el disco externo "
                    "conectado, con scripts/copia_local_api.py."
                )
            valores[t], fecha, fuente = leido
            fechas.append(fecha.isoformat())
            fuentes.append(fuente)
        return BloqueDinamico(valores, fechas, fuentes)
```

- [ ] **Paso 5: Ejecutar los tests**

Run: `$PY -m pytest tests/test_recorte_relleno.py tests/test_ruta_en_vivo.py tests/test_recorte.py tests/test_copia_local_api.py -q`
Expected: 56 passed (7 nuevos; los 11 de la ruta en vivo siguen pasando sin tocarlos).

- [ ] **Paso 6: Commit**

```bash
git add src/ingesta/recorte.py src/api/data_fetcher.py tests/test_recorte_relleno.py
git commit -m "$(cat <<'EOF'
feat(api): tapar los huecos de pasada de SWI y LST al leer el recorte

Un SWI_001 diario cubre la mitad de las celdas; el resto llegaria al modelo
como hueco, y el hueco de SWI se rellena con cero: suelo seco. El lector tapa
cada celda vacia con el dato valido mas reciente de los diez dias anteriores,
que es rellenar_temporal mirando solo hacia atras. NDVI y LAI no se rellenan,
como en el cubo.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```

---

## Task 23: El FWI de CEMS desde 2025-01-01

El canal FWI del modelo es el de CEMS (M7). Se baja por meses con `src/ingesta/fwi_ewds.py`, la misma cadena que la ingesta, y se escribe un ítem por día en el recorte.

**Files:**
- Modify: `src/ingesta/fwi_ewds.py`
- Create: `scripts/recorte_fwi.py`, `tests/test_recorte_fwi.py`

**Interfaces:**
- Consumes: `fwi_ewds.proveer_mes(anyo, mes, estaticas, cliente=None, destino=None, …) -> {"FWI": DataArray(time, y, x)}`, `fwi_ewds.cliente_ewds()` (ya existen); `recorte.escribir_item`, `recorte.fechas_disponibles` (Task 6); `local_dir` (Task 5).
- Produces:
  - en `src.ingesta.fwi_ewds`: `TIPO_CONSOLIDADO = "consolidated_dataset"`, `TIPO_INTERMEDIO = "intermediate_dataset"`, y el parámetro `dataset_type` (por defecto el consolidado) en `peticion_fwi`, `descargar_mes` y `proveer_mes`.
  - en `scripts.recorte_fwi`: `PRIMER_MES = (2025, 1)`, `meses_entre(desde, hasta) -> list[(anyo, mes)]`, `dias_que_faltan(almacen, anyo, mes, hasta) -> list[date]`, `procesar_mes(anyo, mes, estaticas, almacen, crudos, cliente, hasta, tipo=…, proveer=…) -> list[date]`.

- [ ] **Paso 1: Escribir los tests, `tests/test_recorte_fwi.py`**

```python
"""El FWI de CEMS al recorte diario: reanudable por mes y por dia, sin red.

`proveer` se sustituye por un doble; la descarga de verdad la prueba
tests/test_ingesta_fwi_ewds.py y aqui no se repite.
"""
import datetime

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from scripts import recorte_fwi as G
from src.ingesta import fwi_ewds, recorte

Y = np.array([2_492_195.9911, 2_491_195.9911])
X = np.array([2_674_734.3466, 2_675_734.3466, 2_676_734.3466])
HOY = datetime.date(2025, 3, 10)


@pytest.fixture
def estaticas():
    return xr.Dataset(coords={"y": Y, "x": X})


def _proveedor(registro, hasta_dia=None, vacios=()):
    """Doble de `fwi_ewds.proveer_mes`: un campo constante por dia, igual a su dia del mes."""
    def proveer(anyo, mes, estaticas, cliente=None, destino=None, dataset_type=None):
        registro.append((anyo, mes, dataset_type))
        destino.mkdir(parents=True, exist_ok=True)
        (destino / f"fwi_{anyo}{mes:02d}.nc").write_bytes(b"crudo")
        dias = pd.date_range(f"{anyo}-{mes:02d}-01",
                             periods=pd.Period(f"{anyo}-{mes:02d}").days_in_month, freq="D")
        if hasta_dia:
            dias = dias[:hasta_dia]
        valores = np.stack([np.full((len(Y), len(X)),
                                    np.nan if d.day in vacios else float(d.day))
                            for d in dias])
        return {"FWI": xr.DataArray(valores, dims=("time", "y", "x"),
                                    coords={"time": dias, "y": Y, "x": X})}
    return proveer


def _mes(tmp_path, estaticas, anyo, mes, proveer, hasta=HOY, tipo=fwi_ewds.TIPO_CONSOLIDADO):
    return G.procesar_mes(anyo, mes, estaticas, tmp_path / "recorte", tmp_path / "crudos",
                          None, hasta, tipo, proveer=proveer)


def test_un_mes_escribe_un_item_por_dia_con_fuente_cems(tmp_path, estaticas):
    escritos = _mes(tmp_path, estaticas, 2025, 1, _proveedor([]))

    assert len(escritos) == 31
    valores, fuente = recorte.leer_item(tmp_path / "recorte", "FWI", "2025-01-17")
    assert fuente == "CEMS"
    assert valores == pytest.approx(np.full((2, 3), 17.0), abs=0.06)


def test_un_mes_completo_no_se_vuelve_a_pedir(tmp_path, estaticas):
    pedidos = []
    _mes(tmp_path, estaticas, 2025, 1, _proveedor(pedidos))
    assert _mes(tmp_path, estaticas, 2025, 1, _proveedor(pedidos)) == []
    assert len(pedidos) == 1


def test_de_un_mes_a_medias_solo_se_escriben_los_dias_nuevos(tmp_path, estaticas):
    """El mes en curso: la primera pasada trae hasta el dia 6, la segunda hasta el 9."""
    _mes(tmp_path, estaticas, 2025, 3, _proveedor([], hasta_dia=6))
    escritos = _mes(tmp_path, estaticas, 2025, 3, _proveedor([], hasta_dia=9))

    assert [d.day for d in escritos] == [7, 8, 9]
    assert G.dias_que_faltan(tmp_path / "recorte", 2025, 3, HOY) == [datetime.date(2025, 3, 10)]


def test_un_dia_que_llega_vacio_no_se_da_por_hecho(tmp_path, estaticas):
    escritos = _mes(tmp_path, estaticas, 2025, 1, _proveedor([], vacios={30, 31}))

    assert len(escritos) == 29
    assert [d.day for d in G.dias_que_faltan(tmp_path / "recorte", 2025, 1, HOY)] == [30, 31]


def test_no_se_piden_dias_que_todavia_no_han_pasado(tmp_path):
    assert G.dias_que_faltan(tmp_path, 2025, 3, HOY)[-1] == HOY
    assert G.dias_que_faltan(tmp_path, 2025, 4, HOY) == []


def test_el_crudo_mensual_se_borra_siempre(tmp_path, estaticas):
    _mes(tmp_path, estaticas, 2025, 1, _proveedor([]))
    assert list((tmp_path / "crudos").iterdir()) == []

    def revienta(anyo, mes, estaticas, cliente=None, destino=None, dataset_type=None):
        destino.mkdir(parents=True, exist_ok=True)
        (destino / f"fwi_{anyo}{mes:02d}.nc").write_bytes(b"truncado")
        raise RuntimeError("el EWDS se ha caido")

    with pytest.raises(RuntimeError):
        _mes(tmp_path, estaticas, 2025, 2, revienta)
    assert list((tmp_path / "crudos").iterdir()) == []


def test_el_intermedio_se_pide_como_tal_y_se_rotula(tmp_path, estaticas):
    pedidos = []
    _mes(tmp_path, estaticas, 2025, 3, _proveedor(pedidos, hasta_dia=3),
         tipo=fwi_ewds.TIPO_INTERMEDIO)

    assert pedidos == [(2025, 3, "intermediate_dataset")]
    assert recorte.leer_item(tmp_path / "recorte", "FWI", "2025-03-02")[1] == "CEMS · intermedio"


def test_los_meses_van_del_primero_al_de_hoy():
    assert G.meses_entre((2025, 11), datetime.date(2026, 2, 3)) == [
        (2025, 11), (2025, 12), (2026, 1), (2026, 2)]
    assert G.PRIMER_MES == (2025, 1)


def test_la_peticion_al_ewds_lleva_el_tipo_pedido():
    assert fwi_ewds.peticion_fwi(2025, 3)["dataset_type"] == "consolidated_dataset"
    assert fwi_ewds.peticion_fwi(2025, 3, fwi_ewds.TIPO_INTERMEDIO)["dataset_type"] == \
        "intermediate_dataset"
```

- [ ] **Paso 2: Ejecutarlos y verificar que fallan**

Run: `$PY -m pytest tests/test_recorte_fwi.py -q`
Expected: FAIL al importar — `ImportError: cannot import name 'recorte_fwi' from 'scripts'`.

- [ ] **Paso 3: El tipo de producto pasa a ser un parámetro en `src/ingesta/fwi_ewds.py`**

La cabecera de `peticion_fwi` y sus tres primeras claves pasan a ser:

```python
# El consolidado es el producto del cubo. El EWDS publica ademas un
# "intermediate_dataset" para los meses que el consolidado todavia no cubre:
# mismo indice, forzado con datos preliminares.
TIPO_CONSOLIDADO = "consolidated_dataset"
TIPO_INTERMEDIO = "intermediate_dataset"


def peticion_fwi(anyo: int, mes: int, dataset_type: str = TIPO_CONSOLIDADO) -> dict:
    return {
        "product_type": "reanalysis",
        "variable": ["fire_weather_index"],
        "dataset_type": dataset_type,
```

En `descargar_mes`, la firma y la llamada:

```python
def descargar_mes(anyo: int, mes: int, destino: Path, cliente,
                  dataset_type: str = TIPO_CONSOLIDADO) -> Path:
```

```python
        descargar_a_temporal(COLECCION_FWI, peticion_fwi(anyo, mes, dataset_type),
                             fichero, cliente)
```

En `proveer_mes`, la firma y la llamada a `descargar_mes`:

```python
def proveer_mes(anyo: int, mes: int, estaticas, cliente=None,
                destino=None, _fichero=None, _dias=None,
                dataset_type: str = TIPO_CONSOLIDADO) -> dict:
```

```python
        _fichero = descargar_mes(anyo, mes, destino, cliente, dataset_type)
```

Con el valor por defecto, quien ya llamaba a estas tres funciones no nota nada.

- [ ] **Paso 4: Crear `scripts/recorte_fwi.py`**

```python
#!/usr/bin/env python3
"""El FWI de CEMS posterior al cubo, al recorte diario del disco interno.

El canal FWI del modelo es el de CEMS (EWDS, `cems-fire-historical-v1`), el
mismo producto que trae el cubo. La ruta en vivo NO lo calcula con la meteo de
Open-Meteo: ese calculo arranca de FFMC 85 / DMC 6 / DC 15 con unos pocos dias
de historia, y en verano el DC real de España esta en cientos, asi que saldria
sistematicamente bajo frente a lo que vio el modelo (decision M7 del diseno).

Este guion baja el FWI mes a mes con `src/ingesta/fwi_ewds.py` -- la misma
cadena que la ingesta, no una paralela --, lo deja en la rejilla del cubo y
escribe un item por dia en el recorte, con fuente "CEMS".

REANUDABLE: un mes con todos sus dias ya escritos no se vuelve a pedir, y de un
mes a medias solo se escriben los dias que faltan. El crudo mensual (~0,2 MB)
se borra siempre al acabar el mes: si se quedara, la siguiente pasada daria por
bueno un mes que la fuente ha seguido completando.

No toca el disco externo: la red, `data/datacube_static.nc` y `local_dir()`.

Uso:
    python scripts/recorte_fwi.py                    # desde 2025-01 hasta hoy
    python scripts/recorte_fwi.py --desde 2026-10    # solo lo reciente
    python scripts/recorte_fwi.py --desde 2026-10 --tipo intermediate_dataset
"""
import argparse
import calendar
import datetime
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ingesta import fwi_ewds, recorte
from src.paths import local_dir

RUTA_ESTATICAS = Path(__file__).resolve().parents[1] / "data" / "datacube_static.nc"
PRIMER_MES = (2025, 1)     # el cubo acaba el 2024-12-31

FUENTES = {fwi_ewds.TIPO_CONSOLIDADO: "CEMS",
           fwi_ewds.TIPO_INTERMEDIO: "CEMS · intermedio"}


def meses_entre(desde: tuple[int, int], hasta: datetime.date) -> list[tuple[int, int]]:
    """Los (anyo, mes) desde `desde` hasta el mes de `hasta`, los dos incluidos."""
    anyo, mes = desde
    salida = []
    while (anyo, mes) <= (hasta.year, hasta.month):
        salida.append((anyo, mes))
        anyo, mes = (anyo + 1, 1) if mes == 12 else (anyo, mes + 1)
    return salida


def dias_que_faltan(almacen, anyo: int, mes: int, hasta: datetime.date) -> list[datetime.date]:
    """Dias del mes, hasta `hasta`, que todavia no tienen item de FWI."""
    ya = set(recorte.fechas_disponibles(almacen, "FWI"))
    ultimo = calendar.monthrange(anyo, mes)[1]
    dias = (datetime.date(anyo, mes, d) for d in range(1, ultimo + 1))
    return [d for d in dias if d <= hasta and d not in ya]


def procesar_mes(anyo: int, mes: int, estaticas, almacen, crudos, cliente,
                 hasta: datetime.date, tipo: str = fwi_ewds.TIPO_CONSOLIDADO,
                 proveer=fwi_ewds.proveer_mes) -> list[datetime.date]:
    """Escribe los dias del mes que falten. Devuelve los que ha escrito."""
    faltan = set(dias_que_faltan(almacen, anyo, mes, hasta))
    if not faltan:
        return []

    crudos = Path(crudos)
    try:
        fwi = proveer(anyo, mes, estaticas, cliente=cliente, destino=crudos,
                      dataset_type=tipo)["FWI"]
        escritos = []
        for i, marca in enumerate(pd.DatetimeIndex(fwi["time"].values)):
            dia = marca.date()
            campo = np.asarray(fwi.values[i], dtype=np.float32)
            # Un dia que la fuente aun no tiene llega entero en NaN: escribirlo
            # lo daria por hecho, y la siguiente pasada ya no lo pediria.
            if dia not in faltan or not np.isfinite(campo).any():
                continue
            recorte.escribir_item(almacen, "FWI", dia, campo, estaticas.y.values,
                                  estaticas.x.values, FUENTES[tipo])
            escritos.append(dia)
        return escritos
    finally:
        (crudos / f"fwi_{anyo}{mes:02d}.nc").unlink(missing_ok=True)


def _mes(texto: str) -> tuple[int, int]:
    anyo, mes = texto.split("-")
    return int(anyo), int(mes)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--desde", type=_mes, default=PRIMER_MES, metavar="AAAA-MM")
    ap.add_argument("--tipo", default=fwi_ewds.TIPO_CONSOLIDADO, choices=sorted(FUENTES))
    args = ap.parse_args()

    hoy = datetime.date.today()
    almacen = recorte.directorio_por_defecto()
    crudos = local_dir() / "crudos_fwi"
    cliente = fwi_ewds.cliente_ewds()

    with xr.open_dataset(RUTA_ESTATICAS) as estaticas:
        for anyo, mes in meses_entre(args.desde, hoy):
            try:
                escritos = procesar_mes(anyo, mes, estaticas, almacen, crudos,
                                        cliente, hoy, args.tipo)
            except Exception as exc:   # noqa: BLE001 -- el EWDS falla de muchas formas
                print(f"{anyo}-{mes:02d}: el EWDS no lo ha servido ({exc}).")
                print("  Se para aquí: los meses siguientes tampoco estarán. Si es un mes "
                      "reciente, el consolidado aún no lo cubre; se puede repetir desde "
                      f"este mes con --desde {anyo}-{mes:02d} --tipo intermediate_dataset.")
                return 2
            pendientes = dias_que_faltan(almacen, anyo, mes, hoy)
            print(f"{anyo}-{mes:02d}: {len(escritos)} días escritos"
                  + (f", faltan {len(pendientes)} (la fuente aún no los tiene)"
                     if pendientes else ""))

    fechas = recorte.fechas_disponibles(almacen, "FWI")
    print(f"FWI en el recorte: {len(fechas)} días, del {fechas[0]} al {fechas[-1]}. "
          f"El recorte ocupa {recorte.tamanyo_total(almacen) / 1e6:.1f} MB.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Paso 5: Ejecutar los tests**

Run: `$PY -m pytest tests/test_recorte_fwi.py tests/test_ingesta_fwi_ewds.py tests/test_ingesta_fwi_proveer.py -q`
Expected: 21 passed (9 nuevos; los 12 de la ingesta del FWI siguen pasando).

- [ ] **Paso 6: Commit**

```bash
git add src/ingesta/fwi_ewds.py scripts/recorte_fwi.py tests/test_recorte_fwi.py
git commit -m "$(cat <<'EOF'
feat(scripts): el FWI de CEMS posterior al cubo, al recorte diario

Baja el FWI mes a mes con la cadena de la ingesta y escribe un item por dia.
Reanudable: un mes completo no se vuelve a pedir y de uno a medias solo se
escriben los dias nuevos; el crudo mensual se borra siempre. El tipo de
producto (consolidado o intermedio) pasa a ser un parametro.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```

- [ ] **Paso 7: [OPERATIVA — la ejecuta el controlador] Bajar el FWI**

Necesita: **red** y las credenciales de EWDS (`EWDS_API_URL` y `EWDS_API_KEY`, que están en el `.env` del árbol principal). **No** necesita el disco externo. Son ~23 peticiones al EWDS, una por mes, cada una de 0,2 MB; el EWDS encola, así que puede tardar de minutos a un par de horas. Escribe ~0,2 GB en `data/local/recorte/FWI/`. Se puede cortar y relanzar.

```bash
cd /Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire/.claude/worktrees/interfaz-prueba
/Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire/.venv/bin/python scripts/recorte_fwi.py
```

Expected: una línea por mes (`2025-01: 31 días escritos`, …) y al final `FWI en el recorte: N días, del 2024-12-31 al …`.

**Qué hay que medir y cómo se decide.** No se sabe hasta qué mes llega el producto consolidado. Si el guion se para con `AAAA-MM: el EWDS no lo ha servido (…)`:

1. Se apunta en el ledger el mes y el mensaje del EWDS.
2. Se repite desde ese mes con el producto intermedio: `… scripts/recorte_fwi.py --desde AAAA-MM --tipo intermediate_dataset`. Sus ítems llevan `fuente: "CEMS · intermedio"`, y la interfaz lo enseña.
3. Si el intermedio tampoco sirve ese mes, se deja ahí: la API usa el último FWI que tenga y dice de qué fecha es. No se sustituye por un FWI calculado (M7).

Después, una consulta en vivo tiene que traer el FWI con `"fuente": "CEMS"` y una fecha reciente:

```bash
curl -s -X POST http://127.0.0.1:8000/predict/ignition -H 'Content-Type: application/json' \
  -d "{\"lat\": 40.2534, \"lon\": -5.14, \"date\": \"$(date +%F)\"}" \
  | python3 -c "import json,sys; print([v for v in json.load(sys.stdin)['variables'] if v['clave']=='fwi'])"
```

---

## Task 24: CLMS — el token de descarga y la cadena por ítem

La parte CLMS de la ingesta (`src/ingesta/clms.py::proveer_mes`) partida por ítem: el mismo recorte a Iberia, el mismo remallado y la misma media diaria de LST, pero guardando cada ítem en cuanto está recortado, para que el relleno se pueda cortar en cualquier punto. No es una segunda cadena: las funciones que tocan el dato se importan de `clms.py` y de `rejilla.py`.

Y el token: el de cliente (`token_cdse`) vale para buscar en el catálogo, pero la descarga lo rechaza con `401 DAT-ZIP-609` (medido el 16-11-2026). Hace falta el de usuario.

**Files:**
- Modify: `src/ingesta/cdse.py`
- Create: `src/ingesta/recorte_clms.py`, `tests/test_recorte_clms.py`

**Interfaces:**
- Consumes: de `src.ingesta.clms`, `_recortar_a_iberia(ds)`, `_ejes(ds) -> (lat, lon)`, `_variable(ds, destino)` y las cuatro `COLECCION_*`; de `src.ingesta.rejilla`, `malla_latlon_destino`, `remallar_media`, `remallar_con_respaldo`; `recorte.escribir_item`, `recorte.fechas_disponibles`, `recorte.tamanyo_total` (Task 6). Un ítem del catálogo es `{"id": str, "fecha": date, "href": str, "bytes": int}`, como lo devuelve `cdse.buscar_items`.
- Produces:
  - en `src.ingesta.cdse`: `CLIENTE_PUBLICO = "cdse-public"`, `token_cdse_usuario(usuario=None, contrasenya=None) -> (token, segundos_de_vida)`; `RuntimeError` nombrando `CDSE_USERNAME` o `CDSE_PASSWORD` si falta.
  - en `src.ingesta.recorte_clms`: `Producto`, `PRODUCTOS` (`"SWI"`, `"NDVI"`, `"LAI"`, `"LST"`), `ORDEN = ("SWI", "NDVI", "LAI", "LST")`, `TOPE_BYTES = 2_000_000_000`, `ESPACIO_PARA_BAJAR_GB`, `class Rejilla(estaticas)`, `extraer`, `pendientes(producto, items, almacen) -> list`, `procesar_item(producto, item, rejilla, almacen, area_de_paso, descargar)`, `procesar_producto(producto, items, rejilla, almacen, area_de_paso, descargar, limite=None, tope_bytes=TOPE_BYTES, avisar=print) -> int`, `leer_parcial`, `acumular_hora`, `cerrar_dia`, `cerrar_dias_completos`, `proyeccion(almacen, fechas_esperadas: dict) -> int`.
  - `descargar` es cualquier función `(item, destino: Path) -> Path`.

- [ ] **Paso 1: Escribir los tests, `tests/test_recorte_clms.py`**

```python
"""El relleno y el proceso diario de CLMS, item a item, sin red.

Los dobles son los de tests/test_ingesta_clms_proveer.py: un buscador que
devuelve items inventados y un descargador que escribe un NetCDF plausible.
"""
import datetime

import numpy as np
import pytest
import xarray as xr

from src.ingesta import recorte
from src.ingesta import recorte_clms as C

LAT = np.array([43.75, 43.5, 43.25])
LON = np.array([-10.75, -10.5, -10.25])
D = datetime.date


@pytest.fixture
def rejilla():
    return C.Rejilla(xr.Dataset(coords={
        "y": np.array([2_492_195.9911, 2_491_195.9911]),
        "x": np.array([2_674_734.3466, 2_675_734.3466, 2_676_734.3466])}))


def _items(prefijo, fechas, por_dia=1):
    return [{"id": f"{prefijo}_{f:%Y%m%d}_{h:02d}", "fecha": f, "href": "https://x",
             "bytes": 10_000_000}
            for f in fechas for h in range(por_dia)]


def _descargador(registro, valores=None, falla_en=None):
    """Doble de `descargar_item`. `valores[id]` fija el valor del campo de ese item."""
    def descargar(item, destino):
        if falla_en is not None and len(registro) == falla_en:
            raise ConnectionError("el portatil se ha ido de la red")
        registro.append(item["id"])
        valor = (valores or {}).get(item["id"], 1.0)
        campo = np.full((1, len(LAT), len(LON)), valor)
        if "SWI" in item["id"]:
            variables = {f"SWI_{n:03d}": campo * n for n in (1, 20)}
        elif "NDVI" in item["id"]:
            variables = {"NDVI": campo * 0.5}
        elif "LAI" in item["id"]:
            variables = {"LAI": campo * 2.0}
        else:
            variables = {"LST": campo}
        destino.parent.mkdir(parents=True, exist_ok=True)
        xr.Dataset({k: (("time", "lat", "lon"), v) for k, v in variables.items()},
                   coords={"time": [0], "lat": LAT, "lon": LON}).to_netcdf(destino)
        return destino
    return descargar


def _procesar(tmp_path, rejilla, nombre, items, descargar, **kw):
    return C.procesar_producto(C.PRODUCTOS[nombre], items, rejilla, tmp_path / "recorte",
                               tmp_path / "paso", descargar, avisar=lambda _: None, **kw)


# --- Un item, un fichero por variable ---

def test_swi_001_y_swi_020_salen_de_la_misma_descarga(tmp_path, rejilla):
    bajados = []
    _procesar(tmp_path, rejilla, "SWI", _items("c_gls_SWI", [D(2025, 1, 1)]),
              _descargador(bajados))

    assert len(bajados) == 1
    for variable, esperado in (("SWI_001", 1.0), ("SWI_020", 20.0)):
        valores, fuente = recorte.leer_item(tmp_path / "recorte", variable, "2025-01-01")
        assert fuente == "CLMS"
        assert valores == pytest.approx(np.full((2, 3), esperado), abs=0.06)


def test_ndvi_se_guarda_por_decena_no_expandido_a_diario(tmp_path, rejilla):
    decenas = [D(2025, 1, 1), D(2025, 1, 11), D(2025, 1, 21)]
    _procesar(tmp_path, rejilla, "NDVI", _items("c_gls_NDVI300", decenas), _descargador([]))

    assert recorte.fechas_disponibles(tmp_path / "recorte", "NDVI") == decenas


# --- Reanudable por item ---

def test_un_item_que_ya_esta_no_se_vuelve_a_bajar(tmp_path, rejilla):
    items = _items("c_gls_SWI", [D(2025, 1, d) for d in (1, 2, 3)])
    bajados = []
    assert _procesar(tmp_path, rejilla, "SWI", items, _descargador(bajados)) == 3

    assert _procesar(tmp_path, rejilla, "SWI", items, _descargador(bajados)) == 0
    assert len(bajados) == 3


def test_tras_un_corte_solo_se_baja_lo_que_faltaba(tmp_path, rejilla):
    items = _items("c_gls_SWI", [D(2025, 1, d) for d in (1, 2, 3, 4)])
    bajados = []
    with pytest.raises(ConnectionError):
        _procesar(tmp_path, rejilla, "SWI", items, _descargador(bajados, falla_en=2))

    _procesar(tmp_path, rejilla, "SWI", items, _descargador(bajados))

    assert [b[-11:-3] for b in bajados] == ["20250101", "20250102", "20250103", "20250104"]


def test_el_proceso_diario_solo_baja_lo_nuevo(tmp_path, rejilla):
    """Es el relleno aplicado a lo que falte: mismo codigo, catalogo mas largo."""
    ayer = _items("c_gls_SWI", [D(2025, 1, 1), D(2025, 1, 2)])
    hoy = ayer + _items("c_gls_SWI", [D(2025, 1, 3)])
    bajados = []
    _procesar(tmp_path, rejilla, "SWI", ayer, _descargador(bajados))
    _procesar(tmp_path, rejilla, "SWI", hoy, _descargador(bajados))

    assert bajados[-1] == "c_gls_SWI_20250103_00" and len(bajados) == 3


# --- El crudo no se queda ---

def test_el_area_de_paso_queda_vacia_tambien_si_la_extraccion_falla(tmp_path, rejilla):
    def descarga_rota(item, destino):
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_bytes(b"esto no es un NetCDF")
        return destino

    with pytest.raises(Exception):
        _procesar(tmp_path, rejilla, "SWI", _items("c_gls_SWI", [D(2025, 1, 1)]), descarga_rota)

    assert list((tmp_path / "paso").iterdir()) == []
    assert recorte.fechas_disponibles(tmp_path / "recorte", "SWI_001") == []


def test_nunca_hay_mas_de_un_crudo_a_la_vez(tmp_path, rejilla):
    maximo = {"n": 0}
    base = _descargador([])

    def espia(item, destino):
        maximo["n"] = max(maximo["n"], len(list(destino.parent.glob("*.nc")))
                          if destino.parent.exists() else 0)
        return base(item, destino)

    _procesar(tmp_path, rejilla, "NDVI",
              _items("c_gls_NDVI300", [D(2025, 1, 1), D(2025, 1, 11)]), espia)

    assert maximo["n"] == 0, "al empezar a bajar uno, el anterior ya no esta"


# --- LST: horas que se acumulan ---

def _lst(dias, horas=3):
    return _items("c_gls_LST", dias, por_dia=horas)


def test_la_media_diaria_de_lst_es_la_de_sus_horas(tmp_path, rejilla):
    items = _lst([D(2025, 1, 1), D(2025, 1, 2)])
    valores = {"c_gls_LST_20250101_00": 290.0, "c_gls_LST_20250101_01": 300.0,
               "c_gls_LST_20250101_02": 310.0}
    _procesar(tmp_path, rejilla, "LST", items, _descargador([], valores))

    media, fuente = recorte.leer_item(tmp_path / "recorte", "LST", "2025-01-01")
    assert fuente == "CLMS"
    assert media == pytest.approx(np.full((2, 3), 300.0), abs=0.06)


def test_el_ultimo_dia_del_catalogo_no_se_cierra(tmp_path, rejilla):
    """La fuente puede seguir publicandole horas, y un dia cerrado no se reabre."""
    items = _lst([D(2025, 1, 1), D(2025, 1, 2)])
    _procesar(tmp_path, rejilla, "LST", items, _descargador([]))

    assert recorte.fechas_disponibles(tmp_path / "recorte", "LST") == [D(2025, 1, 1)]
    _, _, apuntadas = C.leer_parcial(tmp_path / "recorte", D(2025, 1, 2))
    assert len(apuntadas) == 3, "sus horas estan bajadas y apuntadas, esperando"


def test_una_hora_ya_bajada_no_se_repite_aunque_el_dia_no_haya_cerrado(tmp_path, rejilla):
    items = _lst([D(2025, 1, 1), D(2025, 1, 2)], horas=4)
    bajados = []
    with pytest.raises(ConnectionError):
        _procesar(tmp_path, rejilla, "LST", items, _descargador(bajados, falla_en=2))
    assert recorte.fechas_disponibles(tmp_path / "recorte", "LST") == []

    _procesar(tmp_path, rejilla, "LST", items, _descargador(bajados))

    assert len(bajados) == 8 and len(set(bajados)) == 8, "ocho horas, ninguna dos veces"
    assert recorte.fechas_disponibles(tmp_path / "recorte", "LST") == [D(2025, 1, 1)]


def test_cuando_llega_un_dia_nuevo_el_anterior_se_cierra_con_las_horas_nuevas(tmp_path, rejilla):
    primero = _lst([D(2025, 1, 1)], horas=2)
    _procesar(tmp_path, rejilla, "LST", primero, _descargador([]))
    assert recorte.fechas_disponibles(tmp_path / "recorte", "LST") == []

    despues = _lst([D(2025, 1, 1)], horas=3) + _lst([D(2025, 1, 2)], horas=1)
    bajados = []
    _procesar(tmp_path, rejilla, "LST", despues, _descargador(bajados))

    assert sorted(bajados) == ["c_gls_LST_20250101_02", "c_gls_LST_20250102_00"]
    assert recorte.fechas_disponibles(tmp_path / "recorte", "LST") == [D(2025, 1, 1)]
    assert not (tmp_path / "recorte" / "LST" / ".parcial" / "2025-01-01.npz").exists()


def test_una_celda_sin_ninguna_hora_valida_queda_en_nan(tmp_path, rejilla):
    campo = np.full((2, 3), 300.0)
    hueco = campo.copy()
    hueco[0, 0] = np.nan
    C.acumular_hora(tmp_path, D(2025, 1, 1), "a", hueco)
    C.acumular_hora(tmp_path, D(2025, 1, 1), "b", hueco)
    C.cerrar_dia(tmp_path, D(2025, 1, 1), rejilla)

    media, _ = recorte.leer_item(tmp_path, "LST", "2025-01-01")
    assert np.isnan(media[0, 0]) and media[1, 1] == pytest.approx(300.0, abs=0.06)


def test_un_parcial_ilegible_se_tira_y_el_dia_empieza_de_cero(tmp_path):
    ruta = tmp_path / "LST" / ".parcial" / "2025-01-01.npz"
    ruta.parent.mkdir(parents=True)
    ruta.write_bytes(b"medio fichero")

    assert C.leer_parcial(tmp_path, D(2025, 1, 1)) is None
    assert not ruta.exists()


# --- Tope y proyeccion ---

def test_al_llegar_al_tope_no_se_baja_nada_mas(tmp_path, rejilla):
    items = _items("c_gls_SWI", [D(2025, 1, d) for d in (1, 2, 3)])
    bajados, avisos = [], []
    C.procesar_producto(C.PRODUCTOS["SWI"], items, rejilla, tmp_path / "recorte",
                        tmp_path / "paso", _descargador(bajados), tope_bytes=1,
                        avisar=avisos.append)

    assert len(bajados) == 1, "el primero entra con el recorte vacio; el segundo ya no"
    assert "tope" in avisos[0]


def test_medir_baja_solo_los_primeros(tmp_path, rejilla):
    items = _items("c_gls_SWI", [D(2025, 1, d) for d in range(1, 10)])
    bajados = []
    assert _procesar(tmp_path, rejilla, "SWI", items, _descargador(bajados), limite=2) == 2
    assert len(bajados) == 2


def test_la_proyeccion_extrapola_el_tamanyo_medio_de_cada_variable(tmp_path, rejilla):
    _procesar(tmp_path, rejilla, "SWI", _items("c_gls_SWI", [D(2025, 1, 1), D(2025, 1, 2)]),
              _descargador([]))
    almacen = tmp_path / "recorte"
    medio = sum(f.stat().st_size for f in (almacen / "SWI_001").glob("*.nc")) / 2

    assert C.proyeccion(almacen, {"SWI_001": 640}) == int(640 * medio)
    assert C.proyeccion(almacen, {"LST": 640}) == 0, "sin ficheros de LST no hay con que proyectar"


def test_lst_va_el_ultimo():
    assert C.ORDEN[-1] == "LST"
    assert set(C.ORDEN) == set(C.PRODUCTOS)


# --- El token de descarga ---

def test_el_token_de_descarga_se_pide_con_usuario_y_el_cliente_publico(monkeypatch):
    import requests

    from src.ingesta.cdse import URL_TOKEN, token_cdse_usuario

    visto = {}

    class Respuesta:
        def raise_for_status(self):
            pass

        def json(self):
            return {"access_token": "abc", "expires_in": 600}

    def post(url, timeout=None, data=None):
        visto.update(url=url, data=data)
        return Respuesta()

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setenv("CDSE_USERNAME", "alguien@example.org")
    monkeypatch.setenv("CDSE_PASSWORD", "secreto")

    assert token_cdse_usuario() == ("abc", 600.0)
    assert visto["url"] == URL_TOKEN
    assert visto["data"] == {"grant_type": "password", "client_id": "cdse-public",
                             "username": "alguien@example.org", "password": "secreto"}


@pytest.mark.parametrize("falta", ["CDSE_USERNAME", "CDSE_PASSWORD"])
def test_sin_credenciales_de_usuario_se_dice_cual_falta(monkeypatch, falta):
    from src.ingesta.cdse import token_cdse_usuario

    monkeypatch.setenv("CDSE_USERNAME", "alguien@example.org")
    monkeypatch.setenv("CDSE_PASSWORD", "secreto")
    monkeypatch.delenv(falta)

    with pytest.raises(RuntimeError, match=falta):
        token_cdse_usuario()
```

- [ ] **Paso 2: Ejecutarlos y verificar que fallan**

Run: `$PY -m pytest tests/test_recorte_clms.py -q`
Expected: FAIL al importar — `ImportError: cannot import name 'recorte_clms' from 'src.ingesta'`.

- [ ] **Paso 3: Añadir el token de usuario a `src/ingesta/cdse.py`**

Justo antes de `def descargar_item(`:

```python
# El cliente publico de CDSE: el unico `client_id` con el que el servicio de
# descarga acepta un token pedido con usuario y contrasenya.
CLIENTE_PUBLICO = "cdse-public"


def token_cdse_usuario(usuario: str | None = None,
                       contrasenya: str | None = None) -> tuple[str, float]:
    """Token de USUARIO (`grant_type=password`). Es el que acepta la descarga.

    Medido el 16-11-2026: el token de cliente de `token_cdse` sigue valiendo
    para el STAC, pero el servicio de descarga lo rechaza con
    `401 DAT-ZIP-609 "Token audience not allowed"`. El de usuario, pedido con
    el cliente publico `cdse-public`, es la via que documenta la nota del
    25-09 (docs/superpowers/notas/2026-09-25-via-clms.md).

    Misma forma que `token_cdse` -- `(token, segundos_de_vida)` --, asi que
    `TokenCache(token_cdse_usuario)` funciona igual. Este token dura 10
    minutos y no 30: la cache lo renueva sola.
    """
    import requests

    usuario = usuario or os.environ.get("CDSE_USERNAME")
    contrasenya = contrasenya or os.environ.get("CDSE_PASSWORD")
    for nombre, valor in (("CDSE_USERNAME", usuario), ("CDSE_PASSWORD", contrasenya)):
        if not valor:
            raise RuntimeError(
                f"Falta {nombre}. La descarga de CLMS exige un token de usuario: "
                "pon CDSE_USERNAME y CDSE_PASSWORD (la cuenta de "
                "dataspace.copernicus.eu) en .env, que esta en .gitignore. El "
                "token de cliente (CDSE_CLIENT_ID) vale para buscar, no para bajar.")

    r = requests.post(URL_TOKEN, timeout=30, data={
        "grant_type": "password",
        "client_id": CLIENTE_PUBLICO,
        "username": usuario,
        "password": contrasenya})
    r.raise_for_status()
    j = r.json()
    return j["access_token"], float(j["expires_in"])
```

- [ ] **Paso 4: Crear `src/ingesta/recorte_clms.py`**

```python
"""Los productos de CLMS al recorte diario, item a item.

Es la parte CLMS de la ingesta 2025-2026 (`src/ingesta/clms.py::proveer_mes`)
partida por ITEM en vez de por mes: el mismo recorte a Iberia, el mismo
remallado (media para NDVI y LAI; interpolacion con respaldo para SWI y LST) y
la misma media diaria de LST. No hay una segunda cadena: las funciones que
tocan el dato se importan de `clms.py` y de `rejilla.py`.

Lo que cambia es donde acaba y cuando se puede cortar:

  - Cada item se guarda en cuanto esta recortado, y un item ya guardado no se
    vuelve a pedir. El relleno desde 2025-01-01 son ~500 GB de descarga y
    horas de portatil: tiene que poder cortarse en cualquier punto.
  - NDVI y LAI se guardan por DECENA, no expandidos a diario. La expansion
    (`decadal_a_diario`) la hace quien lo necesite, a partir de las decenas.
  - SWI y LST se guardan SIN `rellenar_temporal`. Ese relleno mira a los dos
    lados y solo se puede hacer con el mes cerrado; quien lea el recorte
    rellena como le toque (la API, solo hacia atras: `recorte.leer_con_relleno`).

PATRON OBLIGATORIO, fichero a fichero: descargar -> recortar -> guardar ->
BORRAR el crudo. Nunca dos crudos a la vez. Un NDVI global son 2,75 GiB y el
disco interno tiene entre 4 y 13 GB libres.
"""
from __future__ import annotations

import datetime
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.ingesta import recorte
from src.ingesta.clms import (COLECCION_LAI, COLECCION_LST_PRODUCCION,
                              COLECCION_NDVI, COLECCION_SWI, _ejes,
                              _recortar_a_iberia, _variable)

FUENTE = "CLMS"

# Tope del recorte en el disco interno (diseno del 20-11-2026).
TOPE_BYTES = 2_000_000_000

# GB libres que se exigen antes de bajar un crudo: lo que ocupa, mas margen.
ESPACIO_PARA_BAJAR_GB = {"NDVI": 4.0, "LAI": 4.0, "SWI": 0.5, "LST": 0.5}


@dataclass(frozen=True)
class Producto:
    nombre: str
    coleccion: str
    variables: tuple
    por_media: bool        # True: 300 m -> 1 km promediando. False: interpolacion.
    horario: bool = False  # True: 24 items por dia que se promedian (LST).


PRODUCTOS = {
    "SWI": Producto("SWI", COLECCION_SWI, ("SWI_001", "SWI_020"), por_media=False),
    "NDVI": Producto("NDVI", COLECCION_NDVI, ("NDVI",), por_media=True),
    "LAI": Producto("LAI", COLECCION_LAI, ("LAI",), por_media=True),
    "LST": Producto("LST", COLECCION_LST_PRODUCCION, ("LST",), por_media=False, horario=True),
}

# LST va el ultimo a proposito: son ~15.000 de los ~15.800 ficheros, y es lo
# primero que se cae si no hay tiempo o no cabe (orden del diseno).
ORDEN = ("SWI", "NDVI", "LAI", "LST")


class Rejilla:
    """La rejilla de destino, con su malla lat/lon calculada UNA vez (1,7 s en la real)."""

    def __init__(self, estaticas):
        from src.ingesta.rejilla import malla_latlon_destino

        self.estaticas = estaticas
        self.y = np.asarray(estaticas.y.values, dtype=np.float64)
        self.x = np.asarray(estaticas.x.values, dtype=np.float64)
        self.lat, self.lon = malla_latlon_destino(estaticas)


def extraer(producto: Producto, ruta_crudo, rejilla: Rejilla) -> dict:
    """`{variable: campo (y, x)}` de un crudo global, ya en la rejilla del cubo."""
    import xarray as xr

    from src.ingesta.rejilla import remallar_con_respaldo, remallar_media

    with xr.open_dataset(ruta_crudo) as ds:
        ds = _recortar_a_iberia(ds)       # ANTES de pedir valores: 42 GiB si no
        lat_o, lon_o = _ejes(ds)
        campos = {}
        for variable in producto.variables:
            valores = _variable(ds, variable).values
            if producto.por_media:
                campos[variable] = remallar_media(valores, lat_o, lon_o, rejilla.estaticas)
            else:
                campos[variable] = remallar_con_respaldo(
                    valores, lat_o, lon_o, rejilla.lat, rejilla.lon, variable)
        return campos


# --- LST: 24 items por dia, un fichero por dia -----------------------------

def _ruta_parcial(almacen, fecha) -> Path:
    return Path(almacen) / "LST" / ".parcial" / f"{fecha.isoformat()}.npz"


def leer_parcial(almacen, fecha):
    """`(suma, cuenta, ids)` de las horas ya acumuladas de un dia, o None."""
    ruta = _ruta_parcial(almacen, fecha)
    if not ruta.exists():
        return None
    try:
        with np.load(ruta, allow_pickle=False) as z:
            return z["suma"], z["cuenta"], [str(i) for i in z["ids"]]
    except Exception:   # noqa: BLE001 -- un parcial ilegible se tira y el dia empieza de cero
        ruta.unlink(missing_ok=True)
        return None


def acumular_hora(almacen, fecha, item_id: str, campo) -> None:
    """Suma una hora al parcial del dia y lo guarda. Atomico, como todo aqui.

    El parcial es lo que hace el LST reanudable por item: cada hora bajada
    queda apuntada con su id, y una hora apuntada no se vuelve a pedir aunque
    el dia no haya terminado.
    """
    campo = np.asarray(campo, dtype=np.float64)
    previo = leer_parcial(almacen, fecha)
    if previo is None:
        suma = np.zeros(campo.shape, dtype=np.float64)
        cuenta = np.zeros(campo.shape, dtype=np.uint8)
        ids = []
    else:
        suma, cuenta, ids = previo
    valido = np.isfinite(campo)
    suma = suma + np.where(valido, campo, 0.0)
    cuenta = cuenta + valido.astype(np.uint8)

    ruta = _ruta_parcial(almacen, fecha)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    temporal = ruta.with_name(f"{ruta.stem}.tmp-{os.getpid()}.npz")
    try:
        np.savez(temporal, suma=suma, cuenta=cuenta, ids=np.array(ids + [item_id]))
        temporal.replace(ruta)
    except BaseException:
        temporal.unlink(missing_ok=True)
        raise


def cerrar_dia(almacen, fecha, rejilla: Rejilla) -> Path:
    """Escribe la media diaria de LST a partir del parcial y borra el parcial.

    Media de las horas que hay, celda a celda, sin minimo de horas: es lo
    que hace `proveer_mes` (`np.nanmean` de los items del dia). Una celda sin
    ninguna hora valida queda en NaN.
    """
    suma, cuenta, _ = leer_parcial(almacen, fecha)
    media = np.where(cuenta > 0, suma / np.maximum(cuenta, 1), np.nan)
    ruta = recorte.escribir_item(almacen, "LST", fecha, media, rejilla.y, rejilla.x, FUENTE)
    _ruta_parcial(almacen, fecha).unlink(missing_ok=True)
    return ruta


# --- Que falta y como se procesa -------------------------------------------

def pendientes(producto: Producto, items: list, almacen) -> list:
    """Los items del catalogo que todavia no estan en el recorte, por fecha."""
    if not producto.horario:
        ya = set.intersection(*(set(recorte.fechas_disponibles(almacen, v))
                                for v in producto.variables))
        return sorted((i for i in items if i["fecha"] not in ya),
                      key=lambda i: (i["fecha"], i["id"]))

    cerrados = set(recorte.fechas_disponibles(almacen, "LST"))
    salida = []
    for fecha in sorted({i["fecha"] for i in items} - cerrados):
        parcial = leer_parcial(almacen, fecha)
        apuntados = set(parcial[2]) if parcial else set()
        salida += sorted((i for i in items
                          if i["fecha"] == fecha and i["id"] not in apuntados),
                         key=lambda i: i["id"])
    return salida


def procesar_item(producto: Producto, item: dict, rejilla: Rejilla, almacen,
                  area_de_paso, descargar) -> None:
    """Baja un item, lo recorta, lo guarda y BORRA el crudo, pase lo que pase."""
    area_de_paso = Path(area_de_paso)
    area_de_paso.mkdir(parents=True, exist_ok=True)
    ruta = area_de_paso / f"{item['id']}.nc"
    try:
        campos = extraer(producto, descargar(item, ruta), rejilla)
    finally:
        for sobra in (ruta, ruta.with_suffix(ruta.suffix + ".tmp")):
            sobra.unlink(missing_ok=True)

    if producto.horario:
        acumular_hora(almacen, item["fecha"], item["id"], campos["LST"])
    else:
        for variable, campo in campos.items():
            recorte.escribir_item(almacen, variable, item["fecha"], campo,
                                  rejilla.y, rejilla.x, FUENTE)


def cerrar_dias_completos(items: list, almacen, rejilla: Rejilla) -> list:
    """Cierra los dias de LST que ya tienen todas sus horas del catalogo.

    El ultimo dia del catalogo NO se cierra aunque no le falte nada: la fuente
    puede seguir publicandole horas, y un dia cerrado ya no se reabre.
    """
    fechas = sorted({i["fecha"] for i in items})
    cerrados = []
    for fecha in fechas[:-1]:
        parcial = leer_parcial(almacen, fecha)
        if parcial is None:
            continue
        del_dia = {i["id"] for i in items if i["fecha"] == fecha}
        if del_dia <= set(parcial[2]):
            cerrar_dia(almacen, fecha, rejilla)
            cerrados.append(fecha)
    return cerrados


def procesar_producto(producto: Producto, items: list, rejilla: Rejilla, almacen,
                      area_de_paso, descargar, limite: int | None = None,
                      tope_bytes: int = TOPE_BYTES, avisar=print) -> int:
    """Procesa los items pendientes del producto. Devuelve cuantos ha bajado.

    Se para ANTES de bajar si el recorte ya ha llegado al tope: lo que hay se
    queda y la API sigue sirviendo el ultimo dato que tenga de cada variable.
    """
    hechos = 0
    for item in pendientes(producto, items, almacen):
        if limite is not None and hechos >= limite:
            break
        ocupado = recorte.tamanyo_total(almacen)
        if ocupado >= tope_bytes:
            avisar(f"{producto.nombre}: el recorte ocupa {ocupado / 1e9:.2f} GB y el tope "
                   f"son {tope_bytes / 1e9:.2f}. No se baja nada más.")
            break
        procesar_item(producto, item, rejilla, almacen, area_de_paso, descargar)
        hechos += 1
    if producto.horario:
        cerrar_dias_completos(items, almacen, rejilla)
    return hechos


def proyeccion(almacen, fechas_esperadas: dict) -> int:
    """Bytes que ocuparia el recorte entero, extrapolando de lo ya guardado.

    `fechas_esperadas[variable]` es cuantos ficheros tendra la variable al
    acabar. Cada una se proyecta con el tamanyo medio de los suyos que ya
    existen; las que aun no tienen ninguno no suman, y por eso la proyeccion
    solo vale cuando hay al menos un fichero de cada una.
    """
    total = 0
    for variable, esperadas in fechas_esperadas.items():
        ficheros = list((Path(almacen) / variable).glob("*.nc"))
        if ficheros:
            total += int(esperadas * sum(f.stat().st_size for f in ficheros) / len(ficheros))
    return total
```

- [ ] **Paso 5: Ejecutar los tests**

Run: `$PY -m pytest tests/test_recorte_clms.py -q`
Expected: 20 passed.

Run: `$PY -m pytest tests/test_ingesta_cdse.py tests/test_ingesta_clms.py tests/test_ingesta_clms_proveer.py -q`
Expected: PASS, los mismos que antes: a `clms.py` no se le ha tocado nada y a `cdse.py` solo se le ha añadido una función.

- [ ] **Paso 6: Commit**

```bash
git add src/ingesta/cdse.py src/ingesta/recorte_clms.py tests/test_recorte_clms.py
git commit -m "$(cat <<'EOF'
feat(ingesta): CLMS al recorte diario, item a item

La cadena de proveer_mes partida por item: cada fichero se recorta, se pasa a
la rejilla, se guarda y se borra, y uno ya guardado no se vuelve a pedir. LST
acumula sus horas en un parcial que apunta cada id, asi que tambien se reanuda
por hora. Se para al llegar al tope de 2 GB.

Y token_cdse_usuario: la descarga rechaza el token de cliente (401
DAT-ZIP-609) y exige uno de usuario.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```

---

## Task 25: CLMS — el guion del relleno y del proceso diario

Un solo guion para las dos cosas: el relleno desde el 2025-01-01 y, con `--diario`, lo publicado después de lo que ya hay. **No se puede ejecutar todavía:** faltan `CDSE_USERNAME` y `CDSE_PASSWORD` en `.env`, que solo puede poner el usuario. La tarea deja el guion listo y probado; `--listar` sí funciona hoy.

**Files:**
- Create: `scripts/recorte_clms.py`
- Modify: `tests/test_recorte_clms.py`

**Interfaces:**
- Consumes: todo lo de `src.ingesta.recorte_clms` y `token_cdse_usuario` (Task 24); `TokenCache`, `buscar_items(coleccion, inicio: date, fin: date) -> list[dict]`, `descargar_item(item, destino, cache)` de `src.ingesta.cdse` (ya existen; `buscar_items` pide objetos `date`, no texto); `require_free_space(gb, path)` de `src.paths`.
- Produces, en `scripts.recorte_clms`: `PRIMER_DIA = date(2025, 1, 1)`, `inicio_de(producto, almacen, desde: date, diario: bool) -> date`, `limite_de(producto, medir: int | None) -> int | None`, y la línea de órdenes (`--desde`, `--productos`, `--diario`, `--listar`, `--medir N`). Códigos de salida: 0 bien, 1 faltan credenciales, 3 la proyección no cabe en el tope.

- [ ] **Paso 1: Añadir los tests del guion a `tests/test_recorte_clms.py`**

Justo antes de la sección `# --- El token de descarga ---`:

```python
# --- El guion ---

def test_el_proceso_diario_pregunta_desde_lo_ultimo_que_tiene(tmp_path, rejilla):
    from scripts import recorte_clms as G

    desde = D(2025, 1, 1)
    assert G.inicio_de(C.PRODUCTOS["SWI"], tmp_path / "recorte", desde, diario=True) == desde

    _procesar(tmp_path, rejilla, "SWI", _items("c_gls_SWI", [D(2025, 3, 4), D(2025, 3, 5)]),
              _descargador([]))
    assert G.inicio_de(C.PRODUCTOS["SWI"], tmp_path / "recorte", desde, diario=True) == D(2025, 3, 5)
    assert G.inicio_de(C.PRODUCTOS["SWI"], tmp_path / "recorte", desde, diario=False) == desde


def test_la_copia_del_cubo_no_cuenta_como_ultimo_dato_del_proceso_diario(tmp_path, rejilla):
    """El respaldo del 2024-12-31 esta en el mismo almacen, pero es anterior a
    `desde`: el diario tiene que empezar en 2025-01-01, no saltarse el anyo."""
    from scripts import recorte_clms as G

    recorte.escribir_item(tmp_path, "SWI_001", "2024-12-31", np.zeros((2, 3)),
                          rejilla.y, rejilla.x, recorte.FUENTE_CUBO)
    assert G.inicio_de(C.PRODUCTOS["SWI"], tmp_path, D(2025, 1, 1), diario=True) == D(2025, 1, 1)


def test_medir_baja_dias_enteros_de_lst():
    """Tres HORAS de LST no cierran ningun dia, y sin fichero no hay tamanyo
    que proyectar: la medida diria que LST no ocupa nada."""
    from scripts import recorte_clms as G

    assert G.limite_de(C.PRODUCTOS["LST"], 3) == 72
    assert G.limite_de(C.PRODUCTOS["SWI"], 3) == 3
    assert G.limite_de(C.PRODUCTOS["LST"], None) is None
```

- [ ] **Paso 2: Ejecutarlos y verificar que fallan**

Run: `$PY -m pytest tests/test_recorte_clms.py -q`
Expected: 20 passed, 3 failed — `ImportError: cannot import name 'recorte_clms' from 'scripts'`.

- [ ] **Paso 3: Crear `scripts/recorte_clms.py`**

```python
#!/usr/bin/env python3
"""El relleno y el proceso diario de CLMS: NDVI, LAI, SWI y LST al recorte.

Baja de CDSE lo que el recorte diario todavia no tiene, item a item, lo
recorta a Iberia, lo pasa a la rejilla del cubo y borra el crudo. Es UN guion
para las dos cosas que pide el diseno:

  - El RELLENO: todo lo publicado desde el 2025-01-01. ~64 ficheros de NDVI y
    otros tantos de LAI (2,3-2,9 GB cada uno), ~640 de SWI (11 MB) y ~15.000
    de LST horario (10 MB). Unos 500 GB de descarga, de uno en uno.
  - El PROCESO DIARIO: lo mismo con `--diario`, que solo mira lo publicado
    despues de lo que ya hay. Se lanza a mano o con un cron del sistema.

Se puede cortar en cualquier momento y volver a lanzar: un item ya guardado no
se vuelve a pedir (el LST apunta cada hora en un parcial).

NECESITA `CDSE_USERNAME` y `CDSE_PASSWORD` en .env. El token de cliente
(`CDSE_CLIENT_ID`) vale para buscar en el catalogo pero la descarga lo rechaza
(401 DAT-ZIP-609, medido el 16-11-2026). Sin ellas, `--listar` funciona y dice
cuanto hay pendiente.

No toca el disco externo: la red, `data/datacube_static.nc` y `local_dir()`.

ORDEN Y TOPE. Se procesa SWI, NDVI, LAI y por ultimo LST, que es el 95 % de
los ficheros y lo primero que se cae si no da tiempo. El recorte tiene un tope
de 2 GB en el disco interno: el guion se para al alcanzarlo, y `--medir N`
baja N items de cada producto (N dias en LST) y proyecta el tamanyo final
ANTES de lanzar el relleno entero.

Uso:
    python scripts/recorte_clms.py --listar
    python scripts/recorte_clms.py --medir 3
    python scripts/recorte_clms.py --productos SWI NDVI LAI
    python scripts/recorte_clms.py
    python scripts/recorte_clms.py --diario
"""
import argparse
import datetime
import sys
from pathlib import Path

import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ingesta import recorte
from src.ingesta import recorte_clms as C
from src.paths import local_dir, require_free_space

RUTA_ESTATICAS = Path(__file__).resolve().parents[1] / "data" / "datacube_static.nc"
PRIMER_DIA = datetime.date(2025, 1, 1)     # el cubo acaba el 2024-12-31


def inicio_de(producto: C.Producto, almacen, desde: datetime.date, diario: bool) -> datetime.date:
    """Desde que dia se le pregunta al catalogo por este producto.

    En el relleno, desde `desde`. En el proceso diario, desde el ultimo dia
    que ya se tiene: el catalogo de LST son 24 items por dia, y volver a
    listar 15.000 cada manyana para bajar 24 es gastar peticiones.
    """
    if not diario:
        return desde
    fechas = recorte.fechas_disponibles(almacen, producto.variables[0])
    posteriores = [f for f in fechas if f >= desde]
    return posteriores[-1] if posteriores else desde


def limite_de(producto: C.Producto, medir: int | None) -> int | None:
    """Cuantos items baja `--medir N` de este producto.

    N items, salvo en LST: ahi son N DIAS (24 items cada uno), porque un dia
    de LST no se convierte en fichero hasta que tiene todas sus horas, y sin
    ficheros no hay tamanyo que proyectar.
    """
    if medir is None:
        return None
    return medir * 24 if producto.horario else medir


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--desde", type=datetime.date.fromisoformat, default=PRIMER_DIA,
                    metavar="AAAA-MM-DD")
    ap.add_argument("--productos", nargs="+", choices=C.ORDEN, default=list(C.ORDEN))
    ap.add_argument("--diario", action="store_true",
                    help="solo lo publicado después de lo que ya hay")
    ap.add_argument("--listar", action="store_true",
                    help="cuenta lo pendiente y sale; no descarga nada")
    ap.add_argument("--medir", type=int, metavar="N",
                    help="baja N ítems de cada producto (N días en LST), proyecta y sale")
    args = ap.parse_args()

    from src.ingesta.cdse import TokenCache, buscar_items, descargar_item, token_cdse_usuario

    hoy = datetime.date.today()
    almacen = recorte.directorio_por_defecto()
    paso = local_dir() / "crudos_clms"

    catalogo = {}
    for nombre in (n for n in C.ORDEN if n in args.productos):
        producto = C.PRODUCTOS[nombre]
        desde = inicio_de(producto, almacen, args.desde, args.diario)
        catalogo[nombre] = buscar_items(producto.coleccion, desde, hoy)
        faltan = C.pendientes(producto, catalogo[nombre], almacen)
        megas = sum((i.get("bytes") or 0) for i in faltan) / 1e6
        ultimo = max((i["fecha"] for i in catalogo[nombre]), default=None)
        print(f"{nombre}: {len(catalogo[nombre])} ítems desde {desde} (último: {ultimo}), "
              f"{len(faltan)} pendientes, {megas:,.0f} MB por bajar")
    if args.listar:
        return 0

    cache = TokenCache(token_cdse_usuario)
    try:
        cache.vigente()
    except RuntimeError as exc:
        print(exc)
        return 1

    with xr.open_dataset(RUTA_ESTATICAS) as estaticas:
        rejilla = C.Rejilla(estaticas)
        for nombre, items in catalogo.items():
            producto = C.PRODUCTOS[nombre]

            def descargar(item, destino, _nombre=nombre):
                require_free_space(C.ESPACIO_PARA_BAJAR_GB[_nombre], local_dir())
                return descargar_item(item, destino, cache)

            hechos = C.procesar_producto(producto, items, rejilla, almacen, paso,
                                         descargar, limite=limite_de(producto, args.medir))
            print(f"{nombre}: {hechos} ítems bajados")

    esperadas = {variable: len({i["fecha"] for i in items})
                 for nombre, items in catalogo.items()
                 for variable in C.PRODUCTOS[nombre].variables}
    ocupado = recorte.tamanyo_total(almacen)
    previsto = C.proyeccion(almacen, esperadas)
    sin_medir = [v for v in esperadas if not recorte.fechas_disponibles(almacen, v)]
    if sin_medir:
        print(f"OJO: aún no hay ningún fichero de {', '.join(sin_medir)}; "
              "la proyección no los cuenta y se queda corta.")
    print(f"El recorte ocupa {ocupado / 1e9:.2f} GB. Proyección con todo lo listado: "
          f"{previsto / 1e9:.2f} GB (tope: {C.TOPE_BYTES / 1e9:.1f} GB).")
    if previsto > C.TOPE_BYTES:
        print("NO CABE. Quita LST (--productos SWI NDVI LAI): la API usará su último "
              "dato publicado y lo dirá en la procedencia.")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Paso 4: Ejecutar los tests**

Run: `$PY -m pytest tests/test_recorte_clms.py -q`
Expected: 23 passed.

- [ ] **Paso 5: Commit**

```bash
git add scripts/recorte_clms.py tests/test_recorte_clms.py
git commit -m "$(cat <<'EOF'
feat(scripts): el relleno y el proceso diario de CLMS

Un guion para las dos cosas: todo lo publicado desde el 2025-01-01, o con
--diario solo lo posterior a lo que ya hay. Procesa SWI, NDVI, LAI y por
ultimo LST; --medir N baja N items de cada producto (N dias en LST) y
proyecta el tamaño final antes de lanzar el relleno entero. Necesita CDSE_USERNAME y
CDSE_PASSWORD; --listar funciona sin ellas.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```

- [ ] **Paso 6: [OPERATIVA — la ejecuta el controlador] Ver cuánto hay pendiente**

Necesita **red**. No necesita credenciales de descarga ni el disco externo: solo pregunta al catálogo STAC. Son unas 170 peticiones (el catálogo de LST va de 100 en 100).

```bash
cd /Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire/.claude/worktrees/interfaz-prueba
/Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire/.venv/bin/python scripts/recorte_clms.py --listar
```

Expected: cuatro líneas, una por producto, con los ítems del catálogo, el último publicado y lo pendiente. Lo esperable, si el catálogo sigue parado como el 16-11: SWI ~620 ítems (último 2026-09-16), NDVI y LAI ~61 (2026-09-01), LST ~15.000 (2026-09-21), y del orden de 500.000 MB por bajar. Se apunta en el ledger.

- [ ] **Paso 7: [OPERATIVA — BLOQUEADA hasta que el usuario ponga las credenciales] El relleno**

Necesita: `CDSE_USERNAME` y `CDSE_PASSWORD` en el `.env` del árbol principal (acción del usuario: ruling R4 del ledger), **red** durante horas, y **5 GB libres en el disco interno** (un crudo de NDVI son 2,9 GB y el guion exige 4 antes de bajarlo). No toca el disco externo.

Primero se mide, que son minutos:

```bash
/Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire/.venv/bin/python scripts/recorte_clms.py --medir 3
```

Baja 3 ítems de SWI, de NDVI y de LAI y 3 días de LST (unos 18 GB de tráfico, casi todo por los seis de NDVI y LAI) y acaba con `Proyección con todo lo listado: X GB (tope: 2.0 GB)`.

**Criterio.**
- Proyección ≤ 2 GB → se lanza entero: `… scripts/recorte_clms.py`. Se puede cortar y relanzar las veces que haga falta.
- Proyección > 2 GB (el guion sale con código 3) → se lanza sin LST: `… scripts/recorte_clms.py --productos SWI NDVI LAI`. LST se queda en el último día del cubo y la interfaz lo dice. Es lo que el diseño manda caer primero.
- Si la fecha de congelación (29-11) llega con el relleno a medias, se deja como esté: cada variable sirve su último dato y dice de qué fecha es.

Después, cada mañana (a mano o con un cron del sistema): `… scripts/recorte_clms.py --diario`.

---

## Fase E — Cierre

## Task 26: Cierre de la web — dependencias muertas, README y verificación

**Files:**
- Modify: `src/web/package.json`, `src/web/package-lock.json`, `src/web/README.md`

- [ ] **Paso 1: Comprobar que no queda ningún consumidor**

Run: `grep -rn "lucide-react\|from \"axios\"\|from 'axios'" src/web/app src/web/components src/web/lib`
Expected: sin resultados. `Sidebar.tsx` era el único consumidor de `lucide-react` y la `page.tsx` vieja el único de `axios`; los dos se fueron en la Task 13.

- [ ] **Paso 2: Retirarlas**

```bash
cd src/web && npm uninstall lucide-react axios
```

Es una desinstalación, no una instalación: no añade nada. Solo cambian `package.json` y `package-lock.json`.

- [ ] **Paso 3: Reescribir `src/web/README.md`**

Sustituir el fichero entero (hoy es la plantilla de create-next-app) por lo que sigue. Los títulos van subrayados (`===` y `---`) en vez de con almohadillas: es Markdown igual de válido, y se deja así.

```markdown
La web de IberFire
==================

Una herramienta para probar el modelo de ignición: se pincha una celda de
España, se elige un día, y se lee la probabilidad que da el modelo y con qué
datos la ha calculado.

No es un panel de vigilancia. No hay alertas, ni estaciones, ni pronóstico a
siete días, porque no hay datos para nada de eso. Y solo ignición: el modelo
de propagación no se sirve.

Arrancar
--------

    # API, desde la raíz del repo
    IGNITION_MODEL_PATH=<ruta a ignition_convlstm_v2.pth> \
      uvicorn src.api.main:app --host 127.0.0.1 --port 8000

    # Web
    cd src/web && npm install && npm run dev      # http://localhost:3000

`NEXT_PUBLIC_API_BASE` cambia la dirección de la API (por defecto
`http://127.0.0.1:8000`). `IGNITION_MODEL_PATH` solo hace falta si el
checkpoint no está en `models/`.

Una consulta se puede traer escrita en la dirección:
`/?lat=40.2534&lon=-5.14&fecha=2024-08-15`.

Qué día es «la fecha»
---------------------

El día PARA EL QUE se predice. El modelo usa los tres días anteriores, así que
la ventana de datos acaba la víspera, y el collar lo dice («ventana hasta
el…»). Se puede elegir desde el 02/01/2008 hasta mañana.

De dónde salen los datos
------------------------

- **Hasta el 01/01/2025** («datos del cubo»): del datacubo IberFire, que está
  en el disco externo. Sin el disco, la API lo dice.
- **Después** («datos en vivo»): no hace falta el disco. Las estáticas salen
  de `data/datacube_static.nc`, la meteorología de Open-Meteo, y el satélite y
  el FWI del recorte diario de `data/local/recorte/`. De cada variable se usa
  el último dato publicado en o antes del día, y la hoja dice de qué fecha es.

Para que la ruta en vivo funcione hay que haber hecho una vez, con el disco
conectado, `python scripts/copia_local_api.py`. El recorte se llena con
`scripts/recorte_fwi.py` (FWI de CEMS) y `scripts/recorte_clms.py` (NDVI, LAI,
SWI y LST; necesita `CDSE_USERNAME` y `CDSE_PASSWORD` en `.env`). Sin ellos,
la web funciona igual y enseña datos del 31/12/2024, resaltados.

Capas del mapa
--------------

Todas son contexto: ninguna entra en la predicción, y todas se dibujan sin
color, porque el color es de la salida del modelo.

- **incendios registrados 2023-2024**: perímetros de EFFIS del periodo de
  test. Al pinchar uno se consulta el modelo en su celda y en su fecha de
  inicio. Se generan con `scripts/exportar_incendios_registrados.py`.
- **anomalías térmicas 24 h**: detecciones de NASA FIRMS filtradas. No se
  llaman «incendios activos»: el filtro de fuego de vegetación no existe en
  los productos en tiempo casi real.
- **rejilla**: la malla EPSG:3035 del datacubo, girada como cae sobre la
  Península.

Pruebas
-------

    npm test              # Vitest, una pasada
    npx tsc --noEmit

Se prueba lo que tiene lógica y puede mentir: que una respuesta de error nunca
se convierta en una cifra, que la escala use los cortes de la respuesta, la
celda LAEA, y cómo se escribe la procedencia. Lo puramente presentacional no
lleva test.

Dónde está cada cosa
--------------------

    lib/api.ts          el borde con la API y el contrato de la respuesta
    lib/riesgo.ts       las bandas de la escala; sin números propios
    lib/procedencia.ts  cómo se escribe de dónde sale un dato y cuándo se resalta
    lib/laea.ts         la rejilla EPSG:3035 y la celda que evalúa el modelo
    lib/incendios.ts    los incendios registrados
    components/         Tablero (el estado), el collar y las capas del mapa

Cuatro cosas que no se pueden tocar sin entenderlas
---------------------------------------------------

**El origen de la rejilla no cae en kilómetros redondos.** `ORIGEN_X` y
`ORIGEN_Y` en `lib/laea.ts` son el borde oeste y el borde norte de la celda
(0,0) de `IberFire.nc`, con sus decimales. Redondearlos desplaza la malla
734 m en x y 196 m en y: saldría recta, bonita y falsa.

**La API devuelve los errores con HTTP 200.** `{"error": "..."}` llega con
código 200, así que `fetch` no lanza. Todo pasa por `lib/api.ts`, que lo
comprueba.

**Los cortes de la escala no viven aquí.** Los manda la API, que los saca del
checkpoint. Si alguien vuelve a escribir un 0,5 en `lib/riesgo.ts`, la cifra y
el color pueden contar cosas distintas sin que nada falle (hay un test que lo
vigila).

**La interfaz se monta solo en el navegador.** `app/page.tsx` carga `Tablero`
con `ssr: false` porque la fecha inicial es la de hoy y porque Leaflet toca
`window` al importarse.
```

- [ ] **Paso 4: Verificación completa**

Ejecutar las cuatro y **pegar la salida** en el informe de la tarea, sin resumirla:

```bash
cd src/web && npm test
cd src/web && npx tsc --noEmit
cd src/web && npm run build
cd ../.. && $PY -m pytest -q -m "not datacube" 2>&1 | tail -6
```

Expected: Vitest verde; `tsc` sin errores; `next build` correcto; y pytest con exactamente los **2 fallos previos** de `tests/test_contrato_tta.py` y ninguno más. `-m "not datacube"` es obligatorio: sin él, los tests del cubo real leerían el disco externo.

- [ ] **Paso 5: Repasar el resultado contra el diseño**

Con la API y la web levantadas, una por una:

- [ ] la fecha por defecto es hoy, y el primer click da un resultado sin el disco externo
- [ ] el rótulo dice para qué día es la probabilidad, y que la ventana acaba la víspera
- [ ] una fecha de 2024 dice «datos del cubo»; una de hoy, «datos en vivo»
- [ ] pasado mañana no se puede elegir, y por la dirección (`?fecha=`) da un **aviso**, nunca una cifra
- [ ] un click en el mar o en Portugal da un aviso
- [ ] con la API apagada sale un aviso, no una probabilidad
- [ ] la escala tiene las bandas desiguales y los tres cortes escritos; el nivel coincide con la banda encendida
- [ ] cada lectura lleva su fuente y su fecha; las viejas, resaltadas y sin color
- [ ] no hay botón de avance en ninguna parte
- [ ] los incendios registrados y los focos son de hueso, nunca rojos
- [ ] al pinchar un incendio cambia la fecha del selector y se consulta su celda
- [ ] no hay sombras, tarjetas, emoji ni degradados; los números llevan coma decimal y punto de millares

Lo que dependa de una capa que se haya caído (Tasks 17-21) se tacha diciendo cuál.

- [ ] **Paso 6: Commit**

```bash
git add src/web/package.json src/web/package-lock.json src/web/README.md
git commit -m "$(cat <<'EOF'
chore(web): retirar lucide-react y axios, y documentar la web nueva

Sus unicos consumidores eran Sidebar y la pagina vieja. El README explica que
dia es la fecha, de donde salen los datos en cada ruta y las cuatro cosas que
no se pueden tocar sin entenderlas.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```

---

## Task 27: El texto para la memoria y el registro

Las diferencias de la ruta en vivo se declaran en `desarrollo.tex`. Ese fichero lo lleva otra sesión (una sesión por `.tex`), así que aquí **no se toca ningún `.tex`**: el texto se deja en un `.md` para pasárselo.

**Files:**
- Create: `docs/memoria_ruta_en_vivo.md`
- Modify: `docs/plan_entrega_20_diciembre.md` (solo añadir al final del Registro)

- [ ] **Paso 1: Ver qué hay en el recorte**

Lee solo el disco interno:

```bash
$PY -c "
from src.ingesta import recorte as R
raiz = R.directorio_por_defecto()
for v in R.VARIABLES:
    f = R.fechas_disponibles(raiz, v)
    print(f'{v:8s} {len(f):5d} ficheros', f'{f[0]} .. {f[-1]}' if f else '(ninguno)')
print(f'{R.tamanyo_total(raiz) / 1e6:.0f} MB')
"
```

La salida va tal cual a la tabla del Paso 2. Si una variable solo tiene un fichero, del 2024-12-31, es que su relleno no se ha hecho: se escribe así.

- [ ] **Paso 2: Crear `docs/memoria_ruta_en_vivo.md`**

Con este contenido, sustituyendo el bloque de «Estado de los datos» por la salida del Paso 1 (el resto, literal; los títulos van subrayados en vez de con almohadillas, y se deja así):

````markdown
La interfaz de prueba y su ruta en vivo: texto para `desarrollo.tex`
====================================================================

Para la sesión que lleva `desarrollo.tex` (PENDIENTE de la línea ~841, tarea D2
del plan de entrega). Aquí está lo que hay que declarar y un borrador. Las
capturas están en `reports/figures/web/` (sin versionar: `*.png` está en
`.gitignore`).

Estado de los datos el día de las capturas
------------------------------------------

```
(salida del Paso 1 de la Task 27)
```

Qué hay que declarar
--------------------

La interfaz consulta el modelo de ignición por dos rutas. La del datacubo
(ventanas que acaban el 31-12-2024 o antes) usa exactamente los datos con los
que se entrenó y evaluó, salvo la meteorología, que ya antes venía de
Open-Meteo. La ruta en vivo (ventanas posteriores) no es el mismo experimento:
estas son sus diferencias, y ninguna cifra de la memoria sale de ella.

| Entrada | En el datacubo | En la ruta en vivo |
|---|---|---|
| Estáticas (14) | CLC 2018, población 2020, relieve, distancias | las mismas: `data/datacube_static.nc` es una copia comprobada de las del cubo |
| Meteorología (13 canales) | ERA5-Land en el entrenamiento; la API ya la pedía a Open-Meteo también en la ruta del cubo | Open-Meteo: su archivo de reanálisis y, para los días que el archivo aún no tiene, su pronóstico. La hoja dice cuál |
| FWI | CEMS, consolidado | CEMS, por el EWDS, con su retraso de publicación; el último dato en o antes del día. Nunca un FWI calculado con la meteorología de la consulta |
| NDVI, LAI | CLMS 300 m, decadal; cada día toma la decena MÁS PRÓXIMA en el tiempo, anterior o posterior | la última decena publicada EN O ANTES del día: una consulta no puede mirar al futuro |
| SWI | CLMS V3 | CLMS V4, recalibrado: mismo dinamismo, y entre 0,4 y 0,7 desviaciones típicas de diferencia en el extremo seco |
| LST | CLMS 5 km (V2) | CLMS 3 km (V3): el de 5 km dejó de publicarse el 01-06-2026 |
| Huecos de pasada (SWI, LST) | rellenos en el tiempo (la ingesta lo reproduce con el día más próximo a los dos lados, hasta 10 días) | rellenos solo hacia atrás, hasta 10 días |
| `is_holiday` | del cubo | calculado con el mismo calendario de festivos por comunidad |
| Precisión | float32 | enteros de 16 bits con escala: error de 0,002 a 0,005 desviaciones típicas |

Y la que más pesa: **la antigüedad.** El catálogo de CDSE lleva parado desde
septiembre de 2026 (últimos ítems: NDVI y LAI 01-09, SWI 16-09, LST 21-09), así
que para una fecha reciente el satélite tiene meses. La interfaz no lo esconde:
cada lectura lleva su fecha y, a partir de diez días, la antigüedad resaltada.
Cuando de una variable no hay nada posterior al cubo, usa su último día
(31-12-2024) y lo dice.

Además, dos cosas de la interfaz que conviene que el texto diga igual que la
pantalla:

- **La fecha es el día para el que se predice.** El modelo predice el día
  siguiente al último de su ventana de tres días, así que la ventana acaba la
  víspera. Al pinchar un incendio registrado se consulta su fecha de inicio: la
  pregunta es si el modelo lo veía venir el día antes.
- **Los niveles salen de validación, no de números redondos.** «Moderado»
  empieza en el umbral de máximo F1 (0,325), «alto» en el cuantil 90 de la
  probabilidad en validación (0,924) y «extremo» en el cuantil 99 (0,989). Por
  eso las bandas de la escala son muy desiguales.

Borrador
--------

```latex
\subsection{Interfaz de consulta}

El modelo de ignición se puede consultar desde el navegador: se elige una celda
de la rejilla de 1~km y un día, y la interfaz devuelve la probabilidad de
ignición para ese día junto con los datos con los que se ha calculado
(Figura~\ref{fig:web-collar}). La fecha que se elige es el día para el que se
predice; como el modelo predice el día siguiente al último de su ventana de
entrada, esa ventana acaba la víspera. Los niveles de la escala no son cortes
arbitrarios: «moderado» empieza en el umbral que maximiza el $F_1$ en
validación y «alto» y «extremo» en los cuantiles 90 y 99 de la probabilidad
sobre ese mismo conjunto.

Sobre el mapa se pueden superponer los incendios registrados por EFFIS en
2023--2024, el periodo de test. Al seleccionar uno se consulta el modelo en una
de sus celdas y en su fecha de inicio, lo que equivale a preguntar qué
probabilidad le asignaba con los datos disponibles hasta el día anterior.

La interfaz responde por dos rutas. Si la ventana acaba dentro del datacubo
(hasta el 31 de diciembre de 2024), las variables salen del propio cubo, salvo
la meteorología, que se pide a Open-Meteo. Para fechas posteriores se usa una
ruta en vivo, que no reproduce las condiciones de la evaluación y cuyas
diferencias conviene declarar: la meteorología es el reanálisis o el pronóstico
de Open-Meteo y no ERA5-Land; el índice de humedad del suelo es la versión~4
del producto, recalibrada respecto a la del cubo; la temperatura de superficie
procede del producto de 3~km porque el de 5~km dejó de publicarse; el FWI sigue
siendo el de CEMS, con su retraso de publicación; y de cada variable de satélite
se emplea el último dato publicado en la fecha de la ventana o antes, nunca uno
posterior. La interfaz muestra junto a cada lectura su procedencia y la fecha
del dato, y resalta su antigüedad cuando supera los diez días. Ninguno de los
resultados de este trabajo se ha obtenido por esta ruta: es una herramienta de
demostración, no un experimento.
```

Pendiente fuera de este plan
----------------------------

- **Las credenciales de descarga de CDSE** (`CDSE_USERNAME` y `CDSE_PASSWORD`, o
  claves S3) no son solo de la web: la ingesta de 2025-2026 tampoco puede bajar
  CLMS sin ellas (`401 DAT-ZIP-609`). Hay que apuntarlo en el ledger de la
  ingesta.
- **Al fusionar la rama,** `data/local/` no viaja (está en `.gitignore`): hay
  que moverlo al árbol principal o poner `IBERFIRE_LOCAL_DIR` en `.env`
  apuntando a donde esté. Sin él, la ruta en vivo avisa de que falta la copia.
````

- [ ] **Paso 3: Apuntarlo en el plan de entrega**

Al **final** del Registro de `docs/plan_entrega_20_diciembre.md` (no se toca ninguna otra línea), con la fecha del día y los commits reales de la rama:

```markdown
- 20-11: **D2 en marcha, interfaz de prueba** (rama `feat/interfaz-prueba`, sin fusionar). La web consulta el modelo de ignición para cualquier día hasta mañana: hasta el 01-01-2025 con el datacubo, después con datos en vivo y sin el disco externo. La fecha es el día para el que se predice (la ventana acaba la víspera) y la escala usa los cortes del checkpoint (0,325 / 0,924 / 0,989). El texto para `desarrollo.tex` y lo que hay que declarar de la ruta en vivo están en `docs/memoria_ruta_en_vivo.md`; las capturas, en `reports/figures/web/`. El relleno de CLMS espera a las credenciales de descarga de CDSE.
```

- [ ] **Paso 4: Commit**

```bash
git add docs/memoria_ruta_en_vivo.md docs/plan_entrega_20_diciembre.md
git commit -m "$(cat <<'EOF'
docs: el texto de la ruta en vivo para la memoria, fuera del .tex

desarrollo.tex lo lleva otra sesion. Aqui queda lo que hay que declarar de la
ruta en vivo frente al datacubo, un borrador en LaTeX y el estado del recorte
el dia de las capturas.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
EOF
)"
```
