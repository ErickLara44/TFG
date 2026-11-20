# La interfaz para probar el modelo de ignición

Fecha: 2026-11-20
Estado: diseño acordado con el usuario, pendiente de plan de implementación
Sustituye en parte a: [2026-09-21-rediseno-frontend-design.md](2026-09-21-rediseno-frontend-design.md)
(ver "Qué cambia respecto al diseño del 21-09")

## Para qué

El usuario quiere que cualquiera pueda **probar el modelo de ignición desde el
navegador**: pinchar un punto de España, elegir un día, y ver qué probabilidad da
el modelo y con qué datos la ha calculado. La web sale en la memoria (capturas
para el PENDIENTE de `desarrollo.tex` ~841, tarea D2 del plan de entrega) y
probablemente en la defensa.

Hoy eso no es posible por dos motivos:

1. **La interfaz es la vieja.** La rama del rediseño (fusionada el 16-11, `4651531`)
   solo trajo la base: escala, rejilla, cliente de la API, colores y aviso de error.
   Las pantallas (Tasks 8-16 del plan del 21-09) no existen. En palabras del
   usuario, «más fea no puede estar».
2. **Solo se puede consultar hasta el 31-12-2024**, donde acaba el cubo. La API
   rechaza cualquier fecha posterior.

Además, el usuario quiere ver en el mapa **incendios recientes y vigentes**, como
hace https://incendiosespaña.es.

## Decisiones del usuario

| # | Decisión | Cuándo |
|---|---|---|
| U1 | Al pinchar, las variables **dinámicas** se piden a las APIs de las que salen; las **estáticas** salen del cubo, porque no cambian en unos pocos años. | 16-11 |
| U2 | Para las 5 variables de satélite, cuando no hay dato del día pedido: **opción (a)**, se usa el último dato publicado y la interfaz enseña de qué fecha es. | 16-11 |
| U3 | Hay que añadir incendios **vigentes** y **recientes registrados**. | 16-11 |
| U4 | La interfaz actual es inaceptable de aspecto. | 16-11 |
| U5 | La ruta en vivo tiene que valer para **cualquier día de 2025-2026**, no solo para lo reciente: se va a probar a fondo. Por tanto, el satélite y el FWI se rellenan hacia atrás desde el 2025-01-01. | 20-11 |
| U6 | La web funciona **en el portátil**. | 20-11 |
| U7 | **Primero ignición.** Si sale, la propagación viene después, como proyecto aparte. | 20-11 |

U1 se sostiene mejor de lo que el usuario argumentó. En el cubo, las 14 estáticas
son una foto fija sin eje temporal (CLC 2018, población 2020, distancias,
Natura 2000, relieve), así que el modelo las vio idénticas en 2008 y en 2024.
Usarlas en 2026 no cambia nada respecto a lo que vio al entrenar.

## Decisiones mías (marcadas para que el usuario las revise)

| # | Decisión | Por qué |
|---|---|---|
| M1 | **Solo ignición** (confirmado por U7). `/predict/spread` sigue retirado y la web no tiene bloque de avance. La disposición deja sitio para añadirlo después sin rehacer el collar. | El modelo de propagación vigente (FIRMS, ConvLSTM 0,289) usa como estado en t0 el fuego FIRMS **recortado a la huella de EFFIS**, y esa huella no existe en una consulta real. Servirlo exigiría otra decisión de modelado. |
| M2 | Los datos de incendios salen de las **fuentes primarias** (NASA FIRMS y EFFIS), no de incendiosespaña.es. | Esa web no tiene API: es un agregador particular de FIRMS, EFFIS y servicios autonómicos. Hacer scraping de su HTML se rompe en cuanto la cambian, y en la memoria se citaría a un tercero. |
| M3 | Los datos de satélite posteriores al cubo se bajan **una vez al día** con un proceso aparte, se recortan a España y se pasan a la rejilla del cubo. La API lee ese recorte y nunca descarga al vuelo. | NDVI y LAI son ficheros globales de ~2,3-2,9 GB. No se pueden bajar al pinchar. |
| M4 | Los niveles de riesgo los fija **la API**, con los cortes del checkpoint, y el frontend los dibuja a partir de la respuesta. | Ver "Escala de riesgo". |
| M5 | Se conserva el **lenguaje visual del 21-09** (panel verde monte, Archivo, collar a la izquierda, teselas Esri oscuras). | El usuario solo ha visto la página vieja, nunca el rediseño. Lo que rechazó es esa página. Ver "Riesgo de aspecto". |

## Flujo de una consulta

```
navegador ── POST /predict/ignition {lat, lon, date} ──► API
                                                          │
       estáticas (14) ◄── IberFire.nc (sin eje temporal)  │
       meteo (13)     ◄── Open-Meteo                      │
       FWI            ◄── calculado de esa meteo          │
       calendario (4) ◄── calculado                       │
       satélite (5)   ◄── cubo si date ≤ 2024-12-31       │
                          si no, recorte diario de CLMS   │
                                                          ▼
            {probabilidad, cortes, celda, variables, procedencia}
```

### Qué día es "la fecha" (M6)

El modelo predice la ignición del **día siguiente** al último de su ventana de
entrada (`t_target = t + 1` en `src/data/data_ignition_improved.py`). La API mete
hoy `date` como último día de la entrada, y la interfaz no lo dice.

**Decisión mía:** la fecha que elige el usuario es **el día para el que se predice**.
El frontend la envía tal cual, y la API usa `date − 1` como último día de la
ventana. Rótulo: «probabilidad de ignición el 15-08-2024». Así, pinchar un
incendio registrado con inicio S consulta S con la ventana acabada en S − 1, que
es la pregunta honesta: ¿lo veía venir el día antes? La ruta del cubo cambia solo
en ese desplazamiento, que es un arreglo y se prueba como tal.

### Rango de fechas

- Mínimo: `2008-01-02`, para que la ventana empiece dentro del cubo.
- Máximo: **mañana**, porque la ventana acaba hoy (M6). Hasta ahora era
  `2024-12-31`, como `FECHA_MAX` en `src/web/lib/api.ts`.
- Si la ventana acaba en o antes del `2024-12-31`, todo sale del cubo y de
  Open-Meteo, como ahora, salvo el desplazamiento de M6.
- Si acaba después, se usa la ruta nueva.

### Las 37 variables por origen (ruta nueva)

Lista sacada del checkpoint servido, `models/ignition_convlstm_v2.pth` (`canales`).

| Grupo | Variables | Origen |
|---|---|---|
| Estáticas (14) | `elevation_mean`, `slope_mean`, 7 `CLC_2018_*`, `dist_to_roads_mean`, `dist_to_railways_mean`, `dist_to_waterways_mean`, `popdens_2020`, `is_natura2000` | cubo, igual que ahora |
| Meteo (13) | `t2m_*`, `RH_*`, `wind_*` (con sus sin/cos), `surface_pressure_mean`, `total_precipitation_mean` | Open-Meteo, igual que ahora |
| FWI (1) | `FWI` | el FWI de CEMS (EWDS, `cems-fire-historical-v1`), el mismo producto que trae el cubo, tratado como las de satélite: el último dato en o antes de `date`, con su fecha (M7) |
| Calendario (4) | `is_holiday`, `is_weekend`, `day_of_year_sin/cos` | calculadas |
| Satélite (5) | `NDVI`, `LAI`, `SWI_001`, `SWI_020`, `LST` | el último dato publicado en o antes de `date`, del recorte diario |

Las tres fechas de la ventana temporal (T = 3) siguen la misma regla, cada una con
su propio "último dato en o antes".

**M7, el FWI.** El canal FWI del modelo es el de CEMS, que la ruta del cubo lee del
cubo. `compute_fwi_window` arranca de FFMC 85 / DMC 6 / DC 15 con solo 7 días de
meteo. En verano, el DC real en España está en cientos, así que ese cálculo saldría
sistemáticamente bajo frente a lo que vio el modelo. Por eso la ruta en vivo baja
el FWI de CEMS en el proceso diario (`src/ingesta/fwi_ewds.py` ya lo descarga por
meses). El FWI calculado con Open-Meteo no entra en el modelo.

### Open-Meteo para fechas recientes

Hoy `fetch_climate_window` usa el endpoint de archivo para cualquier fecha
pasada. El archivo (ERA5) llega con unos días de retraso, así que en los últimos
días puede devolver huecos. El constructor elige cómo cubrirlos (por ejemplo, el
endpoint de pronóstico con `past_days`). Lo que no puede pasar es lo que ya
prohíbe el proyecto: rellenar en silencio con un valor plausible. Si falta un dato,
la API lo dice.

### Procedencia en la respuesta

La respuesta añade, para cada variable que la interfaz enseña y para las 5 de
satélite, **de dónde sale y de qué fecha es el dato usado**. Por ejemplo:
`NDVI · CLMS · 2026-09-01`. El formato exacto del campo lo decide el constructor.
Lo que hace falta es que la interfaz pueda escribir «NDVI del 1-sep, hace 80 días»
sin calcular nada por su cuenta.

## Los datos de satélite posteriores al cubo

### Qué hay (medido el 16-11-2026 contra el STAC de CDSE)

| Producto | Colección CDSE | Último item |
|---|---|---|
| NDVI | `clms_ndvi_global_300m_10daily_v3_nc` | 2026-09-01 |
| LAI | `clms_lai_global_300m_10daily_v2_nc` | 2026-09-01 |
| SWI (001 y 020) | `clms_swi_global_12.5km_daily_v4_nc` | 2026-09-16 |
| LST | `clms_lst_global_3km_hourly_v3_nc` | 2026-09-21 |

Son las mismas fechas que el 28-09, así que **el catálogo lleva dos meses parado**.
Para fechas recientes, el "último dato" tendrá meses. Por eso existe U2: no se
esconde, se enseña.

LST sale del producto de 3 km y no del de 5 km, porque el de 5 km se paró el
2026-06-01. La ingesta ya tomó esta decisión
(`docs/superpowers/notas/2026-09-28-decisiones-y-limitaciones-ingesta.md`, 1.1).

### El relleno hacia atrás (U5)

Antes del proceso diario se rellena el hueco entre el cubo y hoy: todos los items
de NDVI, LAI, SWI y LST, y el FWI de CEMS, desde el 2025-01-01. Volumen medido en
la nota del 25-09:
- ~64 ficheros de NDVI y otros tantos de LAI, de 2,3-2,9 GB cada uno;
- ~640 de SWI, de 11 MB;
- ~15.000 de LST horario, de 10 MB.

En total, unos 500 GB transferidos, de uno en uno y borrando cada crudo tras
recortarlo.

- **Es la misma cadena que la parte CLMS de la ingesta 2025-2026, no una paralela.**
  El relleno produce lo que produciría `proveer_mes`, con su agregación (NDVI/LAI
  de decadal a diario, LST de horaria a media diaria) y su rejilla, para que sirva
  también a la ingesta.
- **Reanudable por item,** porque son horas de descarga y el portátil se mueve.
  Un item ya recortado no se vuelve a pedir.
- **Almacenamiento en el disco interno, con tope de ~2 GB.** Guardar float32 sin
  comprimir son ~10-12 GB, y el interno tiene entre 4 y 13 GB libres. El
  constructor elige el formato (por item y no por día para NDVI/LAI, compresión,
  enteros escalados…) y mide el tamaño real antes de lanzar el relleno entero.
- **Sin carga sobre el disco externo:** el relleno solo usa la red y el interno.
- Solo arranca con las credenciales de CDSE (ver abajo). El FWI de EWDS ya tiene
  credenciales que funcionan.

### El proceso diario

- Busca en el STAC el último item de cada colección y lo baja **solo si es más
  nuevo** que el que ya tiene. Es el relleno, aplicado a lo que falte.
- Lo recorta a Iberia, lo pasa a la rejilla del cubo y aplica la misma agregación
  que la ingesta: decadal a diario para NDVI/LAI y media diaria de LST. Reutiliza
  `src/ingesta/clms.py`, `src/ingesta/rejilla.py` y `src/ingesta/cdse.py`; no se
  escribe una segunda versión de la cadena.
- Guarda el recorte en el disco **interno** y borra el crudo. Cada variable por
  fecha ocupa ~4 MB (920 × 1188 float32), así que la API puede servir la ruta
  nueva sin depender del disco externo para las 5 de satélite.
- Se lanza a mano o con un cron del sistema. No hace falta orquestación.
- Si se intentara recortar en el servidor antes de bajar: solo NDVI tiene recorte
  en servidor (openEO). Una lectura parcial por rangos de bytes no se ha podido
  probar (ver la condición previa de abajo). El constructor puede intentarla.
  Bajar y recortar es el camino que se sabe que funciona.

### Condición previa: credenciales de CDSE (acción del usuario)

Medido el 16-11: el token de cliente de `.env` (`CDSE_CLIENT_ID`/`CDSE_CLIENT_SECRET`)
vale para el STAC, pero el servicio de descarga lo rechaza con
`401 DAT-ZIP-609 "Token audience not allowed"`. **Hace falta que el usuario añada
una de estas dos cosas:**

- `CDSE_USERNAME` y `CDSE_PASSWORD` en `.env`, para pedir el token con
  `grant_type=password` y `client_id=cdse-public`, que es la vía de la nota del 25-09;
- o claves S3 generadas en https://eodata-s3-keysmanager.dataspace.copernicus.eu.

Sin eso, la ruta nueva funciona igual, pero sus 5 de satélite usan el último día
del cubo (2024-12-31) y la interfaz lo dice. Hasta que lleguen las credenciales,
esto no es un fallo: es el caso U2 con una fecha más vieja.

Esto afecta también a la ingesta de 2025-2026, que nunca llegó a descargar CLMS.
No se arregla aquí, pero se apunta en su ledger.

### Sin el disco externo (U6)

La web corre en el portátil, y la ruta en vivo tiene que funcionar **sin el disco
externo** (*decisión mía dentro de U6*): el disco se desconecta, otras sesiones lo
cargan, y en la defensa no se puede depender de él. Para eso se copian una vez al
interno:
- las 14 estáticas (~56 MB);
- `ignition_stats.json`;
- el último día de satélite del cubo (2024-12-31) y su FWI, como respaldo de U2
  para fechas previas al primer item del relleno.

La ruta del cubo (fechas hasta 2024) sigue necesitando el disco. Sin él, la API
lo dice con un mensaje claro, no con un error de fichero.

## Escala de riesgo

La API ya no usa 0,25 / 0,50 / 0,75. `nivel_de_riesgo` en `src/api/inference.py`
usa los cortes del checkpoint:

| Nivel | Desde | Origen (`ignition_convlstm_v2.pth`) |
|---|---|---|
| bajo | 0 | — |
| moderado | 0,3248 | `umbral`, el punto de operación de máximo F1 en validación |
| alto | 0,9238 | `cuantiles.q90` de validación |
| extremo | 0,9895 | `cuantiles.q99` de validación |

`src/web/lib/riesgo.ts` sigue con los cortes fijos del 21-09. El 16-11, una
consulta real dio 0,67: la API dijo «Moderado» y la web habría pintado «alto».

**Arreglo (M4):** la respuesta lleva los cortes, y `EscalaRiesgo` dibuja las
bandas a partir de ellos. `riesgo.ts` deja de tener números propios. Las bandas
salen muy desiguales (moderado ocupa del 0,32 al 0,92) y la escala tiene que
dibujarlas así: es la forma real de la salida del modelo. Si se ve rara, se
explica en la memoria, pero no se cambia.

## Incendios en el mapa (U3)

Dos capas conmutables, las dos de contexto. Ninguna entra en la predicción.

### Focos de calor de las últimas 24 h, los "vigentes"

Es la capa ya diseñada el 21-09 ("Focos activos", Tasks 13-15 del plan), sin
cambios: proxy `GET /fires/active` en FastAPI con `FIRMS_MAP_KEY` (ya en `.env`),
caché de 15 min, filtrado con la máscara de sitios fijos, círculos de color hueso,
y el rótulo **«anomalías térmicas 24 h», no «incendios activos»**. El porqué sigue
en el diseño del 21-09.

### Incendios registrados

Perímetros de EFFIS como polígonos sin croma (regla de color del 21-09: lo
observado no compite con lo predicho).

- **Periodo de test (2023-2024):** salen de los eventos de EFFIS del proyecto
  (`effis_fire_events.parquet`, en el directorio procesado del disco externo), con
  su fecha de inicio. Se exporta una vez a un fichero ligero dentro del repo, como
  hace el plan del 21-09 con la máscara de sitios fijos, para que la web no
  dependa del disco.
- **Al pinchar uno, se consulta el modelo en su celda y su fecha de inicio** (M6:
  la ventana acaba el día antes). `effis_fire_events.parquet` es una tabla de
  celdas (`fire_id`, `t_idx`, `y_idx`, `x_idx`), no de polígonos. La celda que se
  consulta es una de las del primer día, y el constructor elige cuál y lo documenta.
  Los polígonos que se dibujan salen del GeoJSON de EFFIS de
  `~/Erick/Uni/TFG/EFIIS BUENI/`, cruzados por `id`.
  Esa es la forma de "probar el modelo" sobre un caso real. Solo con 2023-2024
  porque es el test: el modelo no vio esos incendios al entrenar. Los de 2008-2022
  no se ofrecen como prueba.
- **Recientes (2025-2026):** área quemada de EFFIS de la temporada, si su servicio
  público de mapas (WMS/WFS) lo permite sin clave. El constructor lo verifica
  contra el servicio real. Si no hay vía estable, esta subcapa se cae y se declara.
  No se rellena con otra fuente.

`effis_fires_mayor30ha.geojson` (raíz del repo, 2.648 polígonos) no trae fechas,
así que no sirve para esto.

## Pantalla

La del 21-09, con estos cambios:

- **Hoja de condiciones:** cada lectura lleva al lado su procedencia corta. Las 5
  de satélite se añaden a la hoja con su fecha y antigüedad. Cuando un dato tiene
  más de unos días, la antigüedad se ve sin tener que buscarla. El umbral lo elige
  el constructor.
- **Escala:** con los cortes de la respuesta (M4).
- **Selector de fecha:** hasta hoy. Un rótulo en el margen dice qué ruta se ha
  usado: «datos del cubo» o «datos en vivo».
- **Capas:** en el pie del mapa, como en el 21-09: proyección, rejilla, anomalías
  térmicas 24 h, incendios registrados.
- **Sin bloque de avance** (M1). `Avance.tsx` no se construye y la Task 11
  (`contorno.ts`) se cae, porque solo servía al perímetro de avance.

## Qué cambia respecto al diseño del 21-09

| Diseño del 21-09 | Ahora |
|---|---|
| Cortes 0,25 / 0,50 / 0,75 | Cortes del checkpoint, servidos por la API |
| `FECHA_MAX = 2024-12-31` | hoy, con ruta en vivo después del cubo |
| Avance 24 h (botón, área, velocidad, perímetro) | fuera, M1 |
| Histórico de incendios: «queda para más adelante» | entra, capa de incendios registrados |
| La celda redondeada al kilómetro / argmin | convención de borde de `src/grid.py` (ya hecho, `4538dd7`, plan C5) |

Todo lo demás del 21-09 sigue: sistema visual, collar, mapa, malla, focos FIRMS,
pruebas y fuera de alcance.

## Riesgo de aspecto

El usuario rechazó la página vieja, no el rediseño, que no ha visto nunca. Antes
de construir las nueve pantallas, el constructor monta el collar con una consulta
real (Tasks 8-10) y se lo enseña con una captura. Si el lenguaje visual no le
convence, se para ahí y se rehace, antes de gastar en el resto.

## Restricciones

- **Plazo:** el plan de entrega da a la web la semana 23-29 nov, y el relleno (U5)
  la alarga. El relleno corre en segundo plano mientras se construyen las pantallas. La congelación
  de experimentos es el 29-11 y el borrador va al tutor el 4-12. Si no da tiempo,
  se cae en este orden: subcapa de EFFIS reciente, malla, focos FIRMS, LST del
  relleno (se queda en el último dato publicado y lo dice). No se cae
  nunca: consulta, escala, hoja con procedencia, ruta en vivo y capturas.
- **Disco externo:** se desconecta cuando va cargado, y otras sesiones entrenan
  sobre él. Nada en bucle ni masivo contra el cubo (ni barridos de fechas ni
  precargas) sin preguntar antes a las sesiones peer (`ListAgents`).
- **Disco interno:** quedan entre 4 y 13 GB según el día, y la swap de los
  entrenamientos lo ha llenado otras veces. El proceso diario borra el crudo
  global en cuanto recorta.
- **`.venv` compartido:** no se instalan paquetes en `.venv` sin preguntar, porque
  el worktree `hibrido-xgb` lo enlaza.
- **La memoria:** las diferencias de la ruta en vivo se declaran en `desarrollo.tex`.
  Esa sección es de otra sesión; antes de editar, preguntar (regla del plan de
  entrega: una sesión por `.tex`). Las diferencias son:
  - la meteo reciente es pronóstico, no ERA5-Land;
  - SWI V4 está recalibrado (0,4-0,7 σ en el extremo seco);
  - LST sale del producto de 3 km;
  - el FWI es el de CEMS, con el retraso de publicación del EWDS;
  - los datos de satélite tienen la antigüedad que enseña la interfaz.

## Pruebas

Además de las del 21-09:

- la ruta del cubo (`date ≤ 2024-12-31`) da exactamente el mismo tensor que antes;
- la ruta en vivo usa el último dato en o antes de `date`, nunca uno posterior;
- sin recorte disponible, usa el cubo a 2024-12-31 y lo dice en la procedencia;
- la escala dibuja los cortes de la respuesta, y con 0,67 y los cortes del
  checkpoint sale «moderado»;
- el proceso diario y el relleno no vuelven a bajar un item que ya tienen;
- la ruta en vivo funciona con el disco externo desmontado.

Las pruebas no tocan la red ni el disco externo: usan el cubo sintético de
`tests/conftest.py` y respuestas simuladas.

## Lo que se deja al constructor

- Formato del campo de procedencia y de los cortes en la respuesta.
- Cómo cubrir los últimos días de Open-Meteo.
- Dónde vive el recorte diario en el disco interno y con qué nombres.
- Umbral de antigüedad a partir del cual se resalta un dato.
- Si probar la lectura parcial por rangos de bytes una vez haya credenciales.
- La vía concreta del EFFIS reciente, o su retirada.
- Orden de las tareas, salvo lo que fija "Riesgo de aspecto".
