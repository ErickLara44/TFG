# Rediseño del frontend de IberFire

Fecha: 2026-09-21
Estado: diseño validado, pendiente de plan de implementación

## Problema

El frontend actual ([src/web/](../../../src/web/)) funciona pero tiene el aspecto de
un ejercicio de Tailwind: degradados naranja→rojo, emoji en los botones, el rótulo
"Riesgo de Ignición AI", sombras en cada caja. Existe un prototipo mejor dibujado
—*FireEye Dashboard*, exportado de Claude Design al disco externo— pero está hecho
de los tics que delatan una interfaz generada, y enseña quince regiones de
información cuando la API sólo alimenta cuatro.

Portar el prototipo tal cual habría cambiado un frontend feo por uno bonito y falso.
Lo que se hace en su lugar: conservar su disciplina, tirar su relleno, y rehacer el
lenguaje visual desde el asunto real del proyecto.

## Qué es esta aplicación

Una herramienta de consulta sobre la rejilla del datacubo: fijas fecha y celda, lees
la probabilidad de ignición que da el modelo y las condiciones que la explican, y
opcionalmente simulas el avance a 24 h.

No es un panel de vigilancia. No hay estaciones fijas que observar, ni alertas que
salten, ni pronóstico a siete días, porque no hay datos para nada de eso.

La unidad de trabajo **no es un punto, es una celda**. La API ya lo dice: devuelve
`x_3035`, `y_3035` y `cell_bounds`. El rediseño lo hace visible.

## Decisiones tomadas

| Eje | Decisión |
|---|---|
| Modelo de producto | herramienta de consulta; sin panel de vigilancia |
| Disposición | dos columnas: collar a la izquierda, mapa a la derecha |
| Tono | oscuro, panel verde monte |
| Teselas | Esri World Dark Gray Canvas |
| Rejilla | malla EPSG:3035 real dibujada sobre el mapa |
| Focos activos | capa de contexto conmutable desde NASA FIRMS |

## Sistema visual

### Color

El panel es el monte. La única fuente de color en la interfaz es el dato: no hay
color corporativo.

```
--monte-hondo  #0e2315   fondo general
--monte        #16341f   superficie del collar
--monte-alto   #1e4429   estado hover
--linea        #2f5c3c   filetes
--hueso        #e5ece2   texto
--apagado      #93ad96   texto secundario
--tenue        #6b8570   unidades y rótulos de margen
```

Escala de peligro, con los cuatro umbrales que ya fija
[inference.py:88-94](../../../src/api/inference.py#L88-L94):

```
--bajo      #6f9c78   prob < 0,25    salvia: el monte sin arder
--moderado  #d2b34c   prob < 0,50
--alto      #d4823a   prob < 0,75
--extremo   #c2412c   prob ≥ 0,75
```

**Regla de color:** el color pertenece a la salida del modelo. Lo observado se dibuja
sin croma. Por eso los focos de FIRMS son marcas de hueso y no rojas: en un trabajo
sobre predicción, confundir lo medido con lo predicho es el error que no se puede
cometer, y el color lo impide por construcción.

### Tipografía

**Archivo** variable, una sola familia, con el eje `wdth` usado como significado:
ancho normal para las lecturas, condensado (75) para rótulos de margen y metadatos.
Es como rotula un mapa — estrecho donde no cabe.

Cifras con `font-variant-numeric: tabular-nums`; no hace falta monoespaciada.
Rótulos en minúscula, nunca en versalitas. Decimales con coma y millares con punto,
vía `toLocaleString('es-ES')`.

Verificar en implementación que Google Fonts sirve el eje `wdth` de Archivo como
variable. Si no, plan B: `Archivo` + `Archivo Narrow` como dos familias.

### Disposición

El collar de una hoja cartográfica lleva leyenda, escala, proyección y fuente en el
margen. El panel izquierdo es ese collar.

```
┌──────────────────────┬─────────────────────────────────────┐
│ IberFire             │                                     │
│ riesgo de ignición   │                                     │
│ ──────────────────── │                                     │
│ fecha   14/08/2024   │        mapa oscuro + malla 1 km     │
│ celda   40,2534 −5,14│                                     │
│ ──────────────────── │             ▢ celda                 │
│ ignición             │            ╱ perímetro 24 h         │
│ 0,86  extremo        │                                     │
│ ▁▁▁▁▁▁▁▁▁▁▁▁▁▆▆▆▆ ▼  │                                     │
│ bajo  mod  alto  extr│                                     │
│ ──────────────────── │                                     │
│ temperatura   34,2 °C│                                     │
│ humedad       14,1 % │                                     │
│ viento       41,0 km/h                                     │
│ dirección      212 ° │                                     │
│ elevación    1.240 m │                                     │
│ bosque        62,4 % │                                     │
│ precipitación  0,0 mm│                                     │
│ FWI             38,2 │                                     │
│ ──────────────────── │                                     │
│ avance 24 h          │                                     │
│ área        1.842 ha │                                     │
│ velocidad  2,4 m/min │                                     │
│ [ recalcular avance ]│   proyección  rejilla  avance 24 h  │
└──────────────────────┴─────────────────────────────────────┘
```

Collar de 296 px, alineado arriba. **Sin tarjetas**: filetes y alineación hacen el
trabajo que hacían las cajas. Las ocho variables son una hoja de lectura con los
valores alineados por la coma y las unidades en columna propia, para escanearla en
vertical como un parte de observación.

Cuando no hay consulta hecha, la mitad inferior del collar queda vacía. Es correcto y
no se rellena.

El bloque de avance tiene dos estados: antes de simular muestra sólo el botón
`simular avance 24 h`; después muestra área y velocidad de frente, y el botón pasa a
`recalcular avance`. La acción conserva el nombre del verbo en ambos estados.

### El foco de atención

No es un número grande: es **la lectura situada sobre una escala bandeada**. Se ve
`0,86`, se ve que cae en *extremo*, y se ve a qué distancia está del corte. Sólo la
banda que marca la aguja lleva color pleno; las otras tres quedan al 18% sobre el
fondo del panel.

### Mapa

- Teselas **Esri World Dark Gray Canvas** (libres, con atribución).
  CARTO Dark Matter queda descartado: devuelve HTTP 200 pero estampa
  **API KEY REQUIRED** en diagonal sobre cada tesela.
- Filtro `brightness(.66) saturate(.42) contrast(1.08)` sobre `.leaflet-tile-pane`
  para que el mapa quede por debajo del collar en valor. Es el mando de calibración:
  por debajo de `.5` el mapa pierde la geografía.
- **Malla EPSG:3035** dibujada con un `L.GridLayer` propio y `proj4js`. Sale girada
  respecto al norte, que es como cae la LAEA sobre la Península; una trama CSS saldría
  recta y sería falsa. Paso por nivel de zoom: 1 km desde z13, 5 km desde z11, 25 km
  desde z9, oculta por debajo. La leyenda del margen indica el paso vigente.
- La celda consultada se dibuja redondeando `x_3035`/`y_3035` al kilómetro, así que
  encaja en la malla: es literalmente la casilla que evalúa el modelo.
- Perímetro de avance en `--extremo`, trazo 2 px, relleno al 15%. Perímetro, no mancha.

## Componentes

`Sidebar.tsx` son 227 líneas que hacen ocho cosas. Se parte:

| Fichero | Responsabilidad |
|---|---|
| `Collar.tsx` | columna, cabecera de marca, composición |
| `Consulta.tsx` | fecha y coordenadas |
| `EscalaRiesgo.tsx` | probabilidad → lectura, nivel y aguja |
| `HojaCondiciones.tsx` | las ocho variables |
| `Avance.tsx` | botón, área y velocidad de frente |
| `Aviso.tsx` | estado de error explícito |
| `MallaLAEA.tsx` | `L.GridLayer` de la rejilla 3035 |
| `FocosActivos.tsx` | capa conmutable de detecciones FIRMS |

`MapaContainer.tsx` se conserva, restilado. Se borran `RiskIndicator.tsx` (0 bytes) y
el directorio `src/web/src/app/` (plantilla muerta de create-next-app que Next ignora
porque existe `app/` en la raíz).

## Correcciones de fondo

No son adorno: sin ellas la interfaz nueva enseñaría basura.

1. **La predicción inventada.** [page.tsx:66-70](../../../src/web/app/page.tsx#L66-L70)
   captura el fallo de red y rellena `probability: 0.12, risk_level: "Low"`, que se
   pinta como si fuera una predicción real. Es el mismo patrón que el backend declara
   estar eliminando en [main.py:8-12](../../../src/api/main.py#L8-L12). Se sustituye
   por `Aviso.tsx`.

2. **Los errores se pintan como resultado.** La API devuelve `{"error": "..."}` con
   HTTP 200 y [page.tsx:63](../../../src/web/app/page.tsx#L63) no lo comprueba: el
   objeto entra en `ignitionResult` y sale `undefined%`. Con la fecha por defecto
   (`new Date()`, hoy, fuera del datacubo que acaba el 2024-12-31) ocurre en el primer
   click siempre. Se comprueba `error` antes de tratar la respuesta como resultado, y
   el `max` del selector pasa a una constante `FECHA_MAX` con comentario.

3. **"48h" es falso.** El botón anuncia `Simulando Avance (48h)` y envía
   `duration_hours: 48`, campo que `SpreadRequest` ni declara. El backend es
   `SPREAD_HORIZON_DAYS = 1` y lo comenta: *"servir esto como un dia seria mentir"*.
   Se etiqueta con el `horizon_days` que devuelve la respuesta.

También: `explanation` no lo devuelve el backend nunca —sólo lo rellenaba el mock—,
así que sale del tipo `IgnitionResult`. Y se muestran `ros_m_min` y `area_hectares`,
que hoy se reciben y se tiran.

## Focos activos

Capa de contexto conmutable. No interviene en la predicción.

**Fuente:** NASA FIRMS, con la clave que ya está en `.env` como `FIRMS_MAP_KEY`.
Verificada: 5.000 peticiones por cada 10 minutos, y 93 detecciones sobre la Península
en las últimas 24 h en el momento de escribir esto.

```
GET firms.modaps.eosdis.nasa.gov/api/area/csv/{clave}/VIIRS_NOAA20_NRT/-10,35,5,44/1
```

**Endpoint propio, no llamada directa.** La clave no puede viajar al navegador, así
que hace falta `GET /fires/active` en FastAPI que haga de proxy. FIRMS refresca cada
~3 h: con cachear 15 minutos sobra y queda lejísimos del límite. Es la única parte de
todo el trabajo que toca Python.

**Filtrado — y lo que no se puede filtrar.** El docstring de
[firms.py:1-29](../../../src/firms.py#L1-L29) documenta que esto son anomalías
térmicas, no incendios, y con qué medidas se limpian. En tiempo real:

| Criterio del pipeline offline | ¿Aplicable en vivo? |
|---|---|
| confianza `n`/`h` | sí, la columna viene |
| agrupación ≥ 2 celdas | sí, agrupando lo devuelto |
| sitios fijos (8+ años) | sí, embarcando las 234 celdas ya identificadas |
| `type == 0` (vegetación) | **no**: la columna no existe en el NRT |

Ese último filtro es el que más descarta —13,5% de MODIS y 30% de VIIRS— y no está
disponible. En consecuencia, la capa **se rotula como "anomalías térmicas 24 h", no
como "incendios activos"**, y el margen indica sensor y ventana. Rotularla de otro
modo sería afirmar algo que los datos no sostienen.

**Dibujo:** círculos de hueso, radio según `frp`, opacidad según confianza. Sin croma,
por la regla de color: lo observado no compite con lo predicho.

## Pruebas

El frontend no tiene arnés. Se añade **Vitest + Testing Library** sólo para lo que
tiene lógica y puede mentir:

- una respuesta `{"error": ...}` produce `Aviso`, nunca una cifra;
- el mapeo probabilidad → nivel → color respeta los cortes 0,25 / 0,50 / 0,75;
- la celda LAEA que se calcula para un `lat/lon` coincide con la que devuelve la API
  en `cell_bounds`;
- el filtrado de FIRMS descarta las celdas de la máscara de sitios fijos.

Lo puramente presentacional no lleva test.

## Dependencias nuevas

| Paquete | Para qué | Peso |
|---|---|---|
| `proj4` | malla y celda en EPSG:3035 | ~40 kB |
| `vitest`, `@testing-library/react` | arnés de pruebas (dev) | — |

Se retira `lucide-react` si al terminar no queda ningún icono en uso.

## Fuera de alcance

Del prototipo FireEye no se porta nada de esto, por no tener fuente de datos:
feed de alertas, pronóstico 24 h y 7 días, histórico de 7 años, lista de estaciones
monitorizadas, humedad del combustible, flechas de tendencia, conmutador ES/EN,
Exportar, Importar, herramientas de dibujo, `SYS · OPERATIONAL` y el panel de *tweaks*.

El histórico de incendios sí tiene dato en disco (`effis_fires_mayor30ha.geojson`)
pero no endpoint; queda para más adelante.
