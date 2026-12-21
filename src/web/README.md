La web de PIRA
==============

PIRA (Predicción de Ignición y Riesgo de Avance) es el sistema del TFG; IberFire
es el datacubo del que aprende. Esta web es una herramienta para probar su
modelo de ignición: se pincha una celda de España, se elige un día, y se lee la
probabilidad que da el modelo, con qué datos la ha calculado y cómo está el
cuadrado de 11 × 11 km a su alrededor.

No es un panel de vigilancia. No hay alertas, ni estaciones, ni pronóstico a
siete días, porque no hay datos para nada de eso. Y solo ignición: el modelo
de propagación no se sirve.

Arrancar
--------

    # API, desde la raíz del repo
    IGNITION_MODEL_PATH=<ruta a ignition_convlstm_v2.pth> \
      uvicorn src.api.main:app --host 127.0.0.1 --port 8000

    # Web, también desde la raíz del repo
    (cd src/web && npm install && npm run dev)    # http://localhost:3000

Si el puerto 3000 está ocupado, la web se sirve en otro (`npm start -- -p 3100`)
y hay que decírselo a la API al arrancarla, o el navegador bloquea sus
respuestas y la web dice que la API no responde:

    IBERFIRE_WEB_ORIGINS=http://localhost:3100,http://127.0.0.1:3100 uvicorn src.api.main:app ...

`NEXT_PUBLIC_API_BASE` cambia la dirección de la API (por defecto
`http://127.0.0.1:8000`). `IGNITION_MODEL_PATH` solo hace falta si el
checkpoint no está en `models/`.

Una consulta se puede traer escrita en la dirección:
`/?lat=40.2534&lon=-5.14&fecha=2024-08-15`.

Qué día es «la fecha»
---------------------

El día PARA EL QUE se predice. El modelo usa los tres días anteriores, así que
la ventana de datos acaba la víspera, y el panel lo dice («El modelo ha visto
los tres días anteriores, hasta el…»). Se puede elegir desde el 02/01/2008 hasta mañana.

De dónde salen los datos
------------------------

- **Hasta el 01/01/2025** («Datos del datacubo IberFire; la meteorología, de
  Open-Meteo»): del datacubo IberFire, que está en el disco externo, salvo la
  meteorología. Sin el disco, la API lo dice.
- **Después** («Datos en vivo…»): no hace falta el disco. Las estáticas salen
  de `data/datacube_static.nc`, la meteorología de Open-Meteo, y el satélite y
  el FWI del recorte diario de `data/local/recorte/`. Del satélite y del FWI
  se usa el último dato cuyas observaciones no son posteriores al último día de
  la ventana, y la hoja dice de qué fecha es.

Para que la ruta en vivo funcione hay que haber hecho una vez, con el disco
conectado, `python scripts/copia_local_api.py`. El recorte se llena con
`scripts/recorte_fwi.py` (FWI de CEMS) y `scripts/recorte_clms.py` (NDVI, LAI,
SWI y LST; necesita `CDSE_USERNAME` y `CDSE_PASSWORD` en `.env`). Sin ellos,
la web funciona igual, pero los datos de satélite e índices (NDVI, LAI, SWI, LST
y FWI) son los del último día del cubo, el 31/12/2024: la hoja los marca como
antiguos, y un aviso bajo la cifra dice cuántas lecturas lo son.

El cuadrado de alrededor
------------------------

Tras la cifra de la celda llega, unos segundos después, la de las 11 × 11
celdas de 1 km que la rodean (`POST /predict/ignition/alrededor`). El mapa las
pinta con la rejilla real y del color de su nivel, todas con la misma
opacidad (la cifra de cada una sale al pasar el ratón); el panel resume el
reparto por nivel, la celda con más riesgo y la media. Las celdas fuera de
España no se evalúan.

La meteorología es la misma en todo el cuadrado, la del punto consultado: lo
que cambia de una celda a otra es el terreno, la vegetación, la humedad del
suelo, la temperatura de superficie y el FWI. Por eso, al pinchar una celda
del cuadrado, la consulta nueva (con el tiempo de su propio punto) puede dar
otra cifra, y el rótulo del ratón lo avisa. El modelo va en CPU: unos cinco
segundos por cuadrado con el ordenador libre (medido el 03-12-2026) y 10-12 s
con otro entrenamiento ocupando la CPU (10-12-2026). Si la misma pestaña pide
otro antes de acabar, el anterior se deja.
El diseño está en `docs/superpowers/specs/2026-12-03-riesgo-alrededor-design.md`.

Capas del mapa
--------------

Todas son contexto: ninguna entra en la predicción, y todas se dibujan en
tinta, porque el color es de la salida del modelo.

- **Incendios de 2023 y 2024**: perímetros de EFFIS del periodo de
  test. Al pinchar uno se consulta el modelo en su celda y en su fecha de
  inicio. Se generan con `scripts/exportar_incendios_registrados.py`.
- **Anomalías térmicas, 24 h**: detecciones de NASA FIRMS filtradas. No se
  llaman «incendios activos»: el filtro de fuego de vegetación no existe en
  los productos en tiempo casi real. La API las pide con la clave de la
  variable `FIRMS_MAP_KEY` en `.env` (gratuita, en
  firms.modaps.eosdis.nasa.gov/api/map_key/); la clave no sale nunca de la
  API. Sin ella, al encender la capa el conmutador se vuelve a apagar, un aviso
  dice que falta la clave, y lo demás funciona igual.
- **Rejilla de 1 km**: la malla EPSG:3035 del datacubo, girada como cae sobre la
  Península.

Pruebas
-------

    (cd src/web && npm test)              # Vitest, una pasada
    (cd src/web && npx tsc --noEmit)

Se prueba lo que tiene lógica y puede mentir: que una respuesta de error nunca
se convierta en una cifra, que la escala use los cortes de la respuesta, la
celda LAEA, y cómo se escribe la procedencia. Del mapa se prueba que cada capa
lleve su clase, porque la regla de color depende de ella. El resto de lo
puramente presentacional no lleva test.

Dónde está cada cosa
--------------------

    lib/api.ts          el borde con la API y el contrato de la respuesta
    lib/riesgo.ts       los cuatro niveles y sus umbrales; sin números propios
    lib/nombres.ts      el nombre entero de cada lectura
    lib/procedencia.ts  cómo se escribe de dónde sale un dato y cuándo se resalta
    lib/laea.ts         la rejilla EPSG:3035 y la celda que evalúa el modelo
    lib/alrededor.ts    el resumen del cuadrado: reparto, máxima, media, rumbo
    lib/incendios.ts    los incendios registrados
    components/         Tablero (el estado), el panel y las capas del mapa

El aspecto
----------

Claro: panel blanco, texto en tinta a 17 px con Source Sans 3 y el mapa de base
del Instituto Geográfico Nacional. Lo eligió Erick el 20-11-2026 entre tres
maquetas, tras rechazar el aspecto oscuro anterior. El diseño, con sus colores
y tamaños, está en `docs/superpowers/specs/2026-11-20-aspecto-claro-design.md`.
Dos reglas: ningún texto por debajo de 14,5 px, y el color es solo del nivel de
riesgo (las capas del mapa van en tinta).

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
