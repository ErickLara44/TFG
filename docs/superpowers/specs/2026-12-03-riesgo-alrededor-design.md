# El riesgo alrededor del punto pinchado

Fecha: 03-12-2026. Rama de destino: `feat/interfaz-prueba` (la implementa la sesión que
lleva la web; ver «Quién lo construye»). Se añade al aspecto «Carta»
(`docs/superpowers/specs/2026-11-20-aspecto-claro-design.md` de esa rama) y a la interfaz
de `2026-11-20-interfaz-prueba-modelo-design.md`. No cambia nada de lo que ya hace la
consulta de una celda.

## Por qué

Erick, el 03-12, con la web clara ya servida: «me parece empty todo». Preguntado si
era el aspecto o lo que enseña la pantalla, la respuesta fue lo segundo: el mapa abre con
media Europa, la consulta es un cuadradito de 1 km y el modelo no se ve en ningún sitio
más que en una cifra.

Se le enseñaron maquetas en el navegador (en
`.claude/worktrees/interfaz-prueba/.superpowers/brainstorm/26132-1796315248/content/`):

- **Mapa de riesgo de toda España**: descartado por coste. El modelo da un número por
  celda y cada número pide su parche de 64 × 64; medido el 03-12, unos 25 ms por celda en
  la GPU del portátil (MPS, lotes de 32) y 38 ms en CPU, es decir, unas 3,5 h por día de
  mapa. En 2025-2026 además no hay meteorología en rejilla.
- **Sala de incendios** (contadores y lista de incendios, al estilo de incendiosespaña.es):
  descartada por Erick: «qué sentido tiene montar incendios si no los adivinamos
  nosotros». La web es para enseñar el modelo.
- **Ficha completa con la serie de 30 días**: descartada por Erick.
- **Alrededor del punto**: elegida. Primero escogió 15 × 15 km («mejor 15 km por 15 km»);
  al saber que en CPU tardaría ~10-13 s, se quedó con **11 × 11 km** («11 km mejor, lo que
  sea más rápido»).

## Qué se quiere

Al consultar un punto, además de la cifra de su celda, el mapa enseña lo que dice el
modelo en las celdas de 1 km de alrededor, con la rejilla real del modelo, y el panel
resume ese cuadrado. Que en la defensa se vea el modelo trabajando sobre el territorio, no
un número suelto.

**Objetivos**
- Cuadrado de 11 × 11 celdas (121) centrado en la celda consultada, pintado en el mapa.
- La celda central del cuadrado tiene exactamente la probabilidad que da la consulta de
  celda: es el mismo parche y el mismo modelo.
- El cuadrado pintado a los ~6-8 s del clic en el portátil, en una fecha del cubo
  con el disco conectado.
- Funciona en cualquier fecha que ya admite la consulta de celda (cubo y ruta en vivo).

**Fuera de alcance**
- Mapas de toda España, precalculados o no. Series temporales.
- Cambiar el modelo, los cortes o la consulta de celda existente.
- Pedir más de un punto a Open-Meteo.

**Sería un fracaso aunque funcione**
- Que el cuadrado parezca decir «aquí hace peor tiempo»: la meteorología es la misma en
  las 121 celdas (ver «Qué enseña de verdad el cuadrado»).
- Que la celda central del cuadrado y la cifra del panel no coincidan.
- Que el cálculo del cuadrado bloquee la API y la siguiente consulta espere.
- Pintar las celdas fuera de España (mar, Portugal, Francia) como si tuvieran riesgo.
- Leer el disco externo en bucle: una sola lectura por variable y día para todo el
  cuadrado.

## Restricciones

- El disco externo lo comparte iberfire-9b, que regenera parches y entrena varios días.
  Consultas sueltas sí; nada masivo.
- Entrega del TFG el 20-12-2026.
- La ConvLSTM reentrenada (`models/negv3/`) llega en dos o tres días y cambiará
  probabilidades y cortes: nada de este diseño fija cifras del modelo actual. Todo sale
  de la respuesta de la API y del checkpoint servido.
- El cuadrado lee con el mismo contrato que la consulta de celda:
  `inference.contrato_del_modelo()` (relleno, CORINE por año, retardo de la vegetación).

## Caminos considerados (los eligió Erick)

| | Qué es | Qué cuesta |
|---|---|---|
| 1 · Todo de una vez | Una consulta devuelve celda y cuadrado juntos, a los ~6-8 s | 6-8 s de pantalla quieta |
| **2 · Primero la celda, luego el cuadrado** (elegido) | La consulta de celda de siempre llena el panel; después, una consulta nueva pinta el cuadrado | Dos peticiones; la de celda no se toca |
| 3 · El cuadrado aparece por filas | Las celdas se pintan según se calculan | Conexión abierta con la API (streaming): más código y más modos de fallo a días de la entrega |

## El diseño

### Flujo

1. El usuario pincha (o escribe coordenadas, o elige un incendio). Sale la consulta de
   celda de siempre (`POST /predict/ignition`); el panel se llena como ahora.
2. **A la vez**, el frontend pide el cuadrado (`POST /predict/ignition/alrededor`,
   mismos `lat`, `lon`, `date`). Como el cálculo del cuadrado va en un hilo aparte (ver
   la API), la consulta de celda no espera detrás de él y llega antes (1-5 s frente a
   ~6-8 s). Pedirlo después habría sumado los dos tiempos. Si la consulta de celda da
   aviso, el resultado del cuadrado se ignora aunque llegue.
3. Mientras se calcula: en el mapa, un rótulo «Calculando el alrededor…»; en el panel,
   la sección del cuadrado con ese mismo texto.
4. Llega el cuadrado: se pinta en el mapa y se rellena la sección del panel.
5. Si el usuario consulta otra cosa antes, la respuesta del cuadrado viejo se descarta
   (el mismo contador de consulta vigente que ya usa `Tablero.tsx`), y lo pintado se
   borra al empezar la consulta nueva.

### La API: `POST /predict/ignition/alrededor`

Entrada: la misma que `/predict/ignition` (`lat`, `lon`, `date` = día que se predice), con
la misma validación (`consulta.validar`) y el mismo desplazamiento de la ventana
(`ventana_de`).

Cómo se calcula:
- Se sitúa la celda central como hoy (`situar`, `en_espanya`). Si la central está fuera
  de España, el mismo aviso que la consulta de celda.
- Se lee **un bloque de 74 × 74** (64 + 10) centrado en la celda central, una vez por
  variable y día, con la misma fuente (`fuente_para`) y la misma lectura
  (`_read_feature_block`) que usa `get_ignition_tensor`. Lo que cae fuera del cubo, NaN,
  rellenado como hoy.
- La meteorología: **una** petición a Open-Meteo, la del punto central, difundida a todo
  el bloque, igual que ya se difunde a los 64 × 64 del parche de la consulta de celda.
- Transformación, relleno de NaN (con la política del checkpoint) y normalización, una
  sola vez sobre el bloque entero, en el mismo orden que `get_ignition_tensor`.
- Los 121 parches son las ventanas de 64 × 64 del bloque centradas en cada celda; se
  sacan como vistas, sin copiar, y pasan al modelo en lotes (32 es el tamaño medido).
- Celdas fuera de España (`is_spain`): no se evalúan y van sin valor (`null`), no a cero.
- El cálculo pesado va fuera del bucle de eventos (`run_in_executor` o equivalente), para
  que la API siga atendiendo mientras tanto.
- **En CPU**, como la consulta de celda (`get_ignition_model` carga en CPU). La GPU (MPS)
  la ocupa el entrenamiento de iberfire-9b durante días. Medido: 38 ms por celda en CPU
  en lotes de 32 (lotes de 128 van peor, 65 ms), así que 121 celdas son ~4,6 s de
  modelo más la lectura.
- **La celda central se evalúa sola, en un lote de 1**, igual que la consulta de celda:
  así su probabilidad es idéntica bit a bit y no depende del tamaño de lote. Las otras
  120 van en lotes de 32.
- Si llega una petición de cuadrado nueva mientras se calcula otra, la vieja se abandona
  entre lotes (una a la vez; la nueva manda).
- Los fallos de lectura del cubo se traducen igual que en la consulta de celda
  (`_tensor_de`: disco desconectado, lectura fallida).

Respuesta (nombres orientativos; el constructor los ajusta al estilo de `consulta.py`):

```
{
  "lado": 11,
  "cortes": {...},                 # los mismos que la consulta de celda
  "fecha_objetivo": "...", "ultimo_dia_ventana": "...", "ruta": "cubo" | "en vivo",
  "centro": {"fil": ..., "col": ...},
  "celdas": [{"fil": ..., "col": ..., "probabilidad": 0.83 | null, "nivel": "moderado" | null}, ...]
}
```

Las esquinas de cada celda no viajan: el frontend las calcula de `fil` y `col` con el
origen y la convención de borde de `lib/laea.ts` (hace falta una función que dé las
esquinas a partir de los índices; hoy `bordesCelda` parte de lat/lon).

El resumen (reparto, máximo, media) lo calcula el frontend con las celdas.

### El mapa

- Cada celda evaluada, un polígono con la rejilla real (girada), relleno según su nivel
  y trazo fino de tinta. Al pasar el ratón: «0,831 · moderado, con el tiempo del punto
  consultado». Pinchar una celda del cuadrado es una consulta nueva en esa celda, que pide
  el tiempo de su propio punto: su cifra puede no ser la que tenía en el cuadrado, y el
  rótulo del ratón ya lo avisa.
- La celda consultada, trazo grueso de tinta con halo blanco (como ahora).
- El borde del cuadrado, trazo de tinta.
- Al llegar el cuadrado, el mapa encuadra los 11 km si no se veían enteros.
- Celdas sin valor (fuera de España): sin relleno.
- Leyenda de los cuatro niveles con sus cortes, sacados de la respuesta.

**El color, pendiente de verificar con datos reales.** Con los cortes del modelo actual
(0,325 / 0,924 / 0,989) es probable que en verano casi todo el cuadrado caiga en
«moderado» y salga de un solo color justo cuando más interesa. Propuesta de partida: el
color del nivel, con la intensidad del relleno según la probabilidad dentro del nivel. Se
decide así: en cuanto exista el endpoint, se sacan los cuadrados reales de dos o tres
sitios y fechas (uno de agosto, uno de invierno, uno en la costa) y se le enseñan a Erick
con la variante por nivel y la de intensidad. Él elige antes de cerrar lo visual.

### El panel

Después del resultado de la celda (cifra, nivel, escalones, frase de origen, avisos):

- **«Alrededor: N celdas de 1 km (11 × 11 km)»**, donde N son las celdas de España
  evaluadas. Si hay celdas fuera de España: «M celdas caen fuera de España y no se
  evalúan.»
- Una barra con el reparto por nivel y, debajo, una fila por nivel: «Moderado, desde
  0,325 · 94 celdas · 78 %».
- «La celda con más riesgo: 0,998, a 5 km al noreste.» (distancia en km enteros desde
  la central, rumbo en ocho direcciones). La frase no se pincha: consultarla daría otra
  cifra (otro tiempo) y en la defensa parecería que no cuadra.
- «Media del cuadrado: 0,61.»
- **Una frase que diga qué enseña el cuadrado:** «La meteorología es la misma en todo el
  cuadrado (la del punto consultado): lo que cambia de una celda a otra es el terreno, la
  vegetación, la humedad del suelo, la temperatura de superficie y el FWI.»
- Las 13 lecturas de condiciones de la celda pasan a ir plegadas, con un botón
  «Condiciones de la celda consultada (13 lecturas)».
- Si el cuadrado falla: un aviso en esa sección; el resultado de la celda se queda.

### El nombre: PIRA

Erick, 04-12: el sistema se llama **PIRA** (*Predicción de Ignición y Riesgo de Avance*),
como en la memoria (`introduccion.tex`; `desarrollo.tex` lo anota: «IberFire» designa
únicamente el datacubo). En la web:

- Cabecera del panel: «PIRA» y, debajo, «Predicción de Ignición y Riesgo de Avance».
- El `<title>` de la página y el README de `src/web`: PIRA.
- Se queda «IberFire» donde nombra los datos: «Datos del datacubo IberFire…» y las
  procedencias («IberFire, dato fijo», «IberFire, último día del cubo…»).

### Qué enseña de verdad el cuadrado

Las 121 celdas comparten meteorología y calendario. Lo que varía entre ellas: estáticas
(relieve, ocupación del suelo, distancias, población, Natura 2000), satélite (NDVI, LAI,
SWI, LST) y FWI. En días de 2025-2026 el satélite es el último descargado (hoy, 31-12-2024),
así que el cuadrado enseñará sobre todo el patrón del terreno. Por eso la frase del panel
es obligatoria, no adorno.

## Quién lo construye

iberfire-26, en `feat/interfaz-prueba`: toca los mismos ficheros que ya lleva
(`data_fetcher.py`, `consulta.py`, `main.py`, `MapaContainer.tsx`, `Collar.tsx`,
`lib/api.ts`), y un worktree aparte acabaría en conflictos. La web y la API las sirve
iberfire-7b desde ese worktree; al terminar, se reconstruye y se reinicia.

## Pruebas que tiene que haber

- El tensor de la celda central del lote es idéntico, valor a valor, al de
  `get_ignition_tensor` para el mismo punto y día (con el mismo contrato), y su
  probabilidad coincide con la de `/predict/ignition`.
- Para dos o tres celdas no centrales, su parche del lote es idéntico al de
  `get_ignition_tensor` llamado en el centro de esa celda (salvo la meteorología, que en
  el lote es la del punto central: el test la fija igual).
- Punto en la costa: las celdas de mar van `null` y no cuentan en el reparto.
- Punto cerca del borde del cubo: el bloque se rellena y la central sigue coincidiendo.
- La API atiende una consulta de celda mientras calcula un cuadrado.
- Frontend: el cuadrado se pide solo tras una respuesta de celda buena; una respuesta de
  cuadrado vieja se descarta; un fallo del cuadrado no borra el resultado de la celda; el
  resumen del panel (reparto, máximo con distancia y rumbo, media) sale bien de unas
  celdas dadas.
- Tiempo: medir y anotar cuánto tarda en el portátil una consulta del cubo y una en vivo.

## Si va justo de tiempo, se cae en este orden

1. Encuadrar el mapa al llegar el cuadrado.
2. Plegar las 13 lecturas (se quedan desplegadas debajo).
3. Abandonar un cuadrado viejo en el servidor entre lotes (el frontend lo sigue
   descartando).

Lo que no se cae: el cuadrado, la celda central coincidente, la frase de qué enseña, el
cálculo fuera del bucle de eventos y el descarte de respuestas viejas.

## Decisiones de iberfire-7b (no de Erick), corregibles

- Pedir el cuadrado a la vez que la celda, con el cálculo en un hilo aparte.
- CPU para el cuadrado, como la celda; la central en un lote de 1 para que coincida bit
  a bit.
- Que el frontend calcule las esquinas y el resumen.
- La frase sobre la meteorología y su texto, y el rótulo del ratón «con el tiempo del
  punto consultado».
- Plegar las 13 lecturas.
- Que pinchar una celda del cuadrado sea una consulta nueva, y que la frase de la celda
  con más riesgo no se pinche.
- La propuesta de color de partida (nivel con intensidad), pendiente de datos reales.

Más adelante, cuando el entrenamiento de iberfire-9b deje libre la GPU, se puede medir
servir el modelo en MPS (~25 ms por celda); eso cambia también la consulta de celda y
queda fuera de este diseño.

## Lo que queda para quien lo construya

Nombres exactos de campos y funciones; el tamaño de lote final; cómo se reparte el código
entre `data_fetcher.py` y un módulo nuevo; el estilo del rótulo de «Calculando…»; el
comportamiento por debajo de 900 px. Hay que actualizar `src/web/README.md`,
`docs/memoria_ruta_en_vivo.md` si cita la API, y avisar a iberfire-dc, que escribe
`docs/memoria/anexo_web.tex`.
