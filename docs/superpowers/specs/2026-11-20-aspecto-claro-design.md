# Aspecto claro de la web de prueba («Carta»)

Fecha: 20-11-2026. Rama: `feat/interfaz-prueba`. Sustituye a la decisión M5 de
`2026-11-20-interfaz-prueba-modelo-design.md` (conservar el lenguaje visual del 21-09)
y a su regla de color. El comportamiento de aquel diseño sigue entero.

## Por qué

Erick vio la web terminada y la rechazó: «no me gusta la interfaz, no es bonita, ni
agradable». Preguntado por qué: «la oscuridad, lo poco legible, la fuente». El aspecto
lo había aprobado el constructor por delegación, sin que él lo viera.

Se le enseñaron tres maquetas con datos reales y eligió la **A · Carta**. La maqueta es
la referencia visual de este diseño:
`docs/superpowers/specs/2026-11-20-aspecto-claro-maqueta.html` (se abre en el navegador;
arriba se cambia de propuesta y de ejemplo).

## Qué se quiere

- **Claro.** Panel blanco, texto negro verdoso, mapa de base claro.
- **Legible.** Ningún texto por debajo de 14,5 px; el cuerpo, a 17 px. Contraste de 7:1
  en el texto principal y de 4,5:1 como mínimo en el secundario.
- **Otra fuente.** Source Sans 3 en lugar de Archivo.
- La web la van a ver su tutor y un tribunal, y sus capturas van impresas en la memoria.

Fuera de alcance: la API, el contrato, las rutas de datos, la lógica de la consulta, las
capas que existen y lo que hace cada una. No hay modo oscuro ni conmutador de tema.

Sería un fracaso aunque funcione: texto gris claro sobre blanco, letra pequeña «porque
cabe más», o color usado como adorno. El color es del nivel de riesgo; lo demás, tinta.

## Caminos considerados

| | Qué es | Qué cuesta |
|---|---|---|
| **A · Carta** (elegida por Erick) | Panel blanco, tinta, mapa base del IGN, Source Sans 3 | El mapa del IGN trae su propio color; las capas van en tinta para no competir |
| B · Niebla | Gris muy claro, bloques redondeados, el resultado tiñe su bloque, Figtree | Más amable, pero el mapa gris dice menos del terreno y se parece a cualquier panel |
| C · Ortofoto | Imagen aérea a pantalla completa y panel flotante, Lexend | La más vistosa; el mapa es oscuro por naturaleza, que es lo que se rechazó |

## El diseño

### Colores y letra

| Nombre | Valor | Uso |
|---|---|---|
| papel | `#ffffff` | fondo del panel |
| tinta | `#17201b` | texto principal, filetes fuertes, trazos del mapa |
| tinta media | `#404b45` | etiquetas de campo, frase de origen |
| tinta suave | `#505c55` | texto secundario (6,9:1 sobre blanco) |
| línea | `#dfe4e0` | separadores de fila |
| borde de campo | `#808b85` | borde de los campos (3,5:1; era `#98a39c`, que no llegaba a 3:1) |
| monte | `#1e5b3c` | el botón «Consultar», con texto blanco |
| bajo / moderado / alto / extremo | `#24804f` / `#e2b224` / `#e37a2b` / `#c42d1f` | solo el nivel de riesgo |
| texto sobre el nivel | blanco / `#2e2400` / `#2b1200` / blanco | la etiqueta del nivel |
| aviso | fondo `#fdf3d6`, línea `#d9a514`, texto `#4a3300` | lecturas antiguas |
| procedencia antigua | `#7a5200`, seminegrita | la fuente de una lectura antigua |

Source Sans 3 (400, 600, 700), cargada con `next/font/google`. Cifras tabulares en los
valores. Tamaños: cuerpo 17 px; título 32 px; la cifra, 80 px en negrita; nivel 22 px;
escalones 16 px con el umbral a 14,5 px; títulos de grupo 17,5 px; filas 17,5 px;
procedencias 15,5 px.

### El panel (412 px, a la izquierda)

De arriba abajo, con los textos en frase normal (sin mayúsculas sostenidas y sin
cadenas unidas por puntos medios):

1. **Cabecera.** «IberFire» y, debajo, «Riesgo de ignición de incendios forestales».
2. **Consulta.** Etiquetas encima de cada campo: «Fecha», «Latitud», «Longitud». Botón
   «Consultar» a todo el ancho. Debajo: «También puedes pinchar en el mapa.»
3. **Antes de la primera consulta**, en el sitio del resultado: «Pincha un punto del mapa
   o escribe sus coordenadas para ver la probabilidad de ignición de esa celda.»
4. **Resultado**, separado por un filete de tinta de 2 px:
   - «Probabilidad de ignición» y la fecha escrita entera: «sábado, 10 de agosto de 2024».
   - La cifra con tres decimales y, a su lado, el nivel en una etiqueta del color del
     nivel.
   - **Cuatro escalones iguales**, siempre los cuatro con su nombre y su umbral: «Bajo,
     hasta 0,325», «Moderado, desde 0,325», «Alto, desde 0,924», «Extremo, desde 0,989».
     El escalón del nivel va en negrita con su barra de color entera y más gruesa; los
     otros, con la barra al 30 %. Los umbrales salen de los cortes de la respuesta.
     Desaparecen la barra continua y la aguja: con cortes tan desiguales solo cabían dos
     rótulos.
   - Una frase de origen. Cubo: «Datos del datacubo IberFire; la meteorología, de
     Open-Meteo. El modelo ha visto los tres días anteriores, hasta el 9 de agosto de
     2024.» (La primera versión decía solo «Datos del datacubo IberFire.»; la revisión
     la corrigió: en esa ruta la meteorología también se pide a Open-Meteo.) En vivo: «Datos en vivo: meteorología
     de Open-Meteo y el último dato disponible de cada índice. El modelo ha visto los tres
     días anteriores, hasta el 19 de noviembre de 2026.»
   - Si hay lecturas antiguas, un aviso con fondo ámbar claro y línea a la izquierda: «5 de
     las 13 lecturas tienen más de 10 días. La más antigua es de hace 688 días. Están
     marcadas más abajo.» En singular: «1 de las 13 lecturas tiene más de 10 días: es de
     hace 688 días. Está marcada más abajo.»
5. **Condiciones de la celda.** Un título y tres grupos (Meteorología, Terreno, Satélite e
   índices). Cada grupo, su nombre subrayado con un filete de tinta. Cada fila, el nombre a
   la izquierda y el valor con su unidad a la derecha.
   - **Procedencia.** Si todas las lecturas del grupo comparten procedencia y ninguna es
     antigua, se escribe una vez, a la derecha del nombre del grupo. Si no, bajo cada fila.
   - Se escribe «fuente, fecha»: «Open-Meteo, archivo, 9 ago 2024»; «IberFire, dato fijo»;
     de respaldo, «IberFire, último día del cubo, 31 dic 2024, hace 688 días». La
     antigüedad se escribe desde el primer día («hace 5 días») y se resalta pasados diez.
   - Nombres para quien no conoce las siglas: Temperatura, Humedad mínima, Viento,
     Dirección del viento, Precipitación, Elevación, Bosque, Riesgo meteorológico (FWI),
     Vegetación (NDVI), Área foliar (LAI), Humedad del suelo, 1 día (SWI), Humedad del
     suelo, 20 días (SWI), Temperatura de superficie (LST). Se asignan en el frontend por
     la clave de la variable; una clave desconocida enseña la etiqueta de la API.
6. **Pie.** «La rejilla es la del modelo: celdas de 1 km en la proyección europea LAEA
   (EPSG:3035). Al acercar el mapa se ve girada respecto al norte.»

Estados: mientras consulta, «Consultando el modelo…»; un aviso de la API, en un recuadro
con línea roja a la izquierda y el texto en tinta.

### El mapa

- Base: el mapa del Instituto Geográfico Nacional
  (`https://www.ign.es/wmts/ign-base`, capa `IGNBaseTodo`), con la atribución que piden sus condiciones de uso, «© Instituto
  Geográfico Nacional, CC BY 4.0 scne.es», y sin el prefijo de Leaflet. Si el servicio
  no responde, un aviso lo dice: «El mapa de base del IGN no responde. Se puede consultar
  escribiendo las coordenadas.» Se van las teselas oscuras de Esri.
- Capas en tinta: la celda consultada, trazo de 2 px; el anillo que la marca con zoom
  bajo, de 11 px de radio con un halo blanco debajo; los incendios registrados, trazo de
  1,2 px y relleno de tinta al 30 %; las anomalías térmicas, puntos de tinta con borde
  blanco; la rejilla, líneas de tinta al 35 %.
- Los tres conmutadores de capa, abajo a la izquierda del mapa, como casillas con fondo
  blanco y borde de tinta: «Rejilla de 1 km», «Anomalías térmicas, 24 h» e «Incendios de
  2023 y 2024». Siguen siendo botones con `aria-pressed`; la casilla se dibuja.

## Decisiones del constructor (no de Erick)

Erick eligió la maqueta A. Estas las tomé yo al escribirla o al pasarla a la web, y se
pueden corregir: los nombres largos de las variables; la procedencia agrupada; los cuatro
escalones iguales en lugar de la barra continua; la fecha escrita entera; las capas del
mapa en tinta; las anomalías térmicas como puntos; el pie que explica la rejilla; el texto
para antes de la primera consulta; los conmutadores como casillas dibujadas.

## Lo que queda para quien lo construya

El espaciado exacto; el comportamiento por debajo de 900 px de ancho (el panel arriba y
el mapa debajo); el foco visible del teclado; cómo se reparten los estilos en
`globals.css`. Las clases de las capas del mapa van como propiedad directa `className`,
nunca dentro de `pathOptions`.

Hay que actualizar los tests que fijan textos o clases, y las frases de
`docs/memoria_ruta_en_vivo.md` y de `src/web/README.md` que citan textos de la interfaz o
describen su aspecto. Las capturas de `reports/figures/web/` se rehacen al acabar.
