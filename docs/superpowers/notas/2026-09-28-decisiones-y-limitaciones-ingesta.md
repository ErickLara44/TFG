# Ingesta 2025-2026: decisiones que hay que declarar y limitaciones conocidas

Registro de las decisiones tomadas al construir la cadena de ingesta que extiende el
datacubo IberFire mas alla de su final publicado (2024-12-31). Lo que va aqui es lo que
**no se deduce leyendo el codigo**: por que se eligio una via y no otra, que se midio para
decidirlo, y que queda sin resolver.

Rama: `feat/ingesta-2025-2026`. Spec: `docs/superpowers/specs/2026-09-25-test-2025-2026-design.md`.

---

## 1. Limitaciones que deben aparecer en la memoria

### 1.1 Cambio de producto en la temperatura superficial (LST)

La coleccion que uso el cubo original (`clms_lst_global_5km_hourly_v2_nc`) deja de
publicarse antes de que se cierre la ventana 2025-2026. La cadena nueva usa
`clms_lst_global_3km_hourly_v3_nc`. **No es el mismo producto**: cambia la resolucion
(5 km -> 3 km) y la version del algoritmo (V2 -> V3).

Consecuencia que hay que declarar: las estadisticas de normalizacion del modelo se
calcularon sobre LST V2, y la spec prohibe -- con razon -- recalcularlas con datos de test.
Asi que un LST V3 sesgado respecto a V2 se normaliza durante toda la ventana con
estadisticas que no le corresponden.

Mitigacion implementada: la puerta de validacion mide la desviacion V3-vs-V2 sobre los
meses de control de 2024 y, si supera 0,25 sigma, imprime un aviso que exige declararlo.
El numero concreto saldra cuando la puerta corra.

### 1.2 Sesgo sub-celda en la georreferenciacion

`src/grid.py` adopta la convencion de BORDE (`ds.x[0]` es el borde izquierdo de la celda).
Su propia cabecera es honesta: **no esta demostrado** que los ejes del datacubo sean bordes;
se adopto porque es la convencion con la que se construyo `is_fire_firms` y, con ella, los
131.733 parches de entrenamiento. Cambiarla los invalidaria.

Evidencia que acota el riesgo: la correlacion cruzada de `is_fire_firms` contra el
`is_fire` del datacubo sobre los 12 dias mas activos tiene el pico en (0,0). No hay
desplazamiento de celda entera. Un sesgo sub-celda no es resoluble por ese metodo y queda
como limitacion declarada.

### 1.3 Todo el codigo esta validado solo con datos sinteticos

344 tests en verde, pero la cadena **no se ha ejecutado nunca contra las fuentes reales**:
falta implementar `proveer_mes` en los tres modulos de descarga, que requiere una cuenta de
CDSE. La puerta de validacion de 2024 existe precisamente para que esa primera ejecucion no
sea un acto de fe, pero hasta que corra no hay evidencia empirica de que la reproduccion
sea comparable con el cubo publicado.

### 1.4 Meses parciales en el borde de cobertura

Las fuentes tienen retardo (ERA5-Land, varios dias; los productos de vegetacion, mas). El
panel NRT de julio-septiembre de 2026 caera necesariamente sobre meses a medio cubrir. Los
ficheros de descarga llevan el ultimo dia cubierto en el nombre, asi que se rehacen solos
cuando la fuente avanza; **el fichero mensual del cubo no**, y hay que borrarlo a mano para
que se reconstruya. Documentado en `scripts/construir_cubo.py`.

---

## 2. Decisiones no obvias, con lo que se midio para tomarlas

### 2.1 La humedad relativa NO se recorta a 100

Medido sobre el cubo publicado: `RH_max` alcanza **100,0138**, con 21.578 valores por
encima de 100 sobre 37.460.112 (0,0576 %). `RH_min` no pasa de 99,3020 en ningun punto.
Coincide con la asimetria del registro del proyecto (`RH_max` declara vmax = 101,0;
`RH_min`, 100,0).

Conclusion: la cadena original no recortaba, y la nueva tampoco debe hacerlo. Recortar
aplanaria esas celdas, y una puerta basada solo en correlacion nunca lo habria detectado.

Es ademas coherente con el principio general de esta cadena: **la ingesta no recorta**. El
recorte es cosa de `apply_transform`, al leer. El cubo publicado contiene valores de
relleno crudos del sensor por el mismo motivo.

### 2.2 La precipitacion no se descarga de donde parecia

El catalogo del CDS dice textualmente que la coleccion de estadisticas diarias
(`derived-era5-land-daily-statistics`) **omite las variables acumuladas**. La precipitacion
solo existe en la coleccion horaria.

Y ahi hay una trampa: ERA5-Land acumula desde las 00 UTC, asi que el total diario correcto
es el valor acumulado en el **ultimo paso del dia**, nunca la suma de los pasos horarios.
Sumarlos cuenta la misma agua varias veces. En un modelo de incendios la lluvia es la senyal
mas fuerte hacia "no hay fuego": inflarla no es un error cosmetico.

El paso que cierra el dia D es el 00:00 del dia D+1, que cae fuera del mes. Como el CDS
construye el producto cartesiano de anyo x mes x dia x hora, no se puede pedir en la misma
peticion sin arrastrar el mes siguiente entero (~260 MB/mes). Por eso se hacen **dos
peticiones horarias** por mes.

### 2.3 La expansion decadal es un escalon, no una interpolacion

Medido sobre el cubo publicado: en 40 dias desde 2024-05-05, NDVI cambia exactamente el
07, el 17 y el 27 de cada mes, y se mantiene constante entre medias. Es una funcion escalon
con los puntos de corte decadales, no una interpolacion lineal.

La expansion tampoco extrapola: si los dias pedidos no estan flanqueados por observaciones
decadales a ambos lados, la cadena **se para** en vez de rellenar hacia el borde. Un relleno
asimetrico inventaba valores al principio de la serie (medido: 5 dias antes, 0 despues).

### 2.4 `t2m_range` se reproduce DESPLAZADA, a proposito

El cubo publicado guarda la amplitud termica diaria desplazada −273,15 (un artefacto del
codigo de su autor). Medido: valores crudos de −272,540 a −252,998, que sumando 273,15 dan
0,610 a 20,152 °C. El registro del proyecto lo declara asi (`vmin=−275`, `vmax=−250`,
`Transform.OFFSET_K`) y lo corrige aguas abajo.

Escribir la amplitud fisicamente correcta romperia el canal en silencio. Se reproduce el
desplazamiento.

### 2.5 Los ejes proyectados no son separables

El cubo es EPSG:3035. Una fila de `y` constante **no** es una fila de latitud constante:
entre el borde oeste y el este de la misma fila la latitud cambia 1,89° (~190 km). Cualquier
remallado que trate los ejes como separables en (fila, columna) esta mal por esa cantidad.

Medido sobre la rejilla real: las esquinas NO y NE de la fila 0 estan a lat 43,485 y 45,379.

### 2.6 El recuadro de descarga cubre la REJILLA, no "Espanya"

Medido: la envolvente real de la rejilla es lat 35,461..45,379 y lon −10,591..4,872. El
recuadro que se pedia originalmente ([44,5 N, −10,0 W, 35,0 S, 5,0 E]) dejaba **45.060
celdas de 1.092.960 fuera (4,12 %)** -- 40.175 por el norte y 4.885 por el oeste -- que se
rellenaban en silencio con el valor del borde, traido de hasta 1° de distancia.

El criterio correcto es "cubre la rejilla del cubo", no "cubre Espanya". El recuadro es
ahora [46,0, −11,0, 34,5, 5,5].

### 2.7 La puerta no se fia solo de la correlacion

La correlacion de Pearson es invariante bajo transformacion afin positiva: da exactamente
1,000000000 para Kelvin en vez de grados Celsius, Pascal en vez de hectopascal, y metros en
vez de milimetros. Son las tres conversiones que ERA5-Land exige.

Por eso el criterio son **tres** condiciones y no una: correlacion, sesgo acotado al 1 % del
rango de la variable, y ratio de desviaciones tipicas dentro del 5 %. El sesgo caza el error
de Kelvin; el ratio caza los de Pascal y metros (en un mes seco el sesgo de la precipitacion
no bastaria). Se reportan ademas MAE y percentiles del error, como diagnostico que no corta.

El umbral del 1 % es uniforme a proposito, aunque eso ate tambien a SWI y LST. Aflojarlo
para ellas seria especular sobre datos que nadie ha visto. Una puerta que para es
recuperable; una que deja pasar un error de unidades, no.

---

## 3. Verificado y descartado

- **No hay fuga del conjunto de test.** `scripts/compute_ignition_stats.py` genera con
  2012-2020 por defecto, con un comentario explicito sobre no contaminar la normalizacion.
  Las estadisticas que usan los umbrales en sigmas son de entrenamiento puro.
- **`is_spain` es estrictamente binaria** (medido: 2 valores distintos, 0 y 1; cero celdas
  donde `.astype(bool)` y `> 0.5` difieran). El codigo usa `> 0.5` por coherencia con el
  resto del proyecto, no porque hiciera falta.
- **Los perimetros de EFFIS con fechas existen**: `~/Erick/Uni/TFG/EFJ/fe.json` (2017 ->
  2025-09-26, 1.217 incendios de 2025). El geojson del repo es un derivado que perdio las
  fechas y no sirve para nada que dependa del tiempo.
