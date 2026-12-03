La interfaz de prueba y su ruta en vivo: texto para `desarrollo.tex`
====================================================================

Para la sesión que lleva `desarrollo.tex` (PENDIENTE de la línea ~841, tarea D2
del plan de entrega). Este documento recoge lo que hay que declarar y un
borrador en LaTeX. No se ha tocado ningún `.tex`. La rama es
`feat/interfaz-prueba`, sin fusionar en `feat/ingesta-2025-2026`. Los datos son
del 20-11-2026.

Estado de los datos el día de las capturas
------------------------------------------

Salida literal de la lectura del almacén local de datos posteriores al cubo, el «recorte» (17:45 del 03-12-2026):

```
NDVI        23 ficheros 2024-12-09 .. 2024-12-31
LAI         23 ficheros 2024-12-09 .. 2024-12-31
SWI_001      3 ficheros 2024-12-29 .. 2024-12-31
SWI_020      3 ficheros 2024-12-29 .. 2024-12-31
LST          3 ficheros 2024-12-29 .. 2024-12-31
FWI        686 ficheros 2024-12-29 .. 2026-11-14
177 MB
```

Qué significa:

- Las cinco variables de satélite (NDVI, LAI, SWI a dos profundidades y LST)
  solo tienen días del propio cubo, hasta el 31-12-2024: los tres últimos, y de
  NDVI y LAI también los veinte anteriores (ver más abajo). El relleno
  de Copernicus (CLMS) no se ha podido lanzar porque faltan las credenciales de
  descarga (`CDSE_USERNAME` y `CDSE_PASSWORD`, de CDSE, el Copernicus Data Space Ecosystem); el token de cliente que hay en
  `.env` sirve para consultar el catálogo, pero el servicio de descarga lo
  rechaza con `401 DAT-ZIP-609`.
- El FWI (índice meteorológico de riesgo de incendio) de CEMS, el servicio de
  emergencias de Copernicus, está bajado entero: los tres días del cubo y, a
  continuación, del 01-01-2025 al 14-11-2026. Hasta el 31-08-2026 es el producto
  consolidado, el mismo del cubo; desde el 01-09-2026 el consolidado todavía no
  existe y se usa el producto intermedio de CEMS, que la interfaz rotula como
  «CEMS, intermedio». El 14-11-2026 era el último día que servía Copernicus el
  20-11-2026 (ver
  más abajo el aviso de que el producto deja de actualizarse).

El límite de fondo
------------------

Mientras el relleno de satélite no se haga, para cualquier fecha de 2025-2026 el
modelo recibe NDVI, LAI, humedad del suelo (SWI) y temperatura de superficie
(LST) del 31 de diciembre de 2024, es decir, de pleno invierno. Una consulta de
verano entró al modelo con una LST de 4,6 °C y un FWI de 4,2; el FWI era
entonces el del 31-12-2024 porque aún no se había bajado ningún mes posterior.
Hoy el FWI llega hasta el 14-11-2026, de modo que una consulta de 2025-2026 usa
el FWI de su fecha y no el de diciembre: el 20-11-2026, una misma celda de
Zamora dio 0,074 para ese día (FWI de 0,0, del 14-11) y 0,747 para el
10-08-2026. Las cuatro variables de satélite siguen siendo las de diciembre de
2024. Por eso, lejos de esa fecha, la cifra de la ruta en vivo no es fiable. La
interfaz no lo esconde: de cada lectura enseña la fuente, la fecha del dato usado
y su antigüedad (junto a la lectura o, si todo un grupo comparte procedencia,
junto al nombre del grupo), y la resalta pasados diez días (`UMBRAL_ANTIGUEDAD_DIAS = 10`
en `src/web/lib/procedencia.ts`; en las capturas, «IberFire, último día del cubo,
31 dic 2024, hace 688 días»). Además, junto a la cifra, un aviso las cuenta:
«5 de las 13 lecturas tienen más de 10 días. La más antigua es de hace 688
días. Están marcadas más abajo.»

El relleno no resuelve del todo el problema. El catálogo de Copernicus, medido
el 20-11-2026 con `scripts/recorte_clms.py --listar`, llega solo hasta el
01-09-2026 para NDVI y LAI, el 16-09-2026 para SWI y el 21-09-2026 para LST.
Lleva parado desde entonces: son prácticamente las mismas fechas que ya tenía
el 28-09-2026 (el SWI, un día más). El mismo listado da el tamaño del relleno:
unos 841 GB de descarga (148 de NDVI, 351 de LAI, 6 de SWI y 335 de LST, en
15.929 ficheros), de los que el almacén solo guarda el recorte de la Península.
Aunque el relleno se haga, una consulta
de finales de 2026 seguirá usando satélite de septiembre de 2026 o anterior, y
cuanto más se aleje la fecha, más antiguo será el dato. La interfaz declara esa
antigüedad en cada lectura.


Diferencias entre la ruta en vivo y los datos de entrenamiento
--------------------------------------------------------------

La interfaz consulta el modelo de ignición por dos rutas. La del datacubo
(ventana de entrada que acaba el 31-12-2024 o antes) usa los datos del cubo con
los que se entrenó y evaluó, salvo la meteorología, que también se pide a
Open-Meteo; necesita el disco externo, y sin él la interfaz lo
dice. La ruta en vivo (ventana posterior) no reproduce el experimento: estas
son sus diferencias, una por una.

| Entrada | En el entrenamiento (cubo) | En la ruta en vivo |
|---|---|---|
| Estáticas (14) | CLC 2018, población 2020, relieve, distancias | las mismas: `data/datacube_static.nc` es una copia comprobada de las del cubo (las 16 variables, los ejes y `end_date` coinciden) |
| Meteorología (13 canales) | ERA5-Land (en la ruta del cubo la API ya la pide a Open-Meteo) | Open-Meteo: su archivo de reanálisis y, para los días que el archivo no tenga completos, su pronóstico (acepta fechas de hasta 92 días atrás, pero, medido el 20-11-2026, más allá de las últimas semanas devuelve los valores vacíos; la API comprueba cada día campo a campo). Cada registro dice de cuál de los dos sale. Si falta algún dato, la API lo dice y no rellena |
| FWI | CEMS, consolidado | el mismo producto de CEMS hasta el 31-08-2026 y, desde el 01-09-2026, su versión intermedia (el consolidado aún no existe para esos meses), descargado del servicio de datos de emergencias de Copernicus (EWDS) con su retraso de publicación: se sirve el último dato en o antes del día, con su fecha. Nunca un FWI calculado con la meteorología de la consulta |
| NDVI y LAI | CLMS 300 m, decadal. El cubo los expandió a diario por vecino más próximo desde el inicio de la decena, lo que puede dar un valor con observaciones posteriores al día | en el almacén se fechan por el ÚLTIMO día de su decena (10, 20 o fin de mes) y se sirve el último en o antes del día consultado, es decir, el último compuesto ya terminado. Va con 0 a 10 días de retraso o más; es lo correcto para servir, pero desplaza la variable respecto a cómo se entrenó |
| SWI | CLMS V3 | CLMS V4, recalibrado: mismo dinamismo, y entre 0,4 y 0,7 desviaciones típicas de diferencia en el extremo seco |
| LST | CLMS 5 km (V2) | CLMS 3 km (V3): el producto de 5 km dejó de publicarse el 01-06-2026 |
| Celdas sin pasada (SWI y LST) | — | las celdas sin pasada de satélite de un día se completan al leer con las de días anteriores, hasta 10; la procedencia que se enseña es la del dato realmente usado |
| `is_holiday` | del cubo | calculado con el mismo calendario de festivos por comunidad |
| Precisión de lo almacenado | float32 | enteros de 16 bits con escala (el error que estimó el plan al diseñar el almacén, de 0,002 a 0,005 desviaciones típicas, no se ha vuelto a medir) |

Una limitación más, que viene del propio servicio de Copernicus: el aviso que
acompaña a la descarga del FWI dice «On Monday, 16th November 2026, updates to
this dataset will cease until further notice. A new mars configuration is...»
(el registro conserva el texto truncado). Es decir, el producto del FWI deja de
actualizarse el 16-11-2026 hasta nuevo aviso. Para fechas posteriores la ruta en
vivo usará el último FWI disponible y lo dirá.

Umbrales sin medir
------------------

- La cobertura mínima del SWI para aceptar un día es 0,25. No está medida: el
  «46-73 %» que se citó al fijarla es una fracción mensual, no diaria. Hay que
  medirla con `--medir` antes de fiarse.
- Para NDVI y LAI se exige que el 0,50 de las celdas de España tenga dato en la
  decena cruda. Es más estricto que lo que hacía la ingesta (que lo aplica al
  mes ya expandido) y el registro no recoge ninguna medición que lo respalde.
- La media diaria de LST se escribe sin comprobar cobertura: un día con las 24
  horas vacías queda cerrado con todo NaN y no se rehace.
- El umbral de antigüedad para resaltar un dato en pantalla (diez días) es una
  elección de diseño, no una medida.

Lo que se cayó, y por qué
-------------------------

- **Subcapa de EFFIS reciente (2025-2026).** El diseño pedía el área quemada
  reciente del servicio público de mapas de EFFIS si respondía sin clave. El
  20-11-2026 el servicio responde 200 pero devuelve imágenes vacías (PNG
  transparente de 1.096 bytes) en las cuatro variantes probadas, así que se
  retiró. Las medidas están en
  `docs/superpowers/notas/2026-11-20-effis-reciente.md`. No se rellenó con otra
  fuente. Queda como decisión del autor usar el GeoJSON local de EFFIS, que trae
  2.671 perímetros de 2025-2026 hasta el 29-04-2026 (cifra medida al escribir el
  plan, no comprobada después); sería una capa estática.
- **Bloque de avance o propagación.** La interfaz solo
  sirve el modelo de ignición. El modelo de propagación vigente usa como estado
  inicial el fuego de FIRMS recortado a la huella de EFFIS, y esa huella no
  existe en una consulta real; en el diseño se decidió servir solo ignición y servirlo exigiría otra decisión de modelado. El
  endpoint `/predict/spread` sigue retirado.

Cambios respecto al diseño por decisiones tomadas al construir
--------------------------------------------------------------

- **La copia local lleva los tres últimos días del cubo (29, 30 y 31-12-2024) y
  no solo el último.** La ventana del modelo es de tres días; sin los tres,
  la primera fecha en vivo que recomienda la propia API (02-01-2025) fallaría.
  Comprobado contra la API real con el disco externo desmontado: esa consulta
  predice (0,4972, «moderado», antigüedad 1 día).
- **De NDVI y LAI lleva además los veinte días anteriores (del 09 al
  28-12-2024).** Los modelos reentrenados tras la auditoría del 03-12-2026 leen
  la vegetación con veinte días de retardo, porque el cubo asigna cada
  compuesto decenal a días anteriores a sus imágenes. En las tres primeras
  semanas en vivo esos días caen dentro del cubo; sin copiarlos, las consultas
  con fecha del 2 al 20 de enero de 2025 fallarían. Comprobado con el almacén
  real: con retardo de 20 días, una ventana que acaba el 04-01-2025 lee el NDVI
  del 15-12-2024. El modelo servido hoy no lleva retardo y no los usa.
- **La capa de focos de calor enseña solo los que caen en España.** Los 15
  focos del 20-11-2026 eran todos de dos complejos industriales, en
  Fos-sur-Mer (Francia) y Arzew (Argelia); enseñarlos como anomalías térmicas
  iba contra la premisa de la capa, y el modelo solo cubre España. Coste: los
  focos de Portugal tampoco se enseñan. La capa se rotula «anomalías térmicas
  24 h», no «incendios activos».
- **La procedencia de una celda rellenada es la del dato usado.** Si una
  celda de SWI o LST se completa con un día anterior, la hoja declara la fecha y
  la antigüedad de ese día y no las del compuesto del día consultado.
- **Las decenas de NDVI y LAI se fechan por su fin.** El diseño pide que
  «en o antes de la fecha» nunca devuelva un dato posterior. Con la fecha de
  inicio de la decena (1, 11, 21) un día del 1 al 10 recibiría un compuesto con
  observaciones posteriores. Coste: se aleja de cómo se construyó el cubo (ver
  la tabla), y la fecha real de publicación sigue siendo posterior y no se
  conoce.
- **La fecha que se elige es el día para el que se predice.** El modelo
  predice el día siguiente al último de su ventana, así que la ventana acaba la
  víspera. Al pinchar un incendio registrado (585 de 2023-2024, el periodo de
  test) se consulta su fecha de inicio, y la pregunta es si el modelo lo veía
  venir el día antes.
- **Los niveles salen del checkpoint, no de números redondos.** «Moderado»
  empieza en 0,325 (umbral de máximo F1 en validación), «alto» en 0,924
  (cuantil 90 de validación) y «extremo» en 0,989 (cuantil 99). Son tramos muy
  desiguales: es la forma real de la salida del modelo. La interfaz enseña los
  cuatro niveles como escalones del mismo ancho, cada uno con su umbral escrito
  debajo, para que se lean los cuatro.

Las capturas
------------

Están en `reports/figures/web/` (no se versionan), hechas el 20-11-2026 a
1440 × 900 con la web en modo producción (`npm run build && npm start` desde
`src/web`; en modo desarrollo aparece una insignia «N» de Next sobre el panel):

- `11-claro-cubo.png`: consulta con datos del cubo (Zamora, 10-08-2024).
- `12-claro-incendios.png`: los incendios registrados de 2023 y 2024, con el
  rótulo de uno.
- `13-claro-celda-y-rejilla.png`: la celda consultada sobre la rejilla de 1 km.
- `14-claro-en-vivo.png` y `15-claro-en-vivo-hoja.png`: consulta en vivo del
  20-11-2026, con el aviso de lecturas antiguas y la hoja de condiciones.
- `16-claro-inicio.png`: antes de la primera consulta.
- `17-claro-estrecho.png`: ventana de 800 px de ancho.

Las de `reports/figures/web/aspecto-anterior/` son del aspecto oscuro, que
Erick rechazó ese mismo día; no son para la memoria.

Borrador
--------

```latex
\subsection{Interfaz de consulta}

El modelo de ignición se puede consultar desde el navegador: se elige una celda
de la rejilla de 1~km y un día, y la interfaz devuelve la probabilidad de
ignición para ese día junto con trece de sus entradas, leídas en la celda
consultada (el modelo recibe además las de las celdas de alrededor, en un parche
de $64 \times 64$~km). La fecha
que se elige es el día para el que se predice; como el modelo predice el día
siguiente al último de su ventana de entrada, esa ventana acaba la víspera. Los
niveles de la escala no son cortes arbitrarios: «moderado» empieza en el umbral
que maximiza el $F_1$ en validación y «alto» y «extremo» en los cuantiles 90 y
99 de la probabilidad sobre ese mismo conjunto.

Sobre el mapa se pueden superponer los incendios registrados por EFFIS en
2023--2024, el periodo de test. Al seleccionar uno se consulta el modelo en una
de sus celdas y en su fecha de inicio, lo que equivale a preguntar qué
probabilidad le asignaba con los datos disponibles hasta el día anterior. La
interfaz muestra también las anomalías térmicas de las últimas 24 horas
detectadas por satélite en España. No se incluyen los incendios de 2025--2026,
porque las cuatro peticiones de mapa (\texttt{GetMap}) que se hicieron al
servicio público de EFFIS el 20 de noviembre de 2026, sobre un recuadro del
noroeste peninsular con incendios de agosto de 2025, devolvieron imágenes vacías;
ni el avance del fuego, porque el modelo de propagación necesita un estado
inicial que no existe en una consulta real.

La interfaz responde por dos rutas. Si la ventana acaba dentro del datacubo
(hasta el 31 de diciembre de 2024), las variables salen del propio cubo, salvo
la meteorología, que se pide a Open-Meteo. Para fechas posteriores se usa una
ruta en vivo, que no reproduce las condiciones del entrenamiento: la
meteorología es el reanálisis o el pronóstico de Open-Meteo y no ERA5-Land; el
índice de humedad del suelo es la versión~4 del producto, recalibrada respecto a
la del cubo (entre 0,4 y 0,7 desviaciones típicas en el extremo seco); la
temperatura de superficie procede del producto de 3~km porque el de 5~km dejó de
publicarse; el FWI es el de CEMS, con su retraso de publicación, y el servicio
anuncia que dejará de actualizarse el 16 de noviembre de 2026; y de cada
variable de satélite se emplea el último dato cuyas observaciones no son
posteriores a la fecha de la ventana. En NDVI y LAI esto significa el último
compuesto decadal ya terminado, mientras que el cubo de entrenamiento los
expandió desde el inicio de cada decena.

En el momento de redactar, el relleno de los datos de satélite posteriores a
2024 no se ha podido ejecutar: para cualquier fecha de 2025--2026 el modelo
recibe NDVI, LAI, humedad del suelo y temperatura de superficie del 31 de
diciembre de 2024, de modo que lejos de esa fecha la cifra no es fiable. La
interfaz muestra de cada lectura su procedencia, la fecha del dato y su
antigüedad, que resalta cuando supera los diez días. Aun con el relleno hecho,
el catálogo de Copernicus no tiene satélite posterior a septiembre de 2026
(NDVI y LAI hasta el 1, SWI hasta el 16 y LST hasta el 21). Ninguno de los resultados
de este trabajo se ha obtenido con la interfaz, por ninguna de sus dos rutas
(tampoco la del cubo reproduce el experimento, porque su meteorología viene de
Open-Meteo): es una herramienta de demostración, no un experimento.
```

Lo que queda para el autor
--------------------------

1. **Credenciales de descarga de Copernicus.** Añadir `CDSE_USERNAME` y
   `CDSE_PASSWORD` a `.env` (o claves S3 de
   https://eodata-s3-keysmanager.dataspace.copernicus.eu) y lanzar el relleno
   con `scripts/recorte_clms.py`, empezando por `--medir`. La ingesta de
   2025-2026 tampoco puede bajar CLMS sin ellas.
2. **El aspecto.** Erick rechazó el aspecto oscuro el 20-11-2026 (oscuro, poco
   legible, la fuente) y eligió entre tres maquetas el claro que hay ahora:
   panel blanco, Source Sans 3 a 17 px y el mapa del Instituto Geográfico
   Nacional (`docs/superpowers/specs/2026-11-20-aspecto-claro-design.md`). De
   las observaciones de la revisión anterior quedan resueltas tres: la celda
   consultada se marca con un anillo de tinta y halo blanco por debajo de z12
   (el mapa no se acerca solo; solo se desplaza si la celda cae fuera de la
   parte central de la vista); las capturas son de modo producción, sin la
   insignia «N»; y los cuatro niveles se leen siempre. Sigue en pie el límite
   de fondo de arriba.
3. **Advertencias marcadas «PARA ERICK» en el registro**, antes de lanzar el
   relleno real:
   - cinco elementos seguidos que fallen siempre (por ejemplo, cinco días de SWI
     bajo la cobertura mínima) atascan el relleno: cada relanzamiento repite los
     mismos cinco y vuelve a salir con cinco, y no hay forma de apartarlos;
   - la cobertura mínima del SWI (0,25) hay que medirla con `--medir`;
   - la media diaria de LST se escribe sin comprobar cobertura;
   - un elemento rechazado por cobertura no se guarda, así que cada pasada lo
     vuelve a bajar (2,75 GiB si es NDVI);
   - la exigencia de 0,50 en NDVI y LAI es más estricta que la de la ingesta.
4. **Al fusionar la rama,** `data/local/` no viaja (está en `.gitignore`): hay
   que moverlo al árbol principal o poner `IBERFIRE_LOCAL_DIR` en `.env`
   apuntando a donde esté. Sin él, la ruta en vivo avisa de que falta la copia.
5. **Decisión sobre EFFIS reciente:** usar o no el GeoJSON local como capa
   estática de 2025-2026 (ver arriba).
