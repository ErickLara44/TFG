# Dónde retomar — 29 agosto 2026

Estado al cerrar la sesión, qué está decidido y qué falta. El registro completo
con el razonamiento de cada decisión está en
`.superpowers/sdd/2026-08-26-correccion-iberfire/progress.md`.

---

## 1. Lo primero al volver

La generación de parches se quedó a medias (se para al apagar el portátil).
**Es reanudable**: guarda un `estado.json` con los meses ya hechos.

```bash
cd ~/Erick/Uni/TFG/Cursor/iberfire
caffeinate -dims .venv/bin/python -u scripts/precompute_data.py \
    --split temporal_strict --all_fires --resume
```

**El `--resume` es imprescindible.** Sin él borra el directorio y empieza de cero.

Al arrancar debe decir *"Reanudando: 15 meses ya generados"* (o los que hubiera).
Si dice otra cosa, párala y comprueba que existe
`.../patches_temporal_strict_FULL/estado.json`.

### Estado en el momento de parar

| | |
|---|---|
| Meses generados | 15 de 156 (todo 2012 + enero-marzo 2013) |
| Parches escritos | 17.565 |
| Faltan | ~128.000 parches, ~215 GB |
| Espacio libre | ~320 GB |

### Aviso: iba muy lenta y hay que vigilarlo

Cuando la paré, la CPU del proceso estaba al **0,0 %** — esperando al disco, no
calculando. La causa fue mía: lancé un análisis pesado que leía el mismo NetCDF
de 28 GB desde el mismo disco USB, y los dos se estorbaban.

**No ejecutes nada que lea `IberFire.nc` mientras la generación corra.**

Si aun estando sola sigue a ~25 min/mes, hay un problema de rendimiento real que
investigar antes de dejarla días corriendo. A ese ritmo serían 60 horas.
Comprobación rápida:

```bash
ps -o etime=,%cpu= -p $(pgrep -f precompute_data | head -1)
```

Si el %CPU está cerca de 0, es el disco. Si está alto, es cómputo.

---

## 2. Lo que quedó decidido (no hace falta volver sobre ello)

### La etiqueta de ignición cambió de raíz

Se abandonó `is_fire` del datacubo. **No es la misma variable a lo largo del
periodo**, y eso se midió de tres formas:

- La persistencia (celdas que ya ardían el día anterior) salta de ~0 % en
  2009-2014 a 31-71 % en 2015-2024.
- Normalizando por hectáreas quemadas de EFFIS, la misma celda quemada
  permanece marcada **2-3 días antes de 2015 y 8-9,5 días después de 2020**.
  Factor 5 entre extremos, con la severidad ya descontada.
- 2022 fue realmente el peor año (303.584 ha), pero su ratio normalizado (85,2)
  está en línea con 2020, 2021 y 2023. Su pico bruto es fuego real; el escalón
  de régimen es otra cosa.

**Sustituto**: `is_fire_firms.nc`, unión de MODIS C6.1 y VIIRS S-NPP.

| | |
|---|---|
| Periodo | 2012-01-20 → 2024-12-31 |
| Celdas-día | 56.044 |
| **Arranques reales** | **48.581 (87 %)** — con `is_fire` eran el 40 % |
| Train 2012-2020 | 34.774 positivos |
| Val 2021-2022 | 8.724 |
| Test 2023-2024 | 5.083 |

Se pierden tres años de train (2009-2011) y aun así hay **más positivos** que
antes: 34.774 frente a ~34.000.

### Filtros aplicados a las detecciones, y por qué

- `type == 0` — el 13,5 % de MODIS y el 30 % de VIIRS son fuentes fijas
  (industria, antorchas) o mar.
- Confianza — se traduce por sensor: MODIS numérica 0-100, VIIRS categórica
  `l`/`n`/`h`. Compararlas sin traducir era un error silencioso.
- **Sitios recurrentes** — una celda con detección en 8+ años distintos no es un
  incendio. Son 189 celdas, el 4,6 % de las detecciones. Verificado a posteriori:
  las más repetidas tienen proporción de suelo industrial entre 0,77 y 1,00.
- **Agrupación mínima de 2 celdas-día** — calibrado contra EFFIS ≥30 ha sobre
  2012-2015 y **verificado sobre 2016-2019**: conserva el 89,3 % / 84,4 % de los
  incendios catalogados eliminando el 74 % del resto, con solo 4,9 pp de
  diferencia entre periodos. Con umbral ≥3 la diferencia sube a 11,6 pp.

Validación que podía tumbar el filtro y la pasó: tras aplicarlo, **el pico anual
se desplaza de marzo a agosto**, que es la firma de un incendio forestal.

> **Corrección importante**: llegué a decir que "el 37 % de las detecciones son
> quemas agrícolas". Era falso — **el 48 % del territorio español es suelo
> agrícola**, así que ese porcentaje era la línea base, no contaminación. La
> señal real de quema agrícola es estacional: octubre 73 % y noviembre 76 %
> frente a la base de 48 %. Marzo está *por debajo* (35 %), así que su pico es
> matorral y pasto, no rastrojo.

### Variables: 35 features → 37 canales

Se añadió **LAI** y se descartó **FAPAR**. Medido dentro de España:

| | Correlación con NDVI | Huecos |
|---|---|---|
| FAPAR | **0,946** — casi la misma señal | 15 % |
| LAI | 0,835 — el más independiente | 15 % |
| NDVI | — | 0,2 % |

Solo compensa pagar el 15 % de huecos por la que aporta algo distinto.

### El modelo de escalada (decidido, sin empezar)

Se añade un **tercer modelo**: dado un foco detectado, probabilidad de que se
convierta en incendio ≥30 ha.

| | |
|---|---|
| Focos 2012-2022 | 44.424 |
| Escalaron | 2.199 (**5,0 %**) |
| Tasa por año | 1,6 % (2014) → 13,8 % (2022) |

Ventajas frente al modelo de rejilla: desbalance 1:20 en vez de 1:100.000 (las
probabilidades salen interpretables sin equilibrado artificial), las quemas
agrícolas dejan de ser contaminación y pasan a ser los negativos, y las entradas
vienen de FIRMS mientras la etiqueta viene de EFFIS — sin circularidad.

**Se añade, no sustituye.** FIRMS cubre el 0,0028 % de las celdas-día de España
(55.913 de 2.003 millones), así que el de escalada solo puede responder donde hay
foco. La web, que pregunta por un punto cualquiera, necesita el de ignición.

Estructura final: **ignición** (antes) → **escalada** (al detectarse el foco) →
**propagación** (si escala).

---

## 3. Pendiente, en orden

### 3.1 Terminar la generación y cerrar la tarea 12

Reanudar con el comando de arriba. Al acabar, revisar el resumen: parches
totales, y que el ratio negativos/positivos salga en 2,00.

### 3.2 Tarea 13 — reentrenar

**Es el punto donde las métricas de la memoria cambian.** Todo lo hecho hasta
ahora arregla los datos sin haber tocado el modelo.

Dos ablaciones que salen casi gratis y conviene meter en el mismo entrenamiento:

- **T=1 contra T=3.** El contexto temporal de 3 días está bien planteado (la
  ConvLSTM procesa cada día con memoria de los anteriores), pero FWI y SWI_020
  ya acumulan memoria de semanas dentro. Un parche de 3 días **contiene** el de
  1, así que basta con `x[:, -1:]` — sin regenerar nada. Si T=3 gana, tienes una
  frase medida para la defensa en vez de "estaba así".
- **Con LAI y sin LAI**, para justificar haberlo añadido.

### 3.3 Los huecos (NaN) — a medias

Está puesto el relleno neutro **solo en LAI**: recibe la media del canal, que
tras normalizar vale 0. El resto de canales siguen con `0.0` crudo, y en varios
eso es falso:

| Variable | Huecos en España | Un `0` crudo significaría |
|---|---|---|
| **`SWI_001`** | **1,24 %** | Suelo totalmente seco → **riesgo máximo** |
| Once meteorológicas | **0,82 % exacto** | Helada, calma, 0 hPa... |
| LAI | 0,72 % | (ya resuelto) |
| NDVI | 0,02 % | Suelo desnudo |

**El hallazgo clave**: once variables meteorológicas tienen *exactamente* el
mismo 0,82 %. No son nubes — son **días completos sin dato**, de la misma fuente.

Eso apunta a algo mejor que imputar: **un día sin meteorología no debería generar
muestras**, ni positivas ni negativas. Son ~27 días de 3.287. Descartarlos no
falsea nada; imputarlos es inventarse el día entero.

`SWI_001` es aparte y el más urgente: necesita relleno neutro como LAI.

La infraestructura ya existe — `Feature.nan_neutral` en `src/features.py` y
`nan_fill_values()`. Es cuestión de marcar más canales.

**Ojo**: el relleno ocurre en **tres sitios** (dataset en vivo, dataset de
parches, API). Cambiar solo dos hace que entrenamiento y producción difieran. Ya
pasó, y lo cazó el test de paridad.

Quedó sin medir: si NDVI está disponible cuando falta LAI (decide si sirve la
imputación por correlación tipo KNN), y cuánto duran los huecos (decide si basta
arrastrar el último valor válido). **La interpolación lineal clásica no vale
aquí**: usa el valor *siguiente*, que está en el futuro respecto al día que se
predice. Solo vale arrastrar hacia delante.

### 3.4 Resto del plan

**14** llevar la API al modelo nuevo · **15** línea base de persistencia ·
**16** EFFIS con negativos · **17** umbral elegido en validación ·
**18** reconciliar el Swin con su documento · **19** entorno y atribución

La 15 dejó de ser opcional: si el 60 % de las celdas que arden ya ardían ayer y
el modelo de propagación recibe el fuego actual como entrada, **copiar la entrada
a la salida ya acierta el 60 %**. Sin esa línea base no hay forma de saber si el
modelo aprendió algo.

### 3.5 El modelo de escalada

Reconstruir el catálogo EFFIS: el parquet cargado llega a 2022, pero
`~/Erick/Uni/TFG/EFFIS FIRE/4979c989....csv` cubre 2017-2025 (1.397 incendios en
2023, 769 en 2024), así que los años de test **sí** tienen etiqueta.

---

## 4. Decisiones tuyas pendientes

1. **`wind_speed_mean` en propagación** es redundante: `wind_u² + wind_v² = ws²`.
   ¿Se quita?
2. **Propagación**: el arreglo del signo del viento **no llegó a los parches
   `.pt` cacheados**, así que `train_spread_v3` y `v4` leen el signo viejo.
   ¿Se rehornean o se documenta como limitación?
3. **Ablación de variables compuestas** (estrés hídrico y demás): quedó sin
   resolver desde el principio.
4. **U-Net para ignición**: replantearla como segmentación daría el mapa nacional
   de una pasada en vez de barrer punto por punto. Cambio de calado, sin decidir.

---

## 5. Limitaciones que deben declararse en la memoria

- **LST está hecha de tres productos**: ERA5-Land hasta jun-2010, CLMS v1.0 hasta
  **18-ene-2021**, CLMS v2.0 después. Ese cambio cae en la frontera train/val.
  Atenuante medido: media (285,6-287,6 K) y desviación estables en las tres, así
  que no hay desplazamiento sistemático. Agravante: la v1.0 tiene valores
  imposibles — mínimo 93,2 K (−180 °C) en 2013 — que desaparecen en la v2.0.
  Además es un producto de **5 km remuestreado a 1 km**.
- **El satélite se pierde el 28 % de los incendios EFFIS ≥30 ha** (pasadas,
  nubes, fuegos pequeños). Y la tasa empeora del 90 % al 55 % porque EFFIS fue
  catalogando incendios cada vez más pequeños.
- **Octubre y noviembre siguen enriquecidos en suelo agrícola** tras el filtro
  (64 % y 71 % frente a la base de 48 %): el rastrojo se quema en parcelas
  contiguas y forma grupos de 2 o más.
- **El periodo de estudio es 2012-2024**, no 2009-2024, por disponibilidad de
  VIIRS.
- Los papers de `REFERENCIA` sobre *Wildfire Detection* son de **detección**, no
  de predicción. Valen para el estado del arte, pero conviene decir que no son
  la misma tarea.

---

## 6. Salud del proyecto

| | |
|---|---|
| Tests | 88 pasan, 1 xfailed |
| Tareas del plan cerradas y revisadas | 0-11 de 19 |
| Árbol de trabajo | Limpio |
| Último commit | `925c4d6` |

El test de paridad entrenamiento/producción (`tests/test_train_serve_parity.py`)
detectó tres fallos distintos solo en la última sesión. **No lo desactives ni lo
relajes**: compara el tensor que ve el modelo al entrenar con el que ve al
servir, canal a canal, y es lo único que impide que la memoria mida una cosa y la
web haga otra.
