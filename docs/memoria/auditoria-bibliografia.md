# Auditoria de la bibliografia de Overleaf

**Fecha:** 29/09/2026. **Metodo:** cada DOI consultado en la API de Crossref y ademas
resuelto en `doi.org` con `Accept: application/vnd.citationstyles.csl+json`. Dos vias
independientes. Los DOI de arXiv (`10.48550/...`) no estan en Crossref y se comprobaron
solo por `doi.org`.

## Resumen

| estado | n |
|---|---|
| DOI correcto y coincide con lo citado | **3** (`ji2024`, `lizlopez2024spainonfire`, `Brunete:2013`) |
| DOI de relleno literal | **2** |
| DOI que no resuelve (404) | **18** |
| DOI que resuelve pero es OTRO articulo | **14** |
| recuperables con metadatos corregidos | **9** |

## 1. Recuperables: el trabajo existe, el DOI estaba mal

Cambia estos campos y la cita queda valida.

| clave | DOI correcto | revista | anyo | que estaba mal |
|---|---|---|---|---|
| `bowman2020` | `10.1111/j.1365-2699.2011.02595.x` | Journal of Biogeography | 2011 | el anyo real es 2011, no 2020: la clave y el anyo citado son falsos |
| `oliveira2012` | `10.1016/j.apgeog.2014.04.002` | Applied Geography | 2014 | revista y anyo distintos de los citados (no IJWF 2012) |
| `kondylatos2022` | `10.1029/2022GL099368` | Geophysical Research Letters | 2022 | solo el DOI estaba mal (099113 -> 099368) |
| `pang2022` | `10.3390/rs14215546` | Remote Sensing | 2022 | solo el DOI estaba mal (rs14215347 -> rs14215546) |
| `khennou2023` | `10.1016/j.srs.2023.100101` | Science of Remote Sensing | 2023 | la revista citada (Fire Safety Journal) es falsa |
| `jain2022` | `10.1139/er-2020-0019` | Environmental Reviews | 2020 | es de 2020 y es una REVISION: en PRISMA no cuenta como estudio |
| `abatzoglou2023` | `10.1029/2018GL080959` | Geophysical Research Letters | 2019 | es de 2019 en GRL, no 2023 en Nature Climate Change |
| `alonso2002` | `10.1016/S0957-4174(03)00095-2` | Expert Systems with Applications | 2003 | es de 2003 en ESWA, no 2002 en LNCS |
| `kim2024` | `10.1186/s42408-024-00306-7` | Fire Ecology | 2024 | candidato plausible (similitud 0,69): CONFIRMA leyendo el resumen |

> Ojo: en cuatro casos cambia el **anyo**, asi que la clave de cita miente sobre la fecha
> (`bowman2020` es de 2011, `jain2022` de 2020, `abatzoglou2023` de 2019, `alonso2002` de 2003).
> Si el texto dice "estudios recientes" apoyandose en ellas, la afirmacion tambien cambia.

## 2. DOI de relleno: fabricados sin disimulo

- `mcfarland2025` -> `10.1038/s41467-025-XXXXX`
- `sun2023` -> `10.1177/03091333231234567`

## 3. Sin rescate: no se encontro el trabajo descrito

La busqueda por titulo en Crossref no devuelve nada parecido. Antes de borrarlos,
comprueba si tienes el PDF: puede ser un trabajo real mal transcrito.

| clave | mejor candidato encontrado | similitud |
|---|---|---|
| `applicationCNN2023` | Enhanced Wildfire Detection using AI/ML: Harnessing Multi- (2024) | 0.557 |
| `fernandezmanso2022` | Synoptic patterns associated with wildfires caused by ligh (2011) | 0.39 |
| `giglio2021` | Pipeline oil fire detection with MODIS active fire product (2018) | 0.632 |
| `haas2024` | Wildfire mitigation through vegetation management (?) | 0.425 |
| `hardy2023` | A global fuel characteristic model and dataset for wildfir (2024) | 0.354 |
| `krause2024` | Spatio-Temporal Multimedia Big Data Analytics Using Deep N (?) | 0.591 |
| `lagouvardos2023` | Deep Learning Wildfire Scenario Modelling: A Case Study fo (2026) | 0.562 |
| `lizlopez2023` | Retrieving Fire Perimeters and Ignition Points of Large Wi (2019) | 0.556 |
| `lopez2021` | Variability of Lightning and Precipitation Associated with (2023) | 0.449 |
| `marjani2024` | USGS Fire Science: Fire Danger Monitoring and Forecasting (2007) | 0.404 |
| `mcfarland2025` | Extreme Wildfire Events and Disasters (2020) | 0.667 |
| `milanovic2021` | Development of a Historical Multi-Year Land Cover Classifi (2014) | 0.448 |
| `moreno2023` | Spatio‐Temporal Domains of Wildfire‐Prone Teleconnection P (2021) | 0.659 |
| `nguyen2023` | Assessing and Explaining Temporal Deep Learning Models for (?) | 0.605 |
| `pereira2021` | Rural Women’s Economic Contribution to Agricultural Work i (2021) | 0.6 |
| `remotesensing2024` | Spatio-Temporal Wildfire Prediction using Multi-Modal Data (?) | 0.577 |
| `rodriguez2024` | Debris flow occurrence under changing climate and wildfire (2023) | 0.391 |
| `schag2021` | Quantifying the direct influence of climate change on the  (2023) | 0.562 |
| `sun2023` | Exploring the Key Drivers of Green Marketing: Factors Infl (2025) | 0.503 |
| `wildfireDL2023` | Deep Learning Approaches for Forest Fires Detection and Pr (2024) | 0.728 |
| `wu2023` | Convolutional neural networks for wildfire spread and inte (2026) | 0.762 |

## 4. Lo que esto implica para el TEXTO, no solo para el `.bib`

Cada afirmacion apoyada en una cita inexistente se queda **sin fuente**. Las dos que
ya estan localizadas:

- `introduccion.tex:127` — «1 evento de fuego por cada 80.000--100.000 no eventos»,
  atribuido a `hardy2023`, que no existe. **La cifra no tiene respaldo.**
- `introduccion.tex:15` — «la velocidad de propagacion puede superar los 22 km/h»,
  atribuido a `mcfarland2025`, cuyo DOI lleva `XXXXX`. **Sin respaldo.**

Hay que recorrer las 36 citas del Estado del arte y las de Introduccion una por una.

## 5. El recambio ya esta disponible

`outputs/prisma_revision.json` contiene **40 trabajos incluidos con DOI verificado**,
39 de ellos nuevos, obtenidos en la busqueda de la Fase 1. Varios cubren exactamente
los huecos que dejan las citas caidas: peligro de ignicion en el Mediterraneo,
propagacion, comparaciones profundo-contra-tabular y desbalanceo de clases.

Es decir: la metodologia PRISMA que pedia el tutor no es un tramite. Es lo que
reconstruye el capitulo sobre fuentes que existen.

---

# ADENDA (29/09/2026): cuatro citas rescatadas de los PDF de REFERENCIA/

Los PDF que tienes en `~/Erick/Uni/TFG/REFERENCIA/` llevan el DOI dentro. Extraido con
`strings` y `mdls`, y confirmado en Crossref:

| clave del .bib | el trabajo REAL que tienes en PDF | DOI verificado |
|---|---|---|
| `applicationCNN2023` | Khan, Patil, Ali Haider — *Application of Convolutional Neural Networks For Wild Fire Detection*, **2020 SoutheastCon** | `10.1109/SoutheastCon44009.2020.9368283` |
| `wengu2025` | Wen, Gu — *Wildfire Detection Based on Satellite Images Using Deep Learning*, **ICAIBD 2025** | `10.1109/ICAIBD64986.2025.11082067` |
| `marjani2024` y `remotesensing2024` | **Marjani**, Mahdianpari, Mohammadimanesh — *CNN-BiLSTM: A Novel Deep Learning Model for Near-Real-Time Daily Wildfire Spread Prediction*, **Remote Sensing 2024** | `10.3390/rs16081467` |
| `lizlopez2024spainonfire` | Liz-Lopez, Huertas-Tato, Casanova-Mateo, Camacho (**todos UPM**) — *Spain on fire*, Knowledge-Based Systems 2024 | `10.1016/j.knosys.2023.111198` (ya correcto) |
| *(nuevo)* | Moreno, Bertolin, Arlanzon, Ortiz, Ortiz — *Climate change, large fires, and cultural landscapes in the mediterranean basin: an analysis in southern Spain*, **Heliyon 2023** | `10.1016/j.heliyon.2023.e16941` |

## Lo que cambia en el texto

1. **`applicationCNN2023` es de 2020, no de 2023**, es congreso IEEE y los autores son
   Khan et al., no "Rahman, Kim, Lee". La clave deberia ser `khan2020`.

2. **`wengu2025` solo tenia el DOI mal.** Autores y titulo eran correctos. Es la entrada
   menos danyada de todo el fichero.

3. **`marjani2024` y `remotesensing2024` son LA MISMA PUBLICACION**, duplicada con dos
   claves y dos DOI, ambos falsos. Hay que fundirlas en una.
   - El texto de `estado_arte.tex:77` la describe **bien**: "arquitectura hibrida CNN--BiLSTM
     que predice la expansion diaria". Es el `.bib` el que miente, no el texto.
   - Pero `estado_arte.tex:195` la cita para los **Spatio-Temporal Transformers**, y este
     trabajo NO es un transformer: es CNN-BiLSTM. **Esa frase hay que reescribirla o
     buscarle otra fuente.**

4. **`spainonfire2024`, `lizlopez2023` y `lizlopez2024` son tres claves alrededor del mismo
   trabajo de la UPM**, y solo `lizlopez2024spainonfire` tiene el DOI bueno. Las otras tres
   se eliminan.

5. **`moreno2023`**: existe un trabajo real de Moreno sobre el Mediterraneo, pero va de
   cambio climatico y paisajes culturales, **no** de "esquemas de validacion espacio-temporal"
   como dice el `.bib`. Y `estado_arte.tex:188` lo cita para resultados con Random Forest a
   escala regional, que tampoco es lo que hace. La cita no sirve donde esta puesta.

## Saldo

- 9 recuperables por correccion de DOI (bloque 1 del documento principal)
- 4 recuperadas desde los PDF, mas 1 trabajo nuevo aprovechable
- 4 claves duplicadas que se funden o eliminan
- siguen sin fuente: `hardy2023`, `krause2024`, `nguyen2023`, `haas2024`, `milanovic2021`,
  `rodriguez2024`, `fernandezmanso2022`, `lopez2021`, `pereira2021`, `sun2023`,
  `mcfarland2025`, `schag2021`, `giglio2021`, `lagouvardos2023`, `wu2023`, `wildfireDL2023`
