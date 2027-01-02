# Plan — meter PRISMA 2020 en el Estado del arte

**Fecha:** 28/09/2026 · **Motivo:** lo exige el tutor.
**Estado del capítulo hoy:** `docs/memoria/estado_arte.tex`, 310 líneas, 10 secciones,
36 citas, **cero** menciones a bases consultadas, cadenas de búsqueda o criterios de
elegibilidad.

## El problema, dicho sin rodeos

No se puede redactar a posteriori una búsqueda que no ocurrió. Si las 36 referencias
se reunieron leyendo y siguiendo citas —lo normal en un TFG— inventar unas cadenas de
búsqueda y unos recuentos que las produzcan sería fabricar datos. El tribunal puede
pedir el fichero de exportación de la base.

**La salida no es inventar: es que PRISMA 2020 ya tiene un hueco para esto.**

El diagrama de flujo de PRISMA 2020 tiene **dos columnas de identificación**:

| Columna | Qué recoge | En este trabajo |
|---|---|---|
| 1 — *Databases and registers* | búsqueda sistemática en bases bibliográficas | **hay que hacerla ahora** |
| 2 — *Other methods* | webs, organismos, **búsqueda de citas** | **las 36 referencias actuales** |

Las 36 citas actuales entran en la columna 2 de forma legítima y declarada: búsqueda
de citas (*citation searching*) y fuentes institucionales (EFFIS, MITECO, Copernicus,
JRC). No se disfrazan de búsqueda sistemática. Se añade la columna 1, que sí es nueva
y sí se ejecuta de verdad. El resultado es PRISMA real, no PRISMA de adorno.

## Prueba de que el hueco es real

Ya sabemos que falta al menos un trabajo que **contradice el resultado central** del
TFG:

| referencia | ¿citada? | qué es |
|---|---|---|
| `kondylatos2022` | sí | Orion Lab |
| `mesogeos2023` | sí | Orion Lab |
| **`prapas2021`** | **no** | ConvLSTM vs Random Forest, peligro diario, Mediterráneo: **conclusión contraria** |
| **`huot2022`** | **no** | *Next Day Wildfire Spread*, el conjunto de referencia de la tarea de propagación |

Dos artículos del mismo grupo citados y el tercero —el único que corre el mismo
experimento— ausente. Eso es exactamente lo que un protocolo de búsqueda evita, y es
el argumento para hacerlo.

---

## Protocolo de la revisión (se fija ANTES de buscar)

Este orden es el punto de PRISMA. Si se ajusta luego, se declara como enmienda
(ítem 24c).

### Pregunta

> ¿Qué modelos de aprendizaje automático se han empleado para predecir el **peligro de
> ignición** y la **propagación** de incendios forestales a escala regional sobre
> rejillas espacio-temporales; con qué fuentes de datos, qué protocolo de validación,
> qué líneas base y qué métricas de discriminación?

Encuadre estructurado (no es un ensayo clínico, así que no hay PICO literal):

| | |
|---|---|
| Población | territorio discretizado en rejilla, escala regional o nacional |
| Intervención | modelo aprendido de los datos (ML clásico, DL, híbrido) |
| Comparador | índices meteorológicos clásicos (FWI) y/o líneas base cuantificadas |
| Resultado | métrica de discriminación o de solape reportada (AUROC, AUPRC, F1, IoU) |

### Criterios de elegibilidad (ítem 5)

**Inclusión**
1. Publicado entre **2015 y 2026**.
2. Revisado por pares, o preprint de arXiv con código público.
3. Predice **ignición/ocurrencia** o **propagación**, no detección a posteriori.
4. Emplea aprendizaje automático o profundo.
5. Declara resolución espacial y temporal.
6. Reporta al menos una métrica cuantitativa de discriminación o solape.
7. Inglés o español.

**Exclusión, con el motivo**
1. **Detección visual de fuego o humo** en imagen/vídeo → es *detección*, no
   predicción: otra tarea, otras métricas, otro dato de entrada.
2. Cartografía *a posteriori* de área quemada sin componente predictivo.
3. Simulación física determinista sin aprendizaje (FARSITE, FIRETEC).
4. Revisiones y *surveys* → **no se cuentan como estudios**, pero sí se explotan
   para búsqueda de citas.
5. Sin métrica cuantitativa, o escala de parcela/laboratorio.

> ⚠️ **Consecuencia que hay que decidir.** El criterio de exclusión 1 saca del ámbito
> de la revisión a `applicationCNN2023` y `wildfireDL2023`, que hoy se citan en la
> línea 79 de `estado_arte.tex` precisamente como «detección visual de incendios».
> **No se borran.** Se mantienen como *contexto de encuadre*, con una nota al pie que
> diga que quedan fuera del ámbito de la revisión por ser otra tarea. Es la opción
> honesta y además refuerza el capítulo: demuestra que el ámbito está delimitado.

### Fuentes de información (ítem 6)

Separadas por quién puede ejecutarlas de verdad:

| Fuente | Quién | Por qué |
|---|---|---|
| **Scopus** | **tú, con el acceso UPM** | de pago; requiere login institucional |
| **Web of Science** | **tú, con el acceso UPM** | ídem |
| Semantic Scholar (API) | el subagente | API abierta, recuento reproducible |
| arXiv (API) | el subagente | preprints de DL, donde vive `prapas2021` |
| Crossref (API) | el subagente | comprobación de DOI y metadatos |
| Búsqueda de citas | el subagente | hacia atrás y adelante sobre los incluidos |
| Webs institucionales | el subagente | EFFIS, MITECO, Copernicus, JRC (§3.10) |

Fecha de consulta: la de ejecución, registrada por fuente. Google Scholar **no** se
usa como fuente primaria: sus recuentos no son reproducibles ni exportables.

### Cadenas de búsqueda (ítem 7) — sintaxis Scopus

**C1 — general**
```
TITLE-ABS-KEY(
  ("wildfire" OR "forest fire" OR "wildland fire")
  AND ("machine learning" OR "deep learning" OR "neural network"
       OR "random forest" OR "XGBoost" OR "gradient boosting"
       OR "ConvLSTM" OR "transformer")
  AND ("prediction" OR "forecast" OR "susceptibility" OR "danger"
       OR "risk" OR "occurrence" OR "ignition" OR "spread" OR "propagation")
) AND PUBYEAR > 2014
```

**C2 — territorio (para §3.10)**
```
TITLE-ABS-KEY(
  ("wildfire" OR "forest fire")
  AND ("Spain" OR "Iberian" OR "Portugal" OR "Mediterranean")
  AND ("machine learning" OR "deep learning")
) AND PUBYEAR > 2014
```

**C3 — la pregunta del capítulo de Resultados: ¿profundo contra tabular?**
```
TITLE-ABS-KEY(
  ("wildfire" OR "forest fire")
  AND ("deep learning" OR "ConvLSTM" OR "neural network")
  AND ("baseline" OR "random forest" OR "gradient boosting"
       OR "tabular" OR "benchmark")
) AND PUBYEAR > 2014
```

C3 es la que importa: es la que debería haber encontrado a `prapas2021`.

### Proceso de selección (ítems 8, 16a)

Un solo revisor —es un TFG, y **se declara como limitación** (PRISMA pide decir
cuántos revisores hubo, no exige dos). Dos cribas: título/resumen, luego texto
completo. Cada exclusión en texto completo se registra con su motivo.

---

## Fases

### Fase 1 — búsqueda (subagente, ~30–45 min, solo lectura)

Consulta Semantic Scholar, arXiv y Crossref con C1–C3, y devuelve
`outputs/prisma_revision.json`:

```json
{
  "consultado": "2026-09-28",
  "fuentes": [{"nombre": "Semantic Scholar", "cadena": "C1",
               "registros": 0, "fecha": "2026-09-28"}],
  "registros": [{"clave": "", "titulo": "", "autores": "", "anyo": 0,
                 "venue": "", "doi": "", "fuente": "", "cadena": "",
                 "decision": "incluido|excluido", "motivo": ""}],
  "flujo": {"bases": 0, "otros_metodos": 36, "duplicados": 0,
            "cribados": 0, "excluidos_titulo": 0, "texto_completo": 0,
            "excluidos_texto": {"motivo": 0}, "incluidos": 0}
}
```

Regla dura para el subagente: **cada registro debe tener DOI o URL de arXiv
verificable.** Nada de referencias reconstruidas de memoria. Si no se verifica, no
entra.

### Fase 2 — cribado y reconciliación (yo)

- Aplicar los criterios, anotar el motivo de cada exclusión.
- Cruzar los incluidos contra las 36 citas actuales: solapan / son nuevos / faltaban.
- Marcar las 36 actuales como *búsqueda de citas* o *fuente institucional*.
- **Lo interesante son los nuevos.** Si aparecen más casos como `prapas2021`, cambian
  §6.2.2 (Contraste con la literatura) además del Estado del arte.

### Fase 3 — el diagrama de flujo

`scripts/figuras/c1_prisma_flujo.py` → `docs/memoria/figuras/c1_prisma_flujo.pdf`

Matplotlib, **no TikZ**: el `main.tex` está en Overleaf y no sé qué paquetes carga;
además así entra en el mismo flujo que las nueve figuras existentes (`_estilo.py`,
`guardar()`), sale idéntica de estilo y **se regenera desde el JSON**, que es la única
fuente de los recuentos. Ningún número se teclea a mano en el `.tex`.

Dos columnas de identificación, como manda PRISMA 2020.

### Fase 4 — la sección nueva

**`estado_arte.tex`: nueva §3.1 «Metodología de la revisión», antes de
`sct:ai_prevencion`.** Los `\label` son nominales, no numéricos, así que ninguna
referencia cruzada del resto de la memoria se rompe.

Va primero porque una revisión declara su método antes de sus resultados. ~1,5
páginas: pregunta, tabla de criterios, tabla de fuentes con fechas, las tres cadenas
literales, el diagrama, y un párrafo de limitaciones (un revisor; Scopus/WoS según
acceso; sin protocolo registrado a priori).

### Fase 5 — el anexo de la lista de comprobación

`docs/memoria/anexo_prisma.tex`: los **27 ítems**, cada uno con dónde se cumple o por
qué no aplica. Es la tabla que el tutor recorre con el dedo.

Los que **no** aplican, con su motivo escrito:

| Ítems | Motivo de no aplicación |
|---|---|
| 11, 18 — riesgo de sesgo | son estudios de rendimiento de modelos, no ensayos con riesgo de sesgo en el sentido clínico |
| 12, 13d–f, 20b–d — síntesis y metaanálisis | no se agrupan estimaciones de efecto: las métricas no son comparables entre conjuntos de datos distintos |
| 15, 22 — certeza GRADE | GRADE valora evidencia clínica; no hay equivalente |
| 24a — registro PROSPERO | PROSPERO solo admite revisiones de salud; se declara expresamente que no hay registro |

Rellenar los 27 a ciegas sería *cargo cult*. Decir cuáles no aplican **y por qué**
es lo que demuestra haber entendido la guía.

### Fase 6 — integrar los hallazgos

- `bib-nuevas.bib`: entradas nuevas verificadas por DOI.
- Insertar las referencias nuevas donde tocan en §3.2–§3.9.
- Nota al pie de exclusión en la línea 79 (detección visual).
- Si algo contradice el resultado del TFG → a §6.2.2, no escondido.
- `revisiones-pendientes.md`: cerrar el punto.

---

## Entregables

| Fichero | Estado |
|---|---|
| `outputs/prisma_revision.json` | nuevo — única fuente de los recuentos |
| `scripts/figuras/c1_prisma_flujo.py` | nuevo |
| `docs/memoria/figuras/c1_prisma_flujo.pdf` | nuevo |
| `docs/memoria/estado_arte.tex` | nueva §3.1 + nota al pie línea 79 |
| `docs/memoria/anexo_prisma.tex` | nuevo — los 27 ítems |
| `docs/memoria/bib-nuevas.bib` | entradas nuevas verificadas |
| `docs/memoria/resultados.tex` | §6.2.2 si aparece literatura relevante |

## Lo que este plan NO hace

- No inventa recuentos de Scopus/WoS: **esas dos las corres tú** con el acceso UPM, y
  hasta que las corras el diagrama las declara como pendientes.
- No rellena los 27 ítems por rellenar.
- No borra ninguna cita existente.
- No afirma dos revisores independientes cuando hay uno.
