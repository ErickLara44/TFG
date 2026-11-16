# Rediseño del frontend de IberFire — Plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Sustituir el frontend actual por una herramienta de consulta sobre la rejilla EPSG:3035 del datacubo — collar cartográfico a la izquierda, mapa oscuro con la malla real a la derecha — corrigiendo de paso las tres cosas que hoy hacen que la interfaz enseñe datos que no existen.

**Architecture:** La lógica que puede mentir se saca a módulos puros bajo `src/web/lib/` (`riesgo.ts`, `laea.ts`, `contorno.ts`, `api.ts`, `formato.ts`) y se prueba con Vitest; los componentes de `src/web/components/` quedan como presentación. `Sidebar.tsx` (227 líneas, ocho responsabilidades) se parte en seis piezas. El mapa gana dos capas propias: la malla EPSG:3035 (`L.GridLayer` + proj4) y las anomalías térmicas de FIRMS, que llegan por un proxy nuevo en FastAPI porque la clave no puede viajar al navegador.

**Tech Stack:** Next.js 16 (App Router) · React 19 · TypeScript 5 · Tailwind CSS v4 (sólo reset y tokens) · Leaflet 1.9 + react-leaflet 5 · proj4 2 · Vitest + Testing Library · FastAPI + httpx (Python, sólo el proxy de FIRMS y tres correcciones en `data_fetcher.py`)

**Spec:** [docs/superpowers/specs/2026-09-21-rediseno-frontend-design.md](../specs/2026-09-21-rediseno-frontend-design.md)

---

## Correcciones al spec

Tres cosas que el spec da por buenas y no lo son. Se comprobaron contra el
datacubo y el código antes de escribir este plan; el plan sigue la versión
corregida, no la del spec.

### C1 · La rejilla NO cae en kilómetros redondos

El spec dice: *«La celda consultada se dibuja redondeando `x_3035`/`y_3035` al
kilómetro, así que encaja en la malla»*. No encaja. Las coordenadas reales de
`IberFire.nc`:

```
x[:4]  [2674734.3466 2675734.3466 2676734.3466 2677734.3466]
y[:4]  [2492195.9911 2491195.9911 2490195.9911 2489195.9911]
dx 1000.0   dy -1000.0   nx 1188   ny 920
```

Redondear al kilómetro desplazaría la malla **734,35 m en x y 195,99 m en y** —
tres cuartos de celda en x. Sería una malla dibujada encima del mapa que no es
la malla que evalúa el modelo: el mismo pecado que el spec le reprocha a la
trama CSS («saldría recta y sería falsa»), sólo que peor, porque ésta parecería
correcta.

**El plan ancla la malla en el origen real**, que va a `src/web/lib/laea.ts`
como constante con su procedencia documentada.

### C2 · `cell_bounds` no es la celda que evalúa el modelo

`src/api/data_fetcher.py` construye el cuadrado alrededor del **punto pedido**
(`x_3035 ± 500`), mientras que el modelo evalúa el parche centrado en la
**celda más cercana** (`cx = argmin|ds.x − x_3035|`). Hasta 500 m de desfase en
cada eje entre lo que se dibuja y lo que se predice. Hoy no se nota porque no
hay malla de referencia; con la malla dibujada encima el descuadre se ve a
simple vista, y la frase del spec —*«es literalmente la casilla que evalúa el
modelo»*— sería falsa.

**Decisión del usuario (21-09-2026): corregir en `data_fetcher.py`.** Task 4.

### C3 · `precipitation` no lo devuelve la API

El collar del spec lista ocho variables, entre ellas `precipitación 0,0 mm`.
`ext_feat` en [data_fetcher.py:371-382](../../../src/api/data_fetcher.py#L371-L382)
devuelve siete: `FWI`, `humidity`, `temperature`, `wind_speed`,
`wind_direction`, `elevation`, `slope`, `forest_prop`, `scrub_prop` — sin
precipitación. El valor sí existe en la ventana climática
(`today["total_precipitation_mean"]`, [línea 161](../../../src/api/data_fetcher.py#L161)):
es una línea. Se añade en Task 4, junto a C2.

Es el mismo tipo de hallazgo que el spec documenta para `explanation`: un campo
que el tipo del frontend declaraba y el backend nunca mandó.

### C4 · El filtrado de FIRMS va en Python, no en el navegador

El spec lo lista bajo las pruebas de Vitest. **Decisión del usuario
(21-09-2026): va en el proxy**, con pytest. Motivo: los umbrales están
calibrados y viven en `src/firms.py`, cuyo docstring dice literalmente que
existe para ser *«fuente única de la lógica […] para que el script que la
genera y el que calibra el umbral no puedan divergir»*. Una segunda copia en
TypeScript, más la máscara de 234 celdas embarcada en el bundle, es justo lo
que ese módulo existe para impedir.

Las otras tres pruebas del spec siguen en Vitest, que es donde les toca.

### C5 · La celda se indexa con la convención de BORDE (16-11-2026)

Este plan se escribió cuando la inferencia usaba `argmin |ds.x − x_3035|`, es
decir, con `ds.x[0]` como **centro** de la columna 0. Mientras tanto, la rama de
ingesta creó `src/grid.py` como fuente única de la georreferenciación y adoptó la
convención de **borde**: `col = floor((x − ds.x[0]) / res)`, que es la que
construyó la etiqueta `is_fire_firms` y los parches. `get_ignition_tensor` ya
elige el parche con `celda_desde_xy`.

Al fusionar el rediseño con esa rama, las Tasks 3 y 4 quedaban media celda
desplazadas respecto al parche que se evalúa, justo el defecto que C2 quería
corregir. Se pasaron las dos a la convención de borde:

- `_bordes_celda` usa `celda_desde_xy` y `resolucion` de `src.grid`, y la celda
  `(fil, col)` ocupa `[x[col], x[col] + res] × [y[fil] − res, y[fil]]`.
- `indiceCelda` usa `Math.floor` en vez de `Math.round`, y `bordesCelda` sale de
  `ORIGEN + k·RES`, sin `± RES/2`.

**Las tareas pendientes siguen esta convención, no la del texto original.** En
la Task 12, las líneas de la malla caen en `ORIGEN_X + k·RES` y
`ORIGEN_Y − k·RES`, sin el `− RES/2`. En la Task 13 ya no hay dos convenciones
que reconciliar: la máscara, el proxy y el frontend usan la misma.

El código de las Tasks 3 y 4 que aparece más abajo es el original y se deja como
registro. El vigente es el del repositorio.

### Añadidos sobre el spec

Dos cosas que el spec no nombra y el plan añade. Ninguna cambia el diseño;
las dos salen de sus propias reglas.

**El directorio `src/web/lib/`.** El spec dice que se prueba *«sólo lo que
tiene lógica y puede mentir»* y que *«lo puramente presentacional no lleva
test»*. Eso exige separar las dos cosas, así que la lógica —cortes de peligro,
rejilla, contorno, borde con la API, formato— vive en `lib/` y los componentes
quedan como presentación. La tabla de componentes del spec se respeta entera.

**`lib/contorno.ts`.** El spec pide *«perímetro, no mancha»*, pero el backend
devuelve el avance como un anillo por píxel del modelo: dibujarlos tal cual da
una cuadrícula de cajitas. El contorno se obtiene cancelando las aristas que
comparten dos píxeles vecinos. Sin esta pieza, la frase del spec no se cumple.

---

## Global Constraints

Valores exactos, copiados del spec. Aplican a todas las tareas.

**Paleta — panel.** `--monte-hondo #0e2315` · `--monte #16341f` ·
`--monte-alto #1e4429` · `--linea #2f5c3c` · `--hueso #e5ece2` ·
`--apagado #93ad96` · `--tenue #6b8570`

**Paleta — escala de peligro.** `--bajo #6f9c78` (prob < 0,25) ·
`--moderado #d2b34c` (< 0,50) · `--alto #d4823a` (< 0,75) ·
`--extremo #c2412c` (≥ 0,75). Los cuatro cortes son los de
[inference.py:87-94](../../../src/api/inference.py#L87-L94) y no se redefinen
en ningún otro sitio del frontend.

**Regla de color.** El color pertenece a la salida del modelo. Lo observado se
dibuja sin croma. Los focos de FIRMS son marcas de `--hueso`, nunca rojas.

**Tipografía.** `Archivo` variable, una sola familia, vía `next/font/google` con
`axes: ["wdth"]`. Verificado el 21-09-2026: Google Fonts la sirve con
`font-stretch: 62% 125%` y `next/font` la declara con el eje `wdth` (62–125),
así que **el plan B de dos familias no hace falta**. Ancho normal para las
lecturas, `font-stretch: 75%` para rótulos de margen y metadatos.
`font-variant-numeric: tabular-nums` en `body`. Rótulos en minúscula, nunca en
versalitas.

**Números.** Decimales con coma y millares con punto, vía `toLocaleString("es-ES")`,
siempre a través de `lib/formato.ts`. Nunca `toFixed()` en un componente.

**Disposición.** Dos columnas. Collar de **296 px**, alineado arriba. **Sin
tarjetas**: filetes y alineación, no cajas ni sombras. Sin emoji. Sin degradados.
Cuando no hay consulta hecha, la mitad inferior del collar queda vacía y no se
rellena.

**Mapa.** Teselas Esri World Dark Gray Canvas:
`https://services.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}`
(ojo al orden `{z}/{y}/{x}`, que es el de ArcGIS REST y no el de OSM).
Atribución: `Esri, HERE, Garmin, © OpenStreetMap contributors, and the GIS user community`.
Filtro `brightness(.66) saturate(.42) contrast(1.08)` sobre `.leaflet-tile-pane`.
Verificado el 21-09-2026: HTTP 200 sobre la Península en z13/z15/z16/z17.

**Rejilla.** Origen real del datacubo (C1): `ORIGEN_X = 2674734.3466`,
`ORIGEN_Y = 2492195.9911` (bordes oeste y norte de la celda 0,0, ver C5), `RES = 1000`.
Paso por zoom: 1 km desde z13, 5 km desde z11, 25 km desde z9, oculta por debajo.

**Fechas.** `FECHA_MIN = "2008-01-01"`, `FECHA_MAX = "2024-12-31"` (último día
de `ds.time`, verificado). Nunca `new Date()` como `max`.

**Horizonte del avance.** Siempre el `horizon_days` que devuelve la respuesta.
Nunca una constante escrita en el frontend, y jamás «48h».

**FIRMS.** La capa se rotula **«anomalías térmicas 24 h»**, nunca «incendios
activos». El margen indica sensor y ventana.

**Idioma.** Todo el texto visible en español. Comentarios y nombres de fichero
en español, siguiendo el repo.

---

## File Structure

### Se crean

| Fichero | Responsabilidad |
|---|---|
| `src/web/lib/riesgo.ts` | probabilidad → nivel → token de color. Los cuatro cortes, una sola vez |
| `src/web/lib/laea.ts` | proj4, origen de la rejilla, índice y bordes de celda |
| `src/web/lib/api.ts` | tipos de respuesta, `FECHA_MIN`/`FECHA_MAX`, consulta que distingue error de resultado |
| `src/web/lib/formato.ts` | `toLocaleString("es-ES")` en un solo sitio |
| `src/web/lib/contorno.ts` | perímetro del avance a partir de los píxeles del modelo |
| `src/web/components/Collar.tsx` | columna, cabecera de marca, composición |
| `src/web/components/Consulta.tsx` | fecha y coordenadas |
| `src/web/components/EscalaRiesgo.tsx` | lectura, nivel y aguja sobre la escala bandeada |
| `src/web/components/HojaCondiciones.tsx` | las ocho variables |
| `src/web/components/Avance.tsx` | botón, área y velocidad de frente |
| `src/web/components/Aviso.tsx` | estado de error explícito |
| `src/web/components/MallaLAEA.tsx` | `L.GridLayer` de la rejilla 3035 |
| `src/web/components/FocosActivos.tsx` | capa conmutable de detecciones FIRMS |
| `src/web/vitest.config.mts` | arnés de pruebas |
| `src/api/firms_live.py` | proxy FIRMS: descarga, filtrado, caché |
| `scripts/export_fixed_sites.py` | genera la máscara de sitios fijos |
| `data/firms_sitios_fijos.json` | las 234 celdas, con su convención de rejilla |
| `tests/test_firms_live.py` | filtrado del proxy |

### Se modifican

| Fichero | Cambio |
|---|---|
| `src/web/app/page.tsx` | reescrito: orquestación, sin predicción inventada |
| `src/web/app/layout.tsx` | fuente Archivo, metadata honesta |
| `src/web/app/globals.css` | reescrito: tokens y clases del collar |
| `src/web/components/MapaContainer.tsx` | renombrado desde `MapContainer.tsx`, restilado |
| `src/web/package.json` | `proj4`, `vitest`, script `test` |
| `src/web/tsconfig.json` | excluir la plantilla muerta |
| `src/api/data_fetcher.py` | `_bordes_celda` (C2) y `precipitation` (C3) |
| `src/api/main.py` | `GET /fires/active` |
| `tests/test_data_fetcher.py` | tests de C2 y C3 |

### Se borran

| Fichero | Motivo |
|---|---|
| `src/web/components/RiskIndicator.tsx` | 0 bytes |
| `src/web/components/Sidebar.tsx` | sustituido por las seis piezas del collar |
| `src/web/src/app/` | plantilla muerta de create-next-app; Next la ignora porque existe `app/` en la raíz |

---

## Task 1: Andamiaje — limpieza, proj4 y Vitest

Sin arnés no hay TDD, así que va primero. Se lleva por delante la plantilla
muerta en el mismo commit porque es lo que hace que `vitest` no recoja dos
`page.tsx` distintos.

**Files:**
- Delete: `src/web/src/app/` (directorio completo), `src/web/components/RiskIndicator.tsx`
- Modify: `src/web/package.json`, `src/web/tsconfig.json`
- Create: `src/web/vitest.config.mts`, `src/web/lib/formato.ts`, `src/web/lib/formato.test.ts`

**Interfaces:**
- Consume: nada.
- Produce: `numero(valor: number, decimales: number): string` y
  `fecha(iso: string): string` desde `@/lib/formato`. Script `npm test`
  (= `vitest run`) desde `src/web/`.

- [ ] **Paso 1: Borrar la plantilla muerta y el fichero vacío**

```bash
cd src/web
git rm -r --quiet src/app
git rm --quiet components/RiskIndicator.tsx
```

Con el directorio se va también `favicon.ico`, que es el de create-next-app
—el triángulo de Vercel—, es decir parte de lo que este rediseño quita. La
aplicación queda sin favicon a propósito; ponerle uno propio no entra en el
alcance de este plan.

Comprobar que `src/web/src/` queda vacío o desaparece:

```bash
ls src 2>&1 || echo "src/ eliminado, correcto"
```

- [ ] **Paso 2: Instalar dependencias**

```bash
cd src/web
npm install proj4@^2.19.10
npm install --save-dev vitest@^3 @vitejs/plugin-react@^5 jsdom@^27 @testing-library/react@^16 @types/proj4@^2.5.6
```

`@testing-library/jest-dom` **no** se instala: las aserciones van con
`expect(...).toBeNull()` y `expect(...).not.toBeNull()` de Vitest, que no
necesitan matchers extra ni tocar `types` en `tsconfig.json`.

- [ ] **Paso 3: Añadir los scripts de prueba**

En `src/web/package.json`, dentro de `"scripts"`:

```json
    "test": "vitest run",
    "test:watch": "vitest"
```

- [ ] **Paso 4: Escribir la configuración de Vitest**

Crear `src/web/vitest.config.mts`:

```ts
import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";
import path from "node:path";

// El arnés cubre `lib/` (lógica que puede mentir) y los pocos componentes con
// ramas de verdad. Lo puramente presentacional no lleva test.
export default defineConfig({
    plugins: [react()],
    resolve: {
        alias: { "@": path.resolve(import.meta.dirname, ".") },
    },
    test: {
        environment: "jsdom",
        include: ["lib/**/*.test.{ts,tsx}", "components/**/*.test.{ts,tsx}"],
        exclude: ["node_modules/**", ".next/**"],
    },
});
```

- [ ] **Paso 5: Excluir la plantilla borrada de TypeScript**

En `src/web/tsconfig.json`, cambiar `"exclude"` a:

```json
  "exclude": [
    "node_modules",
    ".next"
  ]
```

- [ ] **Paso 6: Escribir el test que falla**

Crear `src/web/lib/formato.test.ts`:

```ts
import { describe, expect, it } from "vitest";
import { fecha, numero } from "./formato";

describe("numero", () => {
    it("usa coma decimal", () => {
        expect(numero(0.86, 2)).toBe("0,86");
    });

    it("usa punto de millares", () => {
        expect(numero(1842, 0)).toBe("1.842");
    });

    it("mantiene los decimales pedidos aunque sobren ceros", () => {
        expect(numero(0, 1)).toBe("0,0");
    });
});

describe("fecha", () => {
    it("pasa de ISO a dd/mm/aaaa", () => {
        expect(fecha("2024-08-14")).toBe("14/08/2024");
    });
});
```

- [ ] **Paso 7: Ejecutar el test y verificar que falla**

Run: `cd src/web && npm test`
Expected: FAIL — `Failed to resolve import "./formato"`.

- [ ] **Paso 8: Escribir `lib/formato.ts`**

```ts
/**
 * Todo el formato numérico de la interfaz pasa por aquí.
 *
 * Decimales con coma y millares con punto. Un `toFixed()` suelto en un
 * componente devuelve "0.86" y rompe la convención sin que nadie lo note,
 * así que el formato vive en un sitio y se prueba en un sitio.
 */
const LOCALE = "es-ES";

export function numero(valor: number, decimales: number): string {
    return valor.toLocaleString(LOCALE, {
        minimumFractionDigits: decimales,
        maximumFractionDigits: decimales,
    });
}

/** ISO (`2024-08-14`) a la forma que se lee en el collar (`14/08/2024`). */
export function fecha(iso: string): string {
    const [anyo, mes, dia] = iso.split("-");
    return `${dia}/${mes}/${anyo}`;
}
```

- [ ] **Paso 9: Ejecutar el test y verificar que pasa**

Run: `cd src/web && npm test`
Expected: PASS — 4 tests.

- [ ] **Paso 10: Comprobar que el proyecto sigue compilando**

Run: `cd src/web && npx tsc --noEmit`
Expected: sin errores.

- [ ] **Paso 11: Commit**

```bash
git add src/web/package.json src/web/package-lock.json src/web/tsconfig.json \
        src/web/vitest.config.mts src/web/lib/formato.ts src/web/lib/formato.test.ts
git commit -m "$(cat <<'EOF'
test(web): arnes de pruebas y formato numerico en un solo sitio

Vitest + Testing Library, proj4, y el borrado de src/web/src/app (plantilla
de create-next-app que Next ignoraba porque existe app/ en la raiz) y de
RiskIndicator.tsx (0 bytes).

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 2: `lib/riesgo.ts` — los cuatro cortes, una sola vez

**Files:**
- Create: `src/web/lib/riesgo.ts`, `src/web/lib/riesgo.test.ts`

**Interfaces:**
- Consume: nada.
- Produce: `interface Nivel { nombre: "bajo"|"moderado"|"alto"|"extremo"; corto: string; token: string; desde: number; hasta: number }`,
  `const NIVELES: readonly Nivel[]`, `nivelDe(probabilidad: number): Nivel`.
  `token` es el nombre de la variable CSS **sin** `var()`, p. ej. `"--extremo"`.

- [ ] **Paso 1: Escribir el test que falla**

Crear `src/web/lib/riesgo.test.ts`:

```ts
import { describe, expect, it } from "vitest";
import { NIVELES, nivelDe } from "./riesgo";

describe("nivelDe", () => {
    // Los cortes son los de src/api/inference.py:87-94. Se prueban por ambos
    // lados: un corte que se desplace media milesima cambia el color de la
    // lectura sin cambiar la cifra, y eso no se ve en una captura.
    it.each([
        [0, "bajo"],
        [0.2499, "bajo"],
        [0.25, "moderado"],
        [0.4999, "moderado"],
        [0.5, "alto"],
        [0.7499, "alto"],
        [0.75, "extremo"],
        [0.86, "extremo"],
        [1, "extremo"],
    ])("prob %s cae en %s", (prob, esperado) => {
        expect(nivelDe(prob).nombre).toBe(esperado);
    });

    it("da el token de color del spec", () => {
        expect(nivelDe(0.86).token).toBe("--extremo");
        expect(nivelDe(0.1).token).toBe("--bajo");
    });
});

describe("NIVELES", () => {
    it("cubre [0,1] sin huecos ni solapes", () => {
        expect(NIVELES[0].desde).toBe(0);
        expect(NIVELES[NIVELES.length - 1].hasta).toBe(1);
        for (let i = 1; i < NIVELES.length; i++) {
            expect(NIVELES[i].desde).toBe(NIVELES[i - 1].hasta);
        }
    });
});
```

- [ ] **Paso 2: Ejecutar el test y verificar que falla**

Run: `cd src/web && npm test`
Expected: FAIL — `Failed to resolve import "./riesgo"`.

- [ ] **Paso 3: Escribir `lib/riesgo.ts`**

```ts
/**
 * Probabilidad de ignición → nivel de peligro.
 *
 * Los cuatro cortes (0,25 / 0,50 / 0,75) son los que fija el backend en
 * src/api/inference.py:87-94. Están aquí una vez y sólo una: el frontend no
 * puede tener su propia opinión sobre dónde empieza "extremo", porque
 * entonces la cifra y el color contarían cosas distintas.
 *
 * `token` es el nombre de la variable CSS, sin `var()`, para que quien pinte
 * decida si la usa como color de texto, de trazo o de relleno.
 */
export interface Nivel {
    nombre: "bajo" | "moderado" | "alto" | "extremo";
    /** Forma corta para el pie de la escala, donde no cabe la larga. */
    corto: string;
    token: string;
    desde: number;
    hasta: number;
}

export const NIVELES: readonly Nivel[] = [
    { nombre: "bajo", corto: "bajo", token: "--bajo", desde: 0, hasta: 0.25 },
    { nombre: "moderado", corto: "mod", token: "--moderado", desde: 0.25, hasta: 0.5 },
    { nombre: "alto", corto: "alto", token: "--alto", desde: 0.5, hasta: 0.75 },
    { nombre: "extremo", corto: "extr", token: "--extremo", desde: 0.75, hasta: 1 },
];

/** El nivel al que pertenece una probabilidad. Cada corte pertenece al tramo de arriba. */
export function nivelDe(probabilidad: number): Nivel {
    for (const nivel of NIVELES) {
        if (probabilidad < nivel.hasta) return nivel;
    }
    return NIVELES[NIVELES.length - 1];
}
```

- [ ] **Paso 4: Ejecutar el test y verificar que pasa**

Run: `cd src/web && npm test`
Expected: PASS — 11 tests nuevos (9 del `it.each` + 2).

- [ ] **Paso 5: Commit**

```bash
git add src/web/lib/riesgo.ts src/web/lib/riesgo.test.ts
git commit -m "$(cat <<'EOF'
feat(web): escala de peligro con los cortes del backend

Los umbrales 0,25 / 0,50 / 0,75 los fija src/api/inference.py:87-94. Aqui
estan una vez, con test por ambos lados de cada corte.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 3: `lib/laea.ts` — la celda que evalúa el modelo

El origen de la rejilla **no** es un kilómetro redondo. Ver C1 arriba. Los
números de este test se calcularon con `pyproj` sobre las coordenadas reales
del datacubo y se comprobaron contra `proj4js`: coinciden a 0,1 mm en 3035 y a
seis decimales en grados.

**Files:**
- Create: `src/web/lib/laea.ts`, `src/web/lib/laea.test.ts`

**Interfaces:**
- Consume: `proj4` (npm).
- Produce: `ORIGEN_X`, `ORIGEN_Y`, `RES` (números), `aLAEA(lon, lat): [number, number]`,
  `a4326(x, y): [number, number]`, `indiceCelda(lat, lon): { col: number; fil: number }`,
  `bordesCelda(lat, lon): [number, number][]` (5 puntos `[lat, lon]`, anillo cerrado,
  mismo orden que el `cell_bounds` de la API).

- [ ] **Paso 1: Escribir el test que falla**

Crear `src/web/lib/laea.test.ts`:

```ts
import { describe, expect, it } from "vitest";
import { ORIGEN_X, ORIGEN_Y, RES, a4326, aLAEA, bordesCelda, indiceCelda } from "./laea";

// Punto de referencia: 40,2534 N / 5,14 O, dentro del dominio del datacubo.
const LAT = 40.2534;
const LON = -5.14;

// Calculado con pyproj sobre EPSG:3035 (el mismo transformador que usa
// src/api/data_fetcher.py) y verificado contra proj4js el 21-09-2026.
const CELL_BOUNDS_API: [number, number][] = [
    [40.246966, -5.148888],
    [40.255814, -5.15102],
    [40.257613, -5.139489],
    [40.248764, -5.137358],
    [40.246966, -5.148888],
];

describe("aLAEA", () => {
    it("coincide con pyproj", () => {
        const [x, y] = aLAEA(LON, LAT);
        expect(x).toBeCloseTo(3036106.7994, 3);
        expect(y).toBeCloseTo(2035245.809, 3);
    });
});

describe("indiceCelda", () => {
    it("da la celda del datacubo, no un kilometro redondo", () => {
        expect(indiceCelda(LAT, LON)).toEqual({ col: 361, fil: 457 });
    });

    it("el origen NO cae en kilometros redondos", () => {
        // Si alguien "limpia" estas constantes a 2674000 / 2492000, la malla
        // se desplaza 734 m en x y 196 m en y respecto a la que evalua el
        // modelo: parece correcta y no lo es. Ver C1 del plan.
        expect(ORIGEN_X % RES).toBeCloseTo(734.3466, 3);
        expect(ORIGEN_Y % RES).toBeCloseTo(195.9911, 3);
    });
});

describe("bordesCelda", () => {
    it("coincide con el cell_bounds que devuelve la API", () => {
        const bordes = bordesCelda(LAT, LON);
        expect(bordes).toHaveLength(5);
        bordes.forEach(([lat, lon], i) => {
            expect(lat).toBeCloseTo(CELL_BOUNDS_API[i][0], 5);
            expect(lon).toBeCloseTo(CELL_BOUNDS_API[i][1], 5);
        });
    });

    it("cierra el anillo", () => {
        const bordes = bordesCelda(LAT, LON);
        expect(bordes[0]).toEqual(bordes[4]);
    });

    it("dos puntos de la misma casilla dan la misma celda", () => {
        // 400 m al este y 400 m al sur del centro de la celda: sigue dentro.
        const centroX = ORIGEN_X + 361 * RES;
        const centroY = ORIGEN_Y - 457 * RES;
        const [lonDesviado, latDesviado] = a4326(centroX + 400, centroY - 400);
        expect(indiceCelda(latDesviado, lonDesviado)).toEqual({ col: 361, fil: 457 });
        expect(bordesCelda(latDesviado, lonDesviado)).toEqual(bordesCelda(LAT, LON));
    });
});
```

- [ ] **Paso 2: Ejecutar el test y verificar que falla**

Run: `cd src/web && npm test`
Expected: FAIL — `Failed to resolve import "./laea"`.

- [ ] **Paso 3: Escribir `lib/laea.ts`**

```ts
import proj4 from "proj4";

/**
 * La rejilla de IberFire en el navegador.
 *
 * EPSG:3035 (Lambert Azimuthal Equal Area, ETRS89) es la proyección del
 * datacubo. Sobre la Península cae girada respecto al norte, y esa inclinación
 * es la que hace que la malla tenga que dibujarse proyectada de verdad y no
 * como una trama recta.
 */
export const EPSG3035 =
    "+proj=laea +lat_0=52 +lon_0=10 +x_0=4321000 +y_0=3210000 " +
    "+ellps=GRS80 +towgs84=0,0,0,0,0,0,0 +units=m +no_defs";

/**
 * Origen real de la rejilla: el centro de la celda (0,0) de IberFire.nc.
 *
 *     x[:4]  [2674734.3466 2675734.3466 2676734.3466 ...]
 *     y[:4]  [2492195.9911 2491195.9911 2490195.9911 ...]
 *
 * NO son kilómetros redondos, y no se pueden redondear: hacerlo desplaza la
 * malla 734,35 m en x y 195,99 m en y respecto a las celdas que el modelo
 * evalúa. La malla saldría recta, bonita y falsa.
 */
export const ORIGEN_X = 2674734.3466;
export const ORIGEN_Y = 2492195.9911;
export const RES = 1000;

const proyeccion = proj4("EPSG:4326", EPSG3035);

/** Grados a metros LAEA. Ojo al orden: (lon, lat), como en proj4 y GeoJSON. */
export function aLAEA(lon: number, lat: number): [number, number] {
    const [x, y] = proyeccion.forward([lon, lat]);
    return [x, y];
}

/** Metros LAEA a grados, devueltos como (lon, lat). */
export function a4326(x: number, y: number): [number, number] {
    const [lon, lat] = proyeccion.inverse([x, y]);
    return [lon, lat];
}

/**
 * Índice de la celda que el modelo evalúa para un punto.
 *
 * Es la celda MÁS CERCANA por su centro, que es lo que hace
 * `argmin |ds.x − x_3035|` en src/api/data_fetcher.py. No es lo mismo que el
 * `floor` con el que se construyó la etiqueta de FIRMS: esas dos convenciones
 * se llevan media celda y no se pueden mezclar.
 */
export function indiceCelda(lat: number, lon: number): { col: number; fil: number } {
    const [x, y] = aLAEA(lon, lat);
    return {
        col: Math.round((x - ORIGEN_X) / RES),
        fil: Math.round((ORIGEN_Y - y) / RES),
    };
}

/**
 * Esquinas de la celda en `[lat, lon]`, anillo cerrado de 5 puntos.
 *
 * Mismo orden que el `cell_bounds` de la API para que las dos formas de
 * obtener la casilla se puedan comparar en un test.
 */
export function bordesCelda(lat: number, lon: number): [number, number][] {
    const { col, fil } = indiceCelda(lat, lon);
    const centroX = ORIGEN_X + col * RES;
    const centroY = ORIGEN_Y - fil * RES;
    const mitad = RES / 2;

    const esquinas: [number, number][] = [
        [centroX - mitad, centroY - mitad],
        [centroX - mitad, centroY + mitad],
        [centroX + mitad, centroY + mitad],
        [centroX + mitad, centroY - mitad],
    ].map(([x, y]) => {
        const [lon4326, lat4326] = a4326(x, y);
        return [lat4326, lon4326] as [number, number];
    });

    return [...esquinas, esquinas[0]];
}
```

- [ ] **Paso 4: Ejecutar el test y verificar que pasa**

Run: `cd src/web && npm test`
Expected: PASS.

- [ ] **Paso 5: Commit**

```bash
git add src/web/lib/laea.ts src/web/lib/laea.test.ts
git commit -m "$(cat <<'EOF'
feat(web): la rejilla EPSG:3035 real, no una redondeada al kilometro

El origen del datacubo es x=2674734,3466 / y=2492195,9911: redondearlo al
kilometro desplaza la malla 734 m en x. El test fija esos decimales para que
nadie los "limpie".

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 4: Backend — `cell_bounds` sobre la celda que se evalúa, y `precipitation`

Las correcciones C2 y C3. Van juntas porque tocan el mismo bloque de
`data_fetcher.py` dos veces (ignición y propagación) y el mismo test.

**Files:**
- Modify: `src/api/data_fetcher.py:371-396` (ignición) y `:459-484` (propagación)
- Test: `tests/test_data_fetcher.py`

**Interfaces:**
- Consume: nada.
- Produce: `_bordes_celda(ds, x_3035: float, y_3035: float) -> list[list[float]]` en
  `src.api.data_fetcher`. Devuelve 5 puntos `[lat, lon]`, anillo cerrado. La
  clave `precipitation` aparece en `features` de `/predict/ignition`.

- [ ] **Paso 1: Escribir los tests que fallan**

Añadir al final de `tests/test_data_fetcher.py`:

```python
# --- C2: el cuadrado que se dibuja tiene que ser la celda que se evalua ---

def test_bordes_celda_se_centra_en_el_centro_de_celda(synthetic_datacube):
    """El cuadrado iba centrado en el punto pedido, no en la celda.

    El modelo evalua el parche centrado en `argmin |ds.x - x_3035|`, asi que
    habia hasta 500 m de desfase en cada eje entre lo que se dibujaba y lo que
    se predecia. Con la malla EPSG:3035 dibujada encima se ve a simple vista.
    """
    from pyproj import Transformer

    from src.api.data_fetcher import _bordes_celda

    ds = synthetic_datacube
    centro_x = float(ds.x.values[10])
    centro_y = float(ds.y.values[10])

    # Un punto descentrado 400 m dentro de esa misma celda.
    bordes = _bordes_celda(ds, centro_x + 400.0, centro_y - 400.0)

    assert len(bordes) == 5
    assert bordes[0] == bordes[-1], "el anillo tiene que cerrar"

    a3035 = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    xs, ys = [], []
    for lat, lon in bordes[:-1]:
        x, y = a3035.transform(lon, lat)
        xs.append(x)
        ys.append(y)

    assert np.mean(xs) == pytest.approx(centro_x, abs=1.0)
    assert np.mean(ys) == pytest.approx(centro_y, abs=1.0)
    assert max(xs) - min(xs) == pytest.approx(1000.0, abs=2.0)
    assert max(ys) - min(ys) == pytest.approx(1000.0, abs=2.0)


def test_bordes_celda_ignora_lo_que_sobra_del_punto(synthetic_datacube):
    """Dos puntos de la misma celda dan el mismo cuadrado."""
    from src.api.data_fetcher import _bordes_celda

    ds = synthetic_datacube
    centro_x = float(ds.x.values[10])
    centro_y = float(ds.y.values[10])

    assert _bordes_celda(ds, centro_x + 400.0, centro_y) == \
           _bordes_celda(ds, centro_x - 400.0, centro_y)


# --- C3: la precipitacion se recoge y se tiraba ---

def test_la_precipitacion_esta_en_la_ventana_climatica():
    """El collar la muestra; `ext_feat` no la incluia, aunque el valor ya estaba."""
    import inspect

    from src.api import data_fetcher as df

    fuente = inspect.getsource(df.get_ignition_tensor)
    assert '"precipitation": today["total_precipitation_mean"]' in fuente
```

- [ ] **Paso 2: Ejecutar los tests y verificar que fallan**

Run: `python -m pytest tests/test_data_fetcher.py -q`
Expected: FAIL — `ImportError: cannot import name '_bordes_celda'` en los dos
primeros y `AssertionError` en el tercero.

- [ ] **Paso 3: Escribir el helper**

En `src/api/data_fetcher.py`, justo debajo de los dos `__transformer_*`
(sobre la línea 27):

```python
def _bordes_celda(ds, x_3035: float, y_3035: float) -> list[list[float]]:
    """Esquinas [lat, lon] de la celda del datacubo que contiene al punto.

    Se centra en el CENTRO DE CELDA -- ds.x[cx], ds.y[cy] -- y no en el punto
    pedido. El cuadrado que se devolvia antes iba centrado en x_3035/y_3035,
    o sea donde el usuario hizo click, mientras que el modelo evalua el parche
    centrado en la celda mas cercana: hasta 500 m de desfase en cada eje entre
    lo que se dibuja y lo que se predice.

    Sin rejilla de referencia el descuadre no se veia. El frontend ahora dibuja
    la malla EPSG:3035 encima, y la casilla resaltada tiene que caer dentro de
    ella: es la casilla que evalua el modelo, no la que rodea al raton.

    Anillo cerrado de 5 puntos, en el mismo orden que src/web/lib/laea.ts.
    """
    cx = int(np.abs(ds.x.values - x_3035).argmin())
    cy = int(np.abs(ds.y.values - y_3035).argmin())
    centro_x = float(ds.x.values[cx])
    centro_y = float(ds.y.values[cy])
    mitad = abs(float(ds.x.values[1]) - float(ds.x.values[0])) / 2.0

    esquinas = [
        (centro_x - mitad, centro_y - mitad),
        (centro_x - mitad, centro_y + mitad),
        (centro_x + mitad, centro_y + mitad),
        (centro_x + mitad, centro_y - mitad),
    ]
    bordes = []
    for x, y in esquinas:
        lon, lat = __transformer_to_4326.transform(x, y)
        bordes.append([lat, lon])
    bordes.append(bordes[0])
    return bordes
```

- [ ] **Paso 4: Usar el helper — SÓLO en la rama de ignición**

> **Corrección del 21-09-2026, durante la ejecución.** Este paso decía
> «en las dos ramas». Era un error mío: di por hecho que los dos bloques eran
> idénticos y no comprobé el de propagación. No lo son, y sustituir el de
> propagación es una regresión.
>
> El `cell_bounds` de la rama de propagación **no es un rectángulo de resalte**:
> es el marco de georreferenciación de la máscara 64×64 del modelo. Usa
> `res = 32000` (64 km de lado) y
> [inference.py:211-212](../../../src/api/inference.py#L211-L212) lo divide
> entre 64 para sacar exactamente 1 km por píxel. Con la celda de 1 km cada
> píxel pasaría a 15,6 m y el perímetro entero encogería a 1/64, mientras
> `area_hectares` —calculado aparte como `pixels_burned * 100`— seguiría dando
> la cifra correcta: el área buena junto a un polígono 4096 veces menor.
>
> La rama de propagación se deja como está, con un comentario nuevo que explica
> por qué no puede tocarse.

El bloque de abajo aparece **dos veces** en `data_fetcher.py`, pero sólo se
sustituye el de `get_ignition_tensor`. Se distinguen por su `res`: el de
ignición usa `res = 500`, el de propagación `res = 32000`. Los números de línea
del spec ya no valen aquí —el helper del paso anterior los ha desplazado—, así
que el reemplazo va anclado al texto.

Buscar (sólo la ocurrencia con `res = 500`):

```python
    # Calculate cell bounds (1km patch approx)
    res = 500 # 500m from center
    p1 = __transformer_to_4326.transform(x_3035 - res, y_3035 - res)
    p2 = __transformer_to_4326.transform(x_3035 - res, y_3035 + res)
    p3 = __transformer_to_4326.transform(x_3035 + res, y_3035 + res)
    p4 = __transformer_to_4326.transform(x_3035 + res, y_3035 - res)
    cell_bounds = [[p1[1], p1[0]], [p2[1], p2[0]], [p3[1], p3[0]], [p4[1], p4[0]], [p1[1], p1[0]]]
```

Sustituir por:

```python
    cell_bounds = _bordes_celda(ds, x_3035, y_3035)
```

Comprobar que queda exactamente lo que debe quedar:

```bash
grep -n "res = 500\|res = 32000\|_bordes_celda" src/api/data_fetcher.py
```

Esperado: la definición del helper, **una** llamada a `_bordes_celda` (ignición),
y `res = 32000` intacto (propagación). Ningún `res = 500`.

- [ ] **Paso 5: Añadir la precipitación**

En `get_ignition_tensor`, dentro del diccionario `ext_feat`, justo detrás de
la línea de `wind_direction`:

```python
        "precipitation": today["total_precipitation_mean"],
```

**Sólo en la rama de ignición.** El `ext_feat` de propagación no alimenta el
collar, y añadir un campo que nadie lee es justo lo que este proyecto está
quitando.

- [ ] **Paso 6: Ejecutar los tests y verificar que pasan**

Run: `python -m pytest tests/test_data_fetcher.py -q`
Expected: PASS — 18 tests.

- [ ] **Paso 7: Ejecutar la suite entera para descartar regresiones**

Run: `python -m pytest -q`
Expected: los mismos fallos que antes de esta tarea, ni uno más. Si la
suite estaba verde, sigue verde.

- [ ] **Paso 8: Commit**

```bash
git add src/api/data_fetcher.py tests/test_data_fetcher.py
git commit -m "$(cat <<'EOF'
fix(api): cell_bounds era el cuadrado del raton, no el de la celda

El cuadrado iba centrado en el punto pedido mientras el modelo evaluaba el
parche centrado en la celda mas cercana: hasta 500 m de desfase por eje. Sin
rejilla dibujada no se veia; con ella, la casilla no cae donde debe.

De paso, `precipitation` ya estaba en la ventana climatica y no llegaba al
frontend, que la declaraba en su tipo y nunca la recibia.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 5: `lib/api.ts` — distinguir un error de un resultado

Las correcciones 1, 2 y 3 del spec viven aquí. La API devuelve `{"error": "..."}`
con **HTTP 200**, así que `axios` no lanza y el objeto entra tal cual en el
estado. Con la fecha por defecto (`new Date()`, fuera del datacubo) eso pasaba
en el primer click de cualquier sesión.

**Files:**
- Create: `src/web/lib/api.ts`, `src/web/lib/api.test.ts`

**Interfaces:**
- Consume: nada (usa `fetch`, no axios).
- Produce:
  - `FECHA_MIN = "2008-01-01"`, `FECHA_MAX = "2024-12-31"`, `API_BASE`
  - `interface Condiciones { temperature?, humidity?, wind_speed?, wind_direction?, elevation?, forest_prop?, precipitation?, FWI? }` (todos `number | undefined`)
  - `interface Ignicion { probability: number; risk_level: string; cell_bounds: [number, number][]; features: Condiciones; x_3035: number; y_3035: number }`
  - `interface Avance { geojson_polygon: number[][][]; area_hectares: number; ros_m_min: number; horizon_days: number }`
  - `type Respuesta<T> = { ok: true; datos: T } | { ok: false; aviso: string }`
  - `consultarIgnicion(lat, lon, fecha): Promise<Respuesta<Ignicion>>`
  - `consultarAvance(lat, lon, fecha): Promise<Respuesta<Avance>>`

- [ ] **Paso 1: Escribir el test que falla**

Crear `src/web/lib/api.test.ts`:

```ts
import { afterEach, describe, expect, it, vi } from "vitest";
import { FECHA_MAX, consultarAvance, consultarIgnicion } from "./api";

function respondeCon(cuerpo: unknown, status = 200) {
    vi.stubGlobal(
        "fetch",
        vi.fn(async () => new Response(JSON.stringify(cuerpo), { status })),
    );
}

afterEach(() => {
    vi.unstubAllGlobals();
});

describe("consultarIgnicion", () => {
    it('trata {"error": ...} con HTTP 200 como aviso, no como resultado', async () => {
        // La API contesta 200 con un objeto de error. Antes ese objeto entraba
        // en el estado y se pintaba "undefined%".
        respondeCon({ error: "No se pueden predecir igniciones en fechas futuras no modeladas." });
        const r = await consultarIgnicion(40.25, -5.14, "2025-08-14");
        expect(r.ok).toBe(false);
        if (!r.ok) expect(r.aviso).toContain("fechas futuras");
    });

    it("no inventa una prediccion cuando la red falla", async () => {
        // page.tsx rellenaba probability: 0.12, risk_level: "Low" y lo pintaba
        // como si fuera del modelo.
        vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("Failed to fetch"); }));
        const r = await consultarIgnicion(40.25, -5.14, "2024-08-14");
        expect(r.ok).toBe(false);
        if (!r.ok) expect(r.aviso).toMatch(/no responde|no est/i);
    });

    it("trata un HTTP 500 como aviso", async () => {
        respondeCon({ detail: "boom" }, 500);
        const r = await consultarIgnicion(40.25, -5.14, "2024-08-14");
        expect(r.ok).toBe(false);
    });

    it("devuelve el resultado cuando la respuesta es buena", async () => {
        respondeCon({
            probability: 0.86,
            risk_level: "Extreme",
            cell_bounds: [[40.24, -5.14]],
            features: { temperature: 34.2, FWI: 38.2 },
            x_3035: 3036106.8,
            y_3035: 2035245.8,
        });
        const r = await consultarIgnicion(40.25, -5.14, "2024-08-14");
        expect(r.ok).toBe(true);
        if (r.ok) {
            expect(r.datos.probability).toBe(0.86);
            expect(r.datos.features.temperature).toBe(34.2);
        }
    });

    it("rechaza una respuesta 200 sin probabilidad", async () => {
        // Un 200 con el cuerpo cambiado no puede convertirse en "undefined%".
        respondeCon({ risk_level: "Extreme" });
        const r = await consultarIgnicion(40.25, -5.14, "2024-08-14");
        expect(r.ok).toBe(false);
    });
});

describe("consultarAvance", () => {
    it("no manda duration_hours", async () => {
        // El campo no existe en SpreadRequest: el backend lo ignoraba y el
        // boton anunciaba 48 h sobre un modelo de horizonte 1 dia.
        const espia = vi.fn(async () => new Response(JSON.stringify({
            geojson_polygon: [], area_hectares: 1842, ros_m_min: 2.4, horizon_days: 1,
        })));
        vi.stubGlobal("fetch", espia);
        await consultarAvance(40.25, -5.14, "2024-08-14");
        const cuerpo = JSON.parse(espia.mock.calls[0][1].body as string);
        expect(cuerpo).toEqual({ lat: 40.25, lon: -5.14, date: "2024-08-14" });
    });

    it("propaga el error del modelo sin cargar", async () => {
        respondeCon({ error: "Spread model not loaded. Weights may be missing." });
        const r = await consultarAvance(40.25, -5.14, "2024-08-14");
        expect(r.ok).toBe(false);
    });
});

describe("FECHA_MAX", () => {
    it("es el ultimo dia del datacubo, no hoy", () => {
        expect(FECHA_MAX).toBe("2024-12-31");
        expect(FECHA_MAX).not.toBe(new Date().toISOString().slice(0, 10));
    });
});
```

- [ ] **Paso 2: Ejecutar el test y verificar que falla**

Run: `cd src/web && npm test`
Expected: FAIL — `Failed to resolve import "./api"`.

- [ ] **Paso 3: Escribir `lib/api.ts`**

```ts
/**
 * El borde con la API, y el único sitio donde se decide si una respuesta es un
 * resultado o un aviso.
 *
 * La API contesta `{"error": "..."}` con HTTP 200. Eso significa que ni
 * `fetch` ni `axios` lanzan: el objeto de error entra tal cual en el estado si
 * nadie lo mira. Es lo que hacía page.tsx:63, y con la fecha por defecto
 * (`new Date()`, fuera del datacubo) pasaba en el primer click de cualquier
 * sesión, pintando `undefined%`.
 */
export const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "http://127.0.0.1:8000";

/** Primer día con datos climáticos y topográficos. Lo valida src/api/main.py:53. */
export const FECHA_MIN = "2008-01-01";

/**
 * Último día de `ds.time` en IberFire.nc.
 *
 * El selector tenía `max={new Date()}` — o sea hoy, que cae fuera del
 * datacubo. El límite del selector es el dato, no el calendario.
 */
export const FECHA_MAX = "2024-12-31";

export interface Condiciones {
    temperature?: number;
    humidity?: number;
    wind_speed?: number;
    wind_direction?: number;
    elevation?: number;
    forest_prop?: number;
    precipitation?: number;
    FWI?: number;
}

export interface Ignicion {
    probability: number;
    risk_level: string;
    cell_bounds: [number, number][];
    features: Condiciones;
    x_3035: number;
    y_3035: number;
}

export interface Avance {
    /** Un anillo por píxel del modelo, en [lon, lat]. */
    geojson_polygon: number[][][];
    area_hectares: number;
    ros_m_min: number;
    /** Lo dice la respuesta. El frontend no lo decide ni lo supone. */
    horizon_days: number;
}

export type Respuesta<T> = { ok: true; datos: T } | { ok: false; aviso: string };

const SIN_BACKEND =
    "La API de IberFire no responde. Comprueba que está levantada en " + API_BASE + ".";

/** Un POST con cuerpo JSON, que es la forma de los dos endpoints de predicción. */
function envio(cuerpo: Record<string, unknown>): RequestInit {
    return {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(cuerpo),
    };
}

async function pedir<T>(
    ruta: string,
    opciones: RequestInit,
    valida: (datos: Record<string, unknown>) => boolean,
): Promise<Respuesta<T>> {
    let respuesta: Response;
    try {
        respuesta = await fetch(API_BASE + ruta, opciones);
    } catch {
        // No se rellena nada. Una predicción inventada es peor que ninguna.
        return { ok: false, aviso: SIN_BACKEND };
    }

    let datos: Record<string, unknown>;
    try {
        datos = await respuesta.json();
    } catch {
        return { ok: false, aviso: "La API devolvió algo que no es JSON." };
    }

    if (!respuesta.ok) {
        return { ok: false, aviso: `La API respondió ${respuesta.status}.` };
    }
    // El caso de verdad: HTTP 200 con un objeto de error dentro.
    if (typeof datos.error === "string") {
        return { ok: false, aviso: datos.error };
    }
    if (!valida(datos)) {
        return { ok: false, aviso: "La API devolvió una respuesta incompleta." };
    }
    return { ok: true, datos: datos as T };
}

export function consultarIgnicion(
    lat: number,
    lon: number,
    fecha: string,
): Promise<Respuesta<Ignicion>> {
    return pedir<Ignicion>(
        "/predict/ignition",
        envio({ lat, lon, date: fecha }),
        (d) => typeof d.probability === "number",
    );
}

export function consultarAvance(
    lat: number,
    lon: number,
    fecha: string,
): Promise<Respuesta<Avance>> {
    // Sin `duration_hours`: SpreadRequest no declara ese campo y el modelo
    // tiene horizonte de un día (SPREAD_HORIZON_DAYS). El horizonte real
    // llega en `horizon_days` y se rotula con él.
    return pedir<Avance>(
        "/predict/spread",
        envio({ lat, lon, date: fecha }),
        (d) => typeof d.area_hectares === "number" && typeof d.horizon_days === "number",
    );
}
```

- [ ] **Paso 4: Ejecutar el test y verificar que pasa**

Run: `cd src/web && npm test`
Expected: PASS — 8 tests nuevos.

- [ ] **Paso 5: Commit**

```bash
git add src/web/lib/api.ts src/web/lib/api.test.ts
git commit -m "$(cat <<'EOF'
fix(web): un error con HTTP 200 ya no se pinta como prediccion

La API contesta {"error": ...} con 200, asi que nada lanzaba y el objeto
entraba en el estado: salia "undefined%". Con la fecha por defecto pasaba en
el primer click de cualquier sesion.

Fuera tambien la prediccion inventada del catch (probability 0,12) y el campo
duration_hours, que SpreadRequest no declara.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 6: El lenguaje visual — tokens, Archivo y el filete

Nada de esto se ve hasta la Task 9, pero todo lo que viene después lo usa.
Tailwind se queda por el reset y por `@theme inline`, que publica los tokens
como propiedades CSS con los nombres del spec; los componentes escriben clases
explícitas, no cadenas de utilidades.

**Files:**
- Modify: `src/web/app/globals.css` (reescrito), `src/web/app/layout.tsx`

**Interfaces:**
- Consume: nada.
- Produce: los tokens `--monte-hondo`, `--monte`, `--monte-alto`, `--linea`,
  `--hueso`, `--apagado`, `--tenue`, `--bajo`, `--moderado`, `--alto`,
  `--extremo`, `--collar`; y las clases `.tablero`, `.collar`, `.marca`,
  `.rotulo`, `.filete`, `.bloque`, `.pareja`, `.pareja-nombre`,
  `.pareja-valor`, `.pareja-unidad`, `.consulta-fila`, `.consulta-coords`, `.lectura`, `.lectura-cifra`,
  `.lectura-nivel`, `.escala`, `.escala-banda`, `.escala-aguja`,
  `.escala-pie`, `.accion`, `.aviso`, `.mapa`, `.margen-mapa`, `.conmutador`,
  `.vacio`.

- [ ] **Paso 1: Reescribir `app/globals.css`**

```css
@import "tailwindcss";

/* ===========================================================================
   El panel es el monte.

   La unica fuente de color de la interfaz es el dato: no hay color
   corporativo. Lo observado se dibuja sin croma y el color pertenece a la
   salida del modelo -- en un trabajo sobre prediccion, confundir lo medido
   con lo predicho es el error que no se puede cometer, y aqui lo impide la
   construccion, no la disciplina.

   Sin tarjetas: filetes y alineacion hacen el trabajo que hacian las cajas.
   =========================================================================== */

:root {
    --monte-hondo: #0e2315;
    --monte: #16341f;
    --monte-alto: #1e4429;
    --linea: #2f5c3c;
    --hueso: #e5ece2;
    --apagado: #93ad96;
    --tenue: #6b8570;

    /* Escala de peligro. Los cortes los fija src/api/inference.py:87-94 y los
       lee src/web/lib/riesgo.ts. Aqui solo estan los colores. */
    --bajo: #6f9c78;
    --moderado: #d2b34c;
    --alto: #d4823a;
    --extremo: #c2412c;

    --collar: 296px;
}

/* `inline` hace que las utilidades de Tailwind apunten a la variable y no a
   una copia de su valor, asi que los nombres del spec siguen siendo los
   nombres de verdad. */
@theme inline {
    --color-monte-hondo: var(--monte-hondo);
    --color-monte: var(--monte);
    --color-monte-alto: var(--monte-alto);
    --color-linea: var(--linea);
    --color-hueso: var(--hueso);
    --color-apagado: var(--apagado);
    --color-tenue: var(--tenue);
    --font-sans: var(--font-archivo), system-ui, sans-serif;
}

html,
body {
    height: 100%;
}

body {
    margin: 0;
    overflow: hidden;
    background: var(--monte-hondo);
    color: var(--hueso);
    font-family: var(--font-archivo), system-ui, sans-serif;
    /* Cifras de ancho fijo: una columna de lecturas que baila al actualizarse
       no se puede escanear en vertical. No hace falta monoespaciada. */
    font-variant-numeric: tabular-nums;
    -webkit-font-smoothing: antialiased;
}

/* --- Disposicion: collar a la izquierda, mapa a la derecha --------------- */

.tablero {
    display: grid;
    grid-template-columns: var(--collar) 1fr;
    height: 100vh;
}

.collar {
    display: flex;
    flex-direction: column;
    gap: 14px;
    align-content: start;
    padding: 20px 18px;
    overflow-y: auto;
    background: var(--monte);
    /* Filete, no sombra: el collar se separa del mapa por una linea. */
    border-right: 1px solid var(--linea);
}

.marca h1 {
    margin: 0;
    font-size: 21px;
    font-weight: 600;
    letter-spacing: -0.01em;
}

/* --- Rotulos de margen --------------------------------------------------- */

/* Condensado, como rotula un mapa: estrecho donde no cabe. El eje `wdth` de
   Archivo lleva el significado, no un cambio de familia. */
.rotulo {
    margin: 0;
    font-stretch: 75%;
    font-size: 11px;
    line-height: 1.5;
    letter-spacing: 0.045em;
    color: var(--tenue);
    text-transform: lowercase;
}

.filete {
    height: 0;
    margin: 2px 0;
    border: 0;
    border-top: 1px solid var(--linea);
}

.bloque {
    display: flex;
    flex-direction: column;
    gap: 6px;
}

/* --- Hoja de condiciones ------------------------------------------------- */

/* Nombre, valor y unidad en tres columnas. El valor va a la derecha con
   tabular-nums y decimales fijos, asi que las comas caen alineadas; la unidad
   tiene columna propia para poder leer la hoja en vertical, como un parte de
   observacion. */
.pareja {
    display: grid;
    grid-template-columns: 1fr auto 44px;
    gap: 0 8px;
    align-items: baseline;
    padding: 2px 0;
}

.pareja-nombre {
    font-stretch: 75%;
    font-size: 12px;
    color: var(--apagado);
}

.pareja-valor {
    font-size: 13px;
    text-align: right;
    color: var(--hueso);
}

.pareja-unidad {
    font-stretch: 75%;
    font-size: 11px;
    color: var(--tenue);
}

/* --- Consulta: fecha y coordenadas --------------------------------------- */

.consulta-fila {
    display: grid;
    grid-template-columns: 1fr auto;
    gap: 0 8px;
    align-items: center;
    padding: 2px 0;
}

.consulta-coords {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
    width: 150px;
}

/* --- El foco de atencion: la lectura sobre la escala --------------------- */

.lectura {
    display: flex;
    gap: 10px;
    align-items: baseline;
    margin: 0;
}

.lectura-cifra {
    font-size: 34px;
    font-weight: 600;
    line-height: 1;
    letter-spacing: -0.02em;
}

.lectura-nivel {
    font-stretch: 75%;
    font-size: 13px;
    letter-spacing: 0.05em;
}

.escala {
    position: relative;
    display: flex;
    height: 9px;
    margin-top: 4px;
    overflow: visible;
}

.escala-banda {
    height: 100%;
}

/* La aguja: un triangulo apuntando hacia arriba, justo debajo de la banda. */
.escala-aguja {
    position: absolute;
    top: 100%;
    width: 0;
    height: 0;
    margin-top: 2px;
    border-right: 4px solid transparent;
    border-bottom: 5px solid var(--hueso);
    border-left: 4px solid transparent;
    transform: translateX(-4px);
}

.escala-pie {
    display: flex;
    margin-top: 9px;
}

/* --- Accion -------------------------------------------------------------- */

.accion {
    padding: 8px 10px;
    font: inherit;
    font-stretch: 75%;
    font-size: 12px;
    letter-spacing: 0.05em;
    color: var(--hueso);
    text-transform: lowercase;
    cursor: pointer;
    background: transparent;
    border: 1px solid var(--linea);
    transition: background-color 120ms ease;
}

.accion:hover:not(:disabled) {
    background: var(--monte-alto);
}

.accion:disabled {
    color: var(--tenue);
    cursor: progress;
}

/* --- Campos -------------------------------------------------------------- */

.campo {
    width: 100%;
    padding: 5px 7px;
    font: inherit;
    font-size: 13px;
    color: var(--hueso);
    background: var(--monte-hondo);
    border: 1px solid var(--linea);
}

.campo:focus {
    outline: 1px solid var(--apagado);
    outline-offset: -1px;
}

/* --- Aviso --------------------------------------------------------------- */

/* Un aviso no es un resultado y no se parece a uno: filete a la izquierda en
   el color de peligro maximo, sin cifra, sin caja. */
.aviso {
    padding: 4px 0 4px 10px;
    font-size: 12px;
    line-height: 1.45;
    color: var(--apagado);
    border-left: 2px solid var(--extremo);
}

/* Cuando no hay consulta hecha la mitad inferior del collar queda vacia. Es
   correcto y no se rellena. */
.vacio {
    flex: 1;
}

/* --- Mapa ---------------------------------------------------------------- */

.mapa {
    position: relative;
    height: 100%;
}

.leaflet-container {
    z-index: 0;
    background: var(--monte-hondo);
}

/* El mando de calibracion: el mapa tiene que quedar por debajo del collar en
   valor. Por debajo de .5 de brillo pierde la geografia. */
.leaflet-tile-pane {
    filter: brightness(0.66) saturate(0.42) contrast(1.08);
}

.leaflet-control-attribution {
    font-stretch: 75%;
    font-size: 10px;
    color: var(--tenue);
    background: rgb(14 35 21 / 82%);
}

.leaflet-control-attribution a {
    color: var(--apagado);
}

/* Leaflet pinta los trazos como ATRIBUTOS DE PRESENTACION SVG (`stroke="..."`),
   y ahi `var(--x)` no se resuelve: el navegador lo descarta y sale el azul por
   defecto. Por eso el color de las capas va por clase CSS --que si gana al
   atributo-- y nunca por `pathOptions.color`. */
.celda-trazo {
    stroke: var(--hueso);
}

.avance-trazo {
    stroke: var(--extremo);
    fill: var(--extremo);
}

/* El margen de la hoja: proyeccion, paso de la rejilla y capas conmutables. */
.margen-mapa {
    position: absolute;
    right: 0;
    bottom: 0;
    left: 0;
    z-index: 400;
    display: flex;
    gap: 18px;
    align-items: center;
    padding: 7px 14px 22px;
    pointer-events: none;
    background: linear-gradient(to top, rgb(14 35 21 / 88%), transparent);
}

.margen-mapa > * {
    pointer-events: auto;
}

.conmutador {
    padding: 0;
    font: inherit;
    font-stretch: 75%;
    font-size: 11px;
    letter-spacing: 0.045em;
    color: var(--tenue);
    text-transform: lowercase;
    cursor: pointer;
    background: none;
    border: 0;
    border-bottom: 1px solid transparent;
}

.conmutador[aria-pressed="true"] {
    color: var(--hueso);
    border-bottom-color: var(--linea);
}
```

- [ ] **Paso 2: Reescribir `app/layout.tsx`**

```tsx
import type { Metadata } from "next";
import { Archivo } from "next/font/google";
import "./globals.css";

/**
 * Una sola familia, con el eje `wdth` usado como significado: ancho normal
 * para las lecturas, condensado (75) para rotulos de margen y metadatos. Es
 * como rotula un mapa -- estrecho donde no cabe.
 *
 * Comprobado el 21-09-2026: Google Fonts sirve Archivo como variable con
 * `font-stretch: 62% 125%`, y next/font la declara con el eje `wdth` (62-125).
 * El plan B de `Archivo` + `Archivo Narrow` como dos familias no hace falta.
 */
const archivo = Archivo({
    subsets: ["latin"],
    axes: ["wdth"],
    variable: "--font-archivo",
    display: "swap",
});

export const metadata: Metadata = {
    title: "IberFire",
    description:
        "Consulta de probabilidad de ignición y avance a 24 h sobre la rejilla de 1 km del datacubo IberFire.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
    return (
        <html lang="es" className={archivo.variable}>
            <body>{children}</body>
        </html>
    );
}
```

- [ ] **Paso 3: Comprobar que compila y que la fuente se resuelve**

Run: `cd src/web && npx tsc --noEmit && npm run build`
Expected: build correcto. Si `next/font` rechaza `axes: ["wdth"]`, el error
lo dice explícitamente y **entonces** —y sólo entonces— se aplica el plan B
del spec: dos familias, `Archivo` y `Archivo_Narrow`.

- [ ] **Paso 4: Commit**

```bash
git add src/web/app/globals.css src/web/app/layout.tsx
git commit -m "$(cat <<'EOF'
style(web): el panel es el monte

Tokens del spec, Archivo variable con el eje wdth como significado, y el
filtro de calibracion del mapa. Sin tarjetas: filetes y alineacion.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 7: `Aviso.tsx` y `EscalaRiesgo.tsx`

Las dos piezas con lógica de verdad, y por eso las dos que llevan test.

**Files:**
- Create: `src/web/components/Aviso.tsx`, `src/web/components/EscalaRiesgo.tsx`,
  `src/web/components/EscalaRiesgo.test.tsx`

**Interfaces:**
- Consume: `NIVELES`, `nivelDe` de `@/lib/riesgo`; `numero` de `@/lib/formato`.
- Produce: `<Aviso mensaje={string} />`, `<EscalaRiesgo probabilidad={number} />`.

- [ ] **Paso 1: Escribir el test que falla**

Crear `src/web/components/EscalaRiesgo.test.tsx`:

```tsx
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import EscalaRiesgo from "./EscalaRiesgo";

afterEach(cleanup);

describe("EscalaRiesgo", () => {
    it("escribe la cifra con coma decimal", () => {
        render(<EscalaRiesgo probabilidad={0.86} />);
        expect(screen.getByText("0,86")).not.toBeNull();
    });

    it("nombra el nivel en minuscula y en espanol", () => {
        render(<EscalaRiesgo probabilidad={0.86} />);
        expect(screen.getByText("extremo")).not.toBeNull();
    });

    it("nunca escribe un porcentaje: la lectura es la probabilidad", () => {
        const { container } = render(<EscalaRiesgo probabilidad={0.86} />);
        expect(container.textContent).not.toContain("%");
    });

    it("solo la banda de la aguja lleva color pleno", () => {
        const { container } = render(<EscalaRiesgo probabilidad={0.86} />);
        const bandas = Array.from(container.querySelectorAll(".escala-banda"));
        const opacidades = bandas.map((b) => (b as HTMLElement).style.opacity);
        expect(opacidades).toEqual(["0.18", "0.18", "0.18", "1"]);
    });

    it("coloca la aguja donde cae la probabilidad", () => {
        const { container } = render(<EscalaRiesgo probabilidad={0.86} />);
        const aguja = container.querySelector(".escala-aguja") as HTMLElement;
        expect(aguja.style.left).toBe("86%");
    });
});
```

- [ ] **Paso 2: Ejecutar el test y verificar que falla**

Run: `cd src/web && npm test`
Expected: FAIL — `Failed to resolve import "./EscalaRiesgo"`.

- [ ] **Paso 3: Escribir `components/EscalaRiesgo.tsx`**

```tsx
import { NIVELES, nivelDe } from "@/lib/riesgo";
import { numero } from "@/lib/formato";

/**
 * El foco de atencion del collar.
 *
 * No es un numero grande: es la lectura situada sobre una escala bandeada. Se
 * ve `0,86`, se ve que cae en *extremo*, y se ve a que distancia esta del
 * corte -- que es la informacion que un numero suelto esconde.
 *
 * Solo la banda que marca la aguja lleva color pleno; las otras tres quedan al
 * 18% sobre el fondo del panel.
 */
export default function EscalaRiesgo({ probabilidad }: { probabilidad: number }) {
    const nivel = nivelDe(probabilidad);
    const lectura = numero(probabilidad, 2);

    return (
        <section className="bloque">
            <p className="rotulo">ignición</p>
            <p className="lectura">
                <span className="lectura-cifra">{lectura}</span>
                <span className="lectura-nivel" style={{ color: `var(${nivel.token})` }}>
                    {nivel.nombre}
                </span>
            </p>

            <div
                className="escala"
                role="img"
                aria-label={`probabilidad ${lectura}, nivel ${nivel.nombre}`}
            >
                {NIVELES.map((banda) => (
                    <div
                        key={banda.nombre}
                        className="escala-banda"
                        style={{
                            flexGrow: banda.hasta - banda.desde,
                            flexBasis: 0,
                            background: `var(${banda.token})`,
                            opacity: banda.nombre === nivel.nombre ? 1 : 0.18,
                        }}
                    />
                ))}
                <span
                    className="escala-aguja"
                    style={{ left: `${probabilidad * 100}%` }}
                />
            </div>

            <div className="escala-pie" aria-hidden="true">
                {NIVELES.map((banda) => (
                    <span
                        key={banda.nombre}
                        className="rotulo"
                        style={{ flexGrow: banda.hasta - banda.desde, flexBasis: 0 }}
                    >
                        {banda.corto}
                    </span>
                ))}
            </div>
        </section>
    );
}
```

- [ ] **Paso 4: Escribir `components/Aviso.tsx`**

```tsx
/**
 * El estado de error, explicito.
 *
 * Sustituye a las dos formas que tenia el frontend de mentir: el `catch` que
 * rellenaba `probability: 0.12, risk_level: "Low"` y lo pintaba como si fuera
 * del modelo, y el objeto `{"error": ...}` con HTTP 200 que entraba en el
 * estado y salia como `undefined%`.
 *
 * No lleva cifra ni caja: un aviso no puede parecerse a un resultado.
 */
export default function Aviso({ mensaje }: { mensaje: string }) {
    return (
        <p className="aviso" role="alert">
            {mensaje}
        </p>
    );
}
```

- [ ] **Paso 5: Ejecutar el test y verificar que pasa**

Run: `cd src/web && npm test`
Expected: PASS — 5 tests nuevos.

- [ ] **Paso 6: Commit**

```bash
git add src/web/components/Aviso.tsx src/web/components/EscalaRiesgo.tsx \
        src/web/components/EscalaRiesgo.test.tsx
git commit -m "$(cat <<'EOF'
feat(web): la lectura sobre la escala, y el aviso que no finge ser resultado

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 8: `Consulta.tsx`, `HojaCondiciones.tsx` y `Avance.tsx`

**Files:**
- Create: `src/web/components/Consulta.tsx`, `src/web/components/HojaCondiciones.tsx`,
  `src/web/components/Avance.tsx`, `src/web/components/Avance.test.tsx`
- Modify: `src/web/lib/formato.ts`, `src/web/lib/formato.test.ts`

**Interfaces:**
- Consume: `FECHA_MIN`, `FECHA_MAX`, `Condiciones`, `Avance` (tipo) de `@/lib/api`;
  `numero` de `@/lib/formato`.
- Produce:
  - `coordenadaDesde(texto: string): number | null` en `@/lib/formato`
  - `<Consulta fecha onFecha punto onPunto />` con
    `punto: { lat: number; lon: number } | null`, `onPunto: (lat, lon) => void`
  - `<HojaCondiciones condiciones={Condiciones} />`
  - `<Avance resultado={Avance | null} simulando={boolean} onSimular={() => void} />`

- [ ] **Paso 1: Escribir los tests que fallan**

Añadir a `src/web/lib/formato.test.ts`, **ampliando el import que ya existe**
(`import { coordenadaDesde, fecha, numero } from "./formato";`) en vez de
añadir una segunda línea de import del mismo módulo:

```ts

describe("coordenadaDesde", () => {
    it("acepta coma decimal, que es como se escribe aqui", () => {
        expect(coordenadaDesde("40,2534")).toBe(40.2534);
    });

    it("acepta punto decimal, que es lo que pega quien copia de un mapa", () => {
        expect(coordenadaDesde("-5.14")).toBe(-5.14);
    });

    it("devuelve null en vez de NaN cuando no hay numero", () => {
        expect(coordenadaDesde("")).toBeNull();
        expect(coordenadaDesde("norte")).toBeNull();
    });
});
```

Crear `src/web/components/Avance.test.tsx`:

```tsx
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import Avance from "./Avance";

afterEach(cleanup);

const RESULTADO = {
    geojson_polygon: [],
    area_hectares: 1842,
    ros_m_min: 2.4,
    horizon_days: 1,
};

describe("Avance", () => {
    it("antes de simular muestra solo el boton", () => {
        render(<Avance resultado={null} simulando={false} onSimular={vi.fn()} />);
        expect(screen.getByRole("button").textContent).toBe("simular avance 24 h");
        expect(screen.queryByText("área")).toBeNull();
    });

    it("despues de simular muestra area y velocidad, y el boton cambia de nombre", () => {
        render(<Avance resultado={RESULTADO} simulando={false} onSimular={vi.fn()} />);
        expect(screen.getByRole("button").textContent).toBe("recalcular avance");
        expect(screen.getByText("1.842")).not.toBeNull();
        expect(screen.getByText("2,4")).not.toBeNull();
    });

    it("rotula el horizonte con el que devuelve la respuesta, nunca 48 h", () => {
        // El boton anunciaba "Simulando Avance (48h)" sobre un modelo cuyo
        // SPREAD_HORIZON_DAYS es 1.
        const { container } = render(
            <Avance resultado={{ ...RESULTADO, horizon_days: 2 }} simulando={false} onSimular={vi.fn()} />,
        );
        expect(container.textContent).toContain("avance 48 h");
        expect(container.textContent).not.toContain("24 h");
    });
});
```

- [ ] **Paso 2: Ejecutar los tests y verificar que fallan**

Run: `cd src/web && npm test`
Expected: FAIL — no existe `coordenadaDesde` ni `./Avance`.

- [ ] **Paso 3: Añadir `coordenadaDesde` a `lib/formato.ts`**

```ts
/**
 * Texto de un campo a coordenada.
 *
 * Acepta coma —que es como se escribe un decimal en español— y punto, que es
 * lo que pega quien copia de otro mapa. Devuelve `null` y no `NaN`: un `NaN`
 * viaja callado hasta la petición y vuelve como un error del backend sobre
 * coordenadas fuera de la Península, que no es lo que ha pasado.
 */
export function coordenadaDesde(texto: string): number | null {
    const valor = Number.parseFloat(texto.trim().replace(",", "."));
    return Number.isFinite(valor) ? valor : null;
}
```

- [ ] **Paso 4: Escribir `components/Avance.tsx`**

```tsx
import type { Avance as ResultadoAvance } from "@/lib/api";
import { numero } from "@/lib/formato";

interface AvanceProps {
    resultado: ResultadoAvance | null;
    simulando: boolean;
    onSimular: () => void;
}

/**
 * El bloque de avance, con sus dos estados.
 *
 * El horizonte se rotula con el `horizon_days` que devuelve la respuesta.
 * El boton anunciaba "Simulando Avance (48h)" y mandaba `duration_hours: 48`,
 * un campo que SpreadRequest ni declara, sobre un modelo cuyo
 * SPREAD_HORIZON_DAYS es 1. La accion conserva el nombre del verbo en los dos
 * estados: se simula o se recalcula, no se "genera" ni se "actualiza".
 */
export default function Avance({ resultado, simulando, onSimular }: AvanceProps) {
    const horas = (resultado?.horizon_days ?? 1) * 24;

    return (
        <section className="bloque">
            <p className="rotulo">avance {horas} h</p>

            {resultado && (
                <>
                    <div className="pareja">
                        <span className="pareja-nombre">área</span>
                        <span className="pareja-valor">{numero(resultado.area_hectares, 0)}</span>
                        <span className="pareja-unidad">ha</span>
                    </div>
                    <div className="pareja">
                        <span className="pareja-nombre">velocidad</span>
                        <span className="pareja-valor">{numero(resultado.ros_m_min, 1)}</span>
                        <span className="pareja-unidad">m/min</span>
                    </div>
                </>
            )}

            <button className="accion" onClick={onSimular} disabled={simulando}>
                {simulando
                    ? "simulando…"
                    : resultado
                      ? "recalcular avance"
                      : `simular avance ${horas} h`}
            </button>
        </section>
    );
}
```

- [ ] **Paso 5: Escribir `components/HojaCondiciones.tsx`**

```tsx
import type { Condiciones } from "@/lib/api";
import { numero } from "@/lib/formato";

/**
 * Las ocho variables, como una hoja de lectura.
 *
 * Valores alineados por la coma y unidades en columna propia, para escanearla
 * en vertical como un parte de observacion. Una variable que la API no manda
 * no se rellena con nada: se omite la fila.
 */
interface Fila {
    nombre: string;
    valor: number | undefined;
    unidad: string;
    decimales: number;
}

export default function HojaCondiciones({ condiciones }: { condiciones: Condiciones }) {
    const filas: Fila[] = [
        { nombre: "temperatura", valor: condiciones.temperature, unidad: "°C", decimales: 1 },
        { nombre: "humedad", valor: condiciones.humidity, unidad: "%", decimales: 1 },
        // El backend la da en m/s; el collar la lee en km/h, que es la unidad
        // en la que se habla de viento en un parte.
        {
            nombre: "viento",
            valor: condiciones.wind_speed === undefined ? undefined : condiciones.wind_speed * 3.6,
            unidad: "km/h",
            decimales: 1,
        },
        { nombre: "dirección", valor: condiciones.wind_direction, unidad: "°", decimales: 0 },
        { nombre: "elevación", valor: condiciones.elevation, unidad: "m", decimales: 0 },
        {
            nombre: "bosque",
            valor: condiciones.forest_prop === undefined ? undefined : condiciones.forest_prop * 100,
            unidad: "%",
            decimales: 1,
        },
        { nombre: "precipitación", valor: condiciones.precipitation, unidad: "mm", decimales: 1 },
        { nombre: "FWI", valor: condiciones.FWI, unidad: "", decimales: 1 },
    ];

    return (
        <section className="bloque">
            {filas
                .filter((fila) => fila.valor !== undefined)
                .map((fila) => (
                    <div className="pareja" key={fila.nombre}>
                        <span className="pareja-nombre">{fila.nombre}</span>
                        <span className="pareja-valor">{numero(fila.valor as number, fila.decimales)}</span>
                        <span className="pareja-unidad">{fila.unidad}</span>
                    </div>
                ))}
        </section>
    );
}
```

- [ ] **Paso 6: Escribir `components/Consulta.tsx`**

```tsx
"use client";

import { useEffect, useState } from "react";
import { FECHA_MAX, FECHA_MIN } from "@/lib/api";
import { coordenadaDesde, numero } from "@/lib/formato";

interface ConsultaProps {
    fecha: string;
    onFecha: (fecha: string) => void;
    punto: { lat: number; lon: number } | null;
    onPunto: (lat: number, lon: number) => void;
}

/**
 * Fecha y coordenadas: lo que fija la consulta.
 *
 * El `max` del selector es FECHA_MAX, el ultimo dia del datacubo, y no
 * `new Date()`. Con hoy como maximo, el valor por defecto caia fuera del
 * datacubo y el primer click de cualquier sesion volvia como error.
 */
export default function Consulta({ fecha, onFecha, punto, onPunto }: ConsultaProps) {
    const [lat, setLat] = useState("");
    const [lon, setLon] = useState("");

    // El click en el mapa es la via principal; los campos le siguen.
    useEffect(() => {
        if (!punto) return;
        setLat(numero(punto.lat, 4));
        setLon(numero(punto.lon, 4));
    }, [punto]);

    function enviar(evento: React.FormEvent) {
        evento.preventDefault();
        const valorLat = coordenadaDesde(lat);
        const valorLon = coordenadaDesde(lon);
        if (valorLat === null || valorLon === null) return;
        onPunto(valorLat, valorLon);
    }

    return (
        <form className="bloque" onSubmit={enviar}>
            <label className="consulta-fila">
                <span className="pareja-nombre">fecha</span>
                <input
                    className="campo"
                    type="date"
                    value={fecha}
                    min={FECHA_MIN}
                    max={FECHA_MAX}
                    onChange={(e) => onFecha(e.target.value)}
                />
            </label>

            <div className="consulta-fila">
                <span className="pareja-nombre">celda</span>
                <div className="consulta-coords">
                    <input
                        className="campo"
                        inputMode="decimal"
                        aria-label="latitud"
                        value={lat}
                        onChange={(e) => setLat(e.target.value)}
                    />
                    <input
                        className="campo"
                        inputMode="decimal"
                        aria-label="longitud"
                        value={lon}
                        onChange={(e) => setLon(e.target.value)}
                    />
                </div>
            </div>

            {/* El envio va por Enter; el boton existe para que el formulario
                sea usable con teclado y lector de pantalla. */}
            <button className="accion" type="submit">
                consultar
            </button>
        </form>
    );
}
```

- [ ] **Paso 7: Ejecutar los tests y verificar que pasan**

Run: `cd src/web && npm test`
Expected: PASS — 6 tests nuevos.

- [ ] **Paso 8: Commit**

```bash
git add src/web/lib/formato.ts src/web/lib/formato.test.ts \
        src/web/components/Consulta.tsx src/web/components/HojaCondiciones.tsx \
        src/web/components/Avance.tsx src/web/components/Avance.test.tsx
git commit -m "$(cat <<'EOF'
feat(web): consulta, hoja de condiciones y bloque de avance

El horizonte se rotula con el horizon_days de la respuesta, no con un "48h"
escrito a mano sobre un modelo de horizonte 1 dia. La hoja muestra ros_m_min
y area_hectares, que hoy se reciben y se tiran.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 9: `Collar.tsx` y `page.tsx` — el collar montado

Aquí se ve por primera vez la interfaz entera. `Sidebar.tsx` desaparece.

**Files:**
- Create: `src/web/components/Collar.tsx`, `src/web/components/Collar.test.tsx`
- Modify: `src/web/app/page.tsx` (reescrito)
- Delete: `src/web/components/Sidebar.tsx`

**Interfaces:**
- Consume: todo lo de las Tasks 5, 7 y 8; `MapaContainer` por `dynamic` (Task 10).
- Produce: `<Collar />` con las props que se listan abajo. `page.tsx` es el
  único sitio con estado.

- [ ] **Paso 1: Escribir el test que falla**

Es la primera viñeta de las pruebas del spec: *«una respuesta `{"error": ...}`
produce `Aviso`, nunca una cifra»*. La Task 5 fijó que la respuesta se
convierte en aviso; esto fija que el aviso no llega acompañado de una lectura.

Crear `src/web/components/Collar.test.tsx`:

```tsx
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import Collar from "./Collar";

afterEach(cleanup);

const BASE = {
    fecha: "2024-08-14",
    onFecha: vi.fn(),
    punto: { lat: 40.2534, lon: -5.14 },
    onPunto: vi.fn(),
    ignicion: null,
    aviso: null,
    avance: null,
    avisoAvance: null,
    simulandoAvance: false,
    onSimular: vi.fn(),
};

describe("Collar", () => {
    it("un aviso no trae ninguna lectura consigo", () => {
        const { container } = render(
            <Collar
                {...BASE}
                aviso="No se pueden predecir igniciones en fechas futuras no modeladas."
            />,
        );
        expect(screen.getByRole("alert")).not.toBeNull();
        expect(container.querySelector(".lectura-cifra")).toBeNull();
        expect(container.querySelector(".escala")).toBeNull();
    });

    it("sin consulta hecha, la mitad inferior queda vacia", () => {
        // No se rellena con ceros ni con guiones: no hay nada que decir.
        const { container } = render(<Collar {...BASE} />);
        expect(container.querySelector(".escala")).toBeNull();
        expect(container.querySelector(".pareja-unidad")).toBeNull();
        expect(screen.queryByRole("alert")).toBeNull();
    });
});
```

- [ ] **Paso 2: Ejecutar el test y verificar que falla**

Run: `cd src/web && npm test`
Expected: FAIL — `Failed to resolve import "./Collar"`.

- [ ] **Paso 3: Escribir `components/Collar.tsx`**

```tsx
import type { Avance as ResultadoAvance, Condiciones, Ignicion } from "@/lib/api";
import Aviso from "./Aviso";
import AvanceBloque from "./Avance";
import Consulta from "./Consulta";
import EscalaRiesgo from "./EscalaRiesgo";
import HojaCondiciones from "./HojaCondiciones";

interface CollarProps {
    fecha: string;
    onFecha: (fecha: string) => void;
    punto: { lat: number; lon: number } | null;
    onPunto: (lat: number, lon: number) => void;
    ignicion: Ignicion | null;
    aviso: string | null;
    avance: ResultadoAvance | null;
    avisoAvance: string | null;
    simulandoAvance: boolean;
    onSimular: () => void;
}

/**
 * El collar de una hoja cartografica lleva leyenda, escala, proyeccion y
 * fuente en el margen. Esta columna es ese collar.
 *
 * Cuando no hay consulta hecha, la mitad inferior queda vacia. Es correcto y
 * no se rellena: no hay nada que decir todavia.
 */
export default function Collar(props: CollarProps) {
    const condiciones: Condiciones | null = props.ignicion?.features ?? null;

    return (
        <aside className="collar">
            <header className="marca">
                <h1>IberFire</h1>
                <p className="rotulo">riesgo de ignición</p>
            </header>

            <hr className="filete" />

            <Consulta
                fecha={props.fecha}
                onFecha={props.onFecha}
                punto={props.punto}
                onPunto={props.onPunto}
            />

            <hr className="filete" />

            {props.aviso && <Aviso mensaje={props.aviso} />}

            {props.ignicion && (
                <>
                    <EscalaRiesgo probabilidad={props.ignicion.probability} />
                    <hr className="filete" />
                    {condiciones && <HojaCondiciones condiciones={condiciones} />}
                    <hr className="filete" />
                    {props.avisoAvance && <Aviso mensaje={props.avisoAvance} />}
                    <AvanceBloque
                        resultado={props.avance}
                        simulando={props.simulandoAvance}
                        onSimular={props.onSimular}
                    />
                </>
            )}

            <div className="vacio" />
        </aside>
    );
}
```

- [ ] **Paso 4: Reescribir `app/page.tsx`**

```tsx
"use client";

import dynamic from "next/dynamic";
import { useRef, useState } from "react";
import Collar from "@/components/Collar";
import {
    consultarAvance,
    consultarIgnicion,
    type Avance,
    type Ignicion,
} from "@/lib/api";

const Mapa = dynamic(() => import("@/components/MapaContainer"), {
    ssr: false,
    loading: () => <div className="mapa" />,
});

/** Primer dia de la ultima campaña completa del datacubo. */
const FECHA_INICIAL = "2024-08-14";

export default function Pagina() {
    const [fecha, setFecha] = useState(FECHA_INICIAL);
    const [punto, setPunto] = useState<{ lat: number; lon: number } | null>(null);
    const [ignicion, setIgnicion] = useState<Ignicion | null>(null);
    const [aviso, setAviso] = useState<string | null>(null);
    const [avance, setAvance] = useState<Avance | null>(null);
    const [avisoAvance, setAvisoAvance] = useState<string | null>(null);
    const [simulandoAvance, setSimulandoAvance] = useState(false);

    // Dos clicks seguidos en el mapa lanzan dos peticiones; la primera puede
    // volver despues de la segunda y pisar el resultado bueno. El contador
    // descarta las respuestas que ya no corresponden a la consulta vigente.
    const consultaVigente = useRef(0);

    async function consultar(lat: number, lon: number, cuando: string) {
        const mia = ++consultaVigente.current;
        setPunto({ lat, lon });
        setIgnicion(null);
        setAviso(null);
        setAvance(null);
        setAvisoAvance(null);

        const respuesta = await consultarIgnicion(lat, lon, cuando);
        if (mia !== consultaVigente.current) return;

        if (respuesta.ok) setIgnicion(respuesta.datos);
        else setAviso(respuesta.aviso);
    }

    function cambiarFecha(nueva: string) {
        setFecha(nueva);
        if (punto) void consultar(punto.lat, punto.lon, nueva);
    }

    async function simular() {
        if (!punto) return;
        setSimulandoAvance(true);
        setAvisoAvance(null);
        const respuesta = await consultarAvance(punto.lat, punto.lon, fecha);
        setSimulandoAvance(false);
        if (respuesta.ok) setAvance(respuesta.datos);
        else {
            setAvance(null);
            setAvisoAvance(respuesta.aviso);
        }
    }

    return (
        <main className="tablero">
            <Collar
                fecha={fecha}
                onFecha={cambiarFecha}
                punto={punto}
                onPunto={(lat, lon) => void consultar(lat, lon, fecha)}
                ignicion={ignicion}
                aviso={aviso}
                avance={avance}
                avisoAvance={avisoAvance}
                simulandoAvance={simulandoAvance}
                onSimular={() => void simular()}
            />
            <Mapa
                punto={punto}
                onPunto={(lat, lon) => void consultar(lat, lon, fecha)}
                avance={avance}
            />
        </main>
    );
}
```

- [ ] **Paso 5: Borrar `Sidebar.tsx`**

```bash
git rm --quiet src/web/components/Sidebar.tsx
```

- [ ] **Paso 6: Comprobar que no queda ninguna referencia**

Run: `grep -rn "Sidebar\|RiskIndicator\|IgnitionResult\|explanation" src/web/app src/web/components src/web/lib`
Expected: sin resultados. `explanation` sale del proyecto: el backend no lo
devuelve nunca y sólo lo rellenaba el mock.

- [ ] **Paso 7: Ejecutar la suite y el compilador**

Run: `cd src/web && npm test && npx tsc --noEmit`
Expected: los tests pasan. `tsc` **va a quejarse** de `@/components/MapaContainer`,
que todavía no existe: eso lo cierra la Task 10. Ningún otro error.

- [ ] **Paso 8: Commit**

```bash
git add src/web/components/Collar.tsx src/web/components/Collar.test.tsx src/web/app/page.tsx
git commit -m "$(cat <<'EOF'
refactor(web): el collar sustituye a Sidebar

227 lineas que hacian ocho cosas, repartidas en seis piezas. page.tsx queda
como unico sitio con estado, con un contador de peticion para que una
respuesta lenta no pise a la siguiente.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 10: `MapaContainer.tsx` — teselas Esri, calibración y la celda

**Files:**
- Rename + rewrite: `src/web/components/MapContainer.tsx` → `src/web/components/MapaContainer.tsx`

**Interfaces:**
- Consume: `bordesCelda` de `@/lib/laea`; `Avance` de `@/lib/api`.
- Produce: `export default function MapaContainer({ punto, onPunto, avance })` con
  `punto: { lat: number; lon: number } | null`,
  `onPunto: (lat: number, lon: number) => void`, `avance: Avance | null`.

- [ ] **Paso 1: Renombrar el fichero conservando el historial**

```bash
git mv src/web/components/MapContainer.tsx src/web/components/MapaContainer.tsx
```

- [ ] **Paso 2: Reescribir `components/MapaContainer.tsx`**

```tsx
"use client";

import { useEffect } from "react";
import { MapContainer, Polygon, TileLayer, useMap, useMapEvent } from "react-leaflet";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import type { Avance } from "@/lib/api";
import { bordesCelda } from "@/lib/laea";

/**
 * Teselas Esri World Dark Gray Canvas.
 *
 * Ojo al orden `{z}/{y}/{x}`: es el de ArcGIS REST (nivel/fila/columna) y no
 * el `{z}/{x}/{y}` de OSM. Con el orden cambiado las teselas cargan igual,
 * pero el mapa sale reflejado en la diagonal y cuesta darse cuenta.
 *
 * CARTO Dark Matter queda descartado: devuelve HTTP 200 y estampa
 * "API KEY REQUIRED" en diagonal sobre cada tesela.
 */
const TESELAS =
    "https://services.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}";
const ROTULOS =
    "https://services.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}";
const ATRIBUCION =
    "Esri, HERE, Garmin, &copy; OpenStreetMap contributors, and the GIS user community";

const CENTRO: [number, number] = [40.0, -3.7];
const LIMITES: [[number, number], [number, number]] = [
    [35.0, -10.0],
    [44.0, 5.0],
];

interface MapaProps {
    punto: { lat: number; lon: number } | null;
    onPunto: (lat: number, lon: number) => void;
    avance: Avance | null;
}

function Clicks({ onPunto }: { onPunto: (lat: number, lon: number) => void }) {
    useMapEvent("click", (evento) => onPunto(evento.latlng.lat, evento.latlng.lng));
    return null;
}

/**
 * Encuadre.
 *
 * El mapa NO persigue al raton: si la celda ya se ve, no se mueve nada. El
 * `flyTo` incondicional que habia antes reencuadraba en cada click, de modo
 * que comparar dos celdas vecinas obligaba a reorientarse cada vez.
 */
function Encuadre({ punto }: { punto: MapaProps["punto"] }) {
    const mapa = useMap();
    useEffect(() => {
        if (!punto) return;
        const destino = L.latLng(punto.lat, punto.lon);
        if (!mapa.getBounds().pad(-0.15).contains(destino)) {
            mapa.panTo(destino, { animate: true, duration: 0.6 });
        }
    }, [mapa, punto]);
    return null;
}

export default function MapaContainer({ punto, onPunto, avance }: MapaProps) {
    const celda = punto ? bordesCelda(punto.lat, punto.lon) : null;

    return (
        <div className="mapa">
            <MapContainer
                center={CENTRO}
                zoom={6}
                minZoom={5}
                maxZoom={16}
                maxBounds={LIMITES}
                maxBoundsViscosity={1}
                scrollWheelZoom
                zoomControl={false}
                style={{ height: "100%", width: "100%" }}
            >
                <TileLayer url={TESELAS} attribution={ATRIBUCION} maxNativeZoom={16} />
                <TileLayer url={ROTULOS} maxNativeZoom={16} />

                <Clicks onPunto={onPunto} />
                <Encuadre punto={punto} />

                {celda && (
                    <Polygon
                        positions={celda}
                        pathOptions={{
                            className: "celda-trazo",
                            weight: 1.5,
                            fill: false,
                        }}
                    />
                )}

                {/* El perímetro del avance lo añade la Task 11. */}
                {avance && null}
            </MapContainer>

            <div className="margen-mapa">
                <span className="rotulo">proyección EPSG:3035 · LAEA</span>
            </div>
        </div>
    );
}
```

- [ ] **Paso 3: Comprobar que compila**

Run: `cd src/web && npx tsc --noEmit`
Expected: sin errores (la Task 9 dejaba pendiente justo este import).

- [ ] **Paso 4: Verlo en el navegador**

```bash
cd src/web && npm run dev
```

Comprobar a ojo, en `http://localhost:3000`:
- el mapa es oscuro y queda por debajo del collar en valor;
- **ninguna tesela dice «API KEY REQUIRED»**;
- al hacer click sale un cuadrado de hueso, sin relleno y sin chincheta;
- al hacer click en una celda vecina el mapa **no** se mueve.

- [ ] **Paso 5: Commit**

```bash
git add src/web/components/MapaContainer.tsx
git commit -m "$(cat <<'EOF'
style(web): mapa oscuro Esri y la celda dibujada, sin chincheta

Fuera OSM claro y el flyTo incondicional que reencuadraba en cada click.
La celda se dibuja con lib/laea, asi que aparece antes de que conteste la API
y es, por construccion, la misma casilla que evalua el modelo.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 11: `lib/contorno.ts` — perímetro, no mancha

El backend devuelve el avance como **un anillo por píxel** del modelo
([inference.py:214-230](../../../src/api/inference.py#L214-L230)). Dibujarlos
uno a uno da una cuadrícula de cajitas, que es exactamente la mancha que el
spec descarta. Las aristas que comparten dos píxeles vecinos aparecen dos
veces y se cancelan; las que quedan una sola vez son el contorno.

**Files:**
- Create: `src/web/lib/contorno.ts`, `src/web/lib/contorno.test.ts`
- Modify: `src/web/components/MapaContainer.tsx`

**Interfaces:**
- Consume: nada.
- Produce: `contorno(anillos: number[][][]): [number, number][][]` — recibe lo
  que devuelve `geojson_polygon` (anillos de `[lon, lat]`) y devuelve anillos
  cerrados de `[lat, lon]`, listos para `<Polygon>`.

- [ ] **Paso 1: Escribir el test que falla**

Crear `src/web/lib/contorno.test.ts`:

```ts
import { describe, expect, it } from "vitest";
import { contorno } from "./contorno";

/** Casilla unidad con esquina inferior izquierda en (x, y), en [lon, lat]. */
function casilla(x: number, y: number): number[][] {
    return [
        [x, y + 1],
        [x + 1, y + 1],
        [x + 1, y],
        [x, y],
        [x, y + 1],
    ];
}

describe("contorno", () => {
    it("una casilla sola da su propio borde", () => {
        const anillos = contorno([casilla(0, 0)]);
        expect(anillos).toHaveLength(1);
        expect(anillos[0]).toHaveLength(5);
    });

    it("dos casillas pegadas dan un solo anillo de seis vertices", () => {
        // La arista compartida se cancela: el resultado es un rectangulo 2x1,
        // no dos cuadrados dibujados uno al lado del otro.
        const anillos = contorno([casilla(0, 0), casilla(1, 0)]);
        expect(anillos).toHaveLength(1);
        // Cuatro esquinas del rectangulo + los dos vertices donde estaba la
        // arista compartida, mas el cierre.
        expect(anillos[0]).toHaveLength(7);
    });

    it("dos casillas separadas dan dos anillos", () => {
        expect(contorno([casilla(0, 0), casilla(5, 5)])).toHaveLength(2);
    });

    it("devuelve [lat, lon], no [lon, lat]", () => {
        // geojson_polygon viene en [lon, lat]; Leaflet quiere [lat, lon].
        const [anillo] = contorno([casilla(10, 40)]);
        for (const [lat, lon] of anillo) {
            expect(lat).toBeGreaterThanOrEqual(40);
            expect(lon).toBeGreaterThanOrEqual(10);
        }
    });

    it("sin casillas no hay anillos", () => {
        expect(contorno([])).toEqual([]);
    });

    it("un bloque 3x3 no deja aristas por dentro", () => {
        const bloque: number[][][] = [];
        for (let x = 0; x < 3; x++) for (let y = 0; y < 3; y++) bloque.push(casilla(x, y));
        const anillos = contorno(bloque);
        expect(anillos).toHaveLength(1);
        expect(anillos[0]).toHaveLength(13);
    });

    it("un avance con un hueco dentro da dos anillos", () => {
        // Rosquilla 3x3 sin el centro: el exterior y el del agujero.
        const bloque: number[][][] = [];
        for (let x = 0; x < 3; x++) for (let y = 0; y < 3; y++) bloque.push(casilla(x, y));
        expect(contorno(bloque.filter((_, i) => i !== 4))).toHaveLength(2);
    });
});
```

- [ ] **Paso 2: Ejecutar el test y verificar que falla**

Run: `cd src/web && npm test`
Expected: FAIL — `Failed to resolve import "./contorno"`.

- [ ] **Paso 3: Escribir `lib/contorno.ts`**

```ts
/**
 * Contorno de un conjunto de casillas de rejilla.
 *
 * El backend devuelve el avance como un anillo por pixel del modelo, es decir
 * unas decenas de cuadrados de 1x1 km. Dibujarlos uno a uno da una cuadricula
 * de cajitas: la mancha que este rediseño descarta. Aqui se quedan solo las
 * aristas del borde --las que pertenecen a un unico pixel-- y se encadenan en
 * anillos cerrados.
 *
 * Las coordenadas se redondean a 7 decimales (~1 cm) para comparar aristas.
 * Los limites de dos pixeles vecinos se calculan en el backend por dos
 * caminos distintos (`min + (i+1)*paso` frente a `min + i*paso + paso`) y
 * pueden diferir en el ultimo bit; sin redondeo, una arista compartida no se
 * cancelaria y quedaria dibujada por dentro.
 */
const DECIMALES = 7;

function clave(punto: readonly number[]): string {
    return `${punto[0].toFixed(DECIMALES)},${punto[1].toFixed(DECIMALES)}`;
}

function claveArista(a: readonly number[], b: readonly number[]): string {
    const ka = clave(a);
    const kb = clave(b);
    return ka < kb ? `${ka}|${kb}` : `${kb}|${ka}`;
}

export function contorno(anillos: number[][][]): [number, number][][] {
    // 1. Contar cada arista sin orientación.
    const veces = new Map<string, number>();
    const extremos = new Map<string, [number[], number[]]>();

    for (const anillo of anillos) {
        for (let i = 0; i < anillo.length - 1; i++) {
            const k = claveArista(anillo[i], anillo[i + 1]);
            veces.set(k, (veces.get(k) ?? 0) + 1);
            extremos.set(k, [anillo[i], anillo[i + 1]]);
        }
    }

    // 2. Las aristas del borde son las que aparecen una sola vez.
    const vecinos = new Map<string, number[][]>();
    const puntos = new Map<string, number[]>();

    for (const [k, n] of veces) {
        if (n !== 1) continue;
        const [a, b] = extremos.get(k) as [number[], number[]];
        puntos.set(clave(a), a);
        puntos.set(clave(b), b);
        vecinos.set(clave(a), [...(vecinos.get(clave(a)) ?? []), b]);
        vecinos.set(clave(b), [...(vecinos.get(clave(b)) ?? []), a]);
    }

    // 3. Encadenar. Cada vértice del borde tiene exactamente dos aristas, así
    //    que basta con no repetir arista. Un avance con un hueco dentro sale
    //    como dos anillos: el exterior y el del agujero.
    const usadas = new Set<string>();
    const salida: [number, number][][] = [];

    for (const arranque of vecinos.keys()) {
        let actual = puntos.get(arranque) as number[];
        let siguiente = (vecinos.get(arranque) as number[][]).find(
            (v) => !usadas.has(claveArista(actual, v)),
        );
        if (!siguiente) continue;

        const camino: number[][] = [actual];
        while (siguiente) {
            usadas.add(claveArista(actual, siguiente));
            camino.push(siguiente);
            actual = siguiente;
            siguiente = (vecinos.get(clave(actual)) ?? []).find(
                (v) => !usadas.has(claveArista(actual, v)),
            );
        }

        if (camino.length > 2) {
            salida.push(camino.map(([lon, lat]) => [lat, lon] as [number, number]));
        }
    }

    return salida;
}
```

- [ ] **Paso 4: Ejecutar el test y verificar que pasa**

Run: `cd src/web && npm test`
Expected: PASS — 7 tests nuevos. Si el encadenado deja anillos partidos,
el test de «dos casillas pegadas» lo detecta: saldrían dos anillos en vez de uno.

- [ ] **Paso 5: Dibujar el perímetro en `MapaContainer.tsx`**

Añadir el import:

```tsx
import { contorno } from "@/lib/contorno";
```

Sustituir `{avance && null}` por:

```tsx
                {avance?.geojson_polygon?.length
                    ? contorno(avance.geojson_polygon).map((anillo, i) => (
                          <Polygon
                              key={`avance-${i}`}
                              positions={anillo}
                              pathOptions={{
                                  className: "avance-trazo",
                                  weight: 2,
                                  fillOpacity: 0.15,
                              }}
                          />
                      ))
                    : null}
```

- [ ] **Paso 6: Verificar en el navegador**

```bash
cd src/web && npm run dev
```

Consultar una celda y simular el avance. El resultado tiene que ser **un
perímetro cerrado con relleno tenue**, no una rejilla de cuadraditos con líneas
por dentro.

- [ ] **Paso 7: Commit**

```bash
git add src/web/lib/contorno.ts src/web/lib/contorno.test.ts \
        src/web/components/MapaContainer.tsx
git commit -m "$(cat <<'EOF'
feat(web): perimetro del avance, no una rejilla de cuadraditos

El backend manda un anillo por pixel del modelo. Las aristas compartidas se
cancelan y queda el contorno. Redondeo a 7 decimales porque los limites de dos
pixeles vecinos se calculan por dos caminos y difieren en el ultimo bit.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 12: `MallaLAEA.tsx` — la rejilla real sobre el mapa

Sale girada respecto al norte, que es como cae la LAEA sobre la Península. Una
trama CSS saldría recta y sería falsa; una malla anclada en kilómetros redondos
saldría girada **y** desplazada 734 m, que es peor porque parecería correcta.

**Files:**
- Create: `src/web/components/MallaLAEA.tsx`
- Modify: `src/web/lib/laea.ts`, `src/web/lib/laea.test.ts`, `src/web/components/MapaContainer.tsx`

**Interfaces:**
- Consume: `ORIGEN_X`, `ORIGEN_Y`, `RES`, `aLAEA`, `a4326` de `@/lib/laea`.
- Produce: `pasoParaZoom(zoom: number): number | null` en `@/lib/laea`;
  `<MallaLAEA visible={boolean} />` (componente de react-leaflet, devuelve `null`).

- [ ] **Paso 1: Escribir el test que falla**

Añadir a `src/web/lib/laea.test.ts`, **ampliando el import que ya existe** con
`pasoParaZoom`:

```ts

describe("pasoParaZoom", () => {
    it.each([
        [16, 1000],
        [13, 1000],
        [12, 5000],
        [11, 5000],
        [10, 25000],
        [9, 25000],
        [8, null],
        [5, null],
    ])("z%i usa paso %s", (zoom, esperado) => {
        expect(pasoParaZoom(zoom)).toBe(esperado);
    });

    it("los pasos grandes son multiplos del pequeno", () => {
        // Asi las lineas de 5 km y 25 km son un subconjunto de las de 1 km y
        // la malla no "salta" al cambiar de zoom.
        expect(5000 % 1000).toBe(0);
        expect(25000 % 5000).toBe(0);
    });
});
```

- [ ] **Paso 2: Ejecutar el test y verificar que falla**

Run: `cd src/web && npm test`
Expected: FAIL — `pasoParaZoom is not a function`.

- [ ] **Paso 3: Añadir `pasoParaZoom` a `lib/laea.ts`**

```ts
/**
 * Paso de la malla según el zoom, en metros.
 *
 * Por debajo de z9 no se dibuja: a esa escala 25 km son unos pocos píxeles y
 * la malla deja de ser una rejilla para ser una trama gris encima del mapa.
 * Los tres pasos son múltiplos entre sí y comparten origen, así que las líneas
 * de 5 km son un subconjunto de las de 1 km y la malla no salta al cambiar de
 * zoom: sólo se aclara.
 */
export function pasoParaZoom(zoom: number): number | null {
    if (zoom >= 13) return 1000;
    if (zoom >= 11) return 5000;
    if (zoom >= 9) return 25000;
    return null;
}
```

- [ ] **Paso 4: Escribir `components/MallaLAEA.tsx`**

```tsx
"use client";

import { useEffect } from "react";
import { useMap } from "react-leaflet";
import L from "leaflet";
import { ORIGEN_X, ORIGEN_Y, RES, a4326, aLAEA, pasoParaZoom } from "@/lib/laea";

/** Cuántos vértices se muestrean por línea. */
const MUESTRAS = 4;

/**
 * La malla EPSG:3035 dibujada de verdad.
 *
 * Sale girada respecto al norte, que es como cae la LAEA sobre la Península:
 * cada línea se proyecta punto a punto en vez de trazarse recta sobre el
 * lienzo. Con MUESTRAS = 4 sobra -- en una tesela de 256 px la curvatura son
 * décimas de píxel -- pero dos puntos por línea dejarían costuras visibles
 * entre teselas al alejarse.
 */
const MallaGrid = L.GridLayer.extend({
    // `this` declarado explícitamente: en un método de object literal, con
    // `strict` activado, TypeScript no sabe sobre qué se va a invocar. `_map`
    // es interno de Leaflet, pero está puesto antes de que se llame a
    // createTile y es la vía que usa el propio GridLayer.
    createTile(this: L.GridLayer & { _map: L.Map }, coords: L.Coords): HTMLElement {
        const lienzo = document.createElement("canvas");
        const tam = this.getTileSize();
        lienzo.width = tam.x;
        lienzo.height = tam.y;

        const paso = pasoParaZoom(coords.z);
        if (paso === null) return lienzo;

        const ctx = lienzo.getContext("2d");
        if (!ctx) return lienzo;

        const mapa = this._map;
        const origenPx = coords.scaleBy(tam);

        const aPixel = (x: number, y: number): [number, number] => {
            const [lon, lat] = a4326(x, y);
            const p = mapa.project(L.latLng(lat, lon), coords.z).subtract(origenPx);
            return [p.x, p.y];
        };

        // Rectángulo que ocupa la tesela en 3035, con una celda de margen para
        // que las líneas que entran por el borde no queden cortadas.
        const esquinas = ([
            [0, 0],
            [tam.x, 0],
            [0, tam.y],
            [tam.x, tam.y],
        ] as [number, number][]).map(([px, py]) => {
            const ll = mapa.unproject(origenPx.add(L.point(px, py)), coords.z);
            return aLAEA(ll.lng, ll.lat);
        });
        const xs = esquinas.map((e) => e[0]);
        const ys = esquinas.map((e) => e[1]);
        const xMin = Math.min(...xs) - paso;
        const xMax = Math.max(...xs) + paso;
        const yMin = Math.min(...ys) - paso;
        const yMax = Math.max(...ys) + paso;

        // ORIGEN_X/ORIGEN_Y son ya el borde oeste y el borde norte de la
        // celda (0,0): convencion de BORDE de src/grid.py (C5).
        const bordeX = ORIGEN_X;
        const bordeY = ORIGEN_Y;

        ctx.strokeStyle = "rgba(229, 236, 226, 0.13)";
        ctx.lineWidth = 1;

        const traza = (puntos: [number, number][]) => {
            ctx.beginPath();
            puntos.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
            ctx.stroke();
        };

        for (
            let n = Math.ceil((xMin - bordeX) / paso);
            n <= Math.floor((xMax - bordeX) / paso);
            n++
        ) {
            const x = bordeX + n * paso;
            traza(
                Array.from({ length: MUESTRAS + 1 }, (_, i) =>
                    aPixel(x, yMin + ((yMax - yMin) * i) / MUESTRAS),
                ),
            );
        }

        for (
            let m = Math.ceil((bordeY - yMax) / paso);
            m <= Math.floor((bordeY - yMin) / paso);
            m++
        ) {
            const y = bordeY - m * paso;
            traza(
                Array.from({ length: MUESTRAS + 1 }, (_, i) =>
                    aPixel(xMin + ((xMax - xMin) * i) / MUESTRAS, y),
                ),
            );
        }

        return lienzo;
    },
});

export default function MallaLAEA({ visible }: { visible: boolean }) {
    const mapa = useMap();

    useEffect(() => {
        if (!visible) return;
        const capa = new (MallaGrid as unknown as new (opciones?: L.GridLayerOptions) => L.GridLayer)({
            pane: "overlayPane",
        });
        capa.addTo(mapa);
        return () => {
            mapa.removeLayer(capa);
        };
    }, [mapa, visible]);

    return null;
}
```

- [ ] **Paso 5: Enchufarla en `MapaContainer.tsx`**

Ampliar el import de React (`useEffect` ya está desde la Task 10) y añadir
los nuevos:

```tsx
import { useEffect, useState } from "react";
import { bordesCelda, pasoParaZoom } from "@/lib/laea";
import MallaLAEA from "./MallaLAEA";
import { numero } from "@/lib/formato";
```

Añadir el componente que sigue al zoom, junto a `Clicks` y `Encuadre`:

```tsx
function Zoom({ onZoom }: { onZoom: (zoom: number) => void }) {
    const mapa = useMapEvent("zoomend", () => onZoom(mapa.getZoom()));
    return null;
}
```

Dentro de `MapaContainer`, antes del `return`:

```tsx
    const [zoom, setZoom] = useState(6);
    const [malla, setMalla] = useState(true);
    const paso = pasoParaZoom(zoom);
```

Dentro del `<MapContainer>`, junto a `<Clicks>` y `<Encuadre>`:

```tsx
                <Zoom onZoom={setZoom} />
                <MallaLAEA visible={malla} />
```

Y el margen pasa a:

```tsx
            <div className="margen-mapa">
                <span className="rotulo">proyección EPSG:3035 · LAEA</span>
                <button
                    className="conmutador"
                    aria-pressed={malla}
                    onClick={() => setMalla((v) => !v)}
                >
                    {paso === null
                        ? "rejilla — acerca para verla"
                        : `rejilla ${numero(paso / 1000, 0)} km`}
                </button>
            </div>
```

- [ ] **Paso 6: Ejecutar tests y compilador**

Run: `cd src/web && npm test && npx tsc --noEmit`
Expected: PASS, sin errores de tipos.

- [ ] **Paso 7: Verificar en el navegador lo que ningún test puede ver**

```bash
cd src/web && npm run dev
```

Con el mapa en z13 o más:
- **la malla sale girada**, no perfectamente horizontal y vertical. Si sale
  recta, se está dibujando en el sistema equivocado;
- **la celda consultada encaja exactamente en una casilla de la malla**. Si
  queda descuadrada, el origen o la convención de redondeo están mal (ver C1
  y C2 del plan);
- al alejar a z12 el rótulo dice `rejilla 5 km` y las líneas que quedan son
  un subconjunto de las que había, no un juego nuevo;
- por debajo de z9 la malla desaparece y el rótulo lo dice.

- [ ] **Paso 8: Commit**

```bash
git add src/web/components/MallaLAEA.tsx src/web/components/MapaContainer.tsx \
        src/web/lib/laea.ts src/web/lib/laea.test.ts
git commit -m "$(cat <<'EOF'
feat(web): la malla EPSG:3035 dibujada, girada y en su sitio

L.GridLayer propio con proj4: cada linea se proyecta punto a punto, asi que
sale girada respecto al norte -- como cae la LAEA sobre la Peninsula. Anclada
en el origen real del datacubo, no en kilometros redondos.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 13: La máscara de sitios fijos

Los 234 sitios fijos se calculan hoy dentro de `quitar_sitios_fijos`, a partir
de CSV históricos de cientos de MB que viven en el disco externo. La API no
puede depender de ellos, así que el resultado se exporta una vez y se versiona.

**Files:**
- Modify: `src/firms.py:98-108`
- Create: `scripts/export_fixed_sites.py`, `data/firms_sitios_fijos.json`
- Test: `tests/test_firms_live.py` (primera mitad)

**Interfaces:**
- Consume: `src.firms.a_rejilla`, `src.firms.cargar`.
- Produce: `celdas_de_sitios_fijos(d, anyos_min=ANYOS_SITIO_FIJO) -> set[tuple[int, int]]`
  en `src.firms`, con pares `(fil, col)`. Y el fichero `data/firms_sitios_fijos.json`
  con la forma `{"origen_x", "origen_y", "res", "anyos_min", "convencion", "celdas": [[fil, col], …]}`.

- [ ] **Paso 1: Escribir el test que falla**

Crear `tests/test_firms_live.py`:

```python
"""El filtrado de FIRMS en vivo, y la mascara que lo alimenta."""
import numpy as np
import pandas as pd
import pytest


def _detecciones(filas):
    """DataFrame con la forma que devuelve src.firms.a_rejilla."""
    return pd.DataFrame(
        {
            "fil": [f for f, _, _ in filas],
            "col": [c for _, c, _ in filas],
            "acq_date": pd.to_datetime([a for _, _, a in filas]),
        }
    )


def test_una_celda_con_ocho_anyos_es_sitio_fijo():
    """Una celda con detecciones en 8 anyos distintos es una instalacion.

    Son 234 celdas (0,13%) que aportan el 4,8% de las detecciones, con mediana
    de 14 cada una frente a 1 en el resto. Ver el docstring de src/firms.py.
    """
    from src.firms import celdas_de_sitios_fijos

    fija = [(10, 20, f"{anyo}-07-15") for anyo in range(2012, 2020)]   # 8 anyos
    ocasional = [(30, 40, f"{anyo}-07-15") for anyo in range(2012, 2015)]  # 3

    fijos = celdas_de_sitios_fijos(_detecciones(fija + ocasional))
    assert fijos == {(10, 20)}


def test_varias_detecciones_del_mismo_anyo_no_hacen_un_sitio_fijo():
    """El criterio son ANYOS distintos, no numero de detecciones."""
    from src.firms import celdas_de_sitios_fijos

    muchas = [(10, 20, f"2015-07-{dia:02d}") for dia in range(1, 21)]
    assert celdas_de_sitios_fijos(_detecciones(muchas)) == set()


def test_quitar_sitios_fijos_usa_la_misma_lista():
    """Las dos funciones no pueden divergir: una define y la otra aplica."""
    from src.firms import celdas_de_sitios_fijos, quitar_sitios_fijos

    fija = [(10, 20, f"{anyo}-07-15") for anyo in range(2012, 2020)]
    ocasional = [(30, 40, "2015-07-15")]
    d = _detecciones(fija + ocasional)

    fijos = celdas_de_sitios_fijos(d)
    quedan = quitar_sitios_fijos(d, verbose=False)

    assert (10, 20) in fijos
    assert set(zip(quedan["fil"], quedan["col"])) == {(30, 40)}
```

- [ ] **Paso 2: Ejecutar el test y verificar que falla**

Run: `python -m pytest tests/test_firms_live.py -q`
Expected: FAIL — `ImportError: cannot import name 'celdas_de_sitios_fijos'`.

- [ ] **Paso 3: Extraer `celdas_de_sitios_fijos` en `src/firms.py`**

Sustituir `quitar_sitios_fijos` (líneas 98-108) por:

```python
def celdas_de_sitios_fijos(d, anyos_min=ANYOS_SITIO_FIJO):
    """Celdas (fil, col) con detecciones en `anyos_min` o mas anyos distintos.

    Una celda asi no es un incendio, es una instalacion. Se separa de
    `quitar_sitios_fijos` porque el proxy de FIRMS en vivo necesita la LISTA
    --que se exporta una vez a data/firms_sitios_fijos.json-- y no el
    DataFrame filtrado: los CSV historicos de los que sale ocupan cientos de
    MB y viven en el disco externo, asi que la API no puede recalcularla.

    Definir y aplicar tienen que salir del mismo sitio o acaban divergiendo.
    """
    d = d.copy()
    d["celda"] = d["fil"].values * 100000 + d["col"].values
    anyos = d.groupby("celda")["acq_date"].apply(lambda s: s.dt.year.nunique())
    return {(int(c // 100000), int(c % 100000))
            for c in anyos[anyos >= anyos_min].index}


def quitar_sitios_fijos(d, anyos_min=ANYOS_SITIO_FIJO, verbose=True):
    d = d.copy()
    d["celda"] = d["fil"].values * 100000 + d["col"].values
    fijos = {f * 100000 + c for f, c in celdas_de_sitios_fijos(d, anyos_min)}
    quita = d["celda"].isin(fijos)
    if verbose:
        print(f"  sitios fijos ({anyos_min}+ anyos): {len(fijos)} celdas, "
              f"{quita.sum():,} detecciones ({100*quita.mean():.1f}%)")
    return d[~quita]
```

- [ ] **Paso 4: Ejecutar los tests y verificar que pasan**

Run: `python -m pytest tests/test_firms_live.py -q`
Expected: PASS — 3 tests.

- [ ] **Paso 5: Escribir `scripts/export_fixed_sites.py`**

```python
#!/usr/bin/env python3
"""Exporta la mascara de sitios fijos de FIRMS para el proxy en vivo.

Las 234 celdas que `src/firms.py` identifica como instalaciones salen de los
CSV historicos de MODIS y VIIRS (cientos de MB, en el disco externo) cruzados
con la rejilla del datacubo (28 GB). La API no puede abrir nada de eso en cada
arranque, asi que el resultado se calcula una vez aqui y se versiona.

CONVENCION DE REJILLA -- importante. `a_rejilla` indexa con
`floor((x - ds.x[0]) / res)`, es decir tratando ds.x[0] como el BORDE de la
columna 0. Es la convencion de src/grid.py, la misma con la que la inferencia
elige el parche y con la que el frontend dibuja la celda (C5). No usar argmin:
trataria ds.x[0] como CENTRO y desplazaria todo medio kilometro.

Uso:
    python scripts/export_fixed_sites.py
"""
import argparse
import json
import sys
from pathlib import Path

import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config
from src.firms import ANYOS_SITIO_FIJO, a_rejilla, cargar, celdas_de_sitios_fijos
from src.paths import processed_dir

SALIDA = Path(__file__).resolve().parents[1] / "data" / "firms_sitios_fijos.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datacube", default=config.DATACUBE_PATH)
    ap.add_argument("--output", default=SALIDA)
    args = ap.parse_args()

    print(f"📂 {args.datacube}")
    ds = xr.open_dataset(args.datacube)
    res = abs(float(ds.x[1]) - float(ds.x[0]))

    print("🛰️  Detecciones")
    d = a_rejilla(cargar(processed_dir() / "firms"), ds)
    celdas = sorted(celdas_de_sitios_fijos(d, ANYOS_SITIO_FIJO))
    print(f"\n📍 sitios fijos: {len(celdas)} celdas")

    salida = {
        "descripcion": (
            "Celdas con detecciones FIRMS en 8 o mas anyos distintos: no son "
            "incendios, son instalaciones fijas (industria, antorchas de gas). "
            "Generado por scripts/export_fixed_sites.py."
        ),
        "convencion": (
            "col = floor((x_3035 - origen_x) / res); "
            "fil = floor((origen_y - y_3035) / res). "
            "origen_* es ds.x[0]/ds.y[0] tratado como BORDE de la celda 0, que "
            "es como indexa src.firms.a_rejilla -- NO como centro."
        ),
        "origen_x": float(ds.x[0]),
        "origen_y": float(ds.y[0]),
        "res": res,
        "anyos_min": ANYOS_SITIO_FIJO,
        "celdas": [[fil, col] for fil, col in celdas],
    }
    Path(args.output).write_text(json.dumps(salida, indent=1), encoding="utf-8")
    print(f"💾 {args.output}")


if __name__ == "__main__":
    main()
```

- [ ] **Paso 6: Generarla**

Requiere el disco externo montado (`DATACUBE_PATH` y los CSV en
`IBERFIRE_PROCESSED_DIR/firms`).

Run: `python scripts/export_fixed_sites.py`
Expected: imprime `sitios fijos: 234 celdas` — el número que documenta
`src/firms.py`. Si sale otro, **parar**: o los CSV han cambiado o la rejilla
no es la de siempre, y en ambos casos hay que entender por qué antes de
seguir.

- [ ] **Paso 7: Comprobar el fichero**

```bash
python -c "
import json; d = json.load(open('data/firms_sitios_fijos.json'))
print(d['origen_x'], d['origen_y'], d['res'], d['anyos_min'], len(d['celdas']))
"
```
Expected: `2674734.3466... 2492195.9911... 1000.0 8 234`

- [ ] **Paso 8: Commit**

```bash
git add src/firms.py scripts/export_fixed_sites.py data/firms_sitios_fijos.json \
        tests/test_firms_live.py
git commit -m "$(cat <<'EOF'
feat(firms): exportar la mascara de sitios fijos para el proxy en vivo

celdas_de_sitios_fijos sale de quitar_sitios_fijos para que definir y aplicar
compartan implementacion. El proxy no puede abrir los CSV historicos ni el
datacubo, asi que las 234 celdas se versionan con su convencion de rejilla
escrita al lado: es floor desde ds.x[0], media celda distinta de la que usa
la inferencia.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 14: `GET /fires/active` — el proxy de FIRMS

La única parte del rediseño que añade código a la API. La clave no puede viajar
al navegador, y el filtrado se queda aquí para no tener una segunda copia de
los umbrales calibrados en TypeScript (C4).

**Files:**
- Create: `src/api/firms_live.py`
- Modify: `src/api/main.py`, `tests/test_firms_live.py`

**Interfaces:**
- Consume: `VIIRS_CONF_OK`, `GRUPO_MINIMO`, `filtrar_por_grupo` de `src.firms`.
- Produce, en `src.api.firms_live`:
  - `SENSOR`, `AREA`, `DIAS`, `TTL_SEGUNDOS`, `ROTULO`, `MASCARA_PATH`
  - `@dataclass(frozen=True) class Mascara(origen_x, origen_y, res, celdas)` con
    `celdas: frozenset[tuple[int, int]]`, y `Mascara.desde_json(path)`
  - `indice_celda(mascara, lat, lon) -> tuple[int, int]`
  - `centro_celda(mascara, fil, col) -> tuple[float, float]` (lat, lon)
  - `filtrar(filas: list[dict], mascara, minimo=GRUPO_MINIMO) -> list[dict]`
  - `async focos_activos() -> list[dict]`
- Y `GET /fires/active` en `main.py`, que devuelve
  `{"focos": [...], "sensor": str, "ventana_horas": int, "rotulo": str}` o `{"error": str}`.

- [ ] **Paso 1: Escribir los tests que fallan**

Añadir a `tests/test_firms_live.py`:

```python
# --- El filtrado en vivo ---

@pytest.fixture
def mascara():
    from src.api.firms_live import Mascara

    # Mismo origen y convencion que data/firms_sitios_fijos.json, con una
    # unica celda marcada como instalacion.
    return Mascara(
        origen_x=2674734.3466,
        origen_y=2492195.9911,
        res=1000.0,
        celdas=frozenset({(457, 361)}),
    )


def _fila(lat, lon, confidence="n", frp=12.0, acq_date="2026-09-21"):
    return {"latitude": str(lat), "longitude": str(lon), "confidence": confidence,
            "frp": str(frp), "acq_date": acq_date}


def test_indice_celda_y_centro_celda_son_inversos(mascara):
    """Fija la convencion: floor desde el origen tratado como borde."""
    from src.api.firms_live import centro_celda, indice_celda

    lat, lon = centro_celda(mascara, 457, 361)
    assert indice_celda(mascara, lat, lon) == (457, 361)


def test_descarta_la_confianza_baja(mascara):
    """VIIRS da la confianza como l/n/h. Solo valen n y h."""
    from src.api.firms_live import centro_celda, filtrar

    a = centro_celda(mascara, 500, 300)
    b = centro_celda(mascara, 500, 301)
    filas = [_fila(*a, confidence="l"), _fila(*b, confidence="l")]
    assert filtrar(filas, mascara) == []


def test_descarta_una_deteccion_suelta(mascara):
    """Una quema de rastrojo es una deteccion aislada; un incendio produce
    varias contiguas. El minimo de 2 celdas-dia esta calibrado contra
    EFFIS >=30 ha. [R51]"""
    from src.api.firms_live import centro_celda, filtrar

    sola = centro_celda(mascara, 500, 300)
    assert filtrar([_fila(*sola)], mascara) == []


def test_conserva_dos_celdas_contiguas(mascara):
    from src.api.firms_live import centro_celda, filtrar

    a = centro_celda(mascara, 500, 300)
    b = centro_celda(mascara, 500, 301)
    focos = filtrar([_fila(*a), _fila(*b)], mascara)
    assert len(focos) == 2
    assert {f["confianza"] for f in focos} == {"n"}


def test_descarta_las_celdas_de_la_mascara(mascara):
    """El sitio fijo se cae aunque tenga vecino: no es un incendio."""
    from src.api.firms_live import centro_celda, filtrar

    fijo = centro_celda(mascara, 457, 361)
    vecino = centro_celda(mascara, 457, 362)
    otro = centro_celda(mascara, 457, 363)

    focos = filtrar([_fila(*fijo), _fila(*vecino), _fila(*otro)], mascara)
    celdas = {(round(f["lat"], 4), round(f["lon"], 4)) for f in focos}
    assert (round(fijo[0], 4), round(fijo[1], 4)) not in celdas
    assert len(focos) == 2


def test_una_fila_ilegible_no_tumba_la_capa(mascara):
    """El CSV del NRT llega a veces con filas truncadas."""
    from src.api.firms_live import centro_celda, filtrar

    a = centro_celda(mascara, 500, 300)
    b = centro_celda(mascara, 500, 301)
    # Confianza valida para que la fila llegue al parseo de coordenadas.
    filas = [_fila(*a), {"latitude": "", "longitude": "x", "confidence": "n"}, _fila(*b)]
    assert len(filtrar(filas, mascara)) == 2


def test_el_rotulo_no_dice_incendios():
    """El filtro type==0 (fuego de vegetacion) no existe en los productos NRT
    y es el que mas descarta: 13,5% de MODIS y 30% de VIIRS. Rotular esto como
    "incendios activos" seria afirmar algo que los datos no sostienen."""
    from src.api.firms_live import ROTULO

    assert "anomal" in ROTULO.lower()
    assert "incendio" not in ROTULO.lower()


def test_la_mascara_versionada_se_lee_y_trae_las_234_celdas():
    from src.api.firms_live import MASCARA_PATH, Mascara

    if not MASCARA_PATH.exists():
        pytest.skip("falta data/firms_sitios_fijos.json: correr scripts/export_fixed_sites.py")
    m = Mascara.desde_json(MASCARA_PATH)
    assert m.res == 1000.0
    assert len(m.celdas) == 234
```

- [ ] **Paso 2: Ejecutar los tests y verificar que fallan**

Run: `python -m pytest tests/test_firms_live.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.api.firms_live'`.

- [ ] **Paso 3: Escribir `src/api/firms_live.py`**

```python
"""Proxy de las anomalias termicas de FIRMS de las ultimas 24 h.

Capa de contexto: NO interviene en la prediccion.

Por que un endpoint y no una llamada directa desde el navegador: la clave
(FIRMS_MAP_KEY) no puede viajar al cliente. Y ya que la peticion sale de aqui,
el filtrado se queda aqui tambien. Los umbrales estan calibrados y viven en
src/firms.py, cuyo docstring dice que existe para ser "fuente unica de la
logica [...] para que el script que la genera y el que calibra el umbral no
puedan divergir": una segunda copia en TypeScript es justo lo que ese modulo
impide.

LO QUE NO SE PUEDE FILTRAR EN VIVO
----------------------------------
`type == 0` (fuego de vegetacion). La columna no existe en los productos NRT.
Es el filtro que MAS descarta -- el 13,5% de MODIS y el 30% de VIIRS -- y no
esta disponible. En consecuencia esta capa se rotula "anomalias termicas 24 h"
y no "incendios activos". Rotularla de otro modo seria afirmar algo que los
datos no sostienen.

CONVENCION DE REJILLA
---------------------
`indice_celda` usa `floor` desde el origen tratado como BORDE de la celda 0,
que es como indexo `src.firms.a_rejilla` la mascara de sitios fijos. La
inferencia y el frontend usan el centro mas cercano. Media celda de diferencia:
no se pueden mezclar.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import pyproj

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.firms import GRUPO_MINIMO, VIIRS_CONF_OK, filtrar_por_grupo

# NOAA-20 en tiempo casi real. S-NPP serviria igual; se elige uno y se rotula,
# en vez de unir dos sensores con sensibilidades distintas en una sola capa.
SENSOR = "VIIRS_NOAA20_NRT"
AREA = "-10,35,5,44"  # recuadro de la Peninsula, el mismo que valida la API
DIAS = 1
ROTULO = "anomalías térmicas 24 h"

# FIRMS refresca cada ~3 h y admite 5.000 peticiones por cada 10 minutos.
# Con 15 minutos de cache queda lejisimos del limite y el dato nunca es mas
# viejo que el propio refresco.
TTL_SEGUNDOS = 900

URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{clave}/{sensor}/{area}/{dias}"
MASCARA_PATH = Path(__file__).resolve().parents[2] / "data" / "firms_sitios_fijos.json"

_a3035 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
_a4326 = pyproj.Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)


@dataclass(frozen=True)
class Mascara:
    origen_x: float
    origen_y: float
    res: float
    celdas: frozenset[tuple[int, int]]

    @classmethod
    def desde_json(cls, path: Path) -> "Mascara":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            origen_x=float(d["origen_x"]),
            origen_y=float(d["origen_y"]),
            res=float(d["res"]),
            celdas=frozenset((int(f), int(c)) for f, c in d["celdas"]),
        )


def indice_celda(mascara: Mascara, lat: float, lon: float) -> tuple[int, int]:
    """(fil, col) con la convencion de `src.firms.a_rejilla`: floor desde el borde."""
    x, y = _a3035.transform(lon, lat)
    return (
        int(math.floor((mascara.origen_y - y) / mascara.res)),
        int(math.floor((x - mascara.origen_x) / mascara.res)),
    )


def centro_celda(mascara: Mascara, fil: int, col: int) -> tuple[float, float]:
    """(lat, lon) del centro de esa celda. Inversa de `indice_celda`."""
    x = mascara.origen_x + (col + 0.5) * mascara.res
    y = mascara.origen_y - (fil + 0.5) * mascara.res
    lon, lat = _a4326.transform(x, y)
    return lat, lon


def filtrar(filas: list[dict], mascara: Mascara, minimo: int = GRUPO_MINIMO) -> list[dict]:
    """Aplica los tres criterios que SI son aplicables en vivo.

    Confianza (la columna viene), sitios fijos (la mascara esta embarcada) y
    agrupacion minima de 2 celdas-dia. El cuarto --type == 0-- no existe en el
    NRT; ver el docstring del modulo.
    """
    utiles = []
    for fila in filas:
        confianza = str(fila.get("confidence", "")).strip().lower()
        if confianza not in VIIRS_CONF_OK:
            continue
        try:
            lat = float(fila["latitude"])
            lon = float(fila["longitude"])
        except (KeyError, TypeError, ValueError):
            # El CSV del NRT llega a veces con filas truncadas. Una fila mala
            # no puede tumbar la capa entera.
            continue
        try:
            frp = float(fila.get("frp") or 0.0)
        except ValueError:
            frp = 0.0

        celda = indice_celda(mascara, lat, lon)
        if celda in mascara.celdas:
            continue
        utiles.append({
            "lat": lat, "lon": lon, "frp": frp,
            "confianza": confianza,
            "fecha": str(fila.get("acq_date", "")),
            "_celda": celda,
        })

    if not utiles:
        return []

    dias = {fecha: i for i, fecha in enumerate(sorted({f["fecha"] for f in utiles}))}
    puntos = sorted({(dias[f["fecha"]], f["_celda"][0], f["_celda"][1]) for f in utiles})
    vivos = filtrar_por_grupo(puntos, minimo)

    return [
        {k: v for k, v in f.items() if k != "_celda"}
        for f in utiles
        if (dias[f["fecha"]], f["_celda"][0], f["_celda"][1]) in vivos
    ]


_cache: tuple[float, list[dict]] | None = None
_mascara: Mascara | None = None


def cargar_mascara() -> Mascara:
    global _mascara
    if _mascara is None:
        if not MASCARA_PATH.exists():
            raise RuntimeError(
                f"No existe {MASCARA_PATH}. Generala con "
                "scripts/export_fixed_sites.py (requiere el disco externo)."
            )
        _mascara = Mascara.desde_json(MASCARA_PATH)
    return _mascara


async def focos_activos() -> list[dict]:
    """Detecciones filtradas de las ultimas 24 h, con cache de TTL_SEGUNDOS."""
    global _cache
    ahora = time.monotonic()
    if _cache is not None and ahora - _cache[0] < TTL_SEGUNDOS:
        return _cache[1]

    clave = os.getenv("FIRMS_MAP_KEY")
    if not clave:
        raise RuntimeError(
            "Falta FIRMS_MAP_KEY. Es gratis e instantanea en "
            "firms.modaps.eosdis.nasa.gov/api/map_key/"
        )

    mascara = cargar_mascara()
    async with httpx.AsyncClient(timeout=20.0) as cliente:
        r = await cliente.get(URL.format(clave=clave, sensor=SENSOR, area=AREA, dias=DIAS))
        r.raise_for_status()
        texto = r.text

    focos = filtrar(list(csv.DictReader(io.StringIO(texto))), mascara)
    _cache = (ahora, focos)
    return focos
```

- [ ] **Paso 4: Ejecutar los tests y verificar que pasan**

Run: `python -m pytest tests/test_firms_live.py -q`
Expected: PASS — 11 tests.

- [ ] **Paso 5: Añadir el endpoint a `src/api/main.py`**

Junto al resto de imports:

```python
from . import firms_live
```

Y al final del fichero:

```python
@app.get("/fires/active")
async def fires_active():
    """Anomalias termicas de las ultimas 24 h. Capa de contexto, no prediccion.

    La clave de FIRMS no puede viajar al navegador, asi que la llamada sale de
    aqui. El rotulo tambien: lo que se sirve son anomalias termicas, no
    incendios -- el filtro de fuego de vegetacion no existe en el NRT.
    """
    try:
        focos = await firms_live.focos_activos()
    except RuntimeError as exc:
        return {"error": str(exc)}
    except httpx.HTTPError as exc:
        print(f"[API ERROR] FIRMS no respondio: {exc}")
        return {"error": "El servicio de detecciones (NASA FIRMS) no está disponible ahora mismo."}

    return {
        "focos": focos,
        "sensor": firms_live.SENSOR,
        "ventana_horas": firms_live.DIAS * 24,
        "rotulo": firms_live.ROTULO,
    }
```

- [ ] **Paso 6: Probarlo contra FIRMS de verdad**

```bash
python -m uvicorn src.api.main:app --port 8000 &
sleep 5
curl -s http://127.0.0.1:8000/fires/active | python -c "
import json, sys
d = json.load(sys.stdin)
print(d.get('error') or f\"{len(d['focos'])} focos · {d['rotulo']} · {d['sensor']}\")
"
```

Expected: un recuento y el rótulo `anomalías térmicas 24 h`. El spec midió 93
detecciones sobre la Península en 24 h al escribirlo; **después del filtrado el
número será bastante menor**, que es lo que se busca. Si sale `error`, leerlo:
o falta `FIRMS_MAP_KEY` o falta el JSON de la máscara.

- [ ] **Paso 7: Commit**

```bash
git add src/api/firms_live.py src/api/main.py tests/test_firms_live.py
git commit -m "$(cat <<'EOF'
feat(api): GET /fires/active, proxy filtrado de FIRMS

La clave no puede viajar al navegador y los umbrales calibrados no pueden
tener una segunda copia en TypeScript, asi que descarga y filtrado van juntos
aqui, reutilizando src/firms.py. Cache de 15 min.

Se rotula "anomalias termicas 24 h": el filtro type==0 (fuego de vegetacion)
no existe en el NRT y es el que mas descarta.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 15: `FocosActivos.tsx` — la capa de contexto

Capa conmutable, apagada por defecto. **No interviene en la predicción**, y por
la regla de color se dibuja sin croma: lo observado no compite con lo predicho.

**Files:**
- Create: `src/web/components/FocosActivos.tsx`
- Modify: `src/web/lib/api.ts`, `src/web/lib/api.test.ts`, `src/web/app/globals.css`,
  `src/web/components/MapaContainer.tsx`

**Interfaces:**
- Consume: `consultarFocos` de `@/lib/api`.
- Produce en `@/lib/api`: `interface Foco { lat; lon; frp; confianza; fecha }`,
  `interface Focos { focos: Foco[]; sensor: string; ventana_horas: number; rotulo: string }`,
  `consultarFocos(): Promise<Respuesta<Focos>>`.
  Y `<FocosActivos focos={Foco[]} />`.

- [ ] **Paso 1: Escribir el test que falla**

Añadir a `src/web/lib/api.test.ts`, **ampliando el import que ya existe** con
`consultarFocos`:

```ts

describe("consultarFocos", () => {
    it("devuelve los focos y el rotulo que da la API", async () => {
        respondeCon({
            focos: [{ lat: 40.2, lon: -5.1, frp: 12.4, confianza: "n", fecha: "2026-09-21" }],
            sensor: "VIIRS_NOAA20_NRT",
            ventana_horas: 24,
            rotulo: "anomalías térmicas 24 h",
        });
        const r = await consultarFocos();
        expect(r.ok).toBe(true);
        if (r.ok) {
            expect(r.datos.focos).toHaveLength(1);
            // El rotulo lo decide el backend, que es quien sabe que filtros
            // ha podido aplicar. El frontend no lo reescribe.
            expect(r.datos.rotulo).toBe("anomalías térmicas 24 h");
        }
    });

    it("trata la falta de clave como aviso, no como capa vacia", async () => {
        respondeCon({ error: "Falta FIRMS_MAP_KEY." });
        const r = await consultarFocos();
        expect(r.ok).toBe(false);
    });
});
```

- [ ] **Paso 2: Ejecutar el test y verificar que falla**

Run: `cd src/web && npm test`
Expected: FAIL — `consultarFocos is not a function`.

- [ ] **Paso 3: Añadir `consultarFocos` a `lib/api.ts`**

```ts
export interface Foco {
    lat: number;
    lon: number;
    frp: number;
    /** `n` o `h`, la confianza categórica de VIIRS. */
    confianza: string;
    fecha: string;
}

export interface Focos {
    focos: Foco[];
    sensor: string;
    ventana_horas: number;
    /**
     * Lo decide el backend, que es quien sabe qué filtros ha podido aplicar.
     * Hoy dice «anomalías térmicas», no «incendios activos», porque el filtro
     * de fuego de vegetación no existe en los productos NRT.
     */
    rotulo: string;
}

export function consultarFocos(): Promise<Respuesta<Focos>> {
    return pedir<Focos>("/fires/active", { method: "GET" }, (d) => Array.isArray(d.focos));
}
```

- [ ] **Paso 4: Escribir `components/FocosActivos.tsx`**

```tsx
"use client";

import { useEffect } from "react";
import { useMap } from "react-leaflet";
import L from "leaflet";
import type { Foco } from "@/lib/api";

/** Radio según la potencia radiativa (FRP, en MW). */
function radio(frp: number): number {
    return 3 + Math.min(6, Math.sqrt(Math.max(frp, 0)));
}

/** Opacidad según la confianza categórica de VIIRS. */
function opacidad(confianza: string): number {
    return confianza === "h" ? 0.85 : 0.45;
}

/**
 * Las detecciones de FIRMS, dibujadas sin croma.
 *
 * Marcas de hueso y no rojas: en un trabajo sobre predicción, confundir lo
 * medido con lo predicho es el error que no se puede cometer, y aquí lo impide
 * la paleta. El único color de la interfaz es el de la escala de peligro, que
 * sale del modelo.
 *
 * `interactive: false` para que un click sobre un foco siga siendo un click
 * sobre el mapa: la capa es contexto, no un objeto que consultar.
 */
export default function FocosActivos({ focos }: { focos: Foco[] }) {
    const mapa = useMap();

    useEffect(() => {
        const grupo = L.layerGroup(
            focos.map((foco) =>
                L.circleMarker([foco.lat, foco.lon], {
                    className: "foco",
                    radius: radio(foco.frp),
                    weight: 1,
                    opacity: opacidad(foco.confianza),
                    fillOpacity: opacidad(foco.confianza) * 0.35,
                    interactive: false,
                }),
            ),
        );
        grupo.addTo(mapa);
        return () => {
            mapa.removeLayer(grupo);
        };
    }, [mapa, focos]);

    return null;
}
```

- [ ] **Paso 5: Añadir la clase al CSS**

En `src/web/app/globals.css`, junto al resto de estilos del mapa:

```css
/* Sin croma: lo observado no compite con lo predicho. */
.foco {
    stroke: var(--hueso);
    fill: var(--hueso);
}
```

- [ ] **Paso 6: Enchufarlo en `MapaContainer.tsx`**

Imports:

```tsx
import { consultarFocos, type Foco } from "@/lib/api";
import FocosActivos from "./FocosActivos";
```

Estado, junto a `zoom` y `malla`:

```tsx
    const [verFocos, setVerFocos] = useState(false);
    const [focos, setFocos] = useState<Foco[]>([]);
    const [rotuloFocos, setRotuloFocos] = useState<string | null>(null);

    // Apagada por defecto: es contexto, y cada encendido cuesta una peticion.
    // El proxy cachea 15 minutos, asi que reencender no vuelve a salir a NASA.
    useEffect(() => {
        if (!verFocos) return;
        let vigente = true;
        void consultarFocos().then((r) => {
            if (!vigente) return;
            if (r.ok) {
                setFocos(r.datos.focos);
                setRotuloFocos(`${r.datos.rotulo} · ${r.datos.sensor}`);
            } else {
                setFocos([]);
                setRotuloFocos(r.aviso);
            }
        });
        return () => {
            vigente = false;
        };
    }, [verFocos]);
```

Dentro del `<MapContainer>`:

```tsx
                {verFocos && <FocosActivos focos={focos} />}
```

Y en el margen, después del conmutador de la rejilla:

```tsx
                <button
                    className="conmutador"
                    aria-pressed={verFocos}
                    onClick={() => setVerFocos((v) => !v)}
                >
                    {verFocos && rotuloFocos ? rotuloFocos : "anomalías térmicas 24 h"}
                </button>
```

- [ ] **Paso 7: Ejecutar tests y compilador**

Run: `cd src/web && npm test && npx tsc --noEmit`
Expected: PASS, sin errores.

- [ ] **Paso 8: Verificar en el navegador**

Con la API levantada y `FIRMS_MAP_KEY` en `.env`:
- al encender la capa salen círculos de **hueso, nunca rojos**;
- el rótulo del margen dice **anomalías térmicas**, jamás «incendios activos»;
- **hacer click encima de un foco consulta la celda**, no selecciona el foco;
- apagar y volver a encender no vuelve a salir a NASA (caché de 15 min).

- [ ] **Paso 9: Commit**

```bash
git add src/web/components/FocosActivos.tsx src/web/components/MapaContainer.tsx \
        src/web/lib/api.ts src/web/lib/api.test.ts src/web/app/globals.css
git commit -m "$(cat <<'EOF'
feat(web): capa conmutable de anomalias termicas, sin croma

Marcas de hueso y no rojas: lo observado no compite con lo predicho. El
rotulo lo decide el backend, que es quien sabe que filtros pudo aplicar.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 16: Cierre — retirada de `lucide-react`, README y verificación

**Files:**
- Modify: `src/web/package.json`, `src/web/README.md`

- [ ] **Paso 1: Comprobar que no queda ningún icono en uso**

Run: `grep -rn "lucide-react" src/web --include='*.tsx' --include='*.ts'` (comillas: zsh se come el glob)
Expected: sin resultados. `Sidebar.tsx` era el único consumidor (`Loader2`, `Flame`).

- [ ] **Paso 2: Retirarlo**

```bash
cd src/web && npm uninstall lucide-react
```

- [ ] **Paso 3: Reescribir `src/web/README.md`**

```markdown
# Frontend de IberFire

Herramienta de consulta sobre la rejilla del datacubo: se fija fecha y celda,
se lee la probabilidad de ignición que da el modelo y las condiciones que la
explican, y opcionalmente se simula el avance a 24 h.

No es un panel de vigilancia: no hay estaciones fijas, ni alertas, ni
pronóstico a siete días, porque no hay datos para nada de eso.

## Arrancar

    # API (desde la raíz del repo, con el disco externo montado)
    python -m uvicorn src.api.main:app --reload --port 8000

    # Frontend
    cd src/web && npm install && npm run dev

`NEXT_PUBLIC_API_BASE` cambia la dirección de la API (por defecto
`http://127.0.0.1:8000`).

## Pruebas

    npm test          # Vitest, una pasada
    npm run test:watch

Sólo se prueba lo que tiene lógica y puede mentir: el mapeo probabilidad →
nivel → color, la celda LAEA, el contorno del avance, y que una respuesta de
error nunca se convierta en una cifra. Lo presentacional no lleva test.

## Dónde está cada cosa

    lib/riesgo.ts     los cuatro cortes de peligro (los fija src/api/inference.py)
    lib/laea.ts       la rejilla EPSG:3035 y la celda que evalúa el modelo
    lib/contorno.ts   perímetro del avance a partir de los píxeles del modelo
    lib/api.ts        el borde con la API: error frente a resultado
    components/       el collar (seis piezas) y las capas del mapa

## Dos cosas que no se pueden tocar sin entenderlas

**El origen de la rejilla no cae en kilómetros redondos.** `ORIGEN_X` y
`ORIGEN_Y` en `lib/laea.ts` son los centros de la celda (0,0) de `IberFire.nc`,
con sus decimales. Redondearlos desplaza la malla 734 m en x y 196 m en y: la
malla saldría recta, bonita y falsa.

**La API devuelve errores con HTTP 200.** `{"error": "..."}` llega con código
200, así que `fetch` no lanza. Todo pasa por `lib/api.ts`, que lo comprueba.
```

- [ ] **Paso 4: Verificación completa**

Ejecutar las cuatro y **pegar la salida** en el informe de la tarea, sin
resumirla:

```bash
cd src/web && npm test
cd src/web && npx tsc --noEmit
cd src/web && npm run build
python -m pytest -q
```

Expected: Vitest verde, `tsc` sin errores, `next build` correcto, y pytest con
los mismos fallos que hubiera antes de empezar el plan — ni uno más.

- [ ] **Paso 5: Repasar el resultado contra el spec**

Con `npm run dev` y la API levantada, comprobar una por una:

- [ ] no hay degradados naranja→rojo en ninguna parte
- [ ] no hay emoji en ningún botón
- [ ] no aparece el rótulo «Riesgo de Ignición AI»
- [ ] no hay sombras ni tarjetas: sólo filetes y alineación
- [ ] la fecha por defecto está dentro del datacubo y el primer click da un resultado
- [ ] una fecha de 2025 da un **aviso**, nunca `undefined%`
- [ ] con la API apagada sale un aviso, **no** una probabilidad de 0,12
- [ ] el botón dice `simular avance 24 h`, jamás 48 h
- [ ] el avance muestra área **y** velocidad de frente
- [ ] la malla sale girada y la celda encaja dentro de una casilla
- [ ] los focos son de hueso y la capa se rotula «anomalías térmicas»
- [ ] sin consulta hecha, la mitad inferior del collar está vacía
- [ ] los números llevan coma decimal y punto de millares

- [ ] **Paso 6: Commit**

```bash
git add src/web/package.json src/web/package-lock.json src/web/README.md
git commit -m "$(cat <<'EOF'
chore(web): retirar lucide-react y documentar el frontend nuevo

Sidebar.tsx era su unico consumidor. El README recoge las dos cosas que no se
pueden tocar sin entenderlas: el origen de la rejilla y los errores con 200.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---
