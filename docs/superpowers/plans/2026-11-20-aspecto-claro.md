# Aspecto claro de la web («Carta») Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Cambiar el aspecto de la web de prueba al diseño claro que eligió Erick, sin tocar lo que hace.

**Architecture:** Todo ocurre en `src/web`. Los textos nuevos (fechas, procedencias, nombres, escalones) se calculan en funciones puras de `lib/`, con tests; los componentes solo los colocan; `app/globals.css` se reescribe con la paleta clara. La API, el contrato y las capas del mapa no cambian.

**Tech Stack:** Next.js 16, React 19, react-leaflet 5, Leaflet 1.9, vitest con jsdom, `next/font/google`.

**Spec:** `docs/superpowers/specs/2026-11-20-aspecto-claro-design.md`. Referencia visual: `docs/superpowers/specs/2026-11-20-aspecto-claro-maqueta.html` (propuesta A; sus reglas `.tema-a` son los valores de partida del CSS).

## Global Constraints

- Paleta: papel `#ffffff`; tinta `#17201b`; tinta media `#404b45`; tinta suave `#505c55`; línea `#dfe4e0`; borde de campo `#98a39c`; monte `#1e5b3c`; bajo `#24804f`; moderado `#e2b224`; alto `#e37a2b`; extremo `#c42d1f`; texto sobre el nivel: blanco, `#2e2400`, `#2b1200`, blanco; aviso: fondo `#fdf3d6`, línea `#d9a514`, texto `#4a3300`; procedencia antigua `#7a5200`.
- Fuente: Source Sans 3 (400, 600, 700) con `next/font/google`. Cifras tabulares en los valores.
- Ningún texto por debajo de 14,5 px. Cuerpo 17 px; título 32 px; cifra 80 px negrita; nivel 22 px; escalones 16 px y su umbral 14,5 px; títulos de grupo 17,5 px; filas 17,5 px; procedencias 15,5 px. Panel de 412 px.
- Textos en frase normal: sin mayúsculas sostenidas, sin cadenas unidas con «·» ni con «—».
- El color es solo del nivel de riesgo. Las capas del mapa van en tinta.
- Las clases de las capas del mapa van como propiedad directa `className`, nunca dentro de `pathOptions`.
- La cifra y los umbrales, con tres decimales. Los umbrales salen de `cortes` de la respuesta.
- Shell zsh en macOS. Tests: `npx vitest run` y `npx tsc --noEmit` desde `src/web`. No `npm run build` mientras haya un `npm start` sirviendo de `.next` (lo hace el controlador).

## Review Focus

1. Una variable con una clave que el frontend no conoce enseña la etiqueta de la API, no un hueco. → Task 1, test de `nombreDe`.
2. Un grupo donde una lectura es antigua y las demás no: la procedencia va fila a fila, no arriba. → Task 1, test de `procedenciaDeGrupo`.
3. La fecha escrita entera no se corre un día según la zona horaria del navegador. → Task 1, test de `fechaLarga` con `TZ` al oeste.
4. Con otros cortes, los escalones enseñan esos cortes y no los del checkpoint. → Task 1, test de `escalones`.
5. Ventana estrecha (menos de 900 px): el panel no tapa el mapa y los conmutadores no pisan la atribución. → Task 4, comprobación en navegador.

---

### Task 1: Los textos, en funciones puras

**Files:**
- Modify: `src/web/lib/formato.ts`, `src/web/lib/procedencia.ts`, `src/web/lib/riesgo.ts`, `src/web/lib/incendios.ts`
- Create: `src/web/lib/nombres.ts`, `src/web/lib/nombres.test.ts`
- Test: `src/web/lib/formato.test.ts`, `src/web/lib/procedencia.test.ts`, `src/web/lib/riesgo.test.ts`, `src/web/lib/incendios.test.ts`

**Interfaces:**
- Produces:
  - `fechaLarga(iso: string): string` → `"sábado, 10 de agosto de 2024"`
  - `fechaCorta(iso: string): string` → `"9 ago 2024"`
  - `nombreDe(variable: Pick<Variable, "clave" | "etiqueta">): string`
  - `procedencia(variable: Variable): { texto: string; antigua: boolean }` (misma firma, textos nuevos)
  - `procedenciaDeGrupo(variables: Variable[]): string | null`
  - `resumenAntiguedad(variables: Variable[]): string | null` (misma firma, frases nuevas)
  - `escalones(cortes: Cortes): Escalon[]`, con `Escalon = { nombre: NombreNivel; titulo: string; umbral: string }`
  - `tituloDe(nivel: NombreNivel): string` → `"Bajo" | "Moderado" | "Alto" | "Extremo"`
  - `tokenDe` se queda. `bandas` y `Banda` se borran.

- [ ] **Step 1: Tests que fallan**

```ts
// formato.test.ts
expect(fechaLarga("2024-08-10")).toBe("sábado, 10 de agosto de 2024");
expect(fechaLarga("2026-11-20")).toBe("viernes, 20 de noviembre de 2026");
expect(fechaCorta("2024-08-09")).toBe("9 ago 2024");
// la fecha no depende de la zona del navegador
process.env.TZ = "America/Los_Angeles"; expect(fechaLarga("2024-08-10")).toContain("10 de agosto");

// nombres.test.ts
expect(nombreDe({ clave: "fwi", etiqueta: "FWI" })).toBe("Riesgo meteorológico (FWI)");
expect(nombreDe({ clave: "swi_020", etiqueta: "SWI 20 d" })).toBe("Humedad del suelo, 20 días (SWI)");
expect(nombreDe({ clave: "nueva", etiqueta: "algo nuevo" })).toBe("Algo nuevo");

// procedencia.test.ts
// normal:   "Open-Meteo, archivo, 19 nov 2026"            antigua false
// estática: "IberFire, dato fijo"                          antigua false
// respaldo: "IberFire, último día del cubo, 31 dic 2024, hace 688 días"   antigua true
// antigua sin respaldo: "CLMS, 1 sep 2026, hace 79 días"   antigua true
// procedenciaDeGrupo: todas iguales y ninguna antigua -> ese texto; una distinta -> null;
//                     todas iguales pero antiguas -> null; lista vacía -> null
// resumenAntiguedad:
//   "3 de las 6 lecturas tienen más de 10 días. La más antigua es de hace 688 días. Están marcadas más abajo."
//   "1 de las 6 lecturas tiene más de 10 días (79). Está marcada más abajo."
//   sin antiguas -> null

// riesgo.test.ts
expect(escalones({ moderado: 0.3247738, alto: 0.9238261, extremo: 0.9894728 })).toEqual([
    { nombre: "bajo", titulo: "Bajo", umbral: "hasta 0,325" },
    { nombre: "moderado", titulo: "Moderado", umbral: "desde 0,325" },
    { nombre: "alto", titulo: "Alto", umbral: "desde 0,924" },
    { nombre: "extremo", titulo: "Extremo", umbral: "desde 0,989" },
]);
expect(escalones({ moderado: 0.1, alto: 0.2, extremo: 0.3 })[2].umbral).toBe("desde 0,200");
// se queda el test de que riesgo.ts no tiene ningún número con decimales
```

- [ ] **Step 2: Correr y ver el rojo** — `npx vitest run lib/` desde `src/web`.

- [ ] **Step 3: Implementar**

`fechaLarga` y `fechaCorta` con `Intl.DateTimeFormat("es-ES", { …, timeZone: "UTC" })` sobre `new Date(iso + "T00:00:00Z")`. `procedencia` sustituye el « · » de la fuente de la API por «, ». Los nombres, por clave: `temperatura` Temperatura; `humedad` Humedad mínima; `viento` Viento; `direccion` Dirección del viento; `precipitacion` Precipitación; `elevacion` Elevación; `bosque` Bosque; `fwi` Riesgo meteorológico (FWI); `ndvi` Vegetación (NDVI); `lai` Área foliar (LAI); `swi_001` Humedad del suelo, 1 día (SWI); `swi_020` Humedad del suelo, 20 días (SWI); `lst` Temperatura de superficie (LST). Clave desconocida: la etiqueta de la API con la primera letra en mayúscula. `rotuloIncendio` de `lib/incendios.ts` pasa a «Incendio del 28 mar 2023, 9.722 ha».

- [ ] **Step 4: Verde** — `npx vitest run lib/`.

- [ ] **Step 5: Commit** — `feat(web): los textos de la interfaz, en frase normal y con nombres legibles`

### Task 2: El panel y la hoja de estilos

**Files:**
- Modify: `src/web/app/layout.tsx`, `src/web/app/globals.css`, `src/web/components/Collar.tsx`, `Consulta.tsx`, `EscalaRiesgo.tsx`, `HojaCondiciones.tsx`, `Aviso.tsx`
- Test: `src/web/components/Collar.test.tsx`, `EscalaRiesgo.test.tsx`, `HojaCondiciones.test.tsx`

**Interfaces:**
- Consumes: todo lo de la Task 1.
- Produces (clases que usan los tests y la Task 3): `.collar`, `.lectura-cifra`, `.lectura-nivel`, `.escala` (con `role="img"`), `.escalon`, `.escalon-activo`, `.origen`, `.antiguedad`, `.invitacion`, `.hoja-grupo`, `.grupo-titulo`, `.grupo-procedencia`, `.lectura-fila`, `.pareja-valor`, `.pareja-unidad`, `.procedencia`, `.procedencia-antigua`, `.pie`.

- [ ] **Step 1: Tests que fallan**

```tsx
// EscalaRiesgo.test.tsx (sustituye a los de bandas, aguja y pie)
// con 0,67 y los cortes del checkpoint:
expect(container.querySelector(".lectura-cifra")?.textContent).toBe("0,670");
expect(container.querySelector(".lectura-nivel")?.textContent).toBe("Moderado");
expect([...container.querySelectorAll(".escalon")].map((e) => e.textContent)).toEqual(
    ["Bajohasta 0,325", "Moderadodesde 0,325", "Altodesde 0,924", "Extremodesde 0,989"]);
expect(container.querySelectorAll(".escalon-activo").length).toBe(1);
expect(container.querySelector(".escalon-activo")?.textContent).toContain("Moderado");
expect(container.textContent).toContain("sábado, 10 de agosto de 2024");   // fechaObjetivo 2024-08-10
expect(container.querySelector(".escala")?.getAttribute("aria-label")).toBe("probabilidad 0,670, nivel moderado");
expect(container.textContent).not.toContain("%");
// el nivel es el de la API aunque la cifra esté en el borde (se queda)

// HojaCondiciones.test.tsx
// nombres: "Temperatura", "Riesgo meteorológico (FWI)"…; títulos de grupo "Meteorología", "Terreno", "Satélite e índices"
// grupo con procedencia común y sin antiguas: una sola `.grupo-procedencia` y ninguna `.procedencia` en sus filas
// grupo con una antigua: sin `.grupo-procedencia`; cada fila con su `.procedencia`; la antigua con `.procedencia-antigua`
// valor null: `.pareja-valor` "sin dato" y `.pareja-unidad` vacía (se queda)

// Collar.test.tsx
// sin consulta: `.invitacion` con "Pincha un punto del mapa o escribe sus coordenadas para ver la probabilidad de ignición de esa celda."
// cubo:  `.origen` = "Datos del datacubo IberFire. El modelo ha visto los tres días anteriores, hasta el 9 de agosto de 2024."
// vivo:  `.origen` = "Datos en vivo: meteorología de Open-Meteo y el último dato disponible de cada índice. El modelo ha visto los tres días anteriores, hasta el 19 de noviembre de 2026."
// antiguas: `.origen + .antiguedad` con la frase de `resumenAntiguedad`; sin antiguas, no hay `.antiguedad`
// consultando: "Consultando el modelo…" y ninguna `.lectura-cifra`
// botones del panel: ["Consultar"]; campos con etiqueta visible "Fecha", "Latitud", "Longitud"
// pie: `.pie` contiene "EPSG:3035"
```

- [ ] **Step 2: Rojo** — `npx vitest run components/`.

- [ ] **Step 3: Implementar**

`layout.tsx`: `Source_Sans_3({ subsets: ["latin"], weight: ["400", "600", "700"], variable: "--font-source", display: "swap" })`. `globals.css`: se reescribe entero con la paleta de arriba como variables en `:root`; el panel es `.collar` (412 px, fondo papel, borde derecho, 28 px de margen interior, desplazamiento propio); por debajo de 900 px de ancho, `.tablero` apila el panel arriba y el mapa debajo con 60 vh. Foco visible de 3 px en botones y campos. Los valores de tamaño y espaciado, los de `.tema-a` de la maqueta. El orden del panel y los textos, los de la sección «El panel» del spec. `EscalaRiesgo` pinta `escalones(cortes)`; el color del escalón sale de `tokenDe`.

- [ ] **Step 4: Verde** — `npx vitest run components/ lib/` y `npx tsc --noEmit`.

- [ ] **Step 5: Commit** — `feat(web): panel claro, con Source Sans y los cuatro niveles siempre a la vista`

### Task 3: El mapa

**Files:**
- Modify: `src/web/components/MapaContainer.tsx`, `MallaLAEA.tsx`, `FocosActivos.tsx`, `IncendiosRegistrados.tsx`, `src/web/app/globals.css` (la parte del mapa)
- Test: `src/web/components/MapaContainer.test.tsx`

**Interfaces:**
- Consumes: las variables de color de la Task 2.
- Produces: clases `celda-trazo`, `marca-celda`, `marca-celda-halo`, `foco`, `incendio`, `conmutador`.

- [ ] **Step 1: Tests que fallan**

```tsx
// rótulos de los conmutadores, con zoom inicial:
//   "Rejilla (acerca el mapa para verla)" [pulsado], "Anomalías térmicas, 24 h", "Incendios registrados, 2023 y 2024"
// tras cargar anomalías con 0 focos y sensor VIIRS_NOAA20_NRT:
//   "Anomalías térmicas, 24 h: 0 detecciones (VIIRS NOAA20)" con aria-pressed="true"
// con 1 foco: "…: 1 detección (VIIRS NOAA20)"
// fallo: el botón vuelve a "Anomalías térmicas, 24 h" con aria-pressed="false" y el aviso sale aparte, en role="status"
// la marca: `path.marca-celda` y, debajo, `path.marca-celda-halo`; ninguna con `leaflet-interactive`; fill="none"
// se quedan: `path.celda-trazo`, `path.foco`, `path.incendio`
// el rótulo de proyección ya no está en el mapa
```

- [ ] **Step 2: Rojo** — `npx vitest run components/MapaContainer.test.tsx`.

- [ ] **Step 3: Implementar**

Teselas: `https://www.ign.es/wmts/ign-base?layer=IGNBaseTodo&style=default&tilematrixset=GoogleMapsCompatible&Service=WMTS&Request=GetTile&Version=1.0.0&Format=image/jpeg&TileMatrix={z}&TileCol={x}&TileRow={y}`, atribución `&copy; Instituto Geográfico Nacional`; se quita la segunda capa de rótulos. `zoomControl` activado. `RADIO_MARCA_PX = 11`; el halo es un segundo `CircleMarker` blanco de 6 px de trazo, pintado antes que la marca. La celda, 2 px. `MallaLAEA`: `rgba(23, 32, 27, 0.35)`. Incendios: trazo 1,2 px, relleno al 30 %. Focos: relleno de tinta, borde blanco. Los conmutadores siguen siendo `<button aria-pressed>`; la casilla se dibuja en CSS con `::before`. El sensor se escribe sin `_NRT` y con espacios en vez de guiones bajos.

- [ ] **Step 4: Verde** — `npx vitest run` (todo) y `npx tsc --noEmit`.

- [ ] **Step 5: Commit** — `feat(web): mapa del IGN, capas en tinta y conmutadores legibles`

### Task 4: Documentos y cierre

**Files:**
- Modify: `src/web/README.md`, `docs/memoria_ruta_en_vivo.md`

- [ ] **Step 1:** En los dos documentos, sustituir las citas de textos de la interfaz que ya no existen («IberFire, último día · 31/12/2024 · 688 días antes», «CEMS · intermedio», «6 de 13 lecturas tienen más de 10 días (hasta 688): ver abajo», el pie de la escala) por los nuevos, y la descripción del aspecto (panel verde, teselas oscuras) por la del diseño claro. Buscar con `grep -n -E "·|verde|oscur|hueso|Archivo|mod»" `.
- [ ] **Step 2: [la ejecuta el controlador]** `npm run build`, reiniciar `npm start`, y comprobar en el navegador a 1440 × 900 y a 800 × 900: consulta del cubo, consulta en vivo con lecturas antiguas, clic en un incendio, las tres capas. Sin errores de consola. Capturas nuevas en `reports/figures/web/`.
- [ ] **Step 3: Commit** — `docs: la memoria y el README describen el aspecto claro`
