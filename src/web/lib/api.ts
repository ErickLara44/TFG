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

/**
 * Primera fecha que se puede consultar. La valida src/api/consulta.py.
 *
 * La fecha de una consulta es el día PARA EL QUE se predice, y la ventana de
 * entrada del modelo son los tres días anteriores: con el 2 de enero de 2008
 * empieza el 30-12-2007, dentro del datacubo.
 */
export const FECHA_MIN = "2008-01-02";

/**
 * Fecha local en ISO (`2026-11-20`).
 *
 * No `toISOString()`: esa da la fecha en UTC, y entre medianoche y la una o
 * las dos de la madrugada en España todavía es "ayer". La API compara contra
 * `date.today()`, que es hora local, y las dos tienen que contar igual.
 */
export function isoLocal(dia: Date): string {
    const mes = String(dia.getMonth() + 1).padStart(2, "0");
    const d = String(dia.getDate()).padStart(2, "0");
    return `${dia.getFullYear()}-${mes}-${d}`;
}

export function fechaDeHoy(ahora: Date = new Date()): string {
    return isoLocal(ahora);
}

/**
 * Última fecha que se puede consultar: mañana.
 *
 * El modelo predice el día siguiente al último con datos, y el último con
 * datos es hoy. Hasta el 20-11-2026 esto era la constante `2024-12-31`, el
 * final del datacubo; después de esa fecha la API usa la ruta en vivo.
 */
export function fechaMaxima(ahora: Date = new Date()): string {
    return isoLocal(new Date(ahora.getFullYear(), ahora.getMonth(), ahora.getDate() + 1));
}

export type NombreNivel = "bajo" | "moderado" | "alto" | "extremo";
const NIVELES: readonly string[] = ["bajo", "moderado", "alto", "extremo"];

/** Dónde empieza cada nivel, en probabilidad. Los fija el checkpoint y los manda la API. */
export interface Cortes {
    moderado: number;
    alto: number;
    extremo: number;
}

/** Una lectura de la hoja de condiciones, con su procedencia. */
export interface Variable {
    clave: string;
    etiqueta: string;
    /** En la unidad que se enseña. `null` es un hueco en el dato, no un cero. */
    valor: number | null;
    unidad: string;
    decimales: number;
    grupo: string;
    /** `Open-Meteo · archivo`, `Open-Meteo · pronóstico`, `IberFire`, `CLMS`, `CEMS`… */
    fuente: string;
    /** ISO. `null` en las estáticas, que no tienen fecha. */
    fecha_dato: string | null;
    /** Días entre el dato y el último día de la ventana. `null` en las estáticas. */
    antiguedad_dias: number | null;
    /** El dato es el último día del datacubo, usado porque no hay nada más nuevo. */
    respaldo: boolean;
    /**
     * Días de retardo con que el modelo lee esta variable A PROPÓSITO (20 en
     * NDVI y LAI de los modelos nuevos; 0 o ausente en el resto). No es
     * antigüedad: `antiguedad_dias` ya se cuenta desde el día que tocaba.
     */
    retardo_dias?: number;
}

export interface Celda {
    fil: number;
    col: number;
    /** Anillo cerrado de 5 puntos `[lat, lon]`, como `bordesCelda` de lib/laea. */
    bordes: [number, number][];
}

export type Ruta = "cubo" | "en vivo";

/** La respuesta de `POST /predict/ignition`. El contrato está en el plan del 20-11-2026. */
export interface Ignicion {
    probabilidad: number;
    nivel: NombreNivel;
    cortes: Cortes;
    /** El día para el que se predice: la fecha que se pidió. */
    fecha_objetivo: string;
    /** El último día de la ventana de entrada: la víspera. */
    ultimo_dia_ventana: string;
    ruta: Ruta;
    celda: Celda;
    variables: Variable[];
}

function esNumero(valor: unknown): valor is number {
    return typeof valor === "number" && Number.isFinite(valor);
}

const VERTICES_CELDA = 5;

function esTexto(valor: unknown): valor is string {
    return typeof valor === "string";
}

function esNumeroONull(valor: unknown): boolean {
    return valor === null || esNumero(valor);
}

/** Una lectura entera: todos los campos de `Variable`, con su tipo y su nulabilidad. */
function esVariable(dato: unknown): boolean {
    if (typeof dato !== "object" || dato === null) return false;
    const v = dato as Record<string, unknown>;
    return (
        esTexto(v.clave) &&
        esTexto(v.etiqueta) &&
        esNumeroONull(v.valor) &&
        esTexto(v.unidad) &&
        esNumero(v.decimales) &&
        esTexto(v.grupo) &&
        esTexto(v.fuente) &&
        (v.fecha_dato === null || esTexto(v.fecha_dato)) &&
        esNumeroONull(v.antiguedad_dias) &&
        typeof v.respaldo === "boolean" &&
        (v.retardo_dias === undefined || esNumero(v.retardo_dias))
    );
}

/** Un anillo cerrado de 5 pares `[lat, lon]`. */
function esAnilloDeCelda(bordes: unknown): boolean {
    return (
        Array.isArray(bordes) &&
        bordes.length === VERTICES_CELDA &&
        bordes.every(
            (par) => Array.isArray(par) && par.length === 2 && esNumero(par[0]) && esNumero(par[1]),
        )
    );
}

/**
 * ¿Es esto una respuesta de ignición entera?
 *
 * Se comprueba campo a campo lo que la interfaz va a pintar. Un 200 con el
 * cuerpo a medias no puede llegar a un componente: saldría `undefined` donde
 * va una cifra, o una escala sin cortes.
 */
function esIgnicion(d: Record<string, unknown>): boolean {
    const cortes = d.cortes as Record<string, unknown> | null | undefined;
    const celda = d.celda as Record<string, unknown> | null | undefined;
    return (
        esNumero(d.probabilidad) &&
        typeof d.nivel === "string" &&
        NIVELES.includes(d.nivel) &&
        typeof cortes === "object" &&
        cortes !== null &&
        esNumero(cortes.moderado) &&
        esNumero(cortes.alto) &&
        esNumero(cortes.extremo) &&
        typeof d.fecha_objetivo === "string" &&
        typeof d.ultimo_dia_ventana === "string" &&
        (d.ruta === "cubo" || d.ruta === "en vivo") &&
        typeof celda === "object" &&
        celda !== null &&
        esAnilloDeCelda(celda.bordes) &&
        Array.isArray(d.variables) &&
        d.variables.every(esVariable)
    );
}

/** Una celda del cuadrado de alrededor. `null` fuera de España: no se evalúa. */
export interface CeldaAlrededor {
    fil: number;
    col: number;
    probabilidad: number | null;
    nivel: NombreNivel | null;
}

/**
 * La respuesta de `POST /predict/ignition/alrededor`: las 11 x 11 celdas de
 * 1 km alrededor de la pinchada, fila a fila desde la esquina noroeste de la
 * rejilla. Spec: docs/superpowers/specs/2026-12-03-riesgo-alrededor-design.md
 */
export interface Alrededor {
    lado: number;
    cortes: Cortes;
    fecha_objetivo: string;
    ultimo_dia_ventana: string;
    ruta: Ruta;
    centro: { fil: number; col: number };
    celdas: CeldaAlrededor[];
}

function esCortes(cortes: unknown): boolean {
    if (typeof cortes !== "object" || cortes === null) return false;
    const c = cortes as Record<string, unknown>;
    return esNumero(c.moderado) && esNumero(c.alto) && esNumero(c.extremo);
}

function esCeldaAlrededor(dato: unknown): boolean {
    if (typeof dato !== "object" || dato === null) return false;
    const c = dato as Record<string, unknown>;
    const conValor = esNumero(c.probabilidad) && typeof c.nivel === "string" && NIVELES.includes(c.nivel);
    const sinValor = c.probabilidad === null && c.nivel === null;
    return esNumero(c.fil) && esNumero(c.col) && (conValor || sinValor);
}

/** ¿Es esto un cuadrado entero? Lado por lado celdas, cada una bien formada. */
function esAlrededor(d: Record<string, unknown>): boolean {
    const centro = d.centro as Record<string, unknown> | null | undefined;
    return (
        esNumero(d.lado) &&
        esCortes(d.cortes) &&
        typeof d.fecha_objetivo === "string" &&
        typeof d.ultimo_dia_ventana === "string" &&
        (d.ruta === "cubo" || d.ruta === "en vivo") &&
        typeof centro === "object" &&
        centro !== null &&
        esNumero(centro.fil) &&
        esNumero(centro.col) &&
        Array.isArray(d.celdas) &&
        d.celdas.length === d.lado * d.lado &&
        d.celdas.every(esCeldaAlrededor)
    );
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

    // Un null o un escalar dejaría al caller colgado. Raro pero posible.
    if (datos === null || typeof datos !== "object") {
        return { ok: false, aviso: "La API devolvió una respuesta que no se entiende." };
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
        esIgnicion,
    );
}

/**
 * El cuadrado de alrededor. Se pide a la vez que la celda y tarda más.
 *
 * `cliente` identifica la pestaña: un cuadrado nuevo de la misma pestaña deja
 * a medias en la API el que aún se esté calculando; el de otra, no.
 */
export function consultarAlrededor(
    lat: number,
    lon: number,
    fecha: string,
    cliente: string,
): Promise<Respuesta<Alrededor>> {
    return pedir<Alrededor>(
        "/predict/ignition/alrededor",
        envio({ lat, lon, date: fecha, cliente }),
        esAlrededor,
    );
}

/**
 * Un identificador para la pestaña: 16 cifras hexadecimales al azar.
 *
 * `crypto.getRandomValues` y no `crypto.randomUUID`, que solo existe en
 * contextos seguros y fallaría al abrir la web por http desde otra máquina.
 */
export function idDePestanya(): string {
    return Array.from(crypto.getRandomValues(new Uint8Array(8)), (b) =>
        b.toString(16).padStart(2, "0"),
    ).join("");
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
     * Cómo llama el backend a la capa: «anomalías térmicas», no «incendios
     * activos», porque el filtro de fuego de vegetación no existe en los
     * productos NRT. La interfaz ya no lo escribe tal cual (compone su rótulo
     * con `ventana_horas` y `sensor`), así que no se exige.
     */
    rotulo?: string;
}

/**
 * Un foco con lo que se pinta: posición, radio (`frp`) y opacidad (`confianza`).
 *
 * Un foco sin `lat` haría lanzar a `L.circleMarker` dentro de un efecto y,
 * sin error boundary, desmontaría el tablero entero.
 */
function esFoco(dato: unknown): boolean {
    if (typeof dato !== "object" || dato === null) return false;
    const f = dato as Record<string, unknown>;
    return esNumero(f.lat) && esNumero(f.lon) && esNumero(f.frp) && esTexto(f.confianza);
}

/** La capa entera: cada foco, y la ventana y el sensor que se escriben en el conmutador. */
function esFocos(d: Record<string, unknown>): boolean {
    return (
        Array.isArray(d.focos) &&
        d.focos.every(esFoco) &&
        esNumero(d.ventana_horas) &&
        esTexto(d.sensor)
    );
}

export function consultarFocos(): Promise<Respuesta<Focos>> {
    return pedir<Focos>("/fires/active", { method: "GET" }, esFocos);
}
