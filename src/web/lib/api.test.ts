import { afterEach, describe, expect, it, vi } from "vitest";
import {
    API_BASE,
    FECHA_MIN,
    consultarAlrededor,
    consultarAvance,
    consultarFocos,
    consultarIgnicion,
    fechaDeHoy,
    fechaMaxima,
} from "./api";

/** Una respuesta buena, con la forma del contrato del plan del 20-11-2026. */
const RESPUESTA = {
    probabilidad: 0.67,
    nivel: "moderado",
    cortes: { moderado: 0.3247738182544708, alto: 0.9238260984420776, extremo: 0.9894728064537048 },
    fecha_objetivo: "2024-08-15",
    ultimo_dia_ventana: "2024-08-14",
    ruta: "cubo",
    celda: { fil: 456, col: 361, bordes: [
        [40.25229, -5.144188], [40.261137, -5.14632], [40.262935, -5.134788],
        [40.254088, -5.132656], [40.25229, -5.144188],
    ] },
    variables: [
        {
            clave: "temperatura", etiqueta: "temperatura", valor: 34.2, unidad: "°C",
            decimales: 1, grupo: "meteorología", fuente: "Open-Meteo · archivo",
            fecha_dato: "2024-08-14", antiguedad_dias: 0, respaldo: false,
        },
    ],
};

const LECTURA = RESPUESTA.variables[0];

function sin(lectura: Record<string, unknown>, campo: string) {
    const { [campo]: _quitado, ...resto } = lectura;
    return resto;
}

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
        if (!r.ok) expect(r.aviso).toContain("500");
    });

    it("devuelve el resultado cuando la respuesta es buena", async () => {
        respondeCon(RESPUESTA);
        const r = await consultarIgnicion(40.25, -5.14, "2024-08-15");
        expect(r.ok).toBe(true);
        if (r.ok) {
            expect(r.datos.probabilidad).toBe(0.67);
            expect(r.datos.nivel).toBe("moderado");
            expect(r.datos.cortes.alto).toBe(0.9238260984420776);
            expect(r.datos.variables[0].fuente).toBe("Open-Meteo · archivo");
        }
    });

    it("manda la fecha tal cual: es el dia para el que se predice", async () => {
        // El desplazamiento a la vispera lo hace la API (M6), no el frontend.
        const espia = vi.fn(async (_url: string, _init: RequestInit) =>
            new Response(JSON.stringify(RESPUESTA)),
        );
        vi.stubGlobal("fetch", espia);
        await consultarIgnicion(40.25, -5.14, "2024-08-15");
        const cuerpo = JSON.parse(espia.mock.calls[0][1].body as string);
        expect(cuerpo).toEqual({ lat: 40.25, lon: -5.14, date: "2024-08-15" });
    });

    it.each([
        ["sin probabilidad", { probabilidad: undefined }],
        ["sin cortes", { cortes: undefined }],
        ["con un corte que no es numero", { cortes: { moderado: 0.3, alto: null, extremo: 0.9 } }],
        ["con un nivel desconocido", { nivel: "Extreme" }],
        ["sin variables", { variables: undefined }],
        ["sin celda", { celda: null }],
        ["con una ruta desconocida", { ruta: "otra" }],
        ["con una lectura vacia", { variables: [{}] }],
        ["con una lectura sin fecha_dato", { variables: [sin(LECTURA, "fecha_dato")] }],
        ["con una lectura cuyo valor es texto", { variables: [{ ...LECTURA, valor: "34,2" }] }],
        ["con una lectura sin respaldo", { variables: [sin(LECTURA, "respaldo")] }],
        ["con una antiguedad que es texto", { variables: [{ ...LECTURA, antiguedad_dias: "0" }] }],
        ["con una lectura que es null", { variables: [null] }],
        ["con bordes vacios", { celda: { fil: 1, col: 1, bordes: [] } }],
        ["con bordes de otro tamaño", { celda: { fil: 1, col: 1, bordes: RESPUESTA.celda.bordes.slice(0, 4) } }],
        ["con un vertice que no es un par", { celda: { fil: 1, col: 1, bordes: [...RESPUESTA.celda.bordes.slice(0, 4), [40.2]] } }],
        ["con un vertice no numerico", { celda: { fil: 1, col: 1, bordes: [...RESPUESTA.celda.bordes.slice(0, 4), [40.2, "x"]] } }],
    ])("rechaza una respuesta 200 %s", async (_caso, cambio) => {
        // Un 200 con el cuerpo a medias no puede convertirse en "undefined"
        // en pantalla, ni en una escala sin cortes.
        respondeCon({ ...RESPUESTA, ...cambio });
        const r = await consultarIgnicion(40.25, -5.14, "2024-08-15");
        expect(r.ok).toBe(false);
        if (!r.ok) expect(r.aviso).toContain("incompleta");
    });

    it("una lectura completa con valor null y estatica SIGUE pasando", async () => {
        // Un hueco en el dato y una estatica sin fecha son lecturas validas.
        const hueco = { ...LECTURA, valor: null };
        const estatica = { ...LECTURA, fecha_dato: null, antiguedad_dias: null };
        respondeCon({ ...RESPUESTA, variables: [hueco, estatica] });
        const r = await consultarIgnicion(40.25, -5.14, "2024-08-15");
        expect(r.ok).toBe(true);
    });

    it("rechaza un cuerpo null sin lanzar excepcion", async () => {
        // Si respuesta.json() resuelve a null, leer datos.error lanzaria TypeError.
        // Eso dejaria al caller (que espera Promise<Respuesta>) colgando sin try/catch.
        vi.stubGlobal(
            "fetch",
            vi.fn(async () => new Response("null", { status: 200 })),
        );
        const r = await consultarIgnicion(40.25, -5.14, "2024-08-14");
        expect(r.ok).toBe(false);
    });
});

describe("consultarAvance", () => {
    it("no manda duration_hours", async () => {
        // El campo no existe en SpreadRequest: el backend lo ignoraba y el
        // boton anunciaba 48 h sobre un modelo de horizonte 1 dia.
        const espia = vi.fn(async (url: string, init: RequestInit) =>
            new Response(JSON.stringify({
                geojson_polygon: [], area_hectares: 1842, ros_m_min: 2.4, horizon_days: 1,
            })),
        );
        vi.stubGlobal("fetch", espia);
        await consultarAvance(40.25, -5.14, "2024-08-14");
        const cuerpo = JSON.parse(espia.mock.calls[0][1].body as string);
        expect(cuerpo).toEqual({ lat: 40.25, lon: -5.14, date: "2024-08-14" });
    });

    it("propaga el error del modelo sin cargar", async () => {
        respondeCon({ error: "Spread model not loaded. Weights may be missing." });
        const r = await consultarAvance(40.25, -5.14, "2024-08-14");
        expect(r.ok).toBe(false);
        if (!r.ok) expect(r.aviso).toContain("Spread model not loaded");
    });
});

describe("el rango de fechas", () => {
    it("empieza el 2 de enero de 2008", () => {
        expect(FECHA_MIN).toBe("2008-01-02");
    });

    it("acaba mañana, no el ultimo dia del datacubo", () => {
        const hoy = new Date(2026, 10, 20, 18, 30); // 20 de noviembre de 2026
        expect(fechaDeHoy(hoy)).toBe("2026-11-20");
        expect(fechaMaxima(hoy)).toBe("2026-11-21");
    });

    it("cruza bien el fin de mes y el fin de año", () => {
        expect(fechaMaxima(new Date(2026, 10, 30))).toBe("2026-12-01");
        expect(fechaMaxima(new Date(2026, 11, 31))).toBe("2027-01-01");
        expect(fechaMaxima(new Date(2028, 1, 28))).toBe("2028-02-29");
    });

    it("usa la fecha local, no la UTC", () => {
        // A las 00:30 de España todavia es "ayer" en UTC. `toISOString()`
        // daria el 19 y el selector no dejaria elegir mañana.
        const madrugada = new Date(2026, 10, 20, 0, 30);
        expect(fechaDeHoy(madrugada)).toBe("2026-11-20");
    });
});

describe("el retardo de una lectura", () => {
    const conRetardo = (retardo: unknown) => ({
        ...RESPUESTA,
        variables: RESPUESTA.variables.map((v) => ({ ...v, retardo_dias: retardo })),
    });

    it("se acepta si es un número", async () => {
        respondeCon(conRetardo(20));
        const r = await consultarIgnicion(40.2, -5.1, "2024-08-15");
        expect(r.ok).toBe(true);
        if (r.ok) expect(r.datos.variables[0].retardo_dias).toBe(20);
    });

    it("una API anterior, que no lo manda, sigue valiendo", async () => {
        respondeCon(RESPUESTA);
        expect((await consultarIgnicion(40.2, -5.1, "2024-08-15")).ok).toBe(true);
    });

    it("si viene y no es un número, la respuesta está mal formada", async () => {
        respondeCon(conRetardo("veinte"));
        expect((await consultarIgnicion(40.2, -5.1, "2024-08-15")).ok).toBe(false);
    });
});

describe("consultarFocos", () => {
    it("devuelve los focos, la ventana y el sensor que da la API", async () => {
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
            // El conmutador escribe la ventana y el sensor de la respuesta.
            expect(r.datos.ventana_horas).toBe(24);
            expect(r.datos.sensor).toBe("VIIRS_NOAA20_NRT");
        }
    });

    it("trata la falta de clave como aviso, no como capa vacia", async () => {
        respondeCon({ error: "Falta FIRMS_MAP_KEY." });
        const r = await consultarFocos();
        expect(r.ok).toBe(false);
    });

    // Un foco sin `lat` haría lanzar a `L.circleMarker` y, sin error boundary,
    // desmontaría el tablero. Se valida cada foco, como cada lectura de ignición.
    const FOCO = { lat: 40.2, lon: -5.1, frp: 12.4, confianza: "n", fecha: "2026-09-21" };
    const FOCOS = { focos: [FOCO], sensor: "VIIRS_NOAA20_NRT", ventana_horas: 24, rotulo: "anomalías térmicas 24 h" };

    it.each([
        ["sin lat", { ...FOCOS, focos: [sin(FOCO, "lat")] }],
        ["con lon no finita", { ...FOCOS, focos: [{ ...FOCO, lon: null }] }],
        ["con lat de texto", { ...FOCOS, focos: [{ ...FOCO, lat: "40.2" }] }],
        ["sin frp, que da el radio", { ...FOCOS, focos: [sin(FOCO, "frp")] }],
        ["sin confianza, que da la opacidad", { ...FOCOS, focos: [sin(FOCO, "confianza")] }],
        ["sin ventana_horas, que se escribe en el conmutador", sin(FOCOS, "ventana_horas")],
        ["con ventana_horas de texto", { ...FOCOS, ventana_horas: "24" }],
        ["con un foco que no es un objeto", { ...FOCOS, focos: [null] }],
        ["sin sensor", sin(FOCOS, "sensor")],
    ])("una respuesta %s sale como aviso, no como excepcion", async (_caso, cuerpo) => {
        respondeCon(cuerpo);
        const r = await consultarFocos();
        expect(r.ok).toBe(false);
        if (!r.ok) expect(r.aviso).toBe("La API devolvió una respuesta incompleta.");
    });

    it("cero focos es una respuesta buena, no un error", async () => {
        respondeCon({ ...FOCOS, focos: [] });
        const r = await consultarFocos();
        expect(r.ok).toBe(true);
    });
});

/** Un cuadrado de 11 x 11 bueno: la central en (456, 361), tres celdas fuera de España. */
function cuadrado() {
    const celdas = [];
    for (let i = 0; i < 121; i++) {
        const fuera = i >= 118;
        celdas.push({
            fil: 451 + Math.floor(i / 11),
            col: 356 + (i % 11),
            probabilidad: fuera ? null : 0.2,
            nivel: fuera ? null : "bajo",
        });
    }
    return {
        lado: 11,
        cortes: RESPUESTA.cortes,
        fecha_objetivo: "2024-08-15",
        ultimo_dia_ventana: "2024-08-14",
        ruta: "cubo",
        centro: { fil: 456, col: 361 },
        celdas,
    };
}

describe("consultarAlrededor", () => {
    it("hace POST a /predict/ignition/alrededor con lat, lon, date y la pestaña", async () => {
        const espia = vi.fn(async (_url: string, _init: RequestInit) =>
            new Response(JSON.stringify(cuadrado())),
        );
        vi.stubGlobal("fetch", espia);
        const r = await consultarAlrededor(40.25, -5.14, "2024-08-15", "9f3a");
        expect(espia.mock.calls[0][0]).toBe(API_BASE + "/predict/ignition/alrededor");
        expect(espia.mock.calls[0][1].method).toBe("POST");
        expect(JSON.parse(espia.mock.calls[0][1].body as string)).toEqual({
            lat: 40.25, lon: -5.14, date: "2024-08-15", cliente: "9f3a",
        });
        expect(r.ok).toBe(true);
        if (r.ok) {
            expect(r.datos.celdas).toHaveLength(121);
            expect(r.datos.celdas[120].probabilidad).toBeNull();
        }
    });

    it("una respuesta sin celdas no es un cuadrado", async () => {
        const { celdas: _fuera, ...sinCeldas } = cuadrado();
        respondeCon(sinCeldas);
        expect((await consultarAlrededor(40.25, -5.14, "2024-08-15", "9f3a")).ok).toBe(false);
    });

    it("una celda con un nivel que no existe tampoco", async () => {
        const malo = cuadrado();
        malo.celdas[3] = { ...malo.celdas[3], nivel: "altisimo" };
        respondeCon(malo);
        expect((await consultarAlrededor(40.25, -5.14, "2024-08-15", "9f3a")).ok).toBe(false);
    });

    it("el aviso de la API llega como aviso", async () => {
        respondeCon({ error: "Consulta sustituida por otra más reciente." });
        const r = await consultarAlrededor(40.25, -5.14, "2024-08-15", "9f3a");
        expect(r.ok).toBe(false);
        if (!r.ok) expect(r.aviso).toBe("Consulta sustituida por otra más reciente.");
    });
});
