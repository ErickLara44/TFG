import { afterEach, describe, expect, it, vi } from "vitest";
import {
    FECHA_MIN,
    consultarAvance,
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
    celda: { fil: 456, col: 361, bordes: [[40.25229, -5.144188]] },
    variables: [
        {
            clave: "temperatura", etiqueta: "temperatura", valor: 34.2, unidad: "°C",
            decimales: 1, grupo: "meteorología", fuente: "Open-Meteo · archivo",
            fecha_dato: "2024-08-14", antiguedad_dias: 0, respaldo: false,
        },
    ],
};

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
    ])("rechaza una respuesta 200 %s", async (_caso, cambio) => {
        // Un 200 con el cuerpo a medias no puede convertirse en "undefined"
        // en pantalla, ni en una escala sin cortes.
        respondeCon({ ...RESPUESTA, ...cambio });
        const r = await consultarIgnicion(40.25, -5.14, "2024-08-15");
        expect(r.ok).toBe(false);
        if (!r.ok) expect(r.aviso).toContain("incompleta");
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
