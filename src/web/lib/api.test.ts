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
        if (!r.ok) expect(r.aviso).toContain("500");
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

describe("FECHA_MAX", () => {
    it("es el ultimo dia del datacubo, no hoy", () => {
        expect(FECHA_MAX).toBe("2024-12-31");
        expect(FECHA_MAX).not.toBe(new Date().toISOString().slice(0, 10));
    });
});
