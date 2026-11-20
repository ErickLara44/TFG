import { afterEach, describe, expect, it, vi } from "vitest";
import { RUTA_INCENDIOS, cargarIncendios, rotuloIncendio } from "./incendios";

afterEach(() => {
    vi.unstubAllGlobals();
});

const INCENDIO = { id: 7, inicio: "2023-07-15", area_ha: 1842.4, fil: 20, col: 20, lat: 40.1, lon: -5.2 };

describe("rotuloIncendio", () => {
    it("dice la fecha de inicio y el area, con el formato de la interfaz", () => {
        expect(rotuloIncendio(INCENDIO)).toBe("Incendio del 15 jul 2023, 1.842 ha");
    });
});

describe("cargarIncendios", () => {
    it("lee el fichero estatico de public/, no la API", async () => {
        const espia = vi.fn(async (_url: string) =>
            new Response(JSON.stringify({ type: "FeatureCollection", features: [] })),
        );
        vi.stubGlobal("fetch", espia);
        const r = await cargarIncendios();
        expect(espia.mock.calls[0][0]).toBe(RUTA_INCENDIOS);
        expect(RUTA_INCENDIOS).toBe("/incendios_registrados.json");
        expect(r.ok).toBe(true);
    });

    it("si el fichero no esta, dice como se genera", async () => {
        vi.stubGlobal("fetch", vi.fn(async () => new Response("Not found", { status: 404 })));
        const r = await cargarIncendios();
        expect(r.ok).toBe(false);
        if (!r.ok) expect(r.aviso).toContain("exportar_incendios_registrados");
    });

    it("un fichero con otra forma es un aviso, no una capa vacia", async () => {
        vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ incendios: [] }))));
        const r = await cargarIncendios();
        expect(r.ok).toBe(false);
    });
});
