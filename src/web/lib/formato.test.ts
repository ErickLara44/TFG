import { describe, expect, it } from "vitest";
import { coordenadaDesde, fecha, numero } from "./formato";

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
