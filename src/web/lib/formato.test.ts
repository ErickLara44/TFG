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
