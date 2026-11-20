import { describe, expect, it } from "vitest";
import { nombreDe } from "./nombres";

describe("nombreDe", () => {
    it("da un nombre que se entiende sin conocer las siglas", () => {
        expect(nombreDe({ clave: "fwi", etiqueta: "FWI" })).toBe("Riesgo meteorológico (FWI)");
        expect(nombreDe({ clave: "swi_020", etiqueta: "SWI 20 d" })).toBe("Humedad del suelo, 20 días (SWI)");
        expect(nombreDe({ clave: "humedad", etiqueta: "humedad mín." })).toBe("Humedad mínima");
    });

    it("una clave que no conoce enseña la etiqueta de la API, no un hueco", () => {
        expect(nombreDe({ clave: "nueva", etiqueta: "algo nuevo" })).toBe("Algo nuevo");
    });
});
