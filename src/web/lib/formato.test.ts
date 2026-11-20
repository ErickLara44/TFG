import { describe, expect, it } from "vitest";
import { coordenadaDesde, fecha, fechaCompleta, fechaCorta, fechaLarga, numero } from "./formato";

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

describe("fechaLarga", () => {
    it("escribe la fecha entera, con el dia de la semana", () => {
        expect(fechaLarga("2024-08-10")).toBe("sábado, 10 de agosto de 2024");
        expect(fechaLarga("2026-11-20")).toBe("viernes, 20 de noviembre de 2026");
    });

    it("no se corre un dia en un navegador al oeste de Greenwich", () => {
        const zona = process.env.TZ;
        process.env.TZ = "America/Los_Angeles";
        try {
            expect(fechaLarga("2024-08-10")).toBe("sábado, 10 de agosto de 2024");
            expect(fechaCorta("2024-08-10")).toBe("10 ago 2024");
        } finally {
            if (zona === undefined) delete process.env.TZ;
            else process.env.TZ = zona;
        }
    });
});

describe("una fecha que no lo es", () => {
    it("se devuelve tal cual en vez de lanzar: sin barrera de errores, tumbaría la página", () => {
        expect(fechaLarga("no-es-fecha")).toBe("no-es-fecha");
        expect(fechaCorta("2024-13-45")).toBe("2024-13-45");
        expect(fechaCompleta("")).toBe("");
    });
});

describe("fechaCorta", () => {
    it("dia, mes abreviado y anyo, sin ceros delante", () => {
        expect(fechaCorta("2024-08-09")).toBe("9 ago 2024");
        expect(fechaCorta("2024-12-31")).toBe("31 dic 2024");
    });
});

describe("fechaCompleta", () => {
    it("dia, mes entero y anyo, para dentro de una frase", () => {
        expect(fechaCompleta("2024-08-09")).toBe("9 de agosto de 2024");
    });
});
