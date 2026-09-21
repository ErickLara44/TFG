import { describe, expect, it } from "vitest";
import { NIVELES, nivelDe } from "./riesgo";

describe("nivelDe", () => {
    // Los cortes son los de src/api/inference.py:87-94. Se prueban por ambos
    // lados: un corte que se desplace media milesima cambia el color de la
    // lectura sin cambiar la cifra, y eso no se ve en una captura.
    it.each([
        [0, "bajo"],
        [0.2499, "bajo"],
        [0.25, "moderado"],
        [0.4999, "moderado"],
        [0.5, "alto"],
        [0.7499, "alto"],
        [0.75, "extremo"],
        [0.86, "extremo"],
        [1, "extremo"],
    ])("prob %s cae en %s", (prob, esperado) => {
        expect(nivelDe(prob).nombre).toBe(esperado);
    });

    it("da el token de color del spec", () => {
        expect(nivelDe(0.86).token).toBe("--extremo");
        expect(nivelDe(0.1).token).toBe("--bajo");
    });
});

describe("NIVELES", () => {
    it("cubre [0,1] sin huecos ni solapes", () => {
        expect(NIVELES[0].desde).toBe(0);
        expect(NIVELES[NIVELES.length - 1].hasta).toBe(1);
        for (let i = 1; i < NIVELES.length; i++) {
            expect(NIVELES[i].desde).toBe(NIVELES[i - 1].hasta);
        }
    });
});
