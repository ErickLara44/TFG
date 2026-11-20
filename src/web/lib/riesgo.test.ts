import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { bandas, escalones, tituloDe, tokenDe } from "./riesgo";

// Los cortes del checkpoint servido, models/ignition_convlstm_v2.pth.
const CORTES = { moderado: 0.3247738182544708, alto: 0.9238260984420776, extremo: 0.9894728064537048 };

describe("bandas", () => {
    it("usa los cortes que se le dan, no unos propios", () => {
        const b = bandas(CORTES);
        expect(b.map((x) => x.nombre)).toEqual(["bajo", "moderado", "alto", "extremo"]);
        expect(b.map((x) => x.desde)).toEqual([0, CORTES.moderado, CORTES.alto, CORTES.extremo]);
        expect(b.map((x) => x.hasta)).toEqual([CORTES.moderado, CORTES.alto, CORTES.extremo, 1]);
    });

    it("cubre [0,1] sin huecos ni solapes", () => {
        const b = bandas(CORTES);
        expect(b[0].desde).toBe(0);
        expect(b[b.length - 1].hasta).toBe(1);
        for (let i = 1; i < b.length; i++) expect(b[i].desde).toBe(b[i - 1].hasta);
    });

    it("con otros cortes salen otras bandas", () => {
        const b = bandas({ moderado: 0.1, alto: 0.3, extremo: 0.7 });
        expect(b[1].hasta - b[1].desde).toBeCloseTo(0.2, 10);
    });

    it("da el token de color de cada nivel", () => {
        expect(tokenDe("extremo")).toBe("--extremo");
        expect(bandas(CORTES)[0].token).toBe("--bajo");
    });
});

describe("escalones", () => {
    it("son siempre los cuatro, con su nombre y su umbral a tres decimales", () => {
        expect(escalones(CORTES)).toEqual([
            { nombre: "bajo", titulo: "Bajo", umbral: "hasta 0,325" },
            { nombre: "moderado", titulo: "Moderado", umbral: "desde 0,325" },
            { nombre: "alto", titulo: "Alto", umbral: "desde 0,924" },
            { nombre: "extremo", titulo: "Extremo", umbral: "desde 0,989" },
        ]);
    });

    it("con otros cortes enseña esos cortes, no los del checkpoint", () => {
        const e = escalones({ moderado: 0.1, alto: 0.2, extremo: 0.3 });
        expect(e.map((x) => x.umbral)).toEqual(["hasta 0,100", "desde 0,100", "desde 0,200", "desde 0,300"]);
    });

    it("el nivel se escribe con mayuscula inicial", () => {
        expect(tituloDe("extremo")).toBe("Extremo");
    });
});

describe("riesgo.ts", () => {
    it("no tiene ningun numero con decimales: los cortes son de la API", () => {
        // Si alguien vuelve a escribir aqui un 0,25 o un 0,5, la cifra y el
        // color pueden volver a contar cosas distintas sin que nada falle.
        const fuente = readFileSync(path.resolve(import.meta.dirname, "riesgo.ts"), "utf8");
        const codigo = fuente
            .replace(/\/\*[\s\S]*?\*\//g, "")
            .replace(/\/\/.*$/gm, "");
        expect(codigo).not.toMatch(/\d[.,]\d/);
        expect(codigo).not.toMatch(/nivelDe/);
    });
});
