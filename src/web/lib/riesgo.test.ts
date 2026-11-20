import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { escalones, tituloDe, tokenDe } from "./riesgo";

// Los cortes del checkpoint servido, models/ignition_convlstm_v2.pth.
const CORTES = { moderado: 0.3247738182544708, alto: 0.9238260984420776, extremo: 0.9894728064537048 };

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

    it("da el token de color de cada nivel", () => {
        expect(tokenDe("extremo")).toBe("--extremo");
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
