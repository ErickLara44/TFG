import { describe, expect, it } from "vitest";
import type { Variable } from "./api";
import { UMBRAL_ANTIGUEDAD_DIAS, procedencia } from "./procedencia";

const BASE: Variable = {
    clave: "ndvi", etiqueta: "NDVI", valor: 0.41, unidad: "", decimales: 2,
    grupo: "satélite e índices", fuente: "CLMS", fecha_dato: "2026-09-01",
    antiguedad_dias: 79, respaldo: false,
};

describe("procedencia", () => {
    it("un dato viejo dice de que fecha es y cuanto tiene, y se resalta", () => {
        expect(procedencia(BASE)).toEqual({
            texto: "CLMS · 01/09/2026 · 79 días antes",
            antigua: true,
        });
    });

    it("un dato del dia no lleva antigüedad", () => {
        const meteo = { ...BASE, fuente: "Open-Meteo · archivo", fecha_dato: "2026-11-19", antiguedad_dias: 0 };
        expect(procedencia(meteo)).toEqual({ texto: "Open-Meteo · archivo · 19/11/2026", antigua: false });
    });

    it("hasta el umbral no se resalta: una decena es la cadencia normal de NDVI", () => {
        expect(UMBRAL_ANTIGUEDAD_DIAS).toBe(10);
        expect(procedencia({ ...BASE, antiguedad_dias: 10 }).antigua).toBe(false);
        expect(procedencia({ ...BASE, antiguedad_dias: 11 }).antigua).toBe(true);
    });

    it("el respaldo del datacubo se nombra como tal", () => {
        const respaldo = { ...BASE, fuente: "IberFire", fecha_dato: "2024-12-31", antiguedad_dias: 688, respaldo: true };
        expect(procedencia(respaldo).texto).toBe("IberFire, último día · 31/12/2024 · 688 días antes");
    });

    it("una estatica no tiene fecha y no se resalta", () => {
        const estatica = { ...BASE, fuente: "IberFire", fecha_dato: null, antiguedad_dias: null };
        expect(procedencia(estatica)).toEqual({ texto: "IberFire · dato fijo", antigua: false });
    });
});
