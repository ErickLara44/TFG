import { describe, expect, it } from "vitest";
import type { Variable } from "./api";
import { UMBRAL_ANTIGUEDAD_DIAS, procedencia, procedenciaDeGrupo, resumenAntiguedad } from "./procedencia";

const BASE: Variable = {
    clave: "ndvi", etiqueta: "NDVI", valor: 0.41, unidad: "", decimales: 2,
    grupo: "satélite e índices", fuente: "CLMS", fecha_dato: "2026-09-01",
    antiguedad_dias: 79, respaldo: false,
};
const METEO: Variable = {
    ...BASE, clave: "temperatura", fuente: "Open-Meteo · archivo", fecha_dato: "2026-11-19", antiguedad_dias: 0,
};
const RESPALDO: Variable = {
    ...BASE, clave: "lst", fuente: "IberFire", fecha_dato: "2024-12-31", antiguedad_dias: 688, respaldo: true,
};
const ESTATICA: Variable = { ...BASE, clave: "elevacion", fuente: "IberFire", fecha_dato: null, antiguedad_dias: null };

describe("procedencia", () => {
    it("un dato viejo dice de que fecha es y cuanto tiene, y se resalta", () => {
        expect(procedencia(BASE)).toEqual({ texto: "CLMS, 1 sept 2026, hace 79 días", antigua: true });
    });

    it("un dato del dia no lleva antigüedad, y la fuente se escribe con comas", () => {
        expect(procedencia(METEO)).toEqual({ texto: "Open-Meteo, archivo, 19 nov 2026", antigua: false });
    });

    it("hasta el umbral no se resalta: una decena es la cadencia normal de NDVI", () => {
        expect(UMBRAL_ANTIGUEDAD_DIAS).toBe(10);
        expect(procedencia({ ...BASE, antiguedad_dias: 10 }).antigua).toBe(false);
        expect(procedencia({ ...BASE, antiguedad_dias: 11 }).antigua).toBe(true);
    });

    it("de 1 a 10 días la antigüedad se escribe, pero no se resalta", () => {
        const fwi = { ...BASE, clave: "fwi", fuente: "CEMS · intermedio", fecha_dato: "2026-11-14", antiguedad_dias: 5 };
        expect(procedencia(fwi)).toEqual({ texto: "CEMS, intermedio, 14 nov 2026, hace 5 días", antigua: false });
        expect(procedencia({ ...fwi, antiguedad_dias: 1 }).texto).toBe("CEMS, intermedio, 14 nov 2026, hace 1 día");
        expect(procedencia({ ...fwi, antiguedad_dias: 0 }).texto).toBe("CEMS, intermedio, 14 nov 2026");
    });

    // Los modelos nuevos leen NDVI y LAI de 20 días antes a propósito: el cubo
    // asigna cada compuesto a días anteriores a sus imágenes. No es un dato
    // atrasado, y la hoja lo dice sin resaltarlo.
    it("una lectura con retardo lo dice, y no es antigua", () => {
        const ndvi = { ...BASE, fuente: "IberFire", fecha_dato: "2020-06-15", antiguedad_dias: 0, retardo_dias: 20 };
        expect(procedencia(ndvi)).toEqual({
            texto: "IberFire, 15 jun 2020, con 20 días de retardo",
            antigua: false,
        });
    });

    it("con retardo y además atrasada, se dicen las dos cosas", () => {
        const ndvi = { ...BASE, fuente: "CLMS", fecha_dato: "2020-05-01", antiguedad_dias: 45, retardo_dias: 20 };
        expect(procedencia(ndvi)).toEqual({
            texto: "CLMS, 1 may 2020, con 20 días de retardo, hace 45 días",
            antigua: true,
        });
    });

    it("sin el campo, o con cero, no se dice nada: es lo que manda el modelo de hoy", () => {
        expect(procedencia({ ...METEO, retardo_dias: 0 }).texto).toBe("Open-Meteo, archivo, 19 nov 2026");
        expect(procedencia(METEO).texto).toBe("Open-Meteo, archivo, 19 nov 2026");
    });

    it("un dato caducado que no entra en el modelo lo dice", () => {
        const fwi = { ...BASE, clave: "fwi", valor: null, fuente: "CEMS", fecha_dato: "2026-11-14", antiguedad_dias: 44 };
        expect(procedencia(fwi)).toEqual({
            texto: "CEMS, 14 nov 2026, hace 44 días, no se usa",
            antigua: true,
        });
    });

    it("una fuente sin ningún dato no se confunde con un dato fijo", () => {
        const fwi = { ...BASE, clave: "fwi", valor: null, fuente: "CEMS", fecha_dato: null, antiguedad_dias: null };
        expect(procedencia(fwi)).toEqual({ texto: "CEMS, no disponible", antigua: false });
    });

    it("el respaldo del datacubo se nombra como tal", () => {
        expect(procedencia(RESPALDO).texto).toBe("IberFire, último día del cubo, 31 dic 2024, hace 688 días");
    });

    it("una estatica no tiene fecha y no se resalta", () => {
        expect(procedencia(ESTATICA)).toEqual({ texto: "IberFire, dato fijo", antigua: false });
    });
});

describe("procedenciaDeGrupo", () => {
    it("si todas las lecturas comparten procedencia, se escribe una vez", () => {
        const grupo = [METEO, { ...METEO, clave: "viento" }, { ...METEO, clave: "humedad" }];
        expect(procedenciaDeGrupo(grupo)).toBe("Open-Meteo, archivo, 19 nov 2026");
    });

    it("con una lectura distinta va fila a fila", () => {
        expect(procedenciaDeGrupo([METEO, { ...METEO, clave: "fwi", fuente: "CEMS", antiguedad_dias: 5, fecha_dato: "2026-11-14" }])).toBeNull();
    });

    it("una antigua no se esconde arriba aunque todas coincidan", () => {
        expect(procedenciaDeGrupo([RESPALDO, { ...RESPALDO, clave: "ndvi" }])).toBeNull();
    });

    it("un grupo vacio no tiene procedencia", () => {
        expect(procedenciaDeGrupo([])).toBeNull();
    });
});

describe("resumenAntiguedad", () => {
    it("cuenta las antiguas y dice cuanto tiene la mas vieja", () => {
        const lecturas = [METEO, ESTATICA, BASE, RESPALDO, { ...RESPALDO, clave: "lai" }, { ...METEO, clave: "viento" }];
        expect(resumenAntiguedad(lecturas)).toBe(
            "3 de las 6 lecturas tienen más de 10 días. La más antigua es de hace 688 días. Están marcadas más abajo.",
        );
    });

    it("con una sola, en singular", () => {
        expect(resumenAntiguedad([METEO, ESTATICA, BASE])).toBe(
            "1 de las 3 lecturas tiene más de 10 días: es de hace 79 días. Está marcada más abajo.",
        );
    });

    it("sin antiguas no dice nada", () => {
        expect(resumenAntiguedad([METEO, ESTATICA])).toBeNull();
    });
});
