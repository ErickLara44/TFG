import { describe, expect, it } from "vitest";
import type { Alrededor, CeldaAlrededor, NombreNivel } from "./api";
import { intensidad, resumir, rumbo } from "./alrededor";

const CORTES = { moderado: 0.1, alto: 0.3, extremo: 0.7 };

describe("rumbo", () => {
    // De `[lat, lon]` a `[lat, lon]`, respecto al norte del mapa (el real), no
    // al de la rejilla, que sobre España va girada unos 10 grados.
    const DESDE: [number, number] = [40, -5];

    it("los ocho, con la longitud escalada por la latitud", () => {
        expect(rumbo(DESDE, [40.05, -5])).toBe("norte");
        expect(rumbo(DESDE, [40.05, -4.94])).toBe("noreste");
        expect(rumbo(DESDE, [40, -4.9])).toBe("este");
        expect(rumbo(DESDE, [39.95, -4.94])).toBe("sureste");
        expect(rumbo(DESDE, [39.95, -5])).toBe("sur");
        expect(rumbo(DESDE, [39.95, -5.06])).toBe("suroeste");
        expect(rumbo(DESDE, [40, -5.1])).toBe("oeste");
        expect(rumbo(DESDE, [40.05, -5.06])).toBe("noroeste");
    });
});

describe("intensidad", () => {
    it("de 0,35 al principio de la banda de moderado a 0,85 al final", () => {
        expect(intensidad(CORTES.moderado, "moderado", CORTES)).toBeCloseTo(0.35, 6);
        expect(intensidad(CORTES.alto - 1e-9, "moderado", CORTES)).toBeCloseTo(0.85, 6);
        expect(intensidad(0.2, "moderado", CORTES)).toBeCloseTo(0.6, 6);
    });

    it("bajo empieza en 0 y extremo acaba en 1", () => {
        expect(intensidad(0, "bajo", CORTES)).toBeCloseTo(0.35, 6);
        expect(intensidad(1, "extremo", CORTES)).toBeCloseTo(0.85, 6);
        expect(intensidad(0.85, "extremo", CORTES)).toBeCloseTo(0.6, 6);
    });

    it("no se sale de 0,35 a 0,85 aunque la cifra y el nivel no casen", () => {
        expect(intensidad(0.9, "moderado", CORTES)).toBeCloseTo(0.85, 6);
        expect(intensidad(0.01, "alto", CORTES)).toBeCloseTo(0.35, 6);
    });
});

const NIVEL_DE = (p: number): NombreNivel =>
    p >= CORTES.extremo ? "extremo" : p >= CORTES.alto ? "alto" : p >= CORTES.moderado ? "moderado" : "bajo";

/**
 * 121 celdas, centro en (456, 361), la de 40,2534 N / 5,14 O. Las tres
 * ultimas fuera de España; las diez primeras moderadas, las cinco siguientes
 * altas, la (-3, +3) extrema y el resto bajas.
 */
function hecho(cambios: Record<number, number | null> = {}): Alrededor {
    const celdas: CeldaAlrededor[] = [];
    for (let i = 0; i < 121; i++) {
        let p: number | null = 0.05;
        if (i < 10) p = 0.2;
        else if (i < 15) p = 0.5;
        if (i === 30) p = 0.95;
        if (i >= 118) p = null;
        if (i in cambios) p = cambios[i];
        celdas.push({
            fil: 456 + Math.floor(i / 11) - 5,
            col: 361 + (i % 11) - 5,
            probabilidad: p,
            nivel: p === null ? null : NIVEL_DE(p),
        });
    }
    return {
        lado: 11,
        cortes: CORTES,
        fecha_objetivo: "2024-08-15",
        ultimo_dia_ventana: "2024-08-14",
        ruta: "cubo",
        centro: { fil: 456, col: 361 },
        celdas,
    };
}

describe("resumir", () => {
    it("cuenta, reparte y promedia solo las celdas con valor", () => {
        const r = resumir(hecho());
        expect(r.evaluadas).toBe(118);
        expect(r.fuera).toBe(3);
        expect(r.reparto).toEqual({ bajo: 102, moderado: 10, alto: 5, extremo: 1 });
        expect(r.media).toBeCloseTo((10 * 0.2 + 5 * 0.5 + 0.95 + 102 * 0.05) / 118, 10);
    });

    it("la maxima con su distancia y su rumbo desde el centro", () => {
        // La 30 es la fila 2 y la columna 8: (-3, +3) desde el centro.
        expect(resumir(hecho()).maxima).toEqual({
            probabilidad: 0.95, distanciaKm: 4, rumbo: "noreste", esLaConsultada: false,
        });
    });

    it("el rumbo es el del mapa: la (-5, -2) queda al noroeste aunque en la rejilla quede al norte", () => {
        // En la rejilla, -22 grados (norte); en el mapa, -32 (noroeste): la
        // LAEA va girada unos 10 grados en el centro de la Península.
        const maxima = resumir(hecho({ 3: 0.99 })).maxima;
        expect(maxima?.rumbo).toBe("noroeste");
        expect(maxima?.distanciaKm).toBe(5);
    });

    it("si la maxima es la central, se dice", () => {
        const maxima = resumir(hecho({ 60: 0.99 })).maxima;
        expect(maxima?.esLaConsultada).toBe(true);
        expect(maxima?.distanciaKm).toBe(0);
        expect(maxima?.probabilidad).toBe(0.99);
    });

    it("en un empate gana la primera en orden fila a fila", () => {
        // La 12 es (-4, -4); la 30, (-3, +3). Las dos a 0,95.
        const maxima = resumir(hecho({ 12: 0.95 })).maxima;
        expect(maxima?.rumbo).toBe("noroeste");
        expect(maxima?.distanciaKm).toBe(6);
    });

    it("sin ninguna celda con valor no hay maxima ni media", () => {
        const todas: Record<number, null> = {};
        for (let i = 0; i < 121; i++) todas[i] = null;
        const r = resumir(hecho(todas));
        expect(r.evaluadas).toBe(0);
        expect(r.fuera).toBe(121);
        expect(r.maxima).toBeNull();
        expect(r.media).toBeNull();
    });
});
