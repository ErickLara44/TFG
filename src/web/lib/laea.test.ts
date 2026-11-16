import { describe, expect, it } from "vitest";
import { ORIGEN_X, ORIGEN_Y, RES, a4326, aLAEA, bordesCelda, indiceCelda } from "./laea";

// Punto de referencia: 40,2534 N / 5,14 O, dentro del dominio del datacubo.
const LAT = 40.2534;
const LON = -5.14;

// Salida de `_bordes_celda` (src/api/data_fetcher.py) sobre la rejilla real
// de IberFire.nc, calculada el 16-11-2026 tras pasarla a la convención de
// BORDE de src/grid.py. Celda (fil 456, col 361).
const CELL_BOUNDS_API: [number, number][] = [
    [40.25229, -5.144188],
    [40.261137, -5.14632],
    [40.262935, -5.134788],
    [40.254087, -5.132658],
    [40.25229, -5.144188],
];

describe("aLAEA", () => {
    it("coincide con pyproj", () => {
        const [x, y] = aLAEA(LON, LAT);
        expect(x).toBeCloseTo(3036106.7994, 3);
        expect(y).toBeCloseTo(2035245.809, 3);
    });
});

describe("indiceCelda", () => {
    it("da la celda del datacubo, no un kilometro redondo", () => {
        expect(indiceCelda(LAT, LON)).toEqual({ col: 361, fil: 456 });
    });

    it("usa el floor de src/grid.py, no la celda mas cercana", () => {
        // El punto de referencia esta a 950 m del borde norte de su celda:
        // redondear lo mandaria a la fila 457, media celda al sur del parche
        // que evalua la API.
        const [, y] = aLAEA(LON, LAT);
        expect((ORIGEN_Y - y) / RES).toBeCloseTo(456.95, 2);
        expect(indiceCelda(LAT, LON).fil).toBe(456);
    });

    it("el origen NO cae en kilometros redondos", () => {
        // Si alguien "limpia" estas constantes a 2674000 / 2492000, la malla
        // se desplaza 734 m en x y 196 m en y respecto a la que evalua el
        // modelo: parece correcta y no lo es. Ver C1 del plan.
        expect(ORIGEN_X % RES).toBeCloseTo(734.3466, 3);
        expect(ORIGEN_Y % RES).toBeCloseTo(195.9911, 3);
    });
});

describe("bordesCelda", () => {
    it("coincide con el cell_bounds que devuelve la API", () => {
        const bordes = bordesCelda(LAT, LON);
        expect(bordes).toHaveLength(5);
        bordes.forEach(([lat, lon], i) => {
            expect(lat).toBeCloseTo(CELL_BOUNDS_API[i][0], 5);
            expect(lon).toBeCloseTo(CELL_BOUNDS_API[i][1], 5);
        });
    });

    it("cierra el anillo", () => {
        const bordes = bordesCelda(LAT, LON);
        expect(bordes[0]).toEqual(bordes[4]);
    });

    it("dos puntos de la misma casilla dan la misma celda", () => {
        // 400 m al este y 400 m al sur del centro de la celda: sigue dentro.
        const centroX = ORIGEN_X + 361 * RES + RES / 2;
        const centroY = ORIGEN_Y - 456 * RES - RES / 2;
        const [lonDesviado, latDesviado] = a4326(centroX + 400, centroY - 400);
        expect(indiceCelda(latDesviado, lonDesviado)).toEqual({ col: 361, fil: 456 });
        expect(bordesCelda(latDesviado, lonDesviado)).toEqual(bordesCelda(LAT, LON));
    });
});
