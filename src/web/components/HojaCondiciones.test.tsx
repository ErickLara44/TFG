import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import type { Variable } from "@/lib/api";
import HojaCondiciones from "./HojaCondiciones";

afterEach(cleanup);

function variable(cambios: Partial<Variable>): Variable {
    return {
        clave: "temperatura", etiqueta: "temperatura", valor: 34.2, unidad: "°C", decimales: 1,
        grupo: "meteorología", fuente: "Open-Meteo · archivo", fecha_dato: "2026-11-19",
        antiguedad_dias: 0, respaldo: false, ...cambios,
    };
}

const VARIABLES: Variable[] = [
    variable({}),
    variable({ clave: "viento", etiqueta: "viento", valor: 1041.5, unidad: "km/h" }),
    variable({ clave: "elevacion", etiqueta: "elevación", valor: 1240, unidad: "m", decimales: 0,
               grupo: "terreno", fuente: "IberFire", fecha_dato: null, antiguedad_dias: null }),
    variable({ clave: "ndvi", etiqueta: "NDVI", valor: 0.41, unidad: "", decimales: 2,
               grupo: "satélite e índices", fuente: "CLMS", fecha_dato: "2026-09-01",
               antiguedad_dias: 79 }),
    variable({ clave: "lst", etiqueta: "LST", valor: null, unidad: "°C",
               grupo: "satélite e índices", fuente: "CLMS", fecha_dato: "2026-09-21",
               antiguedad_dias: 59 }),
];

describe("HojaCondiciones", () => {
    it("escribe cada lectura con coma decimal y punto de millares", () => {
        const { container } = render(<HojaCondiciones variables={VARIABLES} />);
        const valores = Array.from(container.querySelectorAll(".pareja-valor")).map((v) => v.textContent);
        expect(valores).toEqual(["34,2", "1.041,5", "1.240", "0,41", "sin dato"]);
    });

    it("pone al lado de cada lectura de donde sale", () => {
        const { container } = render(<HojaCondiciones variables={VARIABLES} />);
        const origenes = Array.from(container.querySelectorAll(".procedencia")).map((p) => p.textContent);
        expect(origenes[0]).toBe("Open-Meteo · archivo · 19/11/2026");
        expect(origenes[2]).toBe("IberFire · dato fijo");
        expect(origenes[3]).toBe("CLMS · 01/09/2026 · 79 días antes");
    });

    it("resalta solo los datos viejos", () => {
        const { container } = render(<HojaCondiciones variables={VARIABLES} />);
        const antiguas = Array.from(container.querySelectorAll(".procedencia-antigua")).map(
            (p) => p.textContent,
        );
        expect(antiguas).toHaveLength(2);
        expect(antiguas[0]).toContain("79 días antes");
    });

    it("un hueco se escribe «sin dato», sin unidad y sin cero", () => {
        const { container } = render(<HojaCondiciones variables={VARIABLES} />);
        const filas = Array.from(container.querySelectorAll(".lectura-fila"));
        const lst = filas[filas.length - 1];
        expect(lst.querySelector(".pareja-valor")?.textContent).toBe("sin dato");
        expect(lst.querySelector(".pareja-unidad")?.textContent).toBe("");
        // Y sigue diciendo de que fecha es el fichero en el que falta.
        expect(lst.querySelector(".procedencia")?.textContent).toContain("21/09/2026");
    });

    it("agrupa las lecturas bajo el rotulo que manda la API, en su orden", () => {
        const { container } = render(<HojaCondiciones variables={VARIABLES} />);
        const rotulos = Array.from(container.querySelectorAll(".hoja-grupo > .rotulo")).map(
            (r) => r.textContent,
        );
        expect(rotulos).toEqual(["meteorología", "terreno", "satélite e índices"]);
    });
});
