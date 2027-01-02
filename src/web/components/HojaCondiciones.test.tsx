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

    it("nombra cada lectura para quien no conoce las siglas", () => {
        const { container } = render(<HojaCondiciones variables={VARIABLES} />);
        const nombres = Array.from(container.querySelectorAll(".pareja-nombre")).map((n) => n.textContent);
        expect(nombres).toEqual([
            "Temperatura", "Viento", "Elevación", "Vegetación (NDVI)", "Temperatura de superficie (LST)",
        ]);
    });

    it("agrupa las lecturas bajo el rotulo que manda la API, en su orden", () => {
        const { container } = render(<HojaCondiciones variables={VARIABLES} />);
        const rotulos = Array.from(container.querySelectorAll(".grupo-titulo")).map((r) => r.textContent);
        expect(rotulos).toEqual(["Meteorología", "Terreno", "Satélite e índices"]);
    });

    it("la procedencia comun de un grupo se escribe una vez, junto a su nombre", () => {
        const { container } = render(<HojaCondiciones variables={VARIABLES} />);
        const grupos = Array.from(container.querySelectorAll(".hoja-grupo"));
        expect(grupos[0].querySelector(".grupo-procedencia")?.textContent).toBe("Open-Meteo, archivo, 19 nov 2026");
        expect(grupos[0].querySelectorAll(".procedencia").length).toBe(0);
        expect(grupos[1].querySelector(".grupo-procedencia")?.textContent).toBe("IberFire, dato fijo");
    });

    it("un dato viejo se marca en su propia fila, nunca en el encabezado", () => {
        const { container } = render(<HojaCondiciones variables={VARIABLES} />);
        const satelite = container.querySelectorAll(".hoja-grupo")[2];
        expect(satelite.querySelector(".grupo-procedencia")).toBeNull();
        const antiguas = Array.from(satelite.querySelectorAll(".procedencia-antigua")).map((p) => p.textContent);
        expect(antiguas).toEqual(["CLMS, 1 sept 2026, hace 79 días", "CLMS, 21 sept 2026, hace 59 días, no se usa"]);
        expect(container.querySelectorAll(".procedencia-antigua").length).toBe(2);
    });

    it("un hueco se escribe «sin dato», sin unidad y sin cero", () => {
        const { container } = render(<HojaCondiciones variables={VARIABLES} />);
        const filas = Array.from(container.querySelectorAll(".lectura-fila"));
        const lst = filas[filas.length - 1];
        expect(lst.querySelector(".pareja-valor")?.textContent).toBe("sin dato");
        expect(lst.querySelector(".pareja-unidad")?.textContent).toBe("");
    });
});
