import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Ignicion } from "@/lib/api";
import Collar from "./Collar";

afterEach(cleanup);

const BASE = {
    fecha: "2024-08-15",
    onFecha: vi.fn(),
    punto: { lat: 40.2534, lon: -5.14 },
    onPunto: vi.fn(),
    ignicion: null,
    aviso: null,
    consultando: false,
};

const IGNICION: Ignicion = {
    probabilidad: 0.67,
    nivel: "moderado",
    cortes: { moderado: 0.3247738182544708, alto: 0.9238260984420776, extremo: 0.9894728064537048 },
    fecha_objetivo: "2024-08-15",
    ultimo_dia_ventana: "2024-08-14",
    ruta: "cubo",
    celda: { fil: 456, col: 361, bordes: [] },
    variables: [
        {
            clave: "temperatura", etiqueta: "temperatura", valor: 34.2, unidad: "°C",
            decimales: 1, grupo: "meteorología", fuente: "Open-Meteo · archivo",
            fecha_dato: "2024-08-14", antiguedad_dias: 0, respaldo: false,
        },
    ],
};

describe("Collar", () => {
    it("un aviso no trae ninguna lectura consigo", () => {
        const { container } = render(
            <Collar {...BASE} aviso="La última fecha que se puede consultar es mañana." />,
        );
        expect(screen.getByRole("alert")).not.toBeNull();
        expect(container.querySelector(".lectura-cifra")).toBeNull();
        expect(container.querySelector(".escala")).toBeNull();
    });

    it("sin consulta hecha, la mitad inferior queda vacia", () => {
        // No se rellena con ceros ni con guiones: no hay nada que decir.
        const { container } = render(<Collar {...BASE} />);
        expect(container.querySelector(".escala")).toBeNull();
        expect(container.querySelector(".pareja-unidad")).toBeNull();
        expect(screen.queryByRole("alert")).toBeNull();
    });

    it("con resultado enseña la escala, la ruta y la hoja", () => {
        const { container } = render(<Collar {...BASE} ignicion={IGNICION} />);
        expect(container.querySelector(".lectura-cifra")?.textContent).toBe("0,67");
        expect(container.querySelector(".ruta")?.textContent).toBe(
            "datos del cubo · ventana hasta el 14/08/2024",
        );
        expect(container.querySelector(".procedencia")?.textContent).toBe(
            "Open-Meteo · archivo · 14/08/2024",
        );
    });

    it("dice cuando la respuesta sale de datos en vivo", () => {
        const { container } = render(
            <Collar {...BASE} ignicion={{ ...IGNICION, ruta: "en vivo" }} />,
        );
        expect(container.querySelector(".ruta")?.textContent).toContain("datos en vivo");
    });

    it("mientras consulta lo dice, y no enseña una cifra vieja", () => {
        const { container } = render(<Collar {...BASE} consultando />);
        expect(container.textContent).toContain("consultando el modelo");
        expect(container.querySelector(".lectura-cifra")).toBeNull();
    });

    it("no tiene bloque de avance", () => {
        const { container } = render(<Collar {...BASE} ignicion={IGNICION} />);
        expect(container.textContent).not.toMatch(/avance|simular/i);
        // El unico boton es el de consultar.
        expect(screen.getAllByRole("button").map((b) => b.textContent)).toEqual(["consultar"]);
    });
});
