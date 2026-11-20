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
        const { container } = render(<Collar {...BASE} aviso="El servicio meteorológico no responde." />);
        expect(screen.getByRole("alert")).not.toBeNull();
        expect(container.querySelector(".lectura-cifra")).toBeNull();
        expect(container.querySelector(".escala")).toBeNull();
    });

    it("sin consulta hecha, dice como se hace una", () => {
        const { container } = render(<Collar {...BASE} punto={null} />);
        expect(container.querySelector(".invitacion")?.textContent).toBe(
            "Pincha un punto del mapa o escribe sus coordenadas para ver la probabilidad de ignición de esa celda.",
        );
        expect(container.querySelector(".escala")).toBeNull();
        expect(container.querySelector(".pareja-unidad")).toBeNull();
        expect(screen.queryByRole("alert")).toBeNull();
    });

    it("con resultado enseña la cifra, de donde salen los datos y la hoja", () => {
        const { container } = render(<Collar {...BASE} ignicion={IGNICION} />);
        expect(container.querySelector(".lectura-cifra")?.textContent).toBe("0,670");
        expect(container.querySelector(".origen")?.textContent).toBe(
            "Datos del datacubo IberFire; la meteorología, de Open-Meteo. " +
                "El modelo ha visto los tres días anteriores, hasta el 14 de agosto de 2024.",
        );
        expect(container.querySelector(".grupo-procedencia")?.textContent).toBe("Open-Meteo, archivo, 14 ago 2024");
        expect(container.querySelector(".invitacion")).toBeNull();
    });

    it("dice cuando la respuesta sale de datos en vivo", () => {
        const { container } = render(
            <Collar {...BASE} ignicion={{ ...IGNICION, ruta: "en vivo" }} />,
        );
        expect(container.querySelector(".origen")?.textContent).toBe(
            "Datos en vivo: meteorología de Open-Meteo y el último dato disponible de cada índice. " +
                "El modelo ha visto los tres días anteriores, hasta el 14 de agosto de 2024.",
        );
    });

    // La hoja resalta cada lectura vieja, pero al final, bajo el pliegue. La
    // cifra no puede leerse como «datos en vivo» sin que se vea, junto a ella,
    // que parte de lo que la produjo tiene meses.
    it("en vivo con lecturas antiguas, lo avisa junto a la cifra con sus numeros", () => {
        const vieja = (clave: string, dias: number) => ({
            ...IGNICION.variables[0],
            clave, etiqueta: clave, grupo: "satélite e índices", fuente: "IberFire",
            fecha_dato: "2024-12-31", antiguedad_dias: dias, respaldo: true,
        });
        const variables = [
            IGNICION.variables[0],
            { ...IGNICION.variables[0], clave: "ndvi", grupo: "satélite e índices", fuente: "CLMS", fecha_dato: "2026-09-01", antiguedad_dias: 79 },
            vieja("fwi", 688),
            vieja("lst", 688),
            // En el umbral no cuenta: diez días es la cadencia de NDVI y LAI.
            { ...IGNICION.variables[0], clave: "lai", grupo: "satélite e índices", fuente: "CLMS", fecha_dato: "2026-11-09", antiguedad_dias: 10 },
            // Una estática no tiene fecha y no es antigua.
            { ...IGNICION.variables[0], clave: "pendiente", grupo: "terreno", fuente: "IberFire", fecha_dato: null, antiguedad_dias: null },
        ];
        const { container } = render(
            <Collar {...BASE} ignicion={{ ...IGNICION, ruta: "en vivo", variables }} />,
        );
        const aviso = container.querySelector(".origen + .antiguedad");
        expect(aviso?.textContent).toBe(
            "3 de las 6 lecturas tienen más de 10 días. La más antigua es de hace 688 días. Están marcadas más abajo.",
        );
    });

    it("con una sola lectura antigua, la frase va en singular", () => {
        const variables = [
            IGNICION.variables[0],
            { ...IGNICION.variables[0], clave: "ndvi", grupo: "satélite e índices", fuente: "CLMS", fecha_dato: "2026-09-01", antiguedad_dias: 79 },
        ];
        const { container } = render(
            <Collar {...BASE} ignicion={{ ...IGNICION, ruta: "en vivo", variables }} />,
        );
        expect(container.querySelector(".antiguedad")?.textContent).toBe(
            "1 de las 2 lecturas tiene más de 10 días (79). Está marcada más abajo.",
        );
    });

    it("sin lecturas antiguas no hay aviso de antigüedad", () => {
        const { container } = render(
            <Collar {...BASE} ignicion={{ ...IGNICION, ruta: "en vivo" }} />,
        );
        expect(container.querySelector(".origen")).not.toBeNull();
        expect(container.querySelector(".antiguedad")).toBeNull();
    });

    it("mientras consulta lo dice, y no enseña una cifra vieja", () => {
        const { container } = render(<Collar {...BASE} consultando />);
        expect(container.textContent).toContain("Consultando el modelo…");
        expect(container.querySelector(".lectura-cifra")).toBeNull();
        expect(container.querySelector(".invitacion")).toBeNull();
    });

    it("cada campo lleva su nombre escrito encima", () => {
        render(<Collar {...BASE} />);
        expect(screen.getByLabelText("Fecha")).not.toBeNull();
        expect((screen.getByLabelText("Latitud") as HTMLInputElement).value).toBe("40,2534");
        expect((screen.getByLabelText("Longitud") as HTMLInputElement).value).toBe("-5,1400");
    });

    it("explica por que la rejilla se ve girada", () => {
        const { container } = render(<Collar {...BASE} />);
        expect(container.querySelector(".pie")?.textContent).toContain("EPSG:3035");
    });

    it("no tiene bloque de avance", () => {
        const { container } = render(<Collar {...BASE} ignicion={IGNICION} />);
        expect(container.textContent).not.toMatch(/avance|simular/i);
        // El unico boton es el de consultar.
        expect(screen.getAllByRole("button").map((b) => b.textContent)).toEqual(["Consultar"]);
    });
});
