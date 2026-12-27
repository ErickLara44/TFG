import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Ignicion } from "@/lib/api";
import Collar from "./Collar";
import { cuadradoDePrueba } from "./cuadradoDePrueba";

afterEach(cleanup);

const BASE = {
    fecha: "2024-08-15",
    onFecha: vi.fn(),
    punto: { lat: 40.2534, lon: -5.14 },
    onPunto: vi.fn(),
    ignicion: null,
    aviso: null,
    consultando: false,
    alrededor: null,
    calculandoAlrededor: false,
    avisoAlrededor: null,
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
            "Pincha un punto del mapa o escribe sus coordenadas para ver el nivel de riesgo de ignición de esa celda.",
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
            "1 de las 2 lecturas tiene más de 10 días: es de hace 79 días. Está marcada más abajo.",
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

    it("explica que rejilla es y por que se ve girada al acercar", () => {
        const { container } = render(<Collar {...BASE} />);
        // Con el zoom inicial no hay rejilla a la vista: la frase no puede dar
        // por hecho que se está viendo.
        expect(container.querySelector(".pie")?.textContent).toBe(
            "La rejilla es la del modelo: celdas de 1 km en la proyección europea LAEA (EPSG:3035). " +
                "Al acercar el mapa se ve girada respecto al norte.",
        );
    });

    it("no deja consultar con las coordenadas vacías sin decir nada", () => {
        render(<Collar {...BASE} punto={null} />);
        expect((screen.getByLabelText("Latitud") as HTMLInputElement).required).toBe(true);
        expect((screen.getByLabelText("Longitud") as HTMLInputElement).required).toBe(true);
    });

    it("lo que cambia tras consultar va en una zona que el lector de pantalla anuncia", () => {
        const { container, rerender } = render(<Collar {...BASE} punto={null} />);
        const salida = container.querySelector(".salida");
        expect(salida?.getAttribute("aria-live")).toBe("polite");
        expect(salida?.querySelector(".invitacion")).not.toBeNull();
        rerender(<Collar {...BASE} ignicion={IGNICION} />);
        // La misma zona, no una nueva: si se desmontara, no anunciaría nada.
        expect(container.querySelector(".salida")).toBe(salida);
        expect(salida?.querySelector(".lectura-cifra")).not.toBeNull();
    });

    describe("en una ventana estrecha, donde el panel queda bajo el mapa o lejos del clic", () => {
        const aLaVista = vi.fn();
        beforeEach(() => {
            aLaVista.mockClear();
            Element.prototype.scrollIntoView = aLaVista;
        });
        const conVentana = (estrecha: boolean) =>
            vi.stubGlobal("matchMedia", (consulta: string) => ({ matches: estrecha, media: consulta }));
        afterEach(() => vi.unstubAllGlobals());

        it("al llegar el resultado lo trae a la vista", () => {
            conVentana(true);
            const { rerender } = render(<Collar {...BASE} consultando />);
            expect(aLaVista).not.toHaveBeenCalled();
            rerender(<Collar {...BASE} ignicion={IGNICION} />);
            expect(aLaVista).toHaveBeenCalledTimes(1);
        });

        it("en una ventana ancha no mueve nada", () => {
            conVentana(false);
            const { rerender } = render(<Collar {...BASE} consultando />);
            rerender(<Collar {...BASE} ignicion={IGNICION} />);
            expect(aLaVista).not.toHaveBeenCalled();
        });
    });

    it("no tiene bloque de avance", () => {
        const { container } = render(<Collar {...BASE} ignicion={IGNICION} />);
        // Fuera de la cabecera: «PIRA, Predicción de Ignición y Riesgo de
        // Avance» es el nombre del sistema, no un bloque de avance.
        expect(container.querySelector(".salida")?.textContent).not.toMatch(/avance|simular/i);
        expect(container.querySelector(".pie")?.textContent).not.toMatch(/avance|simular/i);
        // El unico boton es el de consultar.
        expect(screen.getAllByRole("button").map((b) => b.textContent)).toEqual(["Consultar"]);
    });

    describe("PIRA, el cuadrado y las condiciones plegadas", () => {
        it("la cabecera dice PIRA y lo que significa", () => {
            const { container } = render(<Collar {...BASE} />);
            expect(container.querySelector(".marca h1")?.textContent).toBe("PIRA");
            expect(container.querySelector(".marca .lema")?.textContent).toBe(
                "Predicción de Ignición y Riesgo de Avance",
            );
        });

        it("las condiciones van plegadas, con cuántas lecturas son", () => {
            const variables = Array.from({ length: 13 }, (_, i) => ({
                ...IGNICION.variables[0], clave: `v${i}`, etiqueta: `v${i}`,
            }));
            const { container } = render(<Collar {...BASE} ignicion={{ ...IGNICION, variables }} />);
            const plegado = container.querySelector("details");
            expect(plegado).not.toBeNull();
            expect(plegado?.open).toBe(false);
            expect(plegado?.querySelector("summary")?.textContent).toBe(
                "Condiciones de la celda consultada (13 lecturas)",
            );
            expect(plegado?.querySelectorAll(".lectura-fila")).toHaveLength(13);
        });

        it("con una sola lectura, en singular", () => {
            const { container } = render(<Collar {...BASE} ignicion={IGNICION} />);
            expect(container.querySelector("details summary")?.textContent).toBe(
                "Condiciones de la celda consultada (1 lectura)",
            );
        });

        it("el resumen del cuadrado va tras el origen y antes de las condiciones", () => {
            const { container } = render(
                <Collar {...BASE} ignicion={IGNICION} alrededor={cuadradoDePrueba()} />,
            );
            const resumen = container.querySelector(".resumen-alrededor") as Element;
            const origen = container.querySelector(".origen") as Element;
            const plegado = container.querySelector("details") as Element;
            expect(resumen).not.toBeNull();
            expect(origen.compareDocumentPosition(resumen) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
            expect(resumen.compareDocumentPosition(plegado) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
        });

        it("un aviso del cuadrado no borra el resultado de la celda", () => {
            const { container } = render(
                <Collar {...BASE} ignicion={IGNICION} avisoAlrededor="Falló el cuadrado." />,
            );
            expect(container.querySelector(".lectura-cifra")?.textContent).toBe("0,670");
            expect(screen.getByRole("alert").textContent).toBe("Falló el cuadrado.");
        });

        it("sin resultado de celda no hay resumen del cuadrado", () => {
            const { container } = render(
                <Collar {...BASE} consultando calculandoAlrededor alrededor={null} />,
            );
            expect(container.querySelector(".resumen-alrededor")).toBeNull();
        });
    });
});
