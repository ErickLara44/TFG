import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { cuadradoDePrueba } from "./cuadradoDePrueba";
import ResumenAlrededor from "./ResumenAlrededor";

afterEach(cleanup);

const METEO =
    "La meteorología es la misma en todo el cuadrado (la del punto consultado): lo que cambia de " +
    "una celda a otra es el terreno, la vegetación, la humedad del suelo, la temperatura de " +
    "superficie y el FWI.";

function montar(props: Partial<Parameters<typeof ResumenAlrededor>[0]> = {}) {
    return render(
        <ResumenAlrededor alrededor={cuadradoDePrueba()} calculando={false} aviso={null} {...props} />,
    );
}

describe("ResumenAlrededor", () => {
    it("el título cuenta las celdas de España evaluadas", () => {
        const { container } = montar();
        expect(container.querySelector("h2")?.textContent).toBe(
            "Alrededor: 118 celdas de 1\u00a0km (11\u00a0×\u00a011\u00a0km)",
        );
    });

    it("con una sola celda evaluada, el título va en singular", () => {
        const { container } = montar({ alrededor: cuadradoDePrueba(120) });
        expect(container.querySelector("h2")?.textContent).toBe(
            "Alrededor: 1 celda de 1\u00a0km (11\u00a0×\u00a011\u00a0km)",
        );
    });

    it("dice cuántas caen fuera de España, en plural", () => {
        montar();
        expect(screen.getByText("3 celdas caen fuera de España y no se evalúan.")).not.toBeNull();
    });

    it("y en singular", () => {
        montar({ alrededor: cuadradoDePrueba(1) });
        expect(screen.getByText("1 celda cae fuera de España y no se evalúa.")).not.toBeNull();
    });

    it("si todas son de España, no dice nada de eso", () => {
        const { container } = montar({ alrededor: cuadradoDePrueba(0) });
        expect(container.textContent).not.toContain("fuera de España");
    });

    it("una fila por nivel, con el umbral de la respuesta, las celdas y el porcentaje", () => {
        const { container } = montar();
        const filas = Array.from(container.querySelectorAll(".reparto-fila")).map((f) => f.textContent);
        expect(filas).toEqual([
            "Bajo, hasta 0,325 · 30 celdas · 25 %",
            "Moderado, desde 0,325 · 30 celdas · 25 %",
            "Alto, desde 0,924 · 29 celdas · 25 %",
            "Extremo, desde 0,989 · 29 celdas · 25 %",
        ]);
    });

    it("una barra con el reparto, cada tramo de su nivel y de su ancho", () => {
        const { container } = montar();
        const tramos = Array.from(container.querySelectorAll(".barra-reparto > span")) as HTMLElement[];
        expect(tramos.map((t) => t.className)).toEqual([
            "nivel-bajo", "nivel-moderado", "nivel-alto", "nivel-extremo",
        ]);
        expect(parseFloat(tramos[0].style.width)).toBeCloseTo((30 / 118) * 100, 3);
    });

    it("la celda con más riesgo, con su distancia y su rumbo", () => {
        montar();
        // La (451, 359) está a (-5, -2) de la central: al norte en la rejilla,
        // al noroeste en el mapa, que es lo que ve quien lee.
        expect(screen.getByText("La celda con más riesgo: 0,995, a 5 km al noroeste.")).not.toBeNull();
    });

    it("si la de más riesgo es la consultada, lo dice así", () => {
        montar({ alrededor: cuadradoDePrueba(3, { 60: 0.999 }) });
        expect(screen.getByText("La celda con más riesgo es la consultada.")).not.toBeNull();
    });

    it("la media del cuadrado, con dos decimales", () => {
        montar();
        // (30·0,1 + 30·0,5 + 29·0,95 + 29·0,995) / 118 = 0,6305...
        expect(screen.getByText("Media del cuadrado: 0,63.")).not.toBeNull();
    });

    it("dice qué enseña el cuadrado: la meteorología es la del punto", () => {
        montar();
        expect(screen.getByText(METEO)).not.toBeNull();
    });

    it("mientras se calcula, lo dice y nada más", () => {
        const { container } = montar({ alrededor: null, calculando: true });
        expect(screen.getByText("Calculando el alrededor…").getAttribute("role")).toBe("status");
        expect(container.querySelector("h2")).toBeNull();
    });

    it("con un aviso sale el aviso y nada más de la sección", () => {
        const { container } = montar({ alrededor: null, aviso: "El servicio meteorológico no responde." });
        expect(screen.getByRole("alert").textContent).toBe("El servicio meteorológico no responde.");
        expect(container.querySelector("h2")).toBeNull();
        expect(container.textContent).toBe("El servicio meteorológico no responde.");
    });

    it("sin nada que enseñar no pinta nada", () => {
        const { container } = montar({ alrededor: null });
        expect(container.textContent).toBe("");
    });
});
