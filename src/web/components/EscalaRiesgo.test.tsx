import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import EscalaRiesgo from "./EscalaRiesgo";

afterEach(cleanup);

// Los cortes del checkpoint servido, models/ignition_convlstm_v2.pth.
const CORTES = { moderado: 0.3247738182544708, alto: 0.9238260984420776, extremo: 0.9894728064537048 };

function escala(probabilidad = 0.67, nivel: "bajo" | "moderado" | "alto" | "extremo" = "moderado") {
    return render(
        <EscalaRiesgo
            probabilidad={probabilidad}
            nivel={nivel}
            cortes={CORTES}
            fechaObjetivo="2024-08-15"
        />,
    );
}

describe("EscalaRiesgo", () => {
    it("con 0,67 y los cortes del checkpoint sale «moderado»", () => {
        // La consulta real del 16-11-2026. Con 0,25 / 0,50 / 0,75 escritos en
        // el frontend esto habria salido «alto» mientras la API decia moderado.
        const { container } = escala();
        expect(screen.getByText("0,670")).not.toBeNull();
        expect(container.querySelector(".lectura-nivel")?.textContent).toBe("moderado");
        const opacidades = Array.from(container.querySelectorAll(".escala-banda")).map(
            (b) => (b as HTMLElement).style.opacity,
        );
        expect(opacidades).toEqual(["0.18", "1", "0.18", "0.18"]);
    });

    it("dibuja las bandas con el ancho que dan los cortes de la respuesta", () => {
        const { container } = escala();
        const anchos = Array.from(container.querySelectorAll(".escala-banda")).map((b) =>
            Number((b as HTMLElement).style.flexGrow),
        );
        expect(anchos[0]).toBeCloseTo(0.3248, 4);
        expect(anchos[1]).toBeCloseTo(0.9238 - 0.3248, 3);
        expect(anchos[2]).toBeCloseTo(0.9895 - 0.9238, 3);
        expect(anchos[3]).toBeCloseTo(1 - 0.9895, 3);
    });

    it("el nivel es el que dice la API, aunque la cifra este en el borde", () => {
        // El frontend no recalcula el nivel: si lo hiciera, un redondeo en el
        // corte podria pintar un color y escribir otro nombre.
        const { container } = escala(0.9238260984420776, "alto");
        expect(container.querySelector(".lectura-nivel")?.textContent).toBe("alto");
    });

    it("con tres decimales, la cifra y los cortes no se contradicen", () => {
        // Con dos, 0,987 se leia «0,99 alto» junto a «extremo desde 0,99», y
        // 0,921 «0,92 moderado» junto a «alto desde 0,92».
        const alto = escala(0.987, "alto").container;
        expect(alto.querySelector(".lectura-cifra")?.textContent).toBe("0,987");
        expect(alto.querySelector(".escala-cortes")?.textContent).toContain("extremo desde 0,989");
        cleanup();
        const moderado = escala(0.921, "moderado").container;
        expect(moderado.querySelector(".lectura-cifra")?.textContent).toBe("0,921");
        expect(moderado.querySelector(".escala-cortes")?.textContent).toContain("alto desde 0,924");
    });

    it("dice para que dia es la probabilidad", () => {
        const { container } = escala();
        expect(container.textContent).toContain("probabilidad de ignición el 15/08/2024");
    });

    it("escribe los tres cortes, que en las bandas estrechas no caben", () => {
        const { container } = escala();
        expect(container.querySelector(".escala-cortes")?.textContent).toBe(
            "moderado desde 0,325 · alto desde 0,924 · extremo desde 0,989",
        );
        const pie = Array.from(container.querySelectorAll(".escala-pie span")).map(
            (s) => s.textContent,
        );
        expect(pie).toEqual(["bajo", "mod", "", ""]);
    });

    it("nunca escribe un porcentaje: la lectura es la probabilidad", () => {
        const { container } = escala();
        expect(container.textContent).not.toContain("%");
    });

    it("coloca la aguja donde cae la probabilidad", () => {
        const { container } = escala();
        const aguja = container.querySelector(".escala-aguja") as HTMLElement;
        expect(aguja.style.left).toBe("67%");
    });
});
