import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import EscalaRiesgo from "./EscalaRiesgo";

afterEach(cleanup);

describe("EscalaRiesgo", () => {
    it("escribe la cifra con coma decimal", () => {
        render(<EscalaRiesgo probabilidad={0.86} />);
        expect(screen.getByText("0,86")).not.toBeNull();
    });

    it("nombra el nivel en minuscula y en espanol", () => {
        render(<EscalaRiesgo probabilidad={0.86} />);
        expect(screen.getByText("extremo")).not.toBeNull();
    });

    it("nunca escribe un porcentaje: la lectura es la probabilidad", () => {
        const { container } = render(<EscalaRiesgo probabilidad={0.86} />);
        expect(container.textContent).not.toContain("%");
    });

    it("solo la banda de la aguja lleva color pleno", () => {
        const { container } = render(<EscalaRiesgo probabilidad={0.86} />);
        const bandas = Array.from(container.querySelectorAll(".escala-banda"));
        const opacidades = bandas.map((b) => (b as HTMLElement).style.opacity);
        expect(opacidades).toEqual(["0.18", "0.18", "0.18", "1"]);
    });

    it("coloca la aguja donde cae la probabilidad", () => {
        const { container } = render(<EscalaRiesgo probabilidad={0.86} />);
        const aguja = container.querySelector(".escala-aguja") as HTMLElement;
        expect(aguja.style.left).toBe("86%");
    });
});
