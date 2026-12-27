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
    it("con 0,67 y los cortes del checkpoint sale «Moderado»", () => {
        // La consulta real del 16-11-2026. Con 0,25 / 0,50 / 0,75 escritos en
        // el frontend esto habria salido «alto» mientras la API decia moderado.
        const { container } = escala();
        expect(screen.getByText("0,670")).not.toBeNull();
        expect(container.querySelector(".lectura-nivel")?.textContent).toBe("Moderado");
        expect(container.querySelector(".escalon-activo")?.textContent).toContain("Moderado");
    });

    it("los cuatro niveles se leen siempre, cada uno con su umbral", () => {
        // Antes eran bandas a escala y solo cabian dos rotulos («bajo» y «mod»).
        const { container } = escala();
        const escalones = Array.from(container.querySelectorAll(".escalon")).map((e) => e.textContent);
        expect(escalones).toEqual([
            "Bajohasta 0,325",
            "Moderadodesde 0,325",
            "Altodesde 0,924",
            "Extremodesde 0,989",
        ]);
    });

    it("solo un escalon esta activo, y es el del nivel que dice la API", () => {
        // 0,9238 esta en el borde de «alto»; el nivel no se recalcula aqui.
        const { container } = escala(0.9238, "alto");
        const activos = container.querySelectorAll(".escalon-activo");
        expect(activos.length).toBe(1);
        expect(activos[0].textContent).toContain("Alto");
        expect(activos[0].getAttribute("aria-current")).toBe("true");
        expect(container.querySelector(".lectura-nivel")?.textContent).toBe("Alto");
    });

    it("con tres decimales, la cifra y los umbrales no se contradicen", () => {
        const alto = escala(0.987, "alto").container;
        expect(alto.querySelector(".lectura-cifra")?.textContent).toBe("0,987");
        expect(alto.querySelector(".escala")?.textContent).toContain("Extremodesde 0,989");
        cleanup();
        const moderado = escala(0.921, "moderado").container;
        expect(moderado.querySelector(".lectura-cifra")?.textContent).toBe("0,921");
        expect(moderado.querySelector(".escala")?.textContent).toContain("Altodesde 0,924");
    });

    it("dice para que dia es el nivel, con la fecha escrita entera", () => {
        const { container } = escala();
        expect(container.textContent).toContain("Nivel de riesgo de ignición");
        expect(container.textContent).toContain("jueves, 15 de agosto de 2024");
    });

    it("el color del nivel sale de su variable, no de un color escrito aqui", () => {
        const { container } = escala(0.99, "extremo");
        const nivel = container.querySelector(".lectura-nivel") as HTMLElement;
        expect(nivel.className).toContain("nivel-extremo");
        expect(container.querySelector(".escalon-activo")?.className).toContain("nivel-extremo");
    });

    it("el título es un encabezado y los niveles son una lista, también para Safari", () => {
        const { container } = escala();
        expect(screen.getByRole("heading", { name: "Nivel de riesgo de ignición" })).not.toBeNull();
        // `list-style: none` le quita la semántica de lista en Safari con VoiceOver.
        expect(container.querySelector(".escala")?.getAttribute("role")).toBe("list");
    });

    it("la cifra y el nivel se leen separados", () => {
        const { container } = escala();
        expect(container.querySelector(".lectura")?.textContent).toBe("0,670 Moderado");
    });

    it("dice que la cifra no es una probabilidad real", () => {
        const { container } = escala();
        expect(container.textContent).toContain("no es una probabilidad real");
    });

    it("nunca escribe un porcentaje: la cifra no es una probabilidad", () => {
        const { container } = escala();
        expect(container.textContent).not.toContain("%");
    });
});
