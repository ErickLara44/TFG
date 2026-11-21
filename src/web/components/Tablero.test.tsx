import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { consultarIgnicion, fechaDeHoy, type Ignicion, type Respuesta } from "@/lib/api";
import Tablero from "./Tablero";

// La API, sustituida: lo que se comprueba es qué pregunta el tablero y qué hace
// con la respuesta. Lo demás de `lib/api` (fechas, tipos) es el de verdad.
vi.mock("@/lib/api", async (original) => ({
    ...(await original<typeof import("@/lib/api")>()),
    consultarIgnicion: vi.fn(),
}));

// El mapa, reducido a sus dos salidas: un click en el mapa y uno en un incendio.
vi.mock("@/components/MapaContainer", () => ({
    default: ({
        onPunto,
        onIncendio,
    }: {
        onPunto: (lat: number, lon: number) => void;
        onIncendio: (incendio: { inicio: string; lat: number; lon: number }) => void;
    }) => (
        <div>
            <button onClick={() => onPunto(40.1, -5.2)}>pinchar el mapa</button>
            <button onClick={() => onIncendio({ inicio: "2023-07-15", lat: 41.5, lon: -6.5 })}>
                pinchar un incendio
            </button>
        </div>
    ),
}));

afterEach(cleanup);
beforeEach(() => vi.mocked(consultarIgnicion).mockReset());

function respuesta(probabilidad: number): Respuesta<Ignicion> {
    return {
        ok: true,
        datos: {
            probabilidad,
            nivel: "moderado",
            cortes: { moderado: 0.3247738182544708, alto: 0.9238260984420776, extremo: 0.9894728064537048 },
            fecha_objetivo: "2024-08-15",
            ultimo_dia_ventana: "2024-08-14",
            ruta: "cubo",
            celda: { fil: 456, col: 361, bordes: [] },
            variables: [],
        },
    };
}

describe("Tablero", () => {
    it("un click en el mapa consulta ese punto para la fecha elegida, una sola vez", async () => {
        vi.mocked(consultarIgnicion).mockResolvedValue(respuesta(0.67));
        const { container } = render(<Tablero />);
        fireEvent.click(screen.getByRole("button", { name: "pinchar el mapa" }));
        expect(container.textContent).toContain("Consultando el modelo…");
        await waitFor(() => expect(container.querySelector(".lectura-cifra")?.textContent).toBe("0,670"));
        expect(vi.mocked(consultarIgnicion).mock.calls).toEqual([[40.1, -5.2, fechaDeHoy()]]);
        expect((screen.getByLabelText("Latitud") as HTMLInputElement).value).toBe("40,1000");
    });

    it("un click en un incendio consulta su celda en su fecha de inicio, y la fecha cambia", async () => {
        vi.mocked(consultarIgnicion).mockResolvedValue(respuesta(0.887));
        render(<Tablero />);
        fireEvent.click(screen.getByRole("button", { name: "pinchar un incendio" }));
        await waitFor(() => expect(vi.mocked(consultarIgnicion).mock.calls).toEqual([[41.5, -6.5, "2023-07-15"]]));
        expect((screen.getByLabelText("Fecha") as HTMLInputElement).value).toBe("2023-07-15");
    });

    it("cambiar la fecha con un punto ya elegido vuelve a consultar ese punto", async () => {
        vi.mocked(consultarIgnicion).mockResolvedValue(respuesta(0.67));
        const { container } = render(<Tablero />);
        fireEvent.click(screen.getByRole("button", { name: "pinchar el mapa" }));
        await waitFor(() => expect(container.querySelector(".lectura-cifra")).not.toBeNull());
        fireEvent.change(screen.getByLabelText("Fecha"), { target: { value: "2024-08-01" } });
        await waitFor(() => expect(vi.mocked(consultarIgnicion).mock.calls.length).toBe(2));
        expect(vi.mocked(consultarIgnicion).mock.calls[1]).toEqual([40.1, -5.2, "2024-08-01"]);
    });

    it("una respuesta que llega tarde no pisa a la de la consulta más reciente", async () => {
        let soltarPrimera: (r: Respuesta<Ignicion>) => void = () => {};
        vi.mocked(consultarIgnicion)
            .mockImplementationOnce(() => new Promise((resolver) => { soltarPrimera = resolver; }))
            .mockResolvedValueOnce(respuesta(0.111));
        const { container } = render(<Tablero />);
        fireEvent.click(screen.getByRole("button", { name: "pinchar el mapa" }));
        fireEvent.click(screen.getByRole("button", { name: "pinchar un incendio" }));
        await waitFor(() => expect(container.querySelector(".lectura-cifra")?.textContent).toBe("0,111"));
        soltarPrimera(respuesta(0.999));
        await new Promise((r) => setTimeout(r, 20));
        expect(container.querySelector(".lectura-cifra")?.textContent).toBe("0,111");
    });

    it("un aviso de la API se enseña como aviso, sin ninguna cifra", async () => {
        vi.mocked(consultarIgnicion).mockResolvedValue({ ok: false, aviso: "El servicio meteorológico no responde." });
        const { container } = render(<Tablero />);
        fireEvent.click(screen.getByRole("button", { name: "pinchar el mapa" }));
        expect((await screen.findByRole("alert")).textContent).toBe("El servicio meteorológico no responde.");
        expect(container.querySelector(".lectura-cifra")).toBeNull();
    });
});
