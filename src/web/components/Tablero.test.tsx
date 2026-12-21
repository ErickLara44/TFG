import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
    consultarAlrededor,
    consultarIgnicion,
    fechaDeHoy,
    type Alrededor,
    type Ignicion,
    type Respuesta,
} from "@/lib/api";
import { cuadradoDePrueba } from "./cuadradoDePrueba";
import Tablero from "./Tablero";

// La API, sustituida: lo que se comprueba es qué pregunta el tablero y qué hace
// con la respuesta. Lo demás de `lib/api` (fechas, tipos) es el de verdad.
vi.mock("@/lib/api", async (original) => ({
    ...(await original<typeof import("@/lib/api")>()),
    consultarIgnicion: vi.fn(),
    consultarAlrededor: vi.fn(),
}));

// El mapa, reducido a sus dos salidas (un click en el mapa y uno en un
// incendio) y a lo que recibe del cuadrado: qué centro pinta y si espera.
vi.mock("@/components/MapaContainer", () => ({
    default: ({
        onPunto,
        onIncendio,
        alrededor,
        calculandoAlrededor,
    }: {
        onPunto: (lat: number, lon: number) => void;
        onIncendio: (incendio: { inicio: string; lat: number; lon: number }) => void;
        alrededor: Alrededor | null;
        calculandoAlrededor: boolean;
    }) => (
        <div>
            <button onClick={() => onPunto(40.1, -5.2)}>pinchar el mapa</button>
            <button onClick={() => onIncendio({ inicio: "2023-07-15", lat: 41.5, lon: -6.5 })}>
                pinchar un incendio
            </button>
            <span data-testid="cuadrado-del-mapa">
                {alrededor ? `centro ${alrededor.centro.fil}` : "ninguno"}
            </span>
            <span data-testid="mapa-calculando">{calculandoAlrededor ? "sí" : "no"}</span>
        </div>
    ),
}));

afterEach(cleanup);
beforeEach(() => {
    vi.mocked(consultarIgnicion).mockReset();
    vi.mocked(consultarAlrededor).mockReset();
    // Por defecto el cuadrado no llega nunca: los tests de la celda no lo miran.
    vi.mocked(consultarAlrededor).mockImplementation(() => new Promise(() => {}));
});

/** Una promesa que el test suelta cuando quiere. */
function pendiente<T>() {
    let soltar: (valor: T) => void = () => {};
    const promesa = new Promise<T>((resolver) => {
        soltar = resolver;
    });
    return { promesa, soltar: (valor: T) => soltar(valor) };
}

/** Un cuadrado bueno con su centro en la fila `fil`. */
function cuadrado(fil: number): Respuesta<Alrededor> {
    const datos = cuadradoDePrueba();
    return { ok: true, datos: { ...datos, centro: { ...datos.centro, fil } } };
}

const cuadradoDelMapa = () => screen.getByTestId("cuadrado-del-mapa").textContent;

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

    describe("el cuadrado de alrededor", () => {
        it("un clic pide la celda y el cuadrado a la vez, antes de que responda ninguna", () => {
            vi.mocked(consultarIgnicion).mockImplementation(() => new Promise(() => {}));
            render(<Tablero />);
            fireEvent.click(screen.getByRole("button", { name: "pinchar el mapa" }));
            expect(vi.mocked(consultarIgnicion).mock.calls).toEqual([[40.1, -5.2, fechaDeHoy()]]);
            expect(vi.mocked(consultarAlrededor).mock.calls).toEqual([
                [40.1, -5.2, fechaDeHoy(), expect.stringMatching(/^[0-9a-f]{16}$/)],
            ]);
        });

        it("cada pestaña pide con su identificador, el mismo en todas sus consultas", () => {
            vi.mocked(consultarIgnicion).mockImplementation(() => new Promise(() => {}));
            const primera = render(<Tablero />);
            fireEvent.click(screen.getByRole("button", { name: "pinchar el mapa" }));
            fireEvent.click(screen.getByRole("button", { name: "pinchar un incendio" }));
            primera.unmount();
            render(<Tablero />);
            fireEvent.click(screen.getByRole("button", { name: "pinchar el mapa" }));
            const [a, b, otra] = vi.mocked(consultarAlrededor).mock.calls.map((llamada) => llamada[3]);
            expect(a).toBe(b);
            expect(otra).not.toBe(a);
        });

        it("con la celda resuelta y el cuadrado pendiente, la cifra y «Calculando el alrededor…»", async () => {
            vi.mocked(consultarIgnicion).mockResolvedValue(respuesta(0.67));
            const { container } = render(<Tablero />);
            fireEvent.click(screen.getByRole("button", { name: "pinchar el mapa" }));
            await waitFor(() => expect(container.querySelector(".lectura-cifra")?.textContent).toBe("0,670"));
            expect(container.querySelector(".collar")?.textContent).toContain("Calculando el alrededor…");
            expect(screen.getByTestId("mapa-calculando").textContent).toBe("sí");
            expect(cuadradoDelMapa()).toBe("ninguno");
        });

        it("cuando llega, el mapa lo pinta y el panel lo resume", async () => {
            vi.mocked(consultarIgnicion).mockResolvedValue(respuesta(0.67));
            vi.mocked(consultarAlrededor).mockResolvedValue(cuadrado(456));
            const { container } = render(<Tablero />);
            fireEvent.click(screen.getByRole("button", { name: "pinchar el mapa" }));
            await waitFor(() => expect(cuadradoDelMapa()).toBe("centro 456"));
            expect(container.querySelector(".resumen-titulo")?.textContent).toBe(
                "Alrededor: 118 celdas de 1\u00a0km (11\u00a0×\u00a011\u00a0km)",
            );
            expect(screen.getByTestId("mapa-calculando").textContent).toBe("no");
        });

        it("el cuadrado de un clic anterior que llega el último no se pinta", async () => {
            const primero = pendiente<Respuesta<Alrededor>>();
            vi.mocked(consultarIgnicion).mockResolvedValue(respuesta(0.67));
            vi.mocked(consultarAlrededor)
                .mockImplementationOnce(() => primero.promesa)
                .mockResolvedValueOnce(cuadrado(222));
            render(<Tablero />);
            fireEvent.click(screen.getByRole("button", { name: "pinchar el mapa" }));
            fireEvent.click(screen.getByRole("button", { name: "pinchar un incendio" }));
            await waitFor(() => expect(cuadradoDelMapa()).toBe("centro 222"));
            primero.soltar(cuadrado(111));
            await new Promise((r) => setTimeout(r, 20));
            expect(cuadradoDelMapa()).toBe("centro 222");
        });

        it("el cuadrado viejo tampoco se pinta si su celda ya había llegado", async () => {
            // Lo normal: la celda llega en un segundo y el cuadrado tarda más;
            // entretanto se pincha en otro sitio.
            const primero = pendiente<Respuesta<Alrededor>>();
            vi.mocked(consultarIgnicion).mockResolvedValue(respuesta(0.67));
            vi.mocked(consultarAlrededor)
                .mockImplementationOnce(() => primero.promesa)
                .mockImplementationOnce(() => new Promise(() => {}));
            const { container } = render(<Tablero />);
            fireEvent.click(screen.getByRole("button", { name: "pinchar el mapa" }));
            await waitFor(() => expect(container.querySelector(".lectura-cifra")?.textContent).toBe("0,670"));
            fireEvent.click(screen.getByRole("button", { name: "pinchar un incendio" }));
            await waitFor(() => expect(vi.mocked(consultarIgnicion).mock.calls.length).toBe(2));
            primero.soltar(cuadrado(111));
            await new Promise((r) => setTimeout(r, 20));
            expect(cuadradoDelMapa()).toBe("ninguno");
        });

        it("si la celda da aviso, no se pinta ningún cuadrado aunque llegue bien", async () => {
            vi.mocked(consultarIgnicion).mockResolvedValue({ ok: false, aviso: "Esa celda está fuera de España." });
            vi.mocked(consultarAlrededor).mockResolvedValue(cuadrado(456));
            const { container } = render(<Tablero />);
            fireEvent.click(screen.getByRole("button", { name: "pinchar el mapa" }));
            await screen.findByRole("alert");
            await new Promise((r) => setTimeout(r, 20));
            expect(cuadradoDelMapa()).toBe("ninguno");
            expect(screen.getByTestId("mapa-calculando").textContent).toBe("no");
            expect(container.textContent).not.toContain("Calculando el alrededor…");
        });

        it("si el cuadrado da aviso, la cifra de la celda sigue y el aviso sale en su sección", async () => {
            vi.mocked(consultarIgnicion).mockResolvedValue(respuesta(0.67));
            vi.mocked(consultarAlrededor).mockResolvedValue({
                ok: false, aviso: "La lectura del datacubo ha fallado.",
            });
            const { container } = render(<Tablero />);
            fireEvent.click(screen.getByRole("button", { name: "pinchar el mapa" }));
            expect((await screen.findByRole("alert")).textContent).toBe("La lectura del datacubo ha fallado.");
            expect(container.querySelector(".lectura-cifra")?.textContent).toBe("0,670");
            expect(cuadradoDelMapa()).toBe("ninguno");
            expect(screen.getByTestId("mapa-calculando").textContent).toBe("no");
        });

        it("cambiar la fecha con un punto elegido pide también un cuadrado nuevo, y borra el viejo", async () => {
            vi.mocked(consultarIgnicion).mockResolvedValue(respuesta(0.67));
            vi.mocked(consultarAlrededor)
                .mockResolvedValueOnce(cuadrado(456))
                .mockImplementationOnce(() => new Promise(() => {}));
            render(<Tablero />);
            fireEvent.click(screen.getByRole("button", { name: "pinchar el mapa" }));
            await waitFor(() => expect(cuadradoDelMapa()).toBe("centro 456"));
            fireEvent.change(screen.getByLabelText("Fecha"), { target: { value: "2024-08-01" } });
            expect(vi.mocked(consultarAlrededor).mock.calls[1].slice(0, 3)).toEqual([40.1, -5.2, "2024-08-01"]);
            await waitFor(() => expect(cuadradoDelMapa()).toBe("ninguno"));
        });
    });
});
