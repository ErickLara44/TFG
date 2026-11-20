import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { consultarFocos } from "@/lib/api";
import { cargarIncendios } from "@/lib/incendios";
import MapaContainer from "./MapaContainer";

// Las dos capas que salen a la red, sustituidas: en jsdom no hay red y lo que
// se comprueba aquí es lo que el mapa dibuja, no lo que trae.
vi.mock("@/lib/api", () => ({
    consultarFocos: vi.fn(),
}));
vi.mock("@/lib/incendios", () => ({
    cargarIncendios: vi.fn(),
    rotuloIncendio: () => "",
}));

afterEach(cleanup);

const PUNTO = { lat: 40.2534, lon: -5.14 };

function montar(punto: { lat: number; lon: number } | null = PUNTO) {
    return render(<MapaContainer punto={punto} onPunto={vi.fn()} onIncendio={vi.fn()} />);
}

describe("MapaContainer", () => {
    // Leaflet pinta el trazo como atributo SVG, donde `var(--hueso)` no se
    // resuelve: el color llega solo por la clase. Sin ella la celda sale en el
    // azul por defecto de Leaflet (#3388ff).
    it("la celda consultada lleva su clase", () => {
        const { container } = montar();
        // El mapa monta y dibuja: el fallo, si lo hay, es de la clase.
        expect(container.querySelectorAll("svg path").length).toBeGreaterThan(0);
        expect(container.querySelector("path.celda-trazo")).not.toBeNull();
    });

    it("sin consulta no hay celda ni marca", () => {
        const { container } = montar(null);
        expect(container.querySelector("path.celda-trazo")).toBeNull();
        expect(container.querySelector("path.marca-celda")).toBeNull();
    });

    // Con el zoom inicial (6) un kilómetro es medio píxel: sin la marca no se
    // ve dónde se ha consultado.
    it("con el zoom inicial, la celda lleva una marca visible que no se come los clics", () => {
        const { container } = montar();
        const marca = container.querySelector("path.marca-celda");
        expect(marca).not.toBeNull();
        // `interactive={false}`: Leaflet no le pone la clase que captura el
        // ratón, y un click sobre la marca sigue siendo un click sobre el mapa.
        expect(marca?.classList.contains("leaflet-interactive")).toBe(false);
        // Un anillo, sin relleno.
        expect(marca?.getAttribute("fill")).toBe("none");
    });

    // Sobre un mapa con color, un anillo de tinta solo se pierde: lleva debajo
    // un halo blanco, que tampoco se come los clics.
    it("la marca lleva debajo un halo blanco", () => {
        const { container } = montar();
        const halo = container.querySelector("path.marca-celda-halo");
        const marca = container.querySelector("path.marca-celda");
        expect(halo).not.toBeNull();
        expect(halo?.classList.contains("leaflet-interactive")).toBe(false);
        expect(halo?.getAttribute("fill")).toBe("none");
        const trazos = Array.from(container.querySelectorAll("svg path"));
        expect(trazos.indexOf(halo as Element)).toBeLessThan(trazos.indexOf(marca as Element));
    });

    it("sin consulta tampoco hay halo", () => {
        const { container } = montar(null);
        expect(container.querySelector("path.marca-celda-halo")).toBeNull();
    });

    it("el mapa de base es el del IGN y lo dice", () => {
        const { container } = montar(null);
        expect(container.querySelector(".leaflet-control-attribution")?.textContent).toContain(
            "Instituto Geográfico Nacional",
        );
    });

    it("tiene mando de zoom", () => {
        const { container } = montar(null);
        expect(container.querySelector(".leaflet-control-zoom")).not.toBeNull();
    });

    it("los conmutadores se leen como frases, y la rejilla dice que hay que acercar", () => {
        montar(null);
        expect(screen.getAllByRole("button").filter((b) => b.classList.contains("conmutador")).map((b) => b.textContent)).toEqual([
            "Rejilla (acerca el mapa para verla)",
            "Anomalías térmicas, 24 h",
            "Incendios registrados, 2023 y 2024",
        ]);
        expect(screen.getByRole("button", { name: "Rejilla (acerca el mapa para verla)" }).getAttribute("aria-pressed")).toBe("true");
    });

    it("la proyección ya no se rotula sobre el mapa: lo explica el panel", () => {
        const { container } = montar(null);
        expect(container.querySelector(".margen-mapa")?.textContent).not.toContain("EPSG");
    });

    const FOCOS = {
        sensor: "VIIRS_NOAA20_NRT",
        ventana_horas: 24,
        rotulo: "anomalías térmicas 24 h",
    };

    // Con 0 focos el rótulo tiene que decirlo: si no, «no hay» y «no ha
    // cargado» se leen igual.
    it("la capa de anomalías dice cuántas hay, también cuando son cero", async () => {
        vi.mocked(consultarFocos).mockResolvedValue({ ok: true, datos: { ...FOCOS, focos: [] } });
        montar(null);
        fireEvent.click(screen.getByRole("button", { name: "Anomalías térmicas, 24 h" }));
        const boton = await screen.findByRole("button", {
            name: "Anomalías térmicas, 24 h: 0 detecciones (VIIRS NOAA20)",
        });
        expect(boton.getAttribute("aria-pressed")).toBe("true");
    });

    it("las anomalías se dibujan con su clase y el rótulo las cuenta", async () => {
        const foco = { lat: 40.2, lon: -5.1, frp: 12.4, confianza: "h", fecha: "2026-11-20" };
        vi.mocked(consultarFocos).mockResolvedValue({ ok: true, datos: { ...FOCOS, focos: [foco] } });
        const { container } = montar(null);
        fireEvent.click(screen.getByRole("button", { name: "Anomalías térmicas, 24 h" }));
        await screen.findByRole("button", {
            name: "Anomalías térmicas, 24 h: 1 detección (VIIRS NOAA20)",
        });
        expect(container.querySelector("path.foco")).not.toBeNull();
    });

    // Un fallo no puede leerse como capa encendida y vacía.
    it("si la capa de anomalías falla, el conmutador queda apagado y el aviso aparte", async () => {
        vi.mocked(consultarFocos).mockResolvedValue({ ok: false, aviso: "Falta FIRMS_MAP_KEY." });
        montar(null);
        fireEvent.click(screen.getByRole("button", { name: "Anomalías térmicas, 24 h" }));
        const aviso = await screen.findByText("Falta FIRMS_MAP_KEY.");
        expect(aviso.closest("button")).toBeNull();
        const boton = screen.getByRole("button", { name: "Anomalías térmicas, 24 h" });
        expect(boton.getAttribute("aria-pressed")).toBe("false");
    });

    it("los incendios registrados se dibujan con su clase", async () => {
        vi.mocked(cargarIncendios).mockResolvedValue({
            ok: true,
            datos: {
                type: "FeatureCollection",
                features: [
                    {
                        type: "Feature",
                        properties: {
                            id: 1, inicio: "2023-08-01", area_ha: 120, fil: 456, col: 361,
                            lat: 40.257, lon: -5.139,
                        },
                        geometry: {
                            type: "Polygon",
                            coordinates: [[[-5.15, 40.25], [-5.13, 40.25], [-5.13, 40.27], [-5.15, 40.25]]],
                        },
                    },
                ],
            },
        });
        const { container } = montar(null);
        fireEvent.click(screen.getByRole("button", { name: "Incendios registrados, 2023 y 2024" }));
        await waitFor(() => expect(container.querySelector("path.incendio")).not.toBeNull());
    });

    // Lo mismo que con las anomalías: un fallo no es una capa encendida y vacía.
    it("si la capa de incendios falla, el conmutador queda apagado y el aviso aparte", async () => {
        vi.mocked(cargarIncendios).mockResolvedValue({ ok: false, aviso: "No está el fichero de incendios registrados." });
        montar(null);
        fireEvent.click(screen.getByRole("button", { name: "Incendios registrados, 2023 y 2024" }));
        const aviso = await screen.findByText("No está el fichero de incendios registrados.");
        expect(aviso.closest("button")).toBeNull();
        const boton = screen.getByRole("button", { name: "Incendios registrados, 2023 y 2024" });
        expect(boton.getAttribute("aria-pressed")).toBe("false");
    });
});
