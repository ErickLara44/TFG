import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { consultarFocos, type Alrededor } from "@/lib/api";
import { cargarIncendios } from "@/lib/incendios";
import { centroDeIndice } from "@/lib/laea";
import { cuadradoDePrueba } from "./cuadradoDePrueba";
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

function montar(
    punto: { lat: number; lon: number } | null = PUNTO,
    extra: { alrededor?: Alrededor | null; calculandoAlrededor?: boolean; onPunto?: () => void } = {},
) {
    return render(
        <MapaContainer
            punto={punto}
            onPunto={extra.onPunto ?? vi.fn()}
            onIncendio={vi.fn()}
            alrededor={extra.alrededor ?? null}
            calculandoAlrededor={extra.calculandoAlrededor ?? false}
        />,
    );
}

const cuadrado = () => cuadradoDePrueba();

describe("MapaContainer", () => {
    // Leaflet pinta el trazo como atributo SVG, donde `var(--tinta)` no se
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
        // La formula que piden las condiciones del servicio (CC BY 4.0 scne.es),
        // y sin el prefijo de Leaflet, que trae un enlace azul y una bandera: el
        // unico color de la pagina que no seria nivel de riesgo.
        expect(container.querySelector(".leaflet-control-attribution")?.textContent).toBe(
            "© Instituto Geográfico Nacional, CC BY 4.0 scne.es",
        );
    });

    // En jsdom el mapa mide 0 x 0 y Leaflet no pide teselas. Se le da tamaño
    // para que las pida de verdad; lo que falla o carga son sus <img>.
    function conTamanyo<T>(prueba: () => T): T {
        const ancho = vi.spyOn(Element.prototype, "clientWidth", "get").mockReturnValue(800);
        const alto = vi.spyOn(Element.prototype, "clientHeight", "get").mockReturnValue(600);
        try {
            return prueba();
        } finally {
            ancho.mockRestore();
            alto.mockRestore();
        }
    }
    const SIN_BASE = "El mapa de base del IGN no responde. Se puede consultar escribiendo las coordenadas.";

    it("si el mapa de base no responde, lo dice y explica cómo seguir", () => {
        conTamanyo(() => {
            const { container } = montar(null);
            const teselas = Array.from(container.querySelectorAll("img.leaflet-tile"));
            expect(teselas.length).toBeGreaterThan(0);
            expect(screen.queryByText(SIN_BASE)).toBeNull();
            teselas.forEach((tesela) => fireEvent.error(tesela));
            expect(screen.getByText(SIN_BASE).closest("button")).toBeNull();
        });
    });

    it("una tesela suelta que falla no es que el mapa no responda", () => {
        conTamanyo(() => {
            const { container } = montar(null);
            const teselas = Array.from(container.querySelectorAll("img.leaflet-tile"));
            fireEvent.load(teselas[0]);
            teselas.slice(1).forEach((tesela) => fireEvent.error(tesela));
            expect(screen.queryByText(SIN_BASE)).toBeNull();
        });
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
            "Incendios de 2023 y 2024",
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

    it("la ventana de las anomalías es la que dice la respuesta, no un 24 escrito a mano", async () => {
        vi.mocked(consultarFocos).mockResolvedValue({
            ok: true, datos: { ...FOCOS, ventana_horas: 48, focos: [] },
        });
        montar(null);
        fireEvent.click(screen.getByRole("button", { name: "Anomalías térmicas, 24 h" }));
        const boton = await screen.findByRole("button", {
            name: "Anomalías térmicas, 48 h: 0 detecciones (VIIRS NOAA20)",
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

    // Sobre el mapa claro, una detección de confianza nominal (la mayoría en
    // VIIRS) al 38 % de tinta era un punto gris que no se veía.
    it("una anomalía de confianza nominal se dibuja con relleno suficiente", async () => {
        const foco = { lat: 40.2, lon: -5.1, frp: 12.4, confianza: "n", fecha: "2026-11-20" };
        vi.mocked(consultarFocos).mockResolvedValue({ ok: true, datos: { ...FOCOS, focos: [foco] } });
        const { container } = montar(null);
        fireEvent.click(screen.getByRole("button", { name: "Anomalías térmicas, 24 h" }));
        await waitFor(() => expect(container.querySelector("path.foco")).not.toBeNull());
        expect(Number(container.querySelector("path.foco")?.getAttribute("fill-opacity"))).toBeGreaterThanOrEqual(0.6);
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
        fireEvent.click(screen.getByRole("button", { name: "Incendios de 2023 y 2024" }));
        await waitFor(() => expect(container.querySelector("path.incendio")).not.toBeNull());
    });

    // Lo mismo que con las anomalías: un fallo no es una capa encendida y vacía.
    it("si la capa de incendios falla, el conmutador queda apagado y el aviso aparte", async () => {
        vi.mocked(cargarIncendios).mockResolvedValue({ ok: false, aviso: "No está el fichero de incendios registrados." });
        montar(null);
        fireEvent.click(screen.getByRole("button", { name: "Incendios de 2023 y 2024" }));
        const aviso = await screen.findByText("No está el fichero de incendios registrados.");
        expect(aviso.closest("button")).toBeNull();
        const boton = screen.getByRole("button", { name: "Incendios de 2023 y 2024" });
        expect(boton.getAttribute("aria-pressed")).toBe("false");
    });

    describe("el cuadrado de alrededor", () => {
        it("una celda pintada por cada celda con valor, con la clase de su nivel, y el borde", () => {
            const { container } = montar(PUNTO, { alrededor: cuadrado() });
            expect(container.querySelectorAll("path.alrededor-celda")).toHaveLength(118);
            // 118 = 29 vueltas y media a los cuatro niveles: 30, 30, 29, 29.
            expect(container.querySelectorAll("path.alrededor-bajo")).toHaveLength(30);
            expect(container.querySelectorAll("path.alrededor-moderado")).toHaveLength(30);
            expect(container.querySelectorAll("path.alrededor-alto")).toHaveLength(29);
            expect(container.querySelectorAll("path.alrededor-extremo")).toHaveLength(29);
            expect(container.querySelectorAll("path.alrededor-borde")).toHaveLength(1);
        });

        // El color dice el nivel y nada más (Erick, 21-12-2026). Con la
        // intensidad según la probabilidad dentro del nivel, una celda «alta»
        // al principio de su banda salía más pálida que una «moderada» al
        // final de la suya: el mapa se leía al revés.
        it("todas las celdas llevan la misma opacidad: el color dice el nivel y nada más", () => {
            const { container } = montar(PUNTO, { alrededor: cuadrado() });
            const opacidades = new Set(
                Array.from(container.querySelectorAll("path.alrededor-celda")).map((t) =>
                    t.getAttribute("fill-opacity"),
                ),
            );
            expect(opacidades).toEqual(new Set(["0.58"]));
        });

        it("mientras se calcula se dice, y no se pinta nada", () => {
            const { container } = montar(PUNTO, { calculandoAlrededor: true });
            expect(screen.getByText("Calculando el alrededor…").getAttribute("role")).toBe("status");
            expect(container.querySelector("path.alrededor-celda")).toBeNull();
        });

        it("pinchar una celda del cuadrado consulta el centro de esa celda, una sola vez", () => {
            const onPunto = vi.fn();
            const { container } = montar(PUNTO, { alrededor: cuadrado(), onPunto });
            // La primera pintada es la 0: (451, 356).
            fireEvent.click(container.querySelector("path.alrededor-celda") as Element);
            const [lat, lon] = centroDeIndice(451, 356);
            expect(onPunto).toHaveBeenCalledTimes(1);
            expect(onPunto).toHaveBeenCalledWith(lat, lon);
        });

        // Todas las capas vectoriales comparten el SVG del overlayPane y se
        // apilan por orden de llegada: el cuadrado, que llega el último,
        // tapaba la celda consultada, los incendios y las anomalías. Va en su
        // propio panel, con z-index 390, por debajo del overlayPane (400 en
        // leaflet.css, que jsdom no carga).
        const panelDe = (trazo: Element | null) => trazo?.closest(".leaflet-pane") as HTMLElement | null;

        it("el cuadrado va en su propio panel, por debajo del de las capas", () => {
            const { container } = montar(PUNTO, { alrededor: cuadrado() });
            const panel = panelDe(container.querySelector("path.alrededor-celda"));
            expect(panel?.classList.contains("leaflet-alrededor-pane")).toBe(true);
            expect(panel?.style.zIndex).toBe("390");
            expect(panelDe(container.querySelector("path.alrededor-borde"))).toBe(panel);
            expect(container.querySelectorAll(".leaflet-alrededor-pane path.alrededor-celda")).toHaveLength(118);
        });

        it("la celda consultada y su marca quedan encima, también cuando el cuadrado llega después", () => {
            const { container, rerender } = montar(PUNTO, { calculandoAlrededor: true });
            rerender(
                <MapaContainer
                    punto={PUNTO}
                    onPunto={vi.fn()}
                    onIncendio={vi.fn()}
                    alrededor={cuadrado()}
                    calculandoAlrededor={false}
                />,
            );
            expect(container.querySelectorAll("path.alrededor-celda")).toHaveLength(118);
            for (const clase of ["celda-trazo", "marca-celda", "marca-celda-halo"]) {
                const panel = panelDe(container.querySelector(`path.${clase}`));
                expect(panel?.classList.contains("leaflet-overlay-pane")).toBe(true);
            }
        });

        it("los incendios registrados quedan encima del cuadrado y se siguen pinchando", async () => {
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
            const { container } = montar(PUNTO, { alrededor: cuadrado() });
            fireEvent.click(screen.getByRole("button", { name: "Incendios de 2023 y 2024" }));
            await waitFor(() => expect(container.querySelector("path.incendio")).not.toBeNull());
            const panel = panelDe(container.querySelector("path.incendio"));
            expect(panel?.classList.contains("leaflet-overlay-pane")).toBe(true);
        });

        it("un cuadrado nuevo que llega sin pasar por vacío pinta los niveles nuevos", () => {
            // Leaflet pone la clase de un trazo solo al crearlo: si la capa
            // reutilizara los polígonos, una celda que pasa de «bajo» a
            // «extremo» seguiría en verde.
            const { container, rerender } = montar(PUNTO, { alrededor: cuadrado() });
            const otro = cuadrado();
            otro.fecha_objetivo = "2024-08-16";
            otro.celdas[0] = { ...otro.celdas[0], probabilidad: 0.995, nivel: "extremo" };
            rerender(
                <MapaContainer
                    punto={PUNTO}
                    onPunto={vi.fn()}
                    onIncendio={vi.fn()}
                    alrededor={otro}
                    calculandoAlrededor={false}
                />,
            );
            const primera = container.querySelector("path.alrededor-celda");
            expect(primera?.classList.contains("alrededor-extremo")).toBe(true);
            expect(primera?.classList.contains("alrededor-bajo")).toBe(false);
        });

        it("con el cuadrado hay leyenda, con los cortes de la respuesta", () => {
            const { container } = montar(PUNTO, { alrededor: cuadrado() });
            const leyenda = container.querySelector(".leyenda-alrededor");
            expect(leyenda).not.toBeNull();
            const filas = Array.from(leyenda?.querySelectorAll("li") ?? []).map((li) => li.textContent);
            expect(filas).toEqual([
                "Bajo, hasta 0,325",
                "Moderado, desde 0,325",
                "Alto, desde 0,924",
                "Extremo, desde 0,989",
            ]);
        });

        it("sin cuadrado no hay leyenda", () => {
            const { container } = montar(PUNTO);
            expect(container.querySelector(".leyenda-alrededor")).toBeNull();
        });
    });
});
