"use client";

import { useEffect, useState } from "react";
import {
    AttributionControl,
    CircleMarker,
    MapContainer,
    Pane,
    Polygon,
    TileLayer,
    useMap,
    useMapEvent,
} from "react-leaflet";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { consultarFocos, type Alrededor, type Foco } from "@/lib/api";
import { bordesCelda, centroCelda, pasoParaZoom } from "@/lib/laea";
import { numero } from "@/lib/formato";
import { escalones } from "@/lib/riesgo";
import { cargarIncendios, type Incendio, type Incendios } from "@/lib/incendios";
import CapaAlrededor from "./CapaAlrededor";
import FocosActivos from "./FocosActivos";
import IncendiosRegistrados from "./IncendiosRegistrados";
import MallaLAEA from "./MallaLAEA";

/**
 * El mapa de base es el del Instituto Geográfico Nacional: claro, con el
 * relieve y la toponimia de aquí. Sustituye a las teselas oscuras de Esri del
 * diseño del 21-09.
 */
const TESELAS =
    "https://www.ign.es/wmts/ign-base?layer=IGNBaseTodo&style=default&tilematrixset=GoogleMapsCompatible" +
    "&Service=WMTS&Request=GetTile&Version=1.0.0&Format=image/jpeg&TileMatrix={z}&TileCol={x}&TileRow={y}";
/** La fórmula que piden las condiciones de uso del servicio (CC BY 4.0 scne.es). */
const ATRIBUCION = "&copy; Instituto Geográfico Nacional, CC BY 4.0 scne.es";
const SIN_BASE =
    "El mapa de base del IGN no responde. Se puede consultar escribiendo las coordenadas.";

const ROTULO_FOCOS = "Anomalías térmicas, 24 h";
const ROTULO_INCENDIOS = "Incendios de 2023 y 2024";

/** `VIIRS_NOAA20_NRT` se escribe «VIIRS NOAA20»: el sufijo es del producto, no del sensor. */
function sensorLegible(sensor: string): string {
    return sensor.replace(/_NRT$/, "").replaceAll("_", " ");
}

/**
 * La marca de la celda consultada.
 *
 * Con el zoom inicial (6) un kilómetro es medio píxel y la celda se queda en
 * un punto de 1-2 px: no se ve dónde se ha consultado. Mientras la celda sea
 * pequeña en pantalla se dibuja además un anillo de radio fijo en píxeles,
 * centrado en la CELDA y no en el click, para que marca y polígono coincidan
 * al acercar. Desde z12 la celda ya se ve por sí misma y la marca sobra.
 */
const RADIO_MARCA_PX = 11;
const ZOOM_SIN_MARCA = 12;

const CENTRO: [number, number] = [40.0, -3.7];
const LIMITES: [[number, number], [number, number]] = [
    [35.0, -10.0],
    [44.0, 5.0],
];

interface MapaProps {
    punto: { lat: number; lon: number } | null;
    onPunto: (lat: number, lon: number) => void;
    /** Click sobre un incendio registrado: se consulta su celda y su fecha de inicio. */
    onIncendio: (incendio: Incendio) => void;
    /** Las 11 x 11 celdas alrededor de la consultada; llegan después que la celda. */
    alrededor: Alrededor | null;
    calculandoAlrededor: boolean;
}

function Clicks({ onPunto }: { onPunto: (lat: number, lon: number) => void }) {
    useMapEvent("click", (evento) => onPunto(evento.latlng.lat, evento.latlng.lng));
    return null;
}

/**
 * Encuadre.
 *
 * El mapa NO persigue al raton: si la celda ya se ve, no se mueve nada. El
 * `flyTo` incondicional que habia antes reencuadraba en cada click, de modo
 * que comparar dos celdas vecinas obligaba a reorientarse cada vez.
 */
function Encuadre({ punto }: { punto: MapaProps["punto"] }) {
    const mapa = useMap();
    useEffect(() => {
        if (!punto) return;
        const destino = L.latLng(punto.lat, punto.lon);
        if (!mapa.getBounds().pad(-0.15).contains(destino)) {
            mapa.panTo(destino, { animate: true, duration: 0.6 });
        }
    }, [mapa, punto]);
    return null;
}

function Zoom({ onZoom }: { onZoom: (zoom: number) => void }) {
    const mapa = useMapEvent("zoomend", () => onZoom(mapa.getZoom()));
    return null;
}

export default function MapaContainer({
    punto,
    onPunto,
    onIncendio,
    alrededor,
    calculandoAlrededor,
}: MapaProps) {
    // La celda se dibuja con lib/laea, sin esperar a la API: aparece al
    // pinchar y es, por construccion, la casilla que evalua el modelo.
    const celda = punto ? bordesCelda(punto.lat, punto.lon) : null;
    const centro = punto ? centroCelda(punto.lat, punto.lon) : null;
    const [zoom, setZoom] = useState(6);


    // El mapa de base es un servicio ajeno. Si ninguna tesela ha cargado y
    // alguna ha fallado, se dice: sin el aviso queda un rectángulo gris que
    // nadie sabe leer. Una tesela suelta que falla, con otras cargadas, no
    // cuenta. Dos booleanos y no dos contadores: no se vuelve a pintar el
    // mapa por cada tesela.
    const [hayTeselas, setHayTeselas] = useState(false);
    const [hayFallos, setHayFallos] = useState(false);
    const [malla, setMalla] = useState(true);
    const paso = pasoParaZoom(zoom);
    const [verFocos, setVerFocos] = useState(false);
    const [focos, setFocos] = useState<Foco[]>([]);
    const [rotuloFocos, setRotuloFocos] = useState<string | null>(null);
    const [avisoFocos, setAvisoFocos] = useState<string | null>(null);

    // Apagada por defecto: es contexto, y cada encendido cuesta una peticion.
    // El proxy cachea 15 minutos, asi que reencender no vuelve a salir a NASA.
    useEffect(() => {
        if (!verFocos) return;
        let vigente = true;
        void consultarFocos().then((r) => {
            if (!vigente) return;
            if (r.ok) {
                // El recuento va siempre, tambien con cero: si no, «no hay»
                // y «no ha cargado» se leen igual.
                const n = r.datos.focos.length;
                setFocos(r.datos.focos);
                // La ventana la dice la respuesta; el «24 h» del rótulo apagado
                // es solo lo que se pide por defecto.
                setRotuloFocos(
                    `Anomalías térmicas, ${numero(r.datos.ventana_horas, 0)} h: ${numero(n, 0)} ` +
                        `${n === 1 ? "detección" : "detecciones"} (${sensorLegible(r.datos.sensor)})`,
                );
            } else {
                // Un fallo no es una capa encendida y vacia: el conmutador se
                // apaga y el aviso se escribe aparte.
                setFocos([]);
                setRotuloFocos(null);
                setAvisoFocos(r.aviso);
                setVerFocos(false);
            }
        });
        return () => {
            vigente = false;
        };
    }, [verFocos]);

    const [verIncendios, setVerIncendios] = useState(false);
    const [incendios, setIncendios] = useState<Incendios | null>(null);
    const [avisoIncendios, setAvisoIncendios] = useState<string | null>(null);

    // Apagada por defecto. El fichero (0,4 MB) se pide la primera vez que se
    // enciende y se queda en memoria.
    useEffect(() => {
        if (!verIncendios || incendios) return;
        let vigente = true;
        void cargarIncendios().then((r) => {
            if (!vigente) return;
            if (r.ok) {
                setIncendios(r.datos);
            } else {
                // Igual que con las anomalias: un fallo apaga el conmutador y
                // el aviso se escribe aparte.
                setAvisoIncendios(r.aviso);
                setVerIncendios(false);
            }
        });
        return () => {
            vigente = false;
        };
    }, [verIncendios, incendios]);

    return (
        <div className="mapa">
            <MapContainer
                center={CENTRO}
                zoom={6}
                minZoom={5}
                maxZoom={16}
                maxBounds={LIMITES}
                maxBoundsViscosity={1}
                scrollWheelZoom
                zoomControl
                attributionControl={false}
                style={{ height: "100%", width: "100%" }}
            >
                {/* Sin el prefijo de Leaflet: trae un enlace azul y una
                    bandera, el único color que no sería nivel de riesgo. */}
                <AttributionControl prefix={false} />
                <TileLayer
                    url={TESELAS}
                    attribution={ATRIBUCION}
                    maxNativeZoom={16}
                    eventHandlers={{
                        tileload: () => setHayTeselas(true),
                        tileerror: () => setHayFallos(true),
                    }}
                />

                <Clicks onPunto={onPunto} />
                <Encuadre punto={punto} />
                <Zoom onZoom={setZoom} />
                <MallaLAEA visible={malla} />
                {verFocos && <FocosActivos focos={focos} />}
                {verIncendios && incendios && (
                    <IncendiosRegistrados incendios={incendios} onIncendio={onIncendio} />
                )}

                {/* El cuadrado va en su propio panel, por debajo del de las
                    capas (overlayPane, z-index 400): Leaflet apila los trazos
                    de un mismo panel por orden de llegada, y el cuadrado, que
                    llega el último, tapaba la celda consultada, los incendios
                    registrados y las anomalías. Así queda siempre debajo. */}
                <Pane name="alrededor" style={{ zIndex: 390 }}>
                    {/* Un cuadrado nuevo, una capa nueva: Leaflet pone la clase
                        del nivel solo al crear cada trazo, y reutilizar los
                        polígonos dejaría el color del cuadrado anterior. */}
                    {alrededor && (
                        <CapaAlrededor
                            key={`${alrededor.centro.fil}-${alrededor.centro.col}-${alrededor.fecha_objetivo}`}
                            alrededor={alrededor}
                            onPunto={onPunto}
                        />
                    )}
                </Pane>

                {/* `className` va como propiedad directa y no dentro de
                    `pathOptions`: react-leaflet aplica `pathOptions` con
                    `setStyle`, que no toca clases, y Leaflet solo pone la
                    clase al crear el trazo. */}
                {celda && (
                    <Polygon
                        positions={celda}
                        className="celda-trazo"
                        pathOptions={{ weight: 2, fill: false }}
                    />
                )}
                {centro && zoom < ZOOM_SIN_MARCA && (
                    <>
                        {/* El halo va primero para que quede debajo. */}
                        <CircleMarker
                            center={centro}
                            radius={RADIO_MARCA_PX}
                            className="marca-celda-halo"
                            interactive={false}
                            pathOptions={{ weight: 6, fill: false }}
                        />
                        <CircleMarker
                            center={centro}
                            radius={RADIO_MARCA_PX}
                            className="marca-celda"
                            interactive={false}
                            pathOptions={{ weight: 2.5, fill: false }}
                        />
                    </>
                )}
            </MapContainer>

            {alrededor && (
                <ul className="leyenda-alrededor" aria-label="Niveles del cuadrado">
                    {escalones(alrededor.cortes).map((e) => (
                        <li key={e.nombre} className={`nivel-${e.nombre}`}>
                            <span className="muestra-nivel" aria-hidden="true" />
                            {`${e.titulo}, ${e.umbral}`}
                        </li>
                    ))}
                </ul>
            )}

            <div className="margen-mapa">
                {calculandoAlrededor && (
                    <span className="calculando-alrededor" role="status">
                        Calculando el alrededor…
                    </span>
                )}
                {hayFallos && !hayTeselas && (
                    <span className="aviso-capa" role="status">
                        {SIN_BASE}
                    </span>
                )}
                <button
                    className="conmutador"
                    aria-pressed={malla}
                    onClick={() => setMalla((v) => !v)}
                >
                    {paso === null
                        ? "Rejilla (acerca el mapa para verla)"
                        : `Rejilla de ${numero(paso / 1000, 0)} km`}
                </button>
                <button
                    className="conmutador"
                    aria-pressed={verFocos}
                    onClick={() => {
                        setAvisoFocos(null);
                        setVerFocos((v) => !v);
                    }}
                >
                    {verFocos && rotuloFocos ? rotuloFocos : ROTULO_FOCOS}
                </button>
                {avisoFocos && (
                    <span className="aviso-capa" role="status">
                        {avisoFocos}
                    </span>
                )}
                <button
                    className="conmutador"
                    aria-pressed={verIncendios}
                    onClick={() => {
                        setAvisoIncendios(null);
                        setVerIncendios((v) => !v);
                    }}
                >
                    {ROTULO_INCENDIOS}
                </button>
                {avisoIncendios && (
                    <span className="aviso-capa" role="status">
                        {avisoIncendios}
                    </span>
                )}
            </div>
        </div>
    );
}
