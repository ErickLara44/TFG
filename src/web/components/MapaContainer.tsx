"use client";

import { useEffect, useState } from "react";
import {
    CircleMarker,
    MapContainer,
    Polygon,
    TileLayer,
    useMap,
    useMapEvent,
} from "react-leaflet";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { consultarFocos, type Foco } from "@/lib/api";
import { bordesCelda, centroCelda, pasoParaZoom } from "@/lib/laea";
import { numero } from "@/lib/formato";
import { cargarIncendios, type Incendio, type Incendios } from "@/lib/incendios";
import FocosActivos from "./FocosActivos";
import IncendiosRegistrados from "./IncendiosRegistrados";
import MallaLAEA from "./MallaLAEA";

/**
 * Teselas Esri World Dark Gray Canvas.
 *
 * Ojo al orden `{z}/{y}/{x}`: es el de ArcGIS REST (nivel/fila/columna) y no
 * el `{z}/{x}/{y}` de OSM. Con el orden cambiado las teselas cargan igual,
 * pero el mapa sale reflejado en la diagonal y cuesta darse cuenta.
 *
 * CARTO Dark Matter queda descartado: devuelve HTTP 200 y estampa
 * "API KEY REQUIRED" en diagonal sobre cada tesela.
 */
const TESELAS =
    "https://services.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}";
const ROTULOS =
    "https://services.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}";
const ATRIBUCION =
    "Esri, HERE, Garmin, &copy; OpenStreetMap contributors, and the GIS user community";

/**
 * La marca de la celda consultada.
 *
 * Con el zoom inicial (6) un kilómetro es medio píxel y la celda se queda en
 * un punto de 1-2 px: no se ve dónde se ha consultado. Mientras la celda sea
 * pequeña en pantalla se dibuja además un anillo de radio fijo en píxeles,
 * centrado en la CELDA y no en el click, para que marca y polígono coincidan
 * al acercar. Desde z12 la celda ya se ve por sí misma y la marca sobra.
 */
const RADIO_MARCA_PX = 6;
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

export default function MapaContainer({ punto, onPunto, onIncendio }: MapaProps) {
    // La celda se dibuja con lib/laea, sin esperar a la API: aparece al
    // pinchar y es, por construccion, la casilla que evalua el modelo.
    const celda = punto ? bordesCelda(punto.lat, punto.lon) : null;
    const centro = punto ? centroCelda(punto.lat, punto.lon) : null;
    const [zoom, setZoom] = useState(6);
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
                setRotuloFocos(
                    `${r.datos.rotulo} · ${r.datos.sensor} · ${numero(n, 0)} ` +
                        (n === 1 ? "detección" : "detecciones"),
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
            if (r.ok) setIncendios(r.datos);
            else setAvisoIncendios(r.aviso);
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
                zoomControl={false}
                style={{ height: "100%", width: "100%" }}
            >
                <TileLayer url={TESELAS} attribution={ATRIBUCION} maxNativeZoom={16} />
                <TileLayer url={ROTULOS} maxNativeZoom={16} />

                <Clicks onPunto={onPunto} />
                <Encuadre punto={punto} />
                <Zoom onZoom={setZoom} />
                <MallaLAEA visible={malla} />
                {verFocos && <FocosActivos focos={focos} />}
                {verIncendios && incendios && (
                    <IncendiosRegistrados incendios={incendios} onIncendio={onIncendio} />
                )}

                {/* `className` va como propiedad directa y no dentro de
                    `pathOptions`: react-leaflet aplica `pathOptions` con
                    `setStyle`, que no toca clases, y Leaflet solo pone la
                    clase al crear el trazo. */}
                {celda && (
                    <Polygon
                        positions={celda}
                        className="celda-trazo"
                        pathOptions={{ weight: 1.5, fill: false }}
                    />
                )}
                {centro && zoom < ZOOM_SIN_MARCA && (
                    <CircleMarker
                        center={centro}
                        radius={RADIO_MARCA_PX}
                        className="marca-celda"
                        interactive={false}
                        pathOptions={{ weight: 1.5, fill: false }}
                    />
                )}
            </MapContainer>

            <div className="margen-mapa">
                <span className="rotulo">proyección EPSG:3035 · LAEA</span>
                <button
                    className="conmutador"
                    aria-pressed={malla}
                    onClick={() => setMalla((v) => !v)}
                >
                    {paso === null
                        ? "rejilla — acerca para verla"
                        : `rejilla ${numero(paso / 1000, 0)} km`}
                </button>
                <button
                    className="conmutador"
                    aria-pressed={verFocos}
                    onClick={() => {
                        setAvisoFocos(null);
                        setVerFocos((v) => !v);
                    }}
                >
                    {verFocos && rotuloFocos ? rotuloFocos : "anomalías térmicas 24 h"}
                </button>
                {avisoFocos && (
                    <span className="rotulo" role="status">
                        {avisoFocos}
                    </span>
                )}
                <button
                    className="conmutador"
                    aria-pressed={verIncendios}
                    onClick={() => setVerIncendios((v) => !v)}
                >
                    {verIncendios && avisoIncendios
                        ? avisoIncendios
                        : "incendios registrados 2023-2024"}
                </button>
            </div>
        </div>
    );
}
