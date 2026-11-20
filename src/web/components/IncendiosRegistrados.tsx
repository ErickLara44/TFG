"use client";

import { useEffect, useRef } from "react";
import { useMap } from "react-leaflet";
import L from "leaflet";
import { rotuloIncendio, type Incendio, type Incendios } from "@/lib/incendios";

interface IncendiosProps {
    incendios: Incendios;
    onIncendio: (incendio: Incendio) => void;
}

/**
 * Los perímetros de EFFIS de 2023-2024, dibujados sin croma.
 *
 * Es lo observado, y lo observado no compite con lo predicho: trazo y relleno
 * de hueso, nunca rojos. El color de la interfaz es el de la escala de
 * peligro, que sale del modelo.
 *
 * Al contrario que los focos de FIRMS, esta capa SÍ se pincha: un click sobre
 * un incendio consulta el modelo en su celda y en su fecha de inicio. Por eso
 * el click se para aquí y no llega al mapa, que consultaría el punto pinchado
 * con la fecha que hubiera en el selector.
 */
export default function IncendiosRegistrados({ incendios, onIncendio }: IncendiosProps) {
    const mapa = useMap();

    // El manejador cambia en cada render del padre; la capa (585 polígonos)
    // no puede reconstruirse por eso. Se guarda en una referencia y la capa
    // solo depende del mapa y de los datos.
    const alPinchar = useRef(onIncendio);
    useEffect(() => {
        alPinchar.current = onIncendio;
    }, [onIncendio]);

    useEffect(() => {
        const capa = L.geoJSON(incendios, {
            style: () => ({ className: "incendio", weight: 1, fillOpacity: 0.14 }),
            onEachFeature: (feature, trazo) => {
                const incendio = feature.properties as Incendio;
                trazo.bindTooltip(rotuloIncendio(incendio), { sticky: true, className: "rotulo-mapa" });
                trazo.on("click", (evento) => {
                    L.DomEvent.stopPropagation(evento);
                    alPinchar.current(incendio);
                });
            },
        });
        capa.addTo(mapa);
        return () => {
            mapa.removeLayer(capa);
        };
    }, [mapa, incendios]);

    return null;
}
