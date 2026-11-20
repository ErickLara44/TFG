"use client";

import { useEffect } from "react";
import { useMap } from "react-leaflet";
import L from "leaflet";
import type { Foco } from "@/lib/api";

/** Radio según la potencia radiativa (FRP, en MW). */
function radio(frp: number): number {
    return 3 + Math.min(6, Math.sqrt(Math.max(frp, 0)));
}

/**
 * Relleno según la confianza categórica de VIIRS. La nominal, que es la
 * mayoría, no baja de 0,6: sobre el mapa claro, más tenue no se ve.
 */
function opacidad(confianza: string): number {
    return confianza === "h" ? 0.9 : 0.6;
}

/**
 * Las detecciones de FIRMS, dibujadas en tinta.
 *
 * Marcas de tinta y no rojas: en un trabajo sobre predicción, confundir lo
 * medido con lo predicho es el error que no se puede cometer, y aquí lo impide
 * la paleta. El único color de la interfaz es el de la escala de peligro, que
 * sale del modelo.
 *
 * `interactive: false` para que un click sobre un foco siga siendo un click
 * sobre el mapa: la capa es contexto, no un objeto que consultar.
 */
export default function FocosActivos({ focos }: { focos: Foco[] }) {
    const mapa = useMap();

    useEffect(() => {
        const grupo = L.layerGroup(
            focos.map((foco) =>
                L.circleMarker([foco.lat, foco.lon], {
                    className: "foco",
                    radius: radio(foco.frp),
                    weight: 1.5,
                    opacity: 1,
                    fillOpacity: opacidad(foco.confianza),
                    interactive: false,
                }),
            ),
        );
        grupo.addTo(mapa);
        return () => {
            mapa.removeLayer(grupo);
        };
    }, [mapa, focos]);

    return null;
}
