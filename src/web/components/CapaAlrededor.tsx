"use client";

import { useEffect, useMemo, useRef } from "react";
import { Polygon, Tooltip, useMap } from "react-leaflet";
import L from "leaflet";
import type { Alrededor } from "@/lib/api";
import { intensidad } from "@/lib/alrededor";
import { numero } from "@/lib/formato";
import { bordesDeIndice, centroDeIndice } from "@/lib/laea";

interface CapaAlrededorProps {
    alrededor: Alrededor;
    onPunto: (lat: number, lon: number) => void;
}

/**
 * Por debajo de este ancho en pantalla el cuadrado no se lee: con el zoom
 * inicial (6) sus 11 km son unos 7 px. Entonces se encuadra aunque se vea
 * entero.
 */
const ANCHO_MINIMO_PX = 160;
const MARGEN_PX: [number, number] = [48, 48];

/** Las cuatro esquinas exteriores del cuadrado, de la rejilla real. */
function bordeDelCuadrado(a: Alrededor): [number, number][] {
    const radio = (a.lado - 1) / 2;
    const { fil, col } = a.centro;
    const noroeste = bordesDeIndice(fil - radio, col - radio)[1];
    const noreste = bordesDeIndice(fil - radio, col + radio)[2];
    const sureste = bordesDeIndice(fil + radio, col + radio)[3];
    const suroeste = bordesDeIndice(fil + radio, col - radio)[0];
    return [suroeste, noroeste, noreste, sureste, suroeste];
}

/**
 * Encuadre del cuadrado: si no se ve entero, o se ve tan pequeño que no se
 * lee, el mapa lo encuadra. Si ya se ve bien, no se mueve nada, como con la
 * celda (ver `Encuadre` en MapaContainer). Solo al llegar un cuadrado nuevo:
 * después, el zoom es de quien mira.
 */
function EncuadreDelCuadrado({ borde }: { borde: [number, number][] }) {
    const mapa = useMap();
    useEffect(() => {
        // Un mapa sin tamaño (aún sin maquetar) no puede encuadrar nada.
        if (mapa.getSize().x === 0) return;
        const limites = L.latLngBounds(borde);
        const oeste = mapa.latLngToContainerPoint(limites.getSouthWest());
        const este = mapa.latLngToContainerPoint(limites.getNorthEast());
        const ancho = Math.abs(este.x - oeste.x);
        if (!mapa.getBounds().contains(limites) || ancho < ANCHO_MINIMO_PX) {
            mapa.fitBounds(limites, { padding: MARGEN_PX, animate: true });
        }
    }, [mapa, borde]);
    return null;
}

/**
 * Las 11 x 11 celdas de 1 km alrededor de la consultada, con la rejilla real.
 *
 * Color por nivel (clase CSS, porque Leaflet pinta con atributos SVG y ahí
 * `var(--x)` no se resuelve) e intensidad según dónde cae la probabilidad
 * dentro de su nivel (`fill-opacity`, que sí va como atributo). Las celdas
 * fuera de España no se pintan: no se evalúan.
 *
 * Pinchar una celda es una consulta nueva en su centro, con el tiempo de su
 * propio punto; por eso el rótulo avisa de que la cifra del cuadrado lleva el
 * tiempo del punto consultado.
 */
export default function CapaAlrededor({ alrededor, onPunto }: CapaAlrededorProps) {
    // El manejador cambia en cada render del padre; las 121 celdas no tienen
    // por qué rehacerse por eso (como en IncendiosRegistrados).
    const alPinchar = useRef(onPunto);
    useEffect(() => {
        alPinchar.current = onPunto;
    }, [onPunto]);

    // La geometría y los manejadores, una vez por cuadrado: el mapa se vuelve
    // a pintar con cada zoom, y 121 `setLatLngs` por zoom sobran.
    const celdas = useMemo(
        () =>
            alrededor.celdas.flatMap((celda) => {
                if (celda.probabilidad === null || celda.nivel === null) return [];
                const { fil, col, probabilidad, nivel } = celda;
                return [
                    {
                        clave: `${fil}-${col}`,
                        bordes: bordesDeIndice(fil, col),
                        clase: `alrededor-celda alrededor-${nivel}`,
                        estilo: { weight: 0.4, fillOpacity: intensidad(probabilidad, nivel, alrededor.cortes) },
                        rotulo: `${numero(probabilidad, 3)} · ${nivel}, con el tiempo del punto consultado`,
                        eventos: {
                            click: (evento: L.LeafletMouseEvent) => {
                                // El click no llega al mapa, que consultaría
                                // el punto exacto y no el centro de la celda.
                                L.DomEvent.stopPropagation(evento);
                                const [lat, lon] = centroDeIndice(fil, col);
                                alPinchar.current(lat, lon);
                            },
                        },
                    },
                ];
            }),
        [alrededor],
    );
    const borde = useMemo(() => bordeDelCuadrado(alrededor), [alrededor]);

    return (
        <>
            {celdas.map((c) => (
                <Polygon
                    key={c.clave}
                    positions={c.bordes}
                    className={c.clase}
                    pathOptions={c.estilo}
                    eventHandlers={c.eventos}
                >
                    <Tooltip sticky className="rotulo-mapa">
                        {c.rotulo}
                    </Tooltip>
                </Polygon>
            ))}
            <Polygon
                positions={borde}
                className="alrededor-borde"
                interactive={false}
                pathOptions={{ weight: 1.5, fill: false }}
            />
            <EncuadreDelCuadrado borde={borde} />
        </>
    );
}
