"use client";

import { useEffect } from "react";
import { useMap } from "react-leaflet";
import L from "leaflet";
import { ORIGEN_X, ORIGEN_Y, RES, a4326, aLAEA, pasoParaZoom } from "@/lib/laea";

/** Cuántos vértices se muestrean por línea. */
const MUESTRAS = 4;

/**
 * La malla EPSG:3035 dibujada de verdad.
 *
 * Sale girada respecto al norte, que es como cae la LAEA sobre la Península:
 * cada línea se proyecta punto a punto en vez de trazarse recta sobre el
 * lienzo. Con MUESTRAS = 4 sobra -- en una tesela de 256 px la curvatura son
 * décimas de píxel -- pero dos puntos por línea dejarían costuras visibles
 * entre teselas al alejarse.
 */
const MallaGrid = L.GridLayer.extend({
    // `this` declarado explícitamente: en un método de object literal, con
    // `strict` activado, TypeScript no sabe sobre qué se va a invocar. `_map`
    // es interno de Leaflet, pero está puesto antes de que se llame a
    // createTile y es la vía que usa el propio GridLayer.
    createTile(this: L.GridLayer & { _map: L.Map }, coords: L.Coords): HTMLElement {
        const lienzo = document.createElement("canvas");
        const tam = this.getTileSize();
        lienzo.width = tam.x;
        lienzo.height = tam.y;

        const paso = pasoParaZoom(coords.z);
        if (paso === null) return lienzo;

        const ctx = lienzo.getContext("2d");
        if (!ctx) return lienzo;

        const mapa = this._map;
        const origenPx = coords.scaleBy(tam);

        const aPixel = (x: number, y: number): [number, number] => {
            const [lon, lat] = a4326(x, y);
            const p = mapa.project(L.latLng(lat, lon), coords.z).subtract(origenPx);
            return [p.x, p.y];
        };

        // Rectángulo que ocupa la tesela en 3035, con una celda de margen para
        // que las líneas que entran por el borde no queden cortadas.
        const esquinas = ([
            [0, 0],
            [tam.x, 0],
            [0, tam.y],
            [tam.x, tam.y],
        ] as [number, number][]).map(([px, py]) => {
            const ll = mapa.unproject(origenPx.add(L.point(px, py)), coords.z);
            return aLAEA(ll.lng, ll.lat);
        });
        const xs = esquinas.map((e) => e[0]);
        const ys = esquinas.map((e) => e[1]);
        const xMin = Math.min(...xs) - paso;
        const xMax = Math.max(...xs) + paso;
        const yMin = Math.min(...ys) - paso;
        const yMax = Math.max(...ys) + paso;

        // ORIGEN_X/ORIGEN_Y son ya el borde oeste y el borde norte de la
        // celda (0,0): convencion de BORDE de src/grid.py (C5).
        const bordeX = ORIGEN_X;
        const bordeY = ORIGEN_Y;

        ctx.strokeStyle = "rgba(229, 236, 226, 0.13)";
        ctx.lineWidth = 1;

        const traza = (puntos: [number, number][]) => {
            ctx.beginPath();
            puntos.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
            ctx.stroke();
        };

        for (
            let n = Math.ceil((xMin - bordeX) / paso);
            n <= Math.floor((xMax - bordeX) / paso);
            n++
        ) {
            const x = bordeX + n * paso;
            traza(
                Array.from({ length: MUESTRAS + 1 }, (_, i) =>
                    aPixel(x, yMin + ((yMax - yMin) * i) / MUESTRAS),
                ),
            );
        }

        for (
            let m = Math.ceil((bordeY - yMax) / paso);
            m <= Math.floor((bordeY - yMin) / paso);
            m++
        ) {
            const y = bordeY - m * paso;
            traza(
                Array.from({ length: MUESTRAS + 1 }, (_, i) =>
                    aPixel(xMin + ((xMax - xMin) * i) / MUESTRAS, y),
                ),
            );
        }

        return lienzo;
    },
});

export default function MallaLAEA({ visible }: { visible: boolean }) {
    const mapa = useMap();

    useEffect(() => {
        if (!visible) return;
        const capa = new (MallaGrid as unknown as new (opciones?: L.GridLayerOptions) => L.GridLayer)({
            pane: "overlayPane",
        });
        capa.addTo(mapa);
        return () => {
            mapa.removeLayer(capa);
        };
    }, [mapa, visible]);

    return null;
}
