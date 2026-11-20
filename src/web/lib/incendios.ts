import type { FeatureCollection, MultiPolygon, Polygon } from "geojson";
import type { Respuesta } from "./api";
import { fechaCorta, numero } from "./formato";

/**
 * Los incendios registrados por EFFIS en 2023-2024, el periodo de test.
 *
 * Es un fichero estático de `public/`, generado una vez por
 * scripts/exportar_incendios_registrados.py: la web no depende del disco
 * externo ni de la API para dibujarlos.
 */
export const RUTA_INCENDIOS = "/incendios_registrados.json";

export interface Incendio {
    id: number;
    /** Fecha de inicio, ISO. Es la fecha con la que se consulta el modelo. */
    inicio: string;
    area_ha: number;
    fil: number;
    col: number;
    /** Centro de la celda del datacubo en la que se consulta el modelo. */
    lat: number;
    lon: number;
}

export type Incendios = FeatureCollection<Polygon | MultiPolygon, Incendio>;

/** Lo que se lee al pasar por encima de un incendio. */
export function rotuloIncendio(incendio: Incendio): string {
    return `Incendio del ${fechaCorta(incendio.inicio)}, ${numero(incendio.area_ha, 0)} ha`;
}

export async function cargarIncendios(): Promise<Respuesta<Incendios>> {
    const SIN_FICHERO =
        "No está el fichero de incendios registrados. Se genera con " +
        "scripts/exportar_incendios_registrados.py.";
    let respuesta: Response;
    try {
        respuesta = await fetch(RUTA_INCENDIOS);
    } catch {
        return { ok: false, aviso: SIN_FICHERO };
    }
    if (!respuesta.ok) return { ok: false, aviso: SIN_FICHERO };

    let datos: unknown;
    try {
        datos = await respuesta.json();
    } catch {
        return { ok: false, aviso: "El fichero de incendios registrados no es JSON." };
    }
    const features = (datos as { features?: unknown } | null)?.features;
    if (!Array.isArray(features)) {
        return { ok: false, aviso: "El fichero de incendios registrados no tiene la forma esperada." };
    }
    return { ok: true, datos: datos as Incendios };
}
