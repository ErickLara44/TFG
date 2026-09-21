/**
 * El borde con la API, y el único sitio donde se decide si una respuesta es un
 * resultado o un aviso.
 *
 * La API contesta `{"error": "..."}` con HTTP 200. Eso significa que ni
 * `fetch` ni `axios` lanzan: el objeto de error entra tal cual en el estado si
 * nadie lo mira. Es lo que hacía page.tsx:63, y con la fecha por defecto
 * (`new Date()`, fuera del datacubo) pasaba en el primer click de cualquier
 * sesión, pintando `undefined%`.
 */
export const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "http://127.0.0.1:8000";

/** Primer día con datos climáticos y topográficos. Lo valida src/api/main.py:53. */
export const FECHA_MIN = "2008-01-01";

/**
 * Último día de `ds.time` en IberFire.nc.
 *
 * El selector tenía `max={new Date()}` — o sea hoy, que cae fuera del
 * datacubo. El límite del selector es el dato, no el calendario.
 */
export const FECHA_MAX = "2024-12-31";

export interface Condiciones {
    temperature?: number;
    humidity?: number;
    wind_speed?: number;
    wind_direction?: number;
    elevation?: number;
    forest_prop?: number;
    precipitation?: number;
    FWI?: number;
}

export interface Ignicion {
    probability: number;
    risk_level: string;
    cell_bounds: [number, number][];
    features: Condiciones;
    x_3035: number;
    y_3035: number;
}

export interface Avance {
    /** Un anillo por píxel del modelo, en [lon, lat]. */
    geojson_polygon: number[][][];
    area_hectares: number;
    ros_m_min: number;
    /** Lo dice la respuesta. El frontend no lo decide ni lo supone. */
    horizon_days: number;
}

export type Respuesta<T> = { ok: true; datos: T } | { ok: false; aviso: string };

const SIN_BACKEND =
    "La API de IberFire no responde. Comprueba que está levantada en " + API_BASE + ".";

/** Un POST con cuerpo JSON, que es la forma de los dos endpoints de predicción. */
function envio(cuerpo: Record<string, unknown>): RequestInit {
    return {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(cuerpo),
    };
}

async function pedir<T>(
    ruta: string,
    opciones: RequestInit,
    valida: (datos: Record<string, unknown>) => boolean,
): Promise<Respuesta<T>> {
    let respuesta: Response;
    try {
        respuesta = await fetch(API_BASE + ruta, opciones);
    } catch {
        // No se rellena nada. Una predicción inventada es peor que ninguna.
        return { ok: false, aviso: SIN_BACKEND };
    }

    let datos: Record<string, unknown>;
    try {
        datos = await respuesta.json();
    } catch {
        return { ok: false, aviso: "La API devolvió algo que no es JSON." };
    }

    // Un null o un escalar dejaría al caller colgado. Raro pero posible.
    if (datos === null || typeof datos !== "object") {
        return { ok: false, aviso: "La API devolvió una respuesta que no se entiende." };
    }

    if (!respuesta.ok) {
        return { ok: false, aviso: `La API respondió ${respuesta.status}.` };
    }
    // El caso de verdad: HTTP 200 con un objeto de error dentro.
    if (typeof datos.error === "string") {
        return { ok: false, aviso: datos.error };
    }
    if (!valida(datos)) {
        return { ok: false, aviso: "La API devolvió una respuesta incompleta." };
    }
    return { ok: true, datos: datos as T };
}

export function consultarIgnicion(
    lat: number,
    lon: number,
    fecha: string,
): Promise<Respuesta<Ignicion>> {
    return pedir<Ignicion>(
        "/predict/ignition",
        envio({ lat, lon, date: fecha }),
        (d) => typeof d.probability === "number",
    );
}

export function consultarAvance(
    lat: number,
    lon: number,
    fecha: string,
): Promise<Respuesta<Avance>> {
    // Sin `duration_hours`: SpreadRequest no declara ese campo y el modelo
    // tiene horizonte de un día (SPREAD_HORIZON_DAYS). El horizonte real
    // llega en `horizon_days` y se rotula con él.
    return pedir<Avance>(
        "/predict/spread",
        envio({ lat, lon, date: fecha }),
        (d) => typeof d.area_hectares === "number" && typeof d.horizon_days === "number",
    );
}
