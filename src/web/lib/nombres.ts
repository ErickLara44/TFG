import type { Variable } from "./api";

/**
 * El nombre de cada lectura para quien no conoce las siglas.
 *
 * La API manda etiquetas cortas («SWI 20 d», «humedad mín.»), pensadas para una
 * columna estrecha. Aqui se escriben enteras y la sigla queda entre parentesis,
 * que es como la va a buscar quien lea la memoria.
 */
const NOMBRES: Record<string, string> = {
    temperatura: "Temperatura",
    humedad: "Humedad mínima",
    viento: "Viento",
    direccion: "Dirección del viento",
    precipitacion: "Precipitación",
    elevacion: "Elevación",
    bosque: "Bosque",
    fwi: "Riesgo meteorológico (FWI)",
    ndvi: "Vegetación (NDVI)",
    lai: "Área foliar (LAI)",
    swi_001: "Humedad del suelo, 1 día (SWI)",
    swi_020: "Humedad del suelo, 20 días (SWI)",
    lst: "Temperatura de superficie (LST)",
};

/** Una clave que no esta en la tabla enseña la etiqueta de la API, nunca un hueco. */
export function nombreDe(variable: Pick<Variable, "clave" | "etiqueta">): string {
    const propio = NOMBRES[variable.clave];
    if (propio) return propio;
    return variable.etiqueta.charAt(0).toUpperCase() + variable.etiqueta.slice(1);
}
