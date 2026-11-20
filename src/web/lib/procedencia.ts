import type { Variable } from "./api";
import { fecha, numero } from "./formato";

/**
 * A partir de cuántos días se resalta la antigüedad de un dato.
 *
 * Diez, porque es la cadencia más lenta de las fuentes: NDVI y LAI se
 * publican por decenas, así que un dato de hasta diez días es el último que
 * existe. Más de diez ya no es cadencia: es que la fuente va con retraso o
 * que se está usando un respaldo, y eso tiene que verse sin buscarlo.
 */
export const UMBRAL_ANTIGUEDAD_DIAS = 10;

export interface Procedencia {
    texto: string;
    /** El dato tiene más de `UMBRAL_ANTIGUEDAD_DIAS` días: se resalta. */
    antigua: boolean;
}

/**
 * La procedencia corta que va al lado de cada lectura.
 *
 * No calcula nada: la fuente, la fecha y la antigüedad vienen en la respuesta.
 * Aquí solo se decide cómo se escribe y cuándo se resalta.
 */
export function procedencia(variable: Variable): Procedencia {
    if (variable.fecha_dato === null || variable.antiguedad_dias === null) {
        return { texto: `${variable.fuente} · dato fijo`, antigua: false };
    }
    const fuente = variable.respaldo ? `${variable.fuente}, último día` : variable.fuente;
    const base = `${fuente} · ${fecha(variable.fecha_dato)}`;
    const dias = variable.antiguedad_dias;
    if (dias <= UMBRAL_ANTIGUEDAD_DIAS) return { texto: base, antigua: false };
    return { texto: `${base} · ${dias} días antes`, antigua: true };
}

/**
 * El resumen de antigüedad que va junto a la cifra, o `null` si no hay nada
 * que resumir.
 *
 * La hoja resalta cada lectura vieja, pero al final, bajo el pliegue; este
 * resumen hace que se vea sin buscarla. Cuenta con la MISMA `procedencia()`
 * que resalta en la hoja, así que los dos sitios no pueden discrepar.
 */
export function resumenAntiguedad(variables: Variable[]): string | null {
    const dias = variables
        .filter((variable) => procedencia(variable).antigua)
        .map((variable) => variable.antiguedad_dias as number);
    if (dias.length === 0) return null;
    const total = `${numero(dias.length, 0)} de ${numero(variables.length, 0)} lecturas`;
    const umbral = `más de ${numero(UMBRAL_ANTIGUEDAD_DIAS, 0)} días`;
    const maximo = numero(Math.max(...dias), 0);
    return dias.length === 1
        ? `${total} tiene ${umbral} (${maximo}): ver abajo`
        : `${total} tienen ${umbral} (hasta ${maximo}): ver abajo`;
}
