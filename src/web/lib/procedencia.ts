import type { Variable } from "./api";
import { fechaCorta, numero } from "./formato";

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
 * Aquí solo se decide cómo se escribe y cuándo se resalta. Se escribe como una
 * frase, con comas: la API une las partes de la fuente con un punto medio
 * («Open-Meteo · archivo»), que en pantalla se lee como ruido.
 */
export function procedencia(variable: Variable): Procedencia {
    const fuente = variable.fuente.replaceAll(" · ", ", ");
    if (variable.fecha_dato === null || variable.antiguedad_dias === null) {
        // Sin fecha y sin valor no es una estática: es una fuente sin ningún dato.
        if (variable.valor === null) return { texto: `${fuente}, no disponible`, antigua: false };
        return { texto: `${fuente}, dato fijo`, antigua: false };
    }
    const origen = variable.respaldo ? `${fuente}, último día del cubo` : fuente;
    // Un retardo es intencionado (el modelo lee la vegetación de 20 días
    // antes para no ver el futuro): se dice, pero no cuenta como antigüedad.
    const retardo = variable.retardo_dias ?? 0;
    const conRetardo = retardo > 0 ? `, con ${numero(retardo, 0)} días de retardo` : "";
    const base = `${origen}, ${fechaCorta(variable.fecha_dato)}${conRetardo}`;
    const dias = variable.antiguedad_dias;
    if (dias <= 0) return { texto: base, antigua: false };
    // La antigüedad se escribe desde el primer día; resaltarla, solo pasado
    // el umbral.
    const hace = dias === 1 ? "hace 1 día" : `hace ${numero(dias, 0)} días`;
    const antigua = dias > UMBRAL_ANTIGUEDAD_DIAS;
    // Un FWI caducado no entra en el modelo: la fecha es la del último que hubo.
    const noSeUsa = antigua && variable.valor === null ? ", no se usa" : "";
    return { texto: `${base}, ${hace}${noSeUsa}`, antigua };
}

/**
 * La procedencia común de un grupo de lecturas, o `null` si hay que escribirla
 * fila a fila.
 *
 * Cinco lecturas de meteorología con la misma fuente y el mismo día repetían
 * la misma línea cinco veces. Se escribe una sola vez, junto al nombre del
 * grupo, solo si TODAS coinciden y ninguna es antigua: un dato viejo se marca
 * siempre en su propia fila, nunca se disuelve en el encabezado.
 */
export function procedenciaDeGrupo(variables: Variable[]): string | null {
    if (variables.length === 0) return null;
    const origenes = variables.map(procedencia);
    if (origenes.some((origen) => origen.antigua)) return null;
    return origenes.every((origen) => origen.texto === origenes[0].texto) ? origenes[0].texto : null;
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
    const total = `${numero(dias.length, 0)} de las ${numero(variables.length, 0)} lecturas`;
    const umbral = `más de ${numero(UMBRAL_ANTIGUEDAD_DIAS, 0)} días`;
    const maximo = numero(Math.max(...dias), 0);
    return dias.length === 1
        ? `${total} tiene ${umbral}: es de hace ${maximo} días. Está marcada más abajo.`
        : `${total} tienen ${umbral}. La más antigua es de hace ${maximo} días. Están marcadas más abajo.`;
}
