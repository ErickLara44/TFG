import type { Cortes, NombreNivel } from "./api";
import { numero } from "./formato";

/**
 * Los niveles de peligro: nombre y color. NINGÚN número.
 *
 * Dónde empieza cada nivel lo dice la respuesta de la API (`cortes`), que lo
 * saca del checkpoint: el umbral de máximo F1 y los cuantiles 90 y 99 de la
 * probabilidad en validación. Este fichero tuvo 0,25 / 0,50 / 0,75 escritos a
 * mano, y el 16-11-2026 una consulta real dio 0,67: la API dijo «moderado» y
 * aquí habría salido «alto». Dos opiniones sobre dónde empieza un nivel son
 * una de más, así que el frontend dejó de tener la suya. Tampoco decide a qué
 * nivel pertenece una probabilidad: eso también viene en la respuesta.
 */
const ORDEN: readonly NombreNivel[] = ["bajo", "moderado", "alto", "extremo"];

export function tokenDe(nivel: NombreNivel): string {
    return `--${nivel}`;
}

/** El nivel como se escribe en pantalla: «Moderado». */
export function tituloDe(nivel: NombreNivel): string {
    return nivel.charAt(0).toUpperCase() + nivel.slice(1);
}

export interface Escalon {
    nombre: NombreNivel;
    titulo: string;
    /** «hasta 0,325» en el primero, «desde …» en los demás. */
    umbral: string;
}

const DECIMALES_DEL_UMBRAL = 3;

/**
 * Los cuatro niveles como escalones iguales, cada uno con su umbral escrito.
 *
 * Con el modelo servido los cortes son muy desiguales (moderado va de 0,32 a
 * 0,92 y extremo ocupa el último 1 %), y dibujados a escala solo cabían dos
 * rótulos. Aquí los cuatro se leen siempre; la desigualdad no se esconde, se
 * dice con su cifra debajo de cada nombre. Los umbrales siguen saliendo de la
 * respuesta.
 */
export function escalones(cortes: Cortes): Escalon[] {
    const umbrales = [
        `hasta ${numero(cortes.moderado, DECIMALES_DEL_UMBRAL)}`,
        `desde ${numero(cortes.moderado, DECIMALES_DEL_UMBRAL)}`,
        `desde ${numero(cortes.alto, DECIMALES_DEL_UMBRAL)}`,
        `desde ${numero(cortes.extremo, DECIMALES_DEL_UMBRAL)}`,
    ];
    return ORDEN.map((nombre, i) => ({ nombre, titulo: tituloDe(nombre), umbral: umbrales[i] }));
}
