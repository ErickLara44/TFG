import type { Cortes, NombreNivel } from "./api";
import { numero } from "./formato";

/**
 * Los niveles de peligro: nombre, forma corta y color. NINGÚN número.
 *
 * Dónde empieza cada nivel lo dice la respuesta de la API (`cortes`), que lo
 * saca del checkpoint: el umbral de máximo F1 y los cuantiles 90 y 99 de la
 * probabilidad en validación. Este fichero tuvo 0,25 / 0,50 / 0,75 escritos a
 * mano, y el 16-11-2026 una consulta real dio 0,67: la API dijo «moderado» y
 * aquí habría salido «alto». Dos opiniones sobre dónde empieza un nivel son
 * una de más, así que el frontend dejó de tener la suya. Tampoco decide a qué
 * nivel pertenece una probabilidad: eso también viene en la respuesta.
 *
 * `token` es el nombre de la variable CSS, sin `var()`, para que quien pinte
 * decida si la usa como color de texto, de trazo o de relleno.
 */
export interface Banda {
    nombre: NombreNivel;
    /** Forma corta para el pie de la escala, donde no cabe la larga. */
    corto: string;
    token: string;
    desde: number;
    hasta: number;
}

const ORDEN: readonly { nombre: NombreNivel; corto: string }[] = [
    { nombre: "bajo", corto: "bajo" },
    { nombre: "moderado", corto: "mod" },
    { nombre: "alto", corto: "alto" },
    { nombre: "extremo", corto: "extr" },
];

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
    return ORDEN.map((nivel, i) => ({
        nombre: nivel.nombre,
        titulo: tituloDe(nivel.nombre),
        umbral: umbrales[i],
    }));
}

/**
 * Las cuatro bandas de la escala, de 0 a 1, con los cortes de la respuesta.
 *
 * Salen muy desiguales con el modelo servido (moderado va de 0,32 a 0,92 y
 * extremo ocupa el último 1 %). Es la forma real de la salida del modelo y se
 * dibuja así: no se reparten en cuartos para que quede más bonito.
 */
export function bandas(cortes: Cortes): Banda[] {
    const limites = [0, cortes.moderado, cortes.alto, cortes.extremo, 1];
    return ORDEN.map((nivel, i) => ({
        ...nivel,
        token: tokenDe(nivel.nombre),
        desde: limites[i],
        hasta: limites[i + 1],
    }));
}
