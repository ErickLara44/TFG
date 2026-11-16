/**
 * Probabilidad de ignición → nivel de peligro.
 *
 * Los cuatro cortes (0,25 / 0,50 / 0,75) son los que fija el backend en
 * src/api/inference.py:87-94. Están aquí una vez y sólo una: el frontend no
 * puede tener su propia opinión sobre dónde empieza "extremo", porque
 * entonces la cifra y el color contarían cosas distintas.
 *
 * `token` es el nombre de la variable CSS, sin `var()`, para que quien pinte
 * decida si la usa como color de texto, de trazo o de relleno.
 */
export interface Nivel {
    nombre: "bajo" | "moderado" | "alto" | "extremo";
    /** Forma corta para el pie de la escala, donde no cabe la larga. */
    corto: string;
    token: string;
    desde: number;
    hasta: number;
}

export const NIVELES: readonly Nivel[] = [
    { nombre: "bajo", corto: "bajo", token: "--bajo", desde: 0, hasta: 0.25 },
    { nombre: "moderado", corto: "mod", token: "--moderado", desde: 0.25, hasta: 0.5 },
    { nombre: "alto", corto: "alto", token: "--alto", desde: 0.5, hasta: 0.75 },
    { nombre: "extremo", corto: "extr", token: "--extremo", desde: 0.75, hasta: 1 },
];

/** El nivel al que pertenece una probabilidad. Cada corte pertenece al tramo de arriba. */
export function nivelDe(probabilidad: number): Nivel {
    for (const nivel of NIVELES) {
        if (probabilidad < nivel.hasta) return nivel;
    }
    return NIVELES[NIVELES.length - 1];
}
