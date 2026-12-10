import type { Alrededor, Cortes, NombreNivel } from "./api";

/**
 * Lo que se cuenta del cuadrado de alrededor: rumbo, intensidad del color y
 * el resumen bajo el mapa. Sin React y sin Leaflet, para probarlo solo.
 *
 * Spec: docs/superpowers/specs/2026-12-03-riesgo-alrededor-design.md
 */

const RUMBOS = ["norte", "noreste", "este", "sureste", "sur", "suroeste", "oeste", "noroeste"];

/**
 * Hacia dónde queda la celda `(dfil, dcol)` vista desde el centro, en ocho
 * rumbos. `fil` crece hacia el sur y `col` hacia el este.
 */
export function rumbo(dfil: number, dcol: number): string {
    const grados = (Math.atan2(dcol, -dfil) * 180) / Math.PI;
    const sector = ((Math.round(grados / 45) % 8) + 8) % 8;
    return RUMBOS[sector];
}

const OPACIDAD_MIN = 0.35;
const OPACIDAD_MAX = 0.85;

/**
 * Opacidad del relleno de una celda: de 0,35 al principio de la banda de su
 * nivel a 0,85 al final. El color dice el nivel; la intensidad, dónde cae
 * dentro de él. La banda de «bajo» empieza en 0 y la de «extremo» acaba en 1.
 */
export function intensidad(prob: number, nivel: NombreNivel, cortes: Cortes): number {
    const bandas: Record<NombreNivel, [number, number]> = {
        bajo: [0, cortes.moderado],
        moderado: [cortes.moderado, cortes.alto],
        alto: [cortes.alto, cortes.extremo],
        extremo: [cortes.extremo, 1],
    };
    const [desde, hasta] = bandas[nivel];
    const t = hasta > desde ? (prob - desde) / (hasta - desde) : 1;
    const acotado = Math.min(1, Math.max(0, t));
    return OPACIDAD_MIN + acotado * (OPACIDAD_MAX - OPACIDAD_MIN);
}

export interface Resumen {
    /** Celdas con valor: las de España. */
    evaluadas: number;
    /** Celdas fuera de España, que no se evalúan. */
    fuera: number;
    reparto: Record<NombreNivel, number>;
    maxima: {
        probabilidad: number;
        distanciaKm: number;
        rumbo: string;
        esLaConsultada: boolean;
    } | null;
    media: number | null;
}

/**
 * El resumen del cuadrado: cuántas celdas hay de cada nivel, la de más riesgo
 * y la media. Solo cuentan las celdas con valor. Si hay empate en la máxima,
 * gana la primera fila a fila.
 */
export function resumir(a: Alrededor): Resumen {
    const reparto: Record<NombreNivel, number> = { bajo: 0, moderado: 0, alto: 0, extremo: 0 };
    let evaluadas = 0;
    let suma = 0;
    let mejor: { probabilidad: number; dfil: number; dcol: number } | null = null;

    for (const celda of a.celdas) {
        if (celda.probabilidad === null || celda.nivel === null) continue;
        evaluadas += 1;
        suma += celda.probabilidad;
        reparto[celda.nivel] += 1;
        if (mejor === null || celda.probabilidad > mejor.probabilidad) {
            mejor = {
                probabilidad: celda.probabilidad,
                dfil: celda.fil - a.centro.fil,
                dcol: celda.col - a.centro.col,
            };
        }
    }

    return {
        evaluadas,
        fuera: a.celdas.length - evaluadas,
        reparto,
        maxima:
            mejor === null
                ? null
                : {
                      probabilidad: mejor.probabilidad,
                      distanciaKm: Math.round(Math.hypot(mejor.dfil, mejor.dcol)),
                      rumbo: rumbo(mejor.dfil, mejor.dcol),
                      esLaConsultada: mejor.dfil === 0 && mejor.dcol === 0,
                  },
        media: evaluadas > 0 ? suma / evaluadas : null,
    };
}
