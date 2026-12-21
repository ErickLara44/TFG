import type { Alrededor, NombreNivel } from "./api";
import { centroDeIndice } from "./laea";

/**
 * Lo que se cuenta del cuadrado de alrededor: rumbo, opacidad de las celdas
 * y el resumen bajo el mapa. Sin React y sin Leaflet, para probarlo solo.
 *
 * Spec: docs/superpowers/specs/2026-12-03-riesgo-alrededor-design.md
 */

const RUMBOS = ["norte", "noreste", "este", "sureste", "sur", "suroeste", "oeste", "noroeste"];

/**
 * Hacia dónde queda `hasta` vista desde `desde`, los dos en `[lat, lon]`, en
 * ocho rumbos respecto al norte geográfico: el del mapa que se ve.
 *
 * No se cuenta en filas y columnas: la rejilla LAEA va girada sobre la
 * Península (unos 10 grados en el centro, 11 en Galicia y Huelva), y una
 * celda «al norte» en la rejilla puede verse al noroeste en el mapa, justo al
 * lado de la frase que lo dice. A 11 km basta la aproximación plana, con la
 * longitud escalada por el coseno de la latitud.
 */
export function rumbo(desde: [number, number], hasta: [number, number]): string {
    const [lat1, lon1] = desde;
    const [lat2, lon2] = hasta;
    const este = (lon2 - lon1) * Math.cos((lat1 * Math.PI) / 180);
    const norte = lat2 - lat1;
    const grados = (Math.atan2(este, norte) * 180) / Math.PI;
    const sector = ((Math.round(grados / 45) % 8) + 8) % 8;
    return RUMBOS[sector];
}

/**
 * Opacidad del relleno de las celdas del cuadrado: la misma en todas. El
 * color dice el nivel y nada más; la cifra de cada celda está en su rótulo.
 *
 * Erick lo eligió el 21-12-2026 frente a la intensidad según dónde cae la
 * probabilidad dentro de su nivel: con los cortes del modelo (moderado va de
 * 0,325 a 0,924), una celda «alta» al principio de su banda salía más pálida
 * que una «moderada» al final de la suya, y el mapa se leía al revés.
 */
export const OPACIDAD_CELDA = 0.58;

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
 * gana la central si es una de ellas y, si no, la primera fila a fila.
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
        const dfil = celda.fil - a.centro.fil;
        const dcol = celda.col - a.centro.col;
        // En un empate con la central gana la central: cerca de 1 las
        // probabilidades se saturan, y si la consultada es la de más riesgo
        // la frase tiene que decirlo.
        const esLaCentral = dfil === 0 && dcol === 0;
        if (
            mejor === null ||
            celda.probabilidad > mejor.probabilidad ||
            (esLaCentral && celda.probabilidad === mejor.probabilidad)
        ) {
            mejor = { probabilidad: celda.probabilidad, dfil, dcol };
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
                      rumbo: rumbo(
                          centroDeIndice(a.centro.fil, a.centro.col),
                          centroDeIndice(a.centro.fil + mejor.dfil, a.centro.col + mejor.dcol),
                      ),
                      esLaConsultada: mejor.dfil === 0 && mejor.dcol === 0,
                  },
        media: evaluadas > 0 ? suma / evaluadas : null,
    };
}
