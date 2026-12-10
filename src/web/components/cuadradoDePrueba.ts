import type { Alrededor, CeldaAlrededor, NombreNivel } from "@/lib/api";

/**
 * El cuadrado de las pruebas de componentes (no es un test: lo importan).
 *
 * El de la celda (456, 361), la de 40,2534 N / 5,14 O. Los niveles rotan
 * celda a celda (bajo, moderado, alto, extremo...) y las `fuera` últimas
 * caen fuera de España. Con 3 fuera: 30 bajas, 30 moderadas, 29 altas y 29
 * extremas; la de más riesgo es la 3, (451, 359), a 5 km al noroeste.
 */
export const CORTES_DE_PRUEBA = {
    moderado: 0.3247738182544708,
    alto: 0.9238260984420776,
    extremo: 0.9894728064537048,
};

const NIVELES: NombreNivel[] = ["bajo", "moderado", "alto", "extremo"];
export const PROB_DE: Record<NombreNivel, number> = { bajo: 0.1, moderado: 0.5, alto: 0.95, extremo: 0.995 };

export function cuadradoDePrueba(fuera = 3, cambios: Record<number, number> = {}): Alrededor {
    const celdas: CeldaAlrededor[] = [];
    for (let i = 0; i < 121; i++) {
        const nivel = i >= 121 - fuera ? null : NIVELES[i % 4];
        celdas.push({
            fil: 451 + Math.floor(i / 11),
            col: 356 + (i % 11),
            probabilidad: nivel === null ? null : (cambios[i] ?? PROB_DE[nivel]),
            nivel: nivel === null ? null : cambios[i] !== undefined ? "extremo" : nivel,
        });
    }
    return {
        lado: 11,
        cortes: CORTES_DE_PRUEBA,
        fecha_objetivo: "2024-08-15",
        ultimo_dia_ventana: "2024-08-14",
        ruta: "cubo",
        centro: { fil: 456, col: 361 },
        celdas,
    };
}
