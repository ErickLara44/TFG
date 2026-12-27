import type { Cortes, NombreNivel } from "@/lib/api";
import { fechaLarga, numero } from "@/lib/formato";
import { escalones, tituloDe } from "@/lib/riesgo";

/**
 * La cifra y los umbrales se escriben con tres decimales. Con dos, el corte
 * de «extremo» (0,9895) y una probabilidad de 0,987 se leían los dos como
 * «0,99»: «0,99 alto» junto a «extremo desde 0,99».
 */
const DECIMALES = 3;

interface EscalaProps {
    probabilidad: number;
    /** El nivel lo dice la API. Aquí no se recalcula a partir de la cifra. */
    nivel: NombreNivel;
    cortes: Cortes;
    /** El día para el que se predice, en ISO. */
    fechaObjetivo: string;
}

/**
 * El resultado: para qué día es, la cifra del modelo y su nivel.
 *
 * La cifra no se llama «probabilidad»: el modelo aprendió con un positivo de
 * cada tres muestras y en el territorio hay uno entre decenas de miles.
 *
 * Los cuatro niveles van como escalones iguales, cada uno con su umbral
 * escrito, y el del resultado resaltado. El color es solo del nivel: es lo
 * único de la interfaz que lo lleva.
 */
export default function EscalaRiesgo({ probabilidad, nivel, cortes, fechaObjetivo }: EscalaProps) {
    const lectura = numero(probabilidad, DECIMALES);
    return (
        <section className="resultado">
            <h2 className="resultado-titulo">Nivel de riesgo de ignición</h2>
            <p className="resultado-fecha">{fechaLarga(fechaObjetivo)}</p>
            <p className="lectura">
                <span className="lectura-cifra">{lectura}</span>{" "}
                <span className={`lectura-nivel nivel-${nivel}`}>{tituloDe(nivel)}</span>
            </p>
            {/* `role="list"`: con `list-style: none`, Safari deja de anunciarla como lista. */}
            <ol className="escala" role="list" aria-label="Niveles de riesgo">
                {escalones(cortes).map((escalon) => {
                    const activo = escalon.nombre === nivel;
                    return (
                        <li
                            key={escalon.nombre}
                            className={`escalon nivel-${escalon.nombre}${activo ? " escalon-activo" : ""}`}
                            aria-current={activo ? "true" : undefined}
                        >
                            <span className="escalon-titulo">{escalon.titulo}</span>
                            <small className="escalon-umbral">{escalon.umbral}</small>
                        </li>
                    );
                })}
            </ol>
            <p className="aclaracion">
                La cifra sirve para comparar celdas y días; no es una probabilidad real de incendio.
            </p>
        </section>
    );
}
