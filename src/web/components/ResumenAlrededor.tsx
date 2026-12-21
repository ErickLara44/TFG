import type { Alrededor, NombreNivel } from "@/lib/api";
import { resumir } from "@/lib/alrededor";
import { numero } from "@/lib/formato";
import { escalones } from "@/lib/riesgo";
import Aviso from "./Aviso";

interface ResumenAlrededorProps {
    alrededor: Alrededor | null;
    calculando: boolean;
    aviso: string | null;
}

/**
 * Lo que la celda consultada no dice sola: cómo está lo de alrededor.
 *
 * Las cifras salen de las celdas que manda la API (`resumir`) y los umbrales,
 * de sus cortes (`escalones`). La frase de la meteorología no es adorno: las
 * 121 celdas llevan el tiempo del punto consultado, y sin decirlo el
 * cuadrado parecería un mapa de riesgo completo.
 *
 * La frase de la celda con más riesgo no se pincha: consultarla pediría el
 * tiempo de su propio punto y daría otra cifra.
 *
 * Spec: docs/superpowers/specs/2026-12-03-riesgo-alrededor-design.md
 */
export default function ResumenAlrededor({ alrededor, calculando, aviso }: ResumenAlrededorProps) {
    if (aviso) return <Aviso mensaje={aviso} />;
    if (calculando && !alrededor) {
        return (
            <p className="estado" role="status">
                Calculando el alrededor…
            </p>
        );
    }
    if (!alrededor) return null;

    const r = resumir(alrededor);
    const porNivel = new Map<NombreNivel, number>(Object.entries(r.reparto) as [NombreNivel, number][]);
    const fraccion = (n: number) => (r.evaluadas > 0 ? n / r.evaluadas : 0);

    return (
        <section className="resumen-alrededor">
            {/* Espacios de no separación: el paréntesis no se parte en
                «(11 ×» / «11 km)» al final de la línea. */}
            <h2 className="resumen-titulo">
                {`Alrededor: ${numero(r.evaluadas, 0)} ${r.evaluadas === 1 ? "celda" : "celdas"} de 1\u00a0km ` +
                    `(${alrededor.lado}\u00a0×\u00a0${alrededor.lado}\u00a0km)`}
            </h2>
            {r.fuera > 0 && (
                <p className="resumen-fuera">
                    {r.fuera === 1
                        ? "1 celda cae fuera de España y no se evalúa."
                        : `${numero(r.fuera, 0)} celdas caen fuera de España y no se evalúan.`}
                </p>
            )}

            {/* La barra se ve; las filas se leen. Lo mismo dos veces, así que
                la barra no se anuncia. */}
            <div className="barra-reparto" aria-hidden="true">
                {escalones(alrededor.cortes).map((e) => (
                    <span
                        key={e.nombre}
                        className={`nivel-${e.nombre}`}
                        style={{ width: `${fraccion(porNivel.get(e.nombre) ?? 0) * 100}%` }}
                    />
                ))}
            </div>
            <ul className="reparto">
                {escalones(alrededor.cortes).map((e) => {
                    const n = porNivel.get(e.nombre) ?? 0;
                    return (
                        <li key={e.nombre} className={`reparto-fila nivel-${e.nombre}`}>
                            <span className="muestra-nivel" aria-hidden="true" />
                            {`${e.titulo}, ${e.umbral} · ${numero(n, 0)} ${n === 1 ? "celda" : "celdas"} · ` +
                                `${numero(Math.round(fraccion(n) * 100), 0)} %`}
                        </li>
                    );
                })}
            </ul>

            {r.maxima && (
                <p className="resumen-maxima">
                    {r.maxima.esLaConsultada
                        ? "La celda con más riesgo es la consultada."
                        : `La celda con más riesgo: ${numero(r.maxima.probabilidad, 3)}, a ` +
                          `${numero(r.maxima.distanciaKm, 0)} km al ${r.maxima.rumbo}.`}
                </p>
            )}
            {r.media !== null && <p className="resumen-media">{`Media del cuadrado: ${numero(r.media, 2)}.`}</p>}
            <p className="resumen-meteo">
                La meteorología es la misma en todo el cuadrado (la del punto consultado): lo que cambia de
                una celda a otra es el terreno, la vegetación, la humedad del suelo, la temperatura de
                superficie y el FWI.
            </p>
        </section>
    );
}
