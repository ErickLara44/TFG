import type { Cortes, NombreNivel } from "@/lib/api";
import { fecha, numero } from "@/lib/formato";
import { bandas, tokenDe } from "@/lib/riesgo";

/** Por debajo de este ancho (en probabilidad) el nombre de la banda no cabe en el pie. */
const ANCHO_MINIMO_DEL_ROTULO = 0.12;

/**
 * Decimales de la cifra y de los cortes, los mismos en los dos sitios.
 *
 * Tres y no dos: los cortes del checkpoint (0,3248 / 0,9238 / 0,9895) están
 * tan juntos arriba que con dos 0,987 se leía «0,99 alto» junto a «extremo
 * desde 0,99». La memoria también da tres.
 */
const DECIMALES = 3;

interface EscalaProps {
    probabilidad: number;
    /** Lo dice la API. Aquí no se decide a qué nivel pertenece una probabilidad. */
    nivel: NombreNivel;
    cortes: Cortes;
    /** El día para el que se predice, en ISO. */
    fechaObjetivo: string;
}

/**
 * El foco de atencion del collar.
 *
 * No es un numero grande: es la lectura situada sobre una escala bandeada. Se
 * ve `0,670`, se ve que cae en *moderado*, y se ve a que distancia esta del
 * corte -- que es la informacion que un numero suelto esconde.
 *
 * Las bandas se dibujan con los cortes de la respuesta, que son los del
 * checkpoint, y salen muy desiguales. Es la forma real de la salida del
 * modelo. Los tres cortes se escriben debajo, porque en las bandas estrechas
 * no cabe ni el nombre.
 *
 * Solo la banda del nivel lleva color pleno; las otras tres quedan al 18%
 * sobre el fondo del panel.
 */
export default function EscalaRiesgo({ probabilidad, nivel, cortes, fechaObjetivo }: EscalaProps) {
    const lectura = numero(probabilidad, DECIMALES);
    const escala = bandas(cortes);

    return (
        <section className="bloque">
            <p className="rotulo">probabilidad de ignición el {fecha(fechaObjetivo)}</p>
            <p className="lectura">
                <span className="lectura-cifra">{lectura}</span>
                <span className="lectura-nivel" style={{ color: `var(${tokenDe(nivel)})` }}>
                    {nivel}
                </span>
            </p>

            <div
                className="escala"
                role="img"
                aria-label={`probabilidad ${lectura}, nivel ${nivel}`}
            >
                {escala.map((banda) => (
                    <div
                        key={banda.nombre}
                        className="escala-banda"
                        style={{
                            flexGrow: banda.hasta - banda.desde,
                            flexBasis: 0,
                            background: `var(${banda.token})`,
                            opacity: banda.nombre === nivel ? 1 : 0.18,
                        }}
                    />
                ))}
                <span className="escala-aguja" style={{ left: `${probabilidad * 100}%` }} />
            </div>

            <div className="escala-pie" aria-hidden="true">
                {escala.map((banda) => (
                    <span
                        key={banda.nombre}
                        className="rotulo"
                        style={{ flexGrow: banda.hasta - banda.desde, flexBasis: 0 }}
                    >
                        {banda.hasta - banda.desde >= ANCHO_MINIMO_DEL_ROTULO ? banda.corto : ""}
                    </span>
                ))}
            </div>

            <p className="rotulo escala-cortes">
                moderado desde {numero(cortes.moderado, DECIMALES)} · alto desde{" "}
                {numero(cortes.alto, DECIMALES)} · extremo desde {numero(cortes.extremo, DECIMALES)}
            </p>
        </section>
    );
}
