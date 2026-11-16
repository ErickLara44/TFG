import { NIVELES, nivelDe } from "@/lib/riesgo";
import { numero } from "@/lib/formato";

/**
 * El foco de atencion del collar.
 *
 * No es un numero grande: es la lectura situada sobre una escala bandeada. Se
 * ve `0,86`, se ve que cae en *extremo*, y se ve a que distancia esta del
 * corte -- que es la informacion que un numero suelto esconde.
 *
 * Solo la banda que marca la aguja lleva color pleno; las otras tres quedan al
 * 18% sobre el fondo del panel.
 */
export default function EscalaRiesgo({ probabilidad }: { probabilidad: number }) {
    const nivel = nivelDe(probabilidad);
    const lectura = numero(probabilidad, 2);

    return (
        <section className="bloque">
            <p className="rotulo">ignición</p>
            <p className="lectura">
                <span className="lectura-cifra">{lectura}</span>
                <span className="lectura-nivel" style={{ color: `var(${nivel.token})` }}>
                    {nivel.nombre}
                </span>
            </p>

            <div
                className="escala"
                role="img"
                aria-label={`probabilidad ${lectura}, nivel ${nivel.nombre}`}
            >
                {NIVELES.map((banda) => (
                    <div
                        key={banda.nombre}
                        className="escala-banda"
                        style={{
                            flexGrow: banda.hasta - banda.desde,
                            flexBasis: 0,
                            background: `var(${banda.token})`,
                            opacity: banda.nombre === nivel.nombre ? 1 : 0.18,
                        }}
                    />
                ))}
                <span
                    className="escala-aguja"
                    style={{ left: `${probabilidad * 100}%` }}
                />
            </div>

            <div className="escala-pie" aria-hidden="true">
                {NIVELES.map((banda) => (
                    <span
                        key={banda.nombre}
                        className="rotulo"
                        style={{ flexGrow: banda.hasta - banda.desde, flexBasis: 0 }}
                    >
                        {banda.corto}
                    </span>
                ))}
            </div>
        </section>
    );
}
