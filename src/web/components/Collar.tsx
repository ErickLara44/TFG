import type { Ignicion } from "@/lib/api";
import { fecha as fechaLegible } from "@/lib/formato";
import { resumenAntiguedad } from "@/lib/procedencia";
import Aviso from "./Aviso";
import Consulta from "./Consulta";
import EscalaRiesgo from "./EscalaRiesgo";
import HojaCondiciones from "./HojaCondiciones";

interface CollarProps {
    fecha: string;
    onFecha: (fecha: string) => void;
    punto: { lat: number; lon: number } | null;
    onPunto: (lat: number, lon: number) => void;
    ignicion: Ignicion | null;
    aviso: string | null;
    consultando: boolean;
}

/**
 * El collar de una hoja cartografica lleva leyenda, escala, proyeccion y
 * fuente en el margen. Esta columna es ese collar.
 *
 * Cuando no hay consulta hecha, la mitad inferior queda vacia. Es correcto y
 * no se rellena: no hay nada que decir todavia.
 *
 * Solo ignicion. El bloque de avance del diseno del 21-09 no esta (decision
 * M1 del 20-11-2026): iria debajo de la hoja de condiciones, tras otro filete,
 * sin tocar nada de lo de arriba.
 */
export default function Collar(props: CollarProps) {
    const { ignicion } = props;
    const antiguedad = ignicion ? resumenAntiguedad(ignicion.variables) : null;

    return (
        <aside className="collar">
            <header className="marca">
                <h1>IberFire</h1>
                <p className="rotulo">riesgo de ignición</p>
            </header>

            <hr className="filete" />

            <Consulta
                fecha={props.fecha}
                onFecha={props.onFecha}
                punto={props.punto}
                onPunto={props.onPunto}
            />

            <hr className="filete" />

            {props.consultando && <p className="rotulo">consultando el modelo…</p>}

            {props.aviso && <Aviso mensaje={props.aviso} />}

            {ignicion && (
                <>
                    <EscalaRiesgo
                        probabilidad={ignicion.probabilidad}
                        nivel={ignicion.nivel}
                        cortes={ignicion.cortes}
                        fechaObjetivo={ignicion.fecha_objetivo}
                    />
                    {/* Qué ruta ha usado la API, y hasta qué día llegan los
                        datos: la predicción es para el día siguiente. */}
                    <p className="rotulo ruta">
                        {ignicion.ruta === "cubo" ? "datos del cubo" : "datos en vivo"} · ventana
                        hasta el {fechaLegible(ignicion.ultimo_dia_ventana)}
                    </p>
                    {/* «datos en vivo» no puede leerse sin que se vea, junto a
                        la cifra, que parte de las lecturas tienen meses. */}
                    {antiguedad && (
                        <p className="procedencia procedencia-antigua antiguedad">{antiguedad}</p>
                    )}
                    <hr className="filete" />
                    <HojaCondiciones variables={ignicion.variables} />
                </>
            )}

            <div className="vacio" />
        </aside>
    );
}
