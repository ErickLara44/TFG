import { useEffect, useRef } from "react";
import type { Alrededor, Ignicion } from "@/lib/api";
import { fechaCompleta } from "@/lib/formato";
import { resumenAntiguedad } from "@/lib/procedencia";
import Aviso from "./Aviso";
import Consulta from "./Consulta";
import EscalaRiesgo from "./EscalaRiesgo";
import HojaCondiciones from "./HojaCondiciones";
import ResumenAlrededor from "./ResumenAlrededor";

interface CollarProps {
    fecha: string;
    onFecha: (fecha: string) => void;
    punto: { lat: number; lon: number } | null;
    onPunto: (lat: number, lon: number) => void;
    ignicion: Ignicion | null;
    aviso: string | null;
    consultando: boolean;
    /** El cuadrado de alrededor: llega después que la celda, y puede fallar solo. */
    alrededor: Alrededor | null;
    calculandoAlrededor: boolean;
    avisoAlrededor: string | null;
}

/**
 * El panel: la consulta arriba, el resultado debajo y, al final, los datos con
 * los que se ha calculado.
 *
 * Solo ignicion. El bloque de avance no esta (decision M1 del 20-11-2026): iria
 * debajo de la hoja de condiciones, sin tocar nada de lo de arriba.
 */
export default function Collar(props: CollarProps) {
    const { ignicion } = props;
    const antiguedad = ignicion ? resumenAntiguedad(ignicion.variables) : null;
    const sinConsulta = !ignicion && !props.aviso && !props.consultando;

    // En una ventana estrecha el panel va encima del mapa y el resultado queda
    // lejos de donde se ha pinchado: al llegar, se trae a la vista. En una
    // ancha el panel está siempre al lado y no se mueve nada.
    const salida = useRef<HTMLDivElement>(null);
    useEffect(() => {
        if (!ignicion) return;
        if (!window.matchMedia?.("(max-width: 900px)").matches) return;
        salida.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    }, [ignicion]);

    return (
        <aside className="collar">
            <header className="marca">
                <h1>PIRA</h1>
                <p className="lema">Predicción de Ignición y Riesgo de Avance</p>
            </header>

            <Consulta
                fecha={props.fecha}
                onFecha={props.onFecha}
                punto={props.punto}
                onPunto={props.onPunto}
            />

            {/* Todo lo que cambia tras consultar va en una sola zona, que
                existe siempre: así un lector de pantalla anuncia el resultado
                cuando llega. */}
            <div className="salida" aria-live="polite" ref={salida}>
                {props.consultando && (
                    <p className="estado" role="status">
                        Consultando el modelo…
                    </p>
                )}
                {props.aviso && <Aviso mensaje={props.aviso} />}
                {sinConsulta && (
                    <p className="invitacion">
                        Pincha un punto del mapa o escribe sus coordenadas para ver el nivel de riesgo de
                        ignición de esa celda.
                    </p>
                )}

                {ignicion && (
                    <>
                        <EscalaRiesgo
                            probabilidad={ignicion.probabilidad}
                            nivel={ignicion.nivel}
                            cortes={ignicion.cortes}
                            fechaObjetivo={ignicion.fecha_objetivo}
                        />
                        {/* Qué ruta ha usado la API y hasta qué día llegan los
                            datos: la predicción es para el día siguiente. En la
                            ruta del cubo la meteorología también es de Open-Meteo,
                            y la frase lo dice: la hoja de abajo lo enseña. */}
                        <p className="origen">
                            {ignicion.ruta === "cubo"
                                ? "Datos del datacubo IberFire; la meteorología, de Open-Meteo."
                                : "Datos en vivo: meteorología de Open-Meteo y el último dato disponible de cada índice."}{" "}
                            El modelo ha visto los tres días anteriores, hasta el{" "}
                            {fechaCompleta(ignicion.ultimo_dia_ventana)}.
                        </p>
                        {/* «Datos en vivo» no puede leerse sin que se vea, junto a
                            la cifra, que parte de las lecturas tienen meses. */}
                        {antiguedad && <p className="antiguedad">{antiguedad}</p>}
                        <ResumenAlrededor
                            alrededor={props.alrededor}
                            calculando={props.calculandoAlrededor}
                            aviso={props.avisoAlrededor}
                        />
                        {/* Plegadas: con el cuadrado debajo de la cifra, las
                            13 lecturas empujaban el resumen fuera de la vista. */}
                        <details className="plegado">
                            <summary>
                                <h2 className="hoja-titulo">
                                    {`Condiciones de la celda consultada (${ignicion.variables.length} ${
                                        ignicion.variables.length === 1 ? "lectura" : "lecturas"
                                    })`}
                                </h2>
                            </summary>
                            <HojaCondiciones variables={ignicion.variables} />
                        </details>
                    </>
                )}
            </div>

            <p className="pie">
                La rejilla es la del modelo: celdas de 1 km en la proyección europea LAEA
                (EPSG:3035). Al acercar el mapa se ve girada respecto al norte.
            </p>
        </aside>
    );
}
