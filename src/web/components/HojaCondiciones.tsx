import type { Variable } from "@/lib/api";
import { numero } from "@/lib/formato";
import { procedencia } from "@/lib/procedencia";

/**
 * La hoja de condiciones: cada lectura con su procedencia al lado.
 *
 * Valores alineados por la coma y unidades en columna propia, para escanearla
 * en vertical como un parte de observacion. Debajo de cada lectura, de donde
 * sale y de que fecha es; cuando el dato tiene mas de unos dias, la antigüedad
 * se ve sin buscarla.
 *
 * La hoja no sabe que variables hay ni en que unidad van: pinta lo que manda
 * la API, en el orden en que lo manda. Un hueco (`valor: null`) se escribe
 * «sin dato»: no se rellena con un cero ni se esconde la fila, porque el
 * modelo tambien ha visto ese hueco.
 */
export default function HojaCondiciones({ variables }: { variables: Variable[] }) {
    const grupos: { nombre: string; filas: Variable[] }[] = [];
    for (const variable of variables) {
        const ultimo = grupos[grupos.length - 1];
        if (ultimo && ultimo.nombre === variable.grupo) ultimo.filas.push(variable);
        else grupos.push({ nombre: variable.grupo, filas: [variable] });
    }

    return (
        <section className="bloque hoja">
            {grupos.map((grupo) => (
                <div className="hoja-grupo" key={grupo.nombre}>
                    <p className="rotulo">{grupo.nombre}</p>
                    {grupo.filas.map((variable) => {
                        const origen = procedencia(variable);
                        return (
                            <div className="lectura-fila" key={variable.clave}>
                                <div className="pareja">
                                    <span className="pareja-nombre">{variable.etiqueta}</span>
                                    <span className="pareja-valor">
                                        {variable.valor === null
                                            ? "sin dato"
                                            : numero(variable.valor, variable.decimales)}
                                    </span>
                                    <span className="pareja-unidad">
                                        {variable.valor === null ? "" : variable.unidad}
                                    </span>
                                </div>
                                <p
                                    className={
                                        origen.antigua ? "procedencia procedencia-antigua" : "procedencia"
                                    }
                                >
                                    {origen.texto}
                                </p>
                            </div>
                        );
                    })}
                </div>
            ))}
        </section>
    );
}
