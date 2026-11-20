import type { Variable } from "@/lib/api";
import { numero } from "@/lib/formato";
import { nombreDe } from "@/lib/nombres";
import { procedencia, procedenciaDeGrupo } from "@/lib/procedencia";

/**
 * Las lecturas de la celda consultada, agrupadas como las manda la API.
 *
 * Son los datos con los que se ha calculado la cifra, cada uno con su
 * procedencia. Si todo un grupo sale de la misma fuente y del mismo día, la
 * procedencia se escribe una vez junto al nombre del grupo; si no, en cada
 * fila. Un dato viejo se marca siempre en su fila.
 */
export default function HojaCondiciones({ variables }: { variables: Variable[] }) {
    const grupos: { nombre: string; filas: Variable[] }[] = [];
    for (const variable of variables) {
        const ultimo = grupos[grupos.length - 1];
        if (ultimo && ultimo.nombre === variable.grupo) ultimo.filas.push(variable);
        else grupos.push({ nombre: variable.grupo, filas: [variable] });
    }

    return (
        <section className="hoja">
            <h2 className="hoja-titulo">Condiciones de la celda</h2>
            {grupos.map((grupo) => {
                const comun = procedenciaDeGrupo(grupo.filas);
                return (
                    <div className="hoja-grupo" key={grupo.nombre}>
                        <h3 className="grupo-cabecera">
                            <span className="grupo-titulo">
                                {grupo.nombre.charAt(0).toUpperCase() + grupo.nombre.slice(1)}
                            </span>
                            {comun && <span className="grupo-procedencia">{comun}</span>}
                        </h3>
                        <dl className="hoja-filas">
                            {grupo.filas.map((variable) => {
                                const origen = procedencia(variable);
                                return (
                                    <div className="lectura-fila" key={variable.clave}>
                                        <dt className="pareja-nombre">{nombreDe(variable)}</dt>
                                        <dd className="pareja">
                                            <span className="pareja-valor">
                                                {variable.valor === null
                                                    ? "sin dato"
                                                    : numero(variable.valor, variable.decimales)}
                                            </span>{" "}
                                            <span className="pareja-unidad">
                                                {variable.valor === null ? "" : variable.unidad}
                                            </span>
                                        </dd>
                                        {!comun && (
                                            <dd
                                                className={
                                                    origen.antigua
                                                        ? "procedencia procedencia-antigua"
                                                        : "procedencia"
                                                }
                                            >
                                                {origen.texto}
                                            </dd>
                                        )}
                                    </div>
                                );
                            })}
                        </dl>
                    </div>
                );
            })}
        </section>
    );
}
