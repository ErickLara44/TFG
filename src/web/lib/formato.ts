/**
 * Todo el formato numérico de la interfaz pasa por aquí.
 *
 * Decimales con coma y millares con punto. Un `toFixed()` suelto en un
 * componente devuelve "0.86" y rompe la convención sin que nadie lo note,
 * así que el formato vive en un sitio y se prueba en un sitio.
 */
const LOCALE = "es-ES";

export function numero(valor: number, decimales: number): string {
    return valor.toLocaleString(LOCALE, {
        minimumFractionDigits: decimales,
        maximumFractionDigits: decimales,
        useGrouping: true,
    });
}

/** ISO (`2024-08-14`) a la forma que se lee en el collar (`14/08/2024`). */
export function fecha(iso: string): string {
    const [anyo, mes, dia] = iso.split("-");
    return `${dia}/${mes}/${anyo}`;
}

/**
 * Texto de un campo a coordenada.
 *
 * Acepta coma —que es como se escribe un decimal en español— y punto, que es
 * lo que pega quien copia de otro mapa. Devuelve `null` y no `NaN`: un `NaN`
 * viaja callado hasta la petición y vuelve como un error del backend sobre
 * coordenadas fuera de la Península, que no es lo que ha pasado.
 */
export function coordenadaDesde(texto: string): number | null {
    const valor = Number.parseFloat(texto.trim().replace(",", "."));
    return Number.isFinite(valor) ? valor : null;
}
