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

/** ISO (`2024-08-14`) a la forma corta con barras (`14/08/2024`). */
export function fecha(iso: string): string {
    const [anyo, mes, dia] = iso.split("-");
    return `${dia}/${mes}/${anyo}`;
}

/**
 * Las fechas escritas. Se formatean en UTC a proposito: un ISO sin hora es un
 * dia, no un instante, y leido en la zona del navegador se corre al dia
 * anterior al oeste de Greenwich.
 */
function escrita(iso: string, opciones: Intl.DateTimeFormatOptions): string {
    const dia = new Date(`${iso}T00:00:00Z`);
    // `format` lanza con una fecha inválida, y aquí no hay barrera de errores:
    // una fecha mal formada en la respuesta dejaría la página en blanco. Se
    // enseña tal cual ha llegado.
    if (Number.isNaN(dia.getTime())) return iso;
    return new Intl.DateTimeFormat(LOCALE, { ...opciones, timeZone: "UTC" }).format(dia);
}

/** `sábado, 10 de agosto de 2024`: la fecha de la prediccion, junto a la cifra. */
export function fechaLarga(iso: string): string {
    return escrita(iso, { weekday: "long", day: "numeric", month: "long", year: "numeric" });
}

/** `9 de agosto de 2024`: para dentro de una frase. */
export function fechaCompleta(iso: string): string {
    return escrita(iso, { day: "numeric", month: "long", year: "numeric" });
}

/** `9 ago 2024`: la fecha de un dato, en su procedencia. */
export function fechaCorta(iso: string): string {
    return escrita(iso, { day: "numeric", month: "short", year: "numeric" });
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
