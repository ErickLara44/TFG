import proj4 from "proj4";

/**
 * La rejilla de IberFire en el navegador.
 *
 * EPSG:3035 (Lambert Azimuthal Equal Area, ETRS89) es la proyección del
 * datacubo. Sobre la Península cae girada respecto al norte, y esa inclinación
 * es la que hace que la malla tenga que dibujarse proyectada de verdad y no
 * como una trama recta.
 */
export const EPSG3035 =
    "+proj=laea +lat_0=52 +lon_0=10 +x_0=4321000 +y_0=3210000 " +
    "+ellps=GRS80 +towgs84=0,0,0,0,0,0,0 +units=m +no_defs";

/**
 * Origen real de la rejilla: el centro de la celda (0,0) de IberFire.nc.
 *
 *     x[:4]  [2674734.3466 2675734.3466 2676734.3466 ...]
 *     y[:4]  [2492195.9911 2491195.9911 2490195.9911 ...]
 *
 * NO son kilómetros redondos, y no se pueden redondear: hacerlo desplaza la
 * malla 734,35 m en x y 195,99 m en y respecto a las celdas que el modelo
 * evalúa. La malla saldría recta, bonita y falsa.
 */
export const ORIGEN_X = 2674734.3466;
export const ORIGEN_Y = 2492195.9911;
export const RES = 1000;

const proyeccion = proj4("EPSG:4326", EPSG3035);

/** Grados a metros LAEA. Ojo al orden: (lon, lat), como en proj4 y GeoJSON. */
export function aLAEA(lon: number, lat: number): [number, number] {
    const [x, y] = proyeccion.forward([lon, lat]);
    return [x, y];
}

/** Metros LAEA a grados, devueltos como (lon, lat). */
export function a4326(x: number, y: number): [number, number] {
    const [lon, lat] = proyeccion.inverse([x, y]);
    return [lon, lat];
}

/**
 * Índice de la celda que el modelo evalúa para un punto.
 *
 * Es la celda MÁS CERCANA por su centro, que es lo que hace
 * `argmin |ds.x − x_3035|` en src/api/data_fetcher.py. No es lo mismo que el
 * `floor` con el que se construyó la etiqueta de FIRMS: esas dos convenciones
 * se llevan media celda y no se pueden mezclar.
 */
export function indiceCelda(lat: number, lon: number): { col: number; fil: number } {
    const [x, y] = aLAEA(lon, lat);
    return {
        col: Math.round((x - ORIGEN_X) / RES),
        fil: Math.round((ORIGEN_Y - y) / RES),
    };
}

/**
 * Esquinas de la celda en `[lat, lon]`, anillo cerrado de 5 puntos.
 *
 * Mismo orden que el `cell_bounds` de la API para que las dos formas de
 * obtener la casilla se puedan comparar en un test.
 */
export function bordesCelda(lat: number, lon: number): [number, number][] {
    const { col, fil } = indiceCelda(lat, lon);
    const centroX = ORIGEN_X + col * RES;
    const centroY = ORIGEN_Y - fil * RES;
    const mitad = RES / 2;

    const esquinas: [number, number][] = [
        [centroX - mitad, centroY - mitad],
        [centroX - mitad, centroY + mitad],
        [centroX + mitad, centroY + mitad],
        [centroX + mitad, centroY - mitad],
    ].map(([x, y]) => {
        const [lon4326, lat4326] = a4326(x, y);
        return [lat4326, lon4326] as [number, number];
    });

    return [...esquinas, esquinas[0]];
}
