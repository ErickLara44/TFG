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
 * Origen real de la rejilla: `x[0]` e `y[0]` de IberFire.nc.
 *
 *     x[:4]  [2674734.3466 2675734.3466 2676734.3466 ...]
 *     y[:4]  [2492195.9911 2491195.9911 2490195.9911 ...]
 *
 * Se leen como el borde oeste y el borde norte de la celda (0,0), no como su
 * centro: es la convención de BORDE de src/grid.py, con la que se construyó la
 * etiqueta de FIRMS y con la que la API elige el parche que evalúa.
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
 * Es el `floor` de `celdas_desde_xy` en src/grid.py, la misma cuenta con la
 * que la API elige el parche. Redondear (la celda más cercana por su centro)
 * daría otra convención: se llevan media celda y no se pueden mezclar.
 */
export function indiceCelda(lat: number, lon: number): { col: number; fil: number } {
    const [x, y] = aLAEA(lon, lat);
    return {
        col: Math.floor((x - ORIGEN_X) / RES),
        fil: Math.floor((ORIGEN_Y - y) / RES), // el eje y decrece
    };
}

/**
 * Esquinas de la celda `(fil, col)` en `[lat, lon]`, anillo cerrado de 5 puntos.
 *
 * Mismo orden que el `cell_bounds` de la API para que las dos formas de
 * obtener la casilla se puedan comparar en un test. La usan la celda pinchada
 * y las 121 del cuadrado de alrededor, que llegan de la API por índice.
 */
export function bordesDeIndice(fil: number, col: number): [number, number][] {
    const oeste = ORIGEN_X + col * RES;
    const norte = ORIGEN_Y - fil * RES;

    const esquinas: [number, number][] = [
        [oeste, norte - RES],
        [oeste, norte],
        [oeste + RES, norte],
        [oeste + RES, norte - RES],
    ].map(([x, y]) => {
        const [lon4326, lat4326] = a4326(x, y);
        return [lat4326, lon4326] as [number, number];
    });

    return [...esquinas, esquinas[0]];
}

/** Esquinas de la celda que contiene el punto. Ver `bordesDeIndice`. */
export function bordesCelda(lat: number, lon: number): [number, number][] {
    const { col, fil } = indiceCelda(lat, lon);
    return bordesDeIndice(fil, col);
}

/** Centro de la celda `(fil, col)` en `[lat, lon]`. */
export function centroDeIndice(fil: number, col: number): [number, number] {
    const [lon4326, lat4326] = a4326(ORIGEN_X + (col + 0.5) * RES, ORIGEN_Y - (fil + 0.5) * RES);
    return [lat4326, lon4326];
}

/**
 * Centro de la celda en `[lat, lon]`.
 *
 * Es el centro de la casilla que evalúa el modelo, no el punto pinchado: lo
 * consultado es la celda, y la marca que la señala a zoom bajo tiene que caer
 * dentro del polígono que se ve al acercar.
 */
export function centroCelda(lat: number, lon: number): [number, number] {
    const { col, fil } = indiceCelda(lat, lon);
    return centroDeIndice(fil, col);
}

/**
 * Paso de la malla según el zoom, en metros.
 *
 * Por debajo de z9 no se dibuja: a esa escala 25 km son unos pocos píxeles y
 * la malla deja de ser una rejilla para ser una trama gris encima del mapa.
 * Los tres pasos son múltiplos entre sí y comparten origen, así que las líneas
 * de 5 km son un subconjunto de las de 1 km y la malla no salta al cambiar de
 * zoom: sólo se aclara.
 */
export function pasoParaZoom(zoom: number): number | null {
    if (zoom >= 13) return 1000;
    if (zoom >= 11) return 5000;
    if (zoom >= 9) return 25000;
    return null;
}
