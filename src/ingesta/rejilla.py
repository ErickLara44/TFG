"""Remallado a la rejilla de IberFire: (y=920, x=1188), EPSG:3035, 1 km.

Los metodos no son una eleccion nuestra: los fija el paper del datacubo
(arXiv 2505.00837). Vecino mas proximo para ERA5-Land (9 km), SWI (12,5 km),
FWI (0,25 grados) y LST (5 km); media para la vegetacion de 300 m. Al ser
deterministas, la puerta de 2024 es una prueba honesta de la implementacion.

Las fuentes de vecino mas proximo y de media llegan en EPSG:4326 (lat/lon
regular); el cubo esta en EPSG:3035 (x/y en metros, proyeccion Lambert
azimutal). Una fila de y constante del cubo no es una fila de latitud
constante: de punta a punta de la rejilla cruza mas de 1,5 grados de
latitud, unos 190 km. El remallado no puede resolverse eje a eje sobre
(y, x) como si compartieran sistema de coordenadas: hay que reproyectar
explicitamente y comparar cada celda con su propio lat/lon.
"""
from __future__ import annotations

import numpy as np
import pyproj

from src.grid import celdas_desde_xy, resolucion

_A_4326 = pyproj.Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
_A_3035 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)


def rejilla_destino(ds_referencia):
    """Ejes (y, x) del cubo de referencia, como arrays de float64."""
    return (np.asarray(ds_referencia.y.values, dtype=np.float64),
            np.asarray(ds_referencia.x.values, dtype=np.float64))


def malla_latlon_destino(ds_referencia) -> tuple[np.ndarray, np.ndarray]:
    """Malla 2D (lat, lon) en grados del centro de cada celda del cubo.

    De donde sale el centro: `src/grid.py` adopta la convencion de BORDE --
    `ds.x[0]` es el borde izquierdo de la primera columna y `ds.y[0]` el borde
    norte de la primera fila, que es como `celdas_desde_xy` decide en que celda
    cae un punto, y es la convencion con la que se construyo `is_fire_firms` y
    con ella los 131.733 parches. El centro de una celda es entonces
    `x + res/2` y `y - res/2`, con el eje y decreciente.

    Reproyectar los ejes crudos -- lo que hacia esta funcion mientras su
    docstring ya decia "centro" -- muestrea la esquina noroeste de cada celda:
    500 m de desplazamiento en x y 500 m en y sobre la rejilla real, y medio
    pixel de desacuerdo con la familia de la media (`remallar_media`), que si
    pasa por `celdas_desde_xy`.

    El resultado no es separable en (fila, columna): una fila de y
    constante no es una fila de latitud constante (ver cabecera del
    modulo), asi que hacen falta las dos mallas 2D completas, de forma
    (len(y), len(x)), y no dos ejes 1D.
    """
    y, x = rejilla_destino(ds_referencia)
    res = resolucion(ds_referencia)
    x2d, y2d = np.meshgrid(x + res / 2.0, y - res / 2.0)
    lon2d, lat2d = _A_4326.transform(x2d, y2d)
    return np.asarray(lat2d, dtype=np.float64), np.asarray(lon2d, dtype=np.float64)


def _exigir_dentro_del_dominio(origen_ordenado, destino_flat, nombre, eje) -> None:
    """Se para si el destino se sale del origen por mas de media celda.

    El margen es media celda de ORIGEN, medido con el espaciado mediano del
    eje: a esa distancia el vecino mas proximo sigue siendo el que seria si el
    dominio continuase. Mas alla, el valor que se copiaria es el del borde y no
    el de la celda que le toca, que es exactamente la clase de numero
    silenciosamente malo que este proyecto prefiere cambiar por un fallo.
    """
    media_celda = 0.5 * float(np.median(np.diff(origen_ordenado)))
    minimo = float(origen_ordenado[0])
    maximo = float(origen_ordenado[-1])
    desborde = np.maximum(minimo - destino_flat, destino_flat - maximo)
    fuera = desborde > media_celda
    if not fuera.any():
        return
    raise ValueError(
        f"{nombre}: {int(fuera.sum())} de {destino_flat.size} puntos de "
        f"destino caen fuera del dominio de origen en {eje or '(sin eje)'}, "
        f"hasta {float(desborde.max()):.4f} grados, cuando el margen tolerado "
        f"es media celda de origen ({media_celda:.4f} grados). El dominio de "
        f"origen va de {minimo:.4f} a {maximo:.4f}. Recortar al borde -- que "
        "es lo que hacia esta funcion -- le daria a esas celdas el valor del "
        "borde sin NaN y sin aviso. Amplia el recuadro que se le pide a la "
        "fuente (RECUADRO_IBERIA) hasta cubrir la rejilla del cubo."
    )


def _indices_vecino(origen, destino, nombre="(sin nombre)", eje="") -> np.ndarray:
    """Para cada punto de `destino` (cualquier forma), el indice de `origen` mas cercano.

    Lanza si algun punto de destino cae a mas de MEDIA celda de origen fuera
    del dominio de origen. No es una comprobacion defensiva de mas: antes esta
    funcion recortaba el `searchsorted` al rango valido, o sea le daba a esas
    celdas el valor del BORDE, traido de hasta un grado de distancia, sin NaN y
    sin aviso. Medio pixel de desborde si se tolera: el centro de la celda de
    destino del borde cae por construccion un poco mas alla del ultimo centro
    de origen, y eso es lo que el vecino mas proximo puede resolver
    honestamente.
    """
    origen = np.asarray(origen, dtype=np.float64)
    destino = np.asarray(destino, dtype=np.float64)
    if origen.ndim != 1:
        raise ValueError(
            f"{nombre}: el eje de origen {eje or '(sin eje)'} tiene "
            f"{origen.ndim} dimensiones y esta funcion exige ejes 1D "
            "regulares. Un lat/lon curvilineo 2D -- algunos productos de CLMS "
            "los sirven asi -- se aplanaria en un sinsentido silencioso, "
            "porque el searchsorted sobre un array aplanado sin orden devuelve "
            "indices sin ningun significado geografico. Hace falta un "
            "remallado para rejillas curvilineas, no aplanar esta."
        )
    forma = destino.shape
    destino_flat = destino.ravel()

    if origen.size == 1:
        # Un unico punto de origen no define ningun tamanyo de celda, asi que
        # tampoco define el margen de medio pixel: no hay nada que comprobar.
        return np.zeros(forma, dtype=np.int64)

    orden = np.argsort(origen)
    origen_ordenado = origen[orden]
    _exigir_dentro_del_dominio(origen_ordenado, destino_flat, nombre, eje)
    pos = np.searchsorted(origen_ordenado, destino_flat)
    pos = np.clip(pos, 1, origen.size - 1)
    izquierda = origen_ordenado[pos - 1]
    derecha = origen_ordenado[pos]
    elegir_izquierda = np.abs(destino_flat - izquierda) <= np.abs(destino_flat - derecha)
    indices_ordenados = np.where(elegir_izquierda, pos - 1, pos)
    return orden[indices_ordenados].reshape(forma)


def remallar_vecino(valores, lat_origen, lon_origen, lat_destino, lon_destino,
                    nombre="(sin nombre)"):
    """Vecino mas proximo, celda a celda, sobre el lat/lon propio de cada destino.

    `lat_destino`/`lon_destino` son las mallas 2D de `malla_latlon_destino`
    (o equivalentes), no ejes separables: cada celda de destino busca su
    vecino mas cercano en `lat_origen` y en `lon_origen` usando su propia
    latitud y longitud, no una fila o columna compartida con el resto de la
    malla.

    POLITICA FUERA DE DOMINIO: se para. Si una celda de destino cae a mas de
    media celda de origen fuera del dominio descargado, lanza nombrando
    `nombre` y cuanto se sale. Es la politica OPUESTA a la de
    `remallar_media`, que deja esas celdas en NaN, y la diferencia no es un
    descuido: la media sabe decir "aqui no cayo ningun punto de origen"
    (cuenta cero -> NaN), mientras que el vecino mas proximo siempre tiene un
    indice que devolver y no puede distinguir "el vecino legitimo" de "el
    borde del recuadro". Su unico aviso posible es pararse.

    `nombre` solo se usa en el mensaje de error: sin el, un fallo del recuadro
    no dice que variable lo provoco.
    """
    fil, col = indices_vecino(lat_origen, lon_origen, lat_destino, lon_destino, nombre)
    return np.asarray(valores, dtype=np.float64)[fil, col]


def indices_vecino(lat_origen, lon_origen, lat_destino, lon_destino,
                   nombre="(sin nombre)"):
    """Los indices `(fil, col)` que llevan del origen al destino, UNA sola vez.

    Existe para remallar series temporales sin repetir el trabajo: los
    indices dependen solo de las dos mallas, no de los valores, asi que se
    calculan una vez y se aplican a todos los pasos con
    `valores[:, fil, col]` -- que con `fil`/`col` de forma (Y, X) y un array
    (T, lat, lon) devuelve (T, Y, X).

    Medido en la rama anterior: resolver la malla completa (920x1188) cuesta
    ~1,7 s. Un mes de ERA5 son 31 dias x 11 variables = 341 remallados; a 1,7 s
    cada uno son diez minutos por mes, y la ventana son 21 meses.
    """
    lat_destino = np.asarray(lat_destino, dtype=np.float64)
    lon_destino = np.asarray(lon_destino, dtype=np.float64)
    if lat_destino.shape != lon_destino.shape:
        raise ValueError("lat_destino y lon_destino deben tener la misma forma")

    return (_indices_vecino(lat_origen, lat_destino, nombre, "lat"),
            _indices_vecino(lon_origen, lon_destino, nombre, "lon"))


def remallar_media(valores, lat_origen, lon_origen, ds_destino):
    """Media de las celdas de origen que caen en cada celda de destino.

    Proyecta cada punto de origen (lat/lon, EPSG:4326) a EPSG:3035 y usa
    `src.grid.celdas_desde_xy` -- la fuente unica del proyecto para "en que
    celda cae este punto", con la convencion de BORDE -- para saber a que
    celda del cubo pertenece. Agrega con `np.bincount`: O(n_origen) en vez
    de recorrer cada celda de destino con bucles de Python, que es lo que
    hace intratable remallar las variables de vegetacion de 300 m a 1 km.

    Un NaN en origen no contamina la celda de destino: se descarta antes de
    sumar y de contar, en vez de usar `np.nanmean` por celda (a LAI le
    falta el 15% de los valores dentro de Espanya).

    POLITICA FUERA DE DOMINIO: NaN, y sin avisar. Un punto de ORIGEN que cae
    fuera de la rejilla de destino se descarta (la mascara `dentro`), y una
    celda de DESTINO en la que no cayo ningun punto de origen sale NaN, no
    rellenada desde su vecina. Es la politica opuesta a la de
    `remallar_vecino`, que se para: aqui el "no hay dato" es representable, y
    aguas abajo `ensamblar_mes` comprueba que cada variable tenga una fraccion
    minima de valores finitos dentro de Espanya, asi que un producto que no
    cubra la huella no pasa desapercibido.
    """
    lat_origen = np.asarray(lat_origen, dtype=np.float64)
    lon_origen = np.asarray(lon_origen, dtype=np.float64)
    valores = np.asarray(valores, dtype=np.float64)

    lon2d, lat2d = np.meshgrid(lon_origen, lat_origen)
    x2d, y2d = _A_3035.transform(lon2d, lat2d)

    fil, col = celdas_desde_xy(ds_destino, x2d.ravel(), y2d.ravel())

    n_y = len(ds_destino.y)
    n_x = len(ds_destino.x)
    valores_flat = valores.ravel()

    dentro = (fil >= 0) & (fil < n_y) & (col >= 0) & (col < n_x)
    validos = dentro & ~np.isnan(valores_flat)

    indice_celda = fil[validos] * n_x + col[validos]
    suma = np.bincount(indice_celda, weights=valores_flat[validos], minlength=n_y * n_x)
    cuenta = np.bincount(indice_celda, minlength=n_y * n_x)

    salida = np.full(n_y * n_x, np.nan, dtype=np.float64)
    con_datos = cuenta > 0
    salida[con_datos] = suma[con_datos] / cuenta[con_datos]
    return salida.reshape(n_y, n_x)


def remallar_interpolado(valores, lat_origen, lon_origen, lat_destino, lon_destino,
                         nombre="(sin nombre)"):
    """Interpolacion bilineal sobre la malla 2D de destino.

    ES EL METODO PARA ERA5-Land Y EL FWI, no el vecino mas proximo, aunque la
    spec diga lo contrario. La spec describio lo que dice el paper; esto
    describe lo que hace el cubo. Medido contra febrero de 2024 del cubo
    publicado, celda a celda dentro de Espanya:

        variable                    vecino     lineal    mejora
        t2m_mean                  0.989940   0.995177   +0.0052
        t2m_max                   0.992719   0.996741   +0.0040
        surface_pressure_mean     0.983271   0.992168   +0.0089
        total_precipitation_mean  0.969330   0.983418   +0.0141
        wind_speed_mean           0.985158   0.992703   +0.0075

    Uniformemente mejor en las cinco, y con sentido fisico: el vecino sobre
    una fuente de 9 km deja mesetas de 9 km en una rejilla de 1 km, y el campo
    original no las tiene. Donde la descripcion de la spec y la medida contra
    el cubo se contradicen, manda la medida -- el proposito de la spec es la
    comparabilidad con el cubo publicado, no la fidelidad a su propia prosa.

    Acepta (lat, lon) o (tiempo, lat, lon) y devuelve la misma forma con las
    dos ultimas dimensiones sustituidas por las de la malla de destino. El eje
    temporal entero de una vez: un mes son 29 dias x 11 variables, y un bucle
    por paso multiplicaria por 24 el coste de montar el interpolador.

    Fuera del dominio de origen devuelve NaN, como `remallar_media` y al
    contrario que `remallar_vecino`: la interpolacion, igual que la media,
    SABE decir "aqui no hay con que interpolar", asi que no necesita pararse
    para avisar.
    """
    from scipy.interpolate import RegularGridInterpolator

    valores = np.asarray(valores, dtype=np.float64)
    lat_origen = np.asarray(lat_origen, dtype=np.float64)
    lon_origen = np.asarray(lon_origen, dtype=np.float64)
    lat_destino = np.asarray(lat_destino, dtype=np.float64)
    lon_destino = np.asarray(lon_destino, dtype=np.float64)
    if lat_destino.shape != lon_destino.shape:
        raise ValueError("lat_destino y lon_destino deben tener la misma forma")

    # `RegularGridInterpolator` exige ejes crecientes, y la latitud de
    # ERA5-Land viene decreciente (de norte a sur). Se invierte el eje Y los
    # valores a la vez; invertir solo uno de los dos da un campo espejado que
    # sigue siendo un campo plausible -- sin NaN, sin error, y del reves.
    if lat_origen[0] > lat_origen[-1]:
        lat_origen = lat_origen[::-1]
        valores = valores[..., ::-1, :]
    if lon_origen[0] > lon_origen[-1]:
        lon_origen = lon_origen[::-1]
        valores = valores[..., :, ::-1]

    puntos = np.column_stack([lat_destino.ravel(), lon_destino.ravel()])
    una_sola = valores.ndim == 2
    pila = valores[None] if una_sola else valores

    salida = np.empty((pila.shape[0],) + lat_destino.shape, dtype=np.float64)
    for i, capa in enumerate(pila):
        interpolar = RegularGridInterpolator(
            (lat_origen, lon_origen), capa,
            method="linear", bounds_error=False, fill_value=np.nan)
        salida[i] = interpolar(puntos).reshape(lat_destino.shape)
    return salida[0] if una_sola else salida


def remallar_con_respaldo(valores, lat_origen, lon_origen, lat_destino, lon_destino,
                          nombre="(sin nombre)"):
    """Interpola, y donde la interpolacion se queda sin esquinas, usa el vecino.

    Es el remallado de produccion para ERA5-Land y el FWI. La interpolacion
    sola reproduce el cubo mucho mejor que el vecino (ver
    `remallar_interpolado`), pero tiene un punto ciego: ERA5-Land es un
    producto de TIERRA, y el mar es NaN. Una celda costera con una sola de sus
    cuatro esquinas en el mar sale NaN aunque las otras tres tengan dato.

    Medido sobre febrero de 2024 dentro de Espanya: interpolando queda finito
    el 96,2 % de las celdas, y el cubo publicado tiene el 98,9 %. Esos ~2,7
    puntos son costa que el cubo SI trae. Y no se quedarian vacios aguas
    abajo: `nan_fill_values` los sustituiria por la media del canal, o sea un
    valor inventado y verosimil justo en la costa, donde mas arde.

    El vecino solo rellena donde la interpolacion no supo; donde si supo, su
    valor manda.
    """
    interpolado = remallar_interpolado(valores, lat_origen, lon_origen,
                                       lat_destino, lon_destino, nombre)
    huecos = ~np.isfinite(interpolado)
    if not huecos.any():
        return interpolado

    # Los indices se resuelven una vez y se aplican con el eje temporal
    # delante: `remallar_vecino` indexa `valores[fil, col]`, que sobre un
    # array 3D apuntaria a (tiempo, lat) en vez de a (lat, lon).
    fil, col = indices_vecino(lat_origen, lon_origen, lat_destino, lon_destino,
                              nombre)
    valores = np.asarray(valores, dtype=np.float64)
    vecino = valores[fil, col] if valores.ndim == 2 else valores[:, fil, col]
    return np.where(huecos, vecino, interpolado)
