"""Fuente unica de la georreferenciacion: de coordenadas EPSG:3035 a celda.

Existe por la misma razon que src/features.py: habia dos implementaciones de la
misma pregunta, y diferian en media celda.

    src/firms.py            floor((x - x0) / res)      convencion de BORDE
    src/api/data_fetcher.py argmin(|x - ds.x|)         convencion de CENTRO

Se adopta la de BORDE. No porque este demostrado que ds.x son bordes -- los
atributos del datacubo no lo dicen: geospatial_x_min coincide con x[0], asi que
se escribieron desde las coordenadas -- sino porque es la que construyo la
etiqueta is_fire_firms y, con ella, los 131.733 parches. Cambiarla los
invalidaria.

Medida que acota el riesgo: la correlacion cruzada de is_fire_firms contra el
is_fire del datacubo sobre los 12 dias mas activos tiene el pico en (0,0), con
3.161 celdas coincidentes frente a 2.675-2.875 en los ocho vecinos. No hay
desplazamiento de celda entera. Un sesgo sub-celda no es resoluble asi y queda
declarado como limitacion en la memoria.
"""
from __future__ import annotations

import numpy as np

# La rejilla de IberFire (EPSG:3035, celdas de 1 km), tal como la lleva
# `data/datacube_static.nc`: `x[0]` es el borde oeste y `y[0]` el borde norte.
# Los usa quien escribe sobre esa rejilla sin abrir el cubo para saber si unos
# ejes son los suyos (`src/ingesta/recorte_clms.py`); la web tiene los mismos
# valores en `src/web/lib/laea.ts`.
ORIGEN_X = 2674734.3466
ORIGEN_Y = 2492195.9911
RES = 1000.0
FILAS, COLUMNAS = 920, 1188


def resolucion(ds) -> float:
    """Resolucion en metros, exigiendo lo que `celdas_desde_xy` asume en silencio.

    Publica porque `src/ingesta/rejilla.py` la necesita para colocar el centro
    de cada celda (`x + res/2`, `y - res/2`) sin volver a deducir el tamanyo de
    celda por su cuenta: media celda de desacuerdo entre dos modulos es
    exactamente el defecto que este fichero existe para evitar.

    R20: antes esto solo leia `ds.x` y la formula de `fil` asumia el eje y
    decreciente en un comentario, sin comprobar ninguna de las dos cosas --
    el patron de "valor por defecto plausible" que este proyecto prohibe,
    solo que aqui el valor por defecto era una fila equivocada devuelta sin
    avisar. La prueba de que fallaba solo por suerte: la rejilla sintetica
    de tests/conftest.py tenia el eje y creciente y esto no lo detecto nada
    hasta que numpy exploto con "negative dimensions are not allowed" en
    otro modulo, muy lejos de la causa real.
    """
    res_x = float(abs(float(ds.x[1]) - float(ds.x[0])))
    res_y = float(abs(float(ds.y[1]) - float(ds.y[0])))

    if not (float(ds.y[1]) < float(ds.y[0])):
        raise ValueError(
            "src.grid asume que el eje y DECRECE (ds.y[0] es el borde norte), "
            "porque asi esta construido el datacubo de IberFire y asi se "
            "construyo la etiqueta is_fire_firms sobre el (ver cabecera de "
            f"este modulo). Este dataset tiene ds.y[0]={float(ds.y[0])!r} y "
            f"ds.y[1]={float(ds.y[1])!r}, que no decrece. Si es una rejilla "
            "sintetica o de otra fuente, invierte su eje y para que decrezca "
            "antes de llamar a celdas_desde_xy/celda_desde_xy; no cambies "
            "este modulo para aceptar el otro sentido, porque cambiarias la "
            "convencion para el resto de llamantes que si leen el datacubo "
            "real."
        )

    if abs(res_x - res_y) > 1e-6:
        raise ValueError(
            f"la resolucion en x ({res_x!r} m) y en y ({res_y!r} m) no "
            "coinciden. celdas_desde_xy usa una unica `res` para los dos "
            "ejes; con resoluciones distintas la fila o la columna saldrian "
            "mal en el eje mas fino, en silencio. Revisa como se genero "
            "este dataset (o la rejilla sintetica del test) en vez de forzar "
            "aqui una de las dos resoluciones."
        )

    return res_x


def celdas_desde_xy(ds, x, y):
    """(fil, col) para arrays de coordenadas EPSG:3035. No recorta al dominio."""
    res = resolucion(ds)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    col = np.floor((x - float(ds.x[0])) / res).astype(np.int64)
    fil = np.floor((float(ds.y[0]) - y) / res).astype(np.int64)  # el eje y decrece
    return fil, col


def celda_desde_xy(ds, x: float, y: float) -> tuple[int, int]:
    """(fil, col) para un punto. Misma convencion que la version vectorizada."""
    fil, col = celdas_desde_xy(ds, np.array([x]), np.array([y]))
    return int(fil[0]), int(col[0])
