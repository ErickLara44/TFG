"""Muestras de propagacion construidas sobre el inventario de area quemada de EFFIS.

La unidad de muestra es UN incendio, no un dia. La etiqueta son las celdas que
ese incendio quemo y que no ardian todavia: las casillas nuevas.

El porque esta en docs/auditoria_propagacion.md y en la spec
docs/superpowers/specs/2026-09-23-modelo-y-protocolo-propagacion-design.md.
"""
import numpy as np
import pandas as pd

from src.features import inventario_clc, retardo_dias


def etiqueta_casillas_nuevas(huella: np.ndarray, fuego_hoy: np.ndarray) -> np.ndarray:
    """Las celdas de la huella del incendio que hoy no arden todavia."""
    return huella & ~fuego_hoy


def mascara_de_evaluacion(fuego_hoy: np.ndarray, sin_dato: np.ndarray = None) -> np.ndarray:
    """Las celdas sobre las que tiene sentido puntuar.

    Fuera quedan las que ya arden —acertarlas no es predecir propagacion— y
    aquellas cuyo valor hemos tenido que rellenar: una celda inventada no puede
    puntuar ni a favor ni en contra.
    """
    ok = ~fuego_hoy
    if sin_dato is not None:
        ok = ok & ~sin_dato
    return ok


def centro_de_incendio(ys: np.ndarray, xs: np.ndarray, detectadas: np.ndarray):
    """Centroide de las celdas del perimetro que el satelite ve arder hoy.

    Lanza si no hay ninguna. Un incendio sin deteccion dentro de su propio
    perimetro no se puede centrar, y centrarlo en el medio del mapa es el
    fallback silencioso que esta funcion existe para no repetir.
    """
    if not np.any(detectadas):
        raise ValueError(
            "el perimetro no tiene ninguna deteccion de fuego dentro: "
            "la muestra se descarta, no se centra en otro sitio"
        )
    return int(ys[detectadas].mean()), int(xs[detectadas].mean())


def cabe_en_ventana(ys: np.ndarray, xs: np.ndarray, cy: int, cx: int, radio: int) -> bool:
    """El perimetro entero cae dentro de la ventana centrada en (cy, cx)."""
    return bool(np.all(np.abs(ys - cy) < radio) and np.all(np.abs(xs - cx) < radio))


def split_del_anyo(anyo: int) -> str:
    """El split temporal del proyecto. Un anyo fuera de rango no existe."""
    if anyo <= 2020:
        return "train"
    if anyo <= 2022:
        return "val"
    return "test"


def ventana_dentro_del_raster(cy: int, cx: int, radio: int, forma) -> bool:
    """La ventana entera cae dentro del mapa.

    Rellenar con ceros lo que sobresale inventaria terreno donde no lo hay:
    elevacion 0 m y combustible 0 en celdas que no existen. La muestra se
    descarta. Medido: afecta a 7 de los 3533 incendios de EFFIS.
    """
    alto, ancho = forma
    return bool(cy - radio >= 0 and cx - radio >= 0
                and cy + radio <= alto and cx + radio <= ancho)


def construir_indice(effis, fuego_en, radio: int = 16, *, forma, cubre=None):
    """Convierte el inventario de EFFIS en muestras utilizables.

    `fuego_en(t)` devuelve la mascara `is_fire` completa de ese paso de tiempo.
    `forma` es (alto, ancho) del raster, y es obligatoria: olvidarla es como la
    primera corrida completa reviento, con isel devolviendo 30 filas de 32.

    Devuelve `(muestras, descartes)`. Los descartes se CUENTAN por motivo: una
    muestra que desaparece sin dejar rastro es una muestra sobre la que nadie
    sabe si se entreno.

    `cubre(t0)` es opcional: con el estado de FIRMS decide si todo el contexto
    cae dentro de su periodo. Si no, la muestra se descarta con motivo propio y
    NO como `sin_deteccion`: no es que el satelite no viera nada, es que no
    habia satelite que mirar.
    """
    muestras = []
    descartes = {"sin_deteccion": 0, "no_cabe": 0, "fuera_del_raster": 0,
                 "fuera_del_periodo_firms": 0}

    for fire_id, d in effis.groupby("fire_id", sort=True):
        t = int(d["t_idx"].iloc[0])
        ys = d["y_idx"].to_numpy()
        xs = d["x_idx"].to_numpy()

        # Antes de pedir la mascara: fuera del periodo, fuego_en(t) no existe.
        if cubre is not None and not cubre(t):
            descartes["fuera_del_periodo_firms"] += 1
            continue
        detectadas = fuego_en(t)[ys, xs]

        # Se comprueba antes de llamar en vez de atrapar la excepcion: un
        # try/except alrededor de logica de control es como se cuelan los
        # descartes silenciosos que esta funcion existe para contar.
        if not detectadas.any():
            descartes["sin_deteccion"] += 1
            continue
        cy, cx = centro_de_incendio(ys, xs, detectadas)

        if not cabe_en_ventana(ys, xs, cy, cx, radio):
            descartes["no_cabe"] += 1
            continue

        if not ventana_dentro_del_raster(cy, cx, radio, forma):
            descartes["fuera_del_raster"] += 1
            continue

        muestras.append({
            "fire_id": int(fire_id),
            "t_idx": t,
            "centro": (cy, cx),
            "celdas": (ys, xs),
            "anyo": int(d["year"].iloc[0]),
            "split": split_del_anyo(int(d["year"].iloc[0])),
        })

    return muestras, descartes


# ---------------------------------------------------------------------------
# Relleno de huecos
#
# Medido sobre 40 ventanas reales de EFFIS: 11 de los 23 canales traen NaN, los
# siete meteorologicos en el 2,344 % de las celdas-dia, y 9 de cada 40 ventanas
# tienen al menos uno. La mitad de esos huecos cae DENTRO de is_spain y esta
# disperso por el interior: no son celdas de mar.
#
# Se rellena con la MEDIA de cada canal, que tras normalizar es exactamente 0.
# No se usa `src.features.nan_fill_values` porque devuelve 0,0 en los 23 canales
# de propagacion —el unico marcado nan_neutral es LAI, que no esta en
# SPREAD_FEATURES— y eso pondria elevacion a 0 m y LST a 0 K.
# ---------------------------------------------------------------------------


def relleno_por_canal(canales: list, stats: dict) -> np.ndarray:
    """Valor de relleno de cada canal, en unidades crudas: su media.

    Lanza si falta alguno. Inventarse un relleno es un valor por defecto
    plausible, que es justo lo que las restricciones del proyecto prohiben.
    """
    faltan = [c for c in canales if c not in stats]
    if faltan:
        raise KeyError(
            f"sin estadisticas para rellenar huecos en {faltan}. "
            f"Regenera con: scripts/compute_spread_stats.py --end-year 2020"
        )
    return np.array([float(stats[c]["mean"]) for c in canales], dtype=np.float32)


def rellenar_huecos(x: np.ndarray, relleno: np.ndarray):
    """Sustituye los NaN por la media de SU canal. Devuelve `(x, cuantas)`.

    `x` es (T, C, H, W) y `relleno` tiene un valor por canal. Se cuenta cuantas
    celdas se han rellenado: un hueco que nadie cuenta deja un conjunto de
    entrenamiento que nadie conoce.
    """
    huecos = np.isnan(x)
    if not huecos.any():
        return x, 0
    forma = (1, x.shape[1]) + (1,) * (x.ndim - 2)
    return np.where(huecos, relleno.reshape(forma), x), int(huecos.sum())


def comprobar_relleno(rellenadas: int, total: int, umbral: float) -> None:
    """Aborta si se ha rellenado mas de `umbral` del tensor.

    El volumen externo tiene el mapa de objetos de APFS danyado y `torch.load`
    no detecta su corrupcion. Una muestra que llega medio vacia no se entrena:
    se para y se dice cuanto.
    """
    fraccion = rellenadas / total if total else 0.0
    if fraccion > umbral:
        raise RuntimeError(
            f"se han rellenado {rellenadas} de {total} celdas "
            f"({fraccion * 100:.1f} %), por encima del {umbral * 100:.1f} % tolerado"
        )


# ---------------------------------------------------------------------------
# Lectura de la ventana
# ---------------------------------------------------------------------------


def viento_uv(ws: np.ndarray, wd: np.ndarray):
    """Vector de desplazamiento del viento, a favor del viento.

    `wind_direction` dice de DONDE viene, asi que el vector lleva signo
    negativo: sin el, la propagacion avanza 180 grados girada. [V-06]

    Esta es la UNICA definicion de la convencion para el camino de propagacion.
    Tenerla repetida es como `src/api/data_fetcher.py` acabo sirviendo el
    vector al reves mientras tres tests juraban cubrir "todos los caminos".
    """
    rad = np.deg2rad(wd)
    return (-ws * np.sin(rad)).astype(np.float32), (-ws * np.cos(rad)).astype(np.float32)


def leer_ventana(datacube, var: str, t0: int, contexto: int,
                 y1: int, y2: int, x1: int, x2: int) -> np.ndarray:
    """Los `contexto` dias que terminan en `t0`, recortados a la ventana.

    Devuelve (T, alto, ancho) con **`t0` en el ULTIMO indice**. El orden importa:
    la perdida fisica de SwinV2 leia `x[:, 0]` creyendo que era hoy y era
    anteayer, y en el 79,9 % de los incendios anteayer no hay fuego.

    La lectura del eje temporal se hace de una sola vez: el datacubo esta
    troceado en bloques de 781 pasos, asi que pedir tres dias por separado
    descomprime el mismo bloque tres veces.
    """
    # NDVI y LAI se leen con retardo (src.features.RETARDO_VEGETACION): el cubo
    # les asigna compuestos con imagenes posteriores, y en propagacion eso
    # dibujaba la huella del fuego de manyana en la entrada de hoy.
    t_fin = t0 - retardo_dias(var)
    t_ini = t_fin - contexto + 1
    if t_ini < 0:
        raise ValueError(
            f"el contexto de {contexto} dias no cabe antes de t={t0}. "
            f"La muestra se descarta; repetir el primer dia fabrica historia "
            f"que no existe."
        )

    if var in ("wind_u", "wind_v"):
        ws = leer_ventana(datacube, "wind_speed_mean", t0, contexto, y1, y2, x1, x2)
        wd = leer_ventana(datacube, "wind_direction_mean", t0, contexto, y1, y2, x1, x2)
        u, v = viento_uv(ws, wd)
        return u if var == "wind_u" else v

    if var.startswith("CLC_current_"):
        return leer_ventana(datacube, _clc_del_anyo(datacube, t0, var),
                            t0, contexto, y1, y2, x1, x2)

    da = datacube[var]
    if "time" in da.dims:
        arr = da.isel(time=slice(t_ini, t_fin + 1),
                      y=slice(y1, y2), x=slice(x1, x2)).values
        return arr.astype(np.float32)

    plano = da.isel(y=slice(y1, y2), x=slice(x1, x2)).values.astype(np.float32)
    return np.repeat(plano[None, ...], contexto, axis=0)


def _clc_del_anyo(datacube, t0: int, var: str) -> str:
    """Que inventario de CLC toca para la fecha de `t0`.

    El CLC dinamico existe para no usar el inventario de 2018 en fuegos de 2009,
    que es lo que hace hoy `src/api/data_fetcher.py`. El bucket sale del anyo de
    t0: dentro de una ventana de tres dias el anyo es el mismo salvo en Fin de
    Anyo, y elegir dos inventarios distintos para la misma muestra seria peor.

    La regla es la de ignicion (src.features.inventario_clc). La anterior
    (<=2015 -> 2012, despues 2018) daba CLC_2012 a los fuegos de 2013 y CLC_2018
    a los de 2016-18, y esas imagenes ya los traen quemados: la etiqueta de
    propagacion (las celdas que arden) salia dibujada en la entrada (A3, 03-12).
    """
    anyo = pd.to_datetime(datacube.time.values[t0]).year
    return f"{inventario_clc(anyo)}_{var[len('CLC_current_'):]}"


class LectorFirms:
    """Lee `is_fire_firms` convirtiendo el eje del cubo al de FIRMS POR FECHA.

    `effis_fire_events.parquet` indexa `t_idx` sobre el eje del cubo entero
    (desde 2007-12-01) y FIRMS empieza en 2012-01-20. Recortar el cubo, como
    hace `src.firms.abrir_con_etiqueta`, desplazaria todos los `t_idx`; aqui el
    cubo no se toca y solo se traduce el indice por la fecha.
    """

    def __init__(self, ruta_nc, tiempos_cubo, variable: str = "is_fire_firms"):
        import xarray as xr
        self._ds = xr.open_dataset(ruta_nc)
        self._var = variable
        self._tiempos_cubo = pd.to_datetime(np.asarray(tiempos_cubo)).normalize()
        t_firms = pd.to_datetime(self._ds.time.values).normalize()
        self._pos = {f: i for i, f in enumerate(t_firms)}

    def indice(self, t_cubo: int):
        """Indice en FIRMS de la fecha de `t_cubo`, o None si queda fuera."""
        return self._pos.get(self._tiempos_cubo[t_cubo])

    def mascara(self, t_cubo: int) -> np.ndarray:
        i = self.indice(t_cubo)
        if i is None:
            raise ValueError(f"t={t_cubo} ({self._tiempos_cubo[t_cubo].date()}) "
                             f"queda fuera del periodo de FIRMS")
        return self._ds[self._var].isel(time=i).values > 0

    def cubre(self, t0: int, contexto: int) -> bool:
        """Todos los dias del contexto estan en FIRMS. Un solo dia fuera basta
        para descartar: rellenar el que falta seria inventar historia."""
        if t0 - contexto + 1 < 0:
            return False
        return all(self.indice(t) is not None
                   for t in range(t0 - contexto + 1, t0 + 1))

    def ventana(self, t0: int, contexto: int, y1: int, y2: int, x1: int, x2: int):
        """(T, h, w) bool con `t0` en el ULTIMO indice, igual que leer_ventana."""
        if not self.cubre(t0, contexto):
            raise ValueError(f"el contexto de {contexto} dias que termina en "
                             f"t={t0} no cabe en el periodo de FIRMS")
        da = self._ds[self._var]
        return np.stack([
            da.isel(time=self.indice(t), y=slice(y1, y2), x=slice(x1, x2)).values > 0
            for t in range(t0 - contexto + 1, t0 + 1)])


def construir_muestra(datacube, muestra: dict, canales: list, stats: dict,
                      contexto: int = 3, radio: int = 16,
                      umbral_relleno: float = 0.10,
                      leer_fuego=None, ya_ardio: str = "hoy") -> dict:
    """Ensambla una muestra: entrada, etiqueta y mascara de evaluacion.

    `leer_fuego(t0, contexto, y1, y2, x1, x2)` da el estado del fuego (T, h, w);
    con None se lee `is_fire` del cubo, que son los poligonos finales de EFFIS.
    `ya_ardio` es lo que NO cuenta como casilla nueva: "hoy" (solo `t0`, el
    camino EFFIS) o "contexto" (cualquier dia del contexto: con detecciones de
    satelite, lo que ardia ayer y hoy ya no se ve sigue sin ser nuevo).

    Devuelve `x` (T, C+1, 2r, 2r) con `fire_state` en el ULTIMO canal y `t0` en
    el ULTIMO paso de tiempo, `y` (2r, 2r) con las casillas nuevas, `mascara`
    (2r, 2r) con las celdas puntuables, y cuantas celdas se han rellenado.
    """
    if ya_ardio not in ("hoy", "contexto"):
        raise ValueError(f"ya_ardio debe ser 'hoy' o 'contexto', no {ya_ardio!r}")
    t0 = muestra["t_idx"]
    cy, cx = muestra["centro"]
    y1, y2, x1, x2 = cy - radio, cy + radio, cx - radio, cx + radio

    capas = [leer_ventana(datacube, c, t0, contexto, y1, y2, x1, x2) for c in canales]
    x = np.stack(capas, axis=1)                                   # (T, C, h, w)

    # Donde habia hueco, en cualquier canal o dia, antes de taparlo.
    sin_dato = np.isnan(x).any(axis=(0, 1))

    relleno = relleno_por_canal(canales, stats)
    x, rellenadas = rellenar_huecos(x, relleno)
    comprobar_relleno(rellenadas, x.size, umbral_relleno)

    # fire_state: las detecciones REALES de cada dia, no una forma inventada.
    if leer_fuego is None:
        fuego = leer_ventana(datacube, "is_fire", t0, contexto, y1, y2, x1, x2) > 0
    else:
        fuego = leer_fuego(t0, contexto, y1, y2, x1, x2)
    x = np.concatenate([x, fuego[:, None].astype(np.float32)], axis=1)

    # La huella de ESTE incendio, recortada a la ventana.
    ys, xs = muestra["celdas"]
    huella = np.zeros((2 * radio, 2 * radio), dtype=bool)
    huella[ys - y1, xs - x1] = True

    ardido = fuego[-1] if ya_ardio == "hoy" else fuego.any(axis=0)
    return {
        "x": x,
        "y": etiqueta_casillas_nuevas(huella, ardido),
        "mascara": mascara_de_evaluacion(ardido, sin_dato=sin_dato),
        "rellenadas": rellenadas,
        "fire_id": muestra["fire_id"],
        "split": muestra["split"],
    }


def nombre_de_fichero(fire_id: int) -> str:
    """El nombre lleva el fire_id: es lo que permite reanudar por identidad."""
    return f"fuego_{fire_id:06d}.pt"


def pendientes(muestras: list, directorio) -> list:
    """Las muestras que todavia no estan en disco, por fire_id.

    Reanudar contando ficheros se desalinea en cuanto una muestra falla: el
    contador y el indice dejan de coincidir y se saltan muestras distintas de
    las guardadas.
    """
    from pathlib import Path
    d = Path(directorio)
    hay = {p.name for p in d.glob("fuego_*.pt")} if d.exists() else set()
    return [m for m in muestras if nombre_de_fichero(m["fire_id"]) not in hay]


def resumen_de_disco(salida) -> dict:
    """Cuenta lo que hay EN DISCO, no lo que produjo esta corrida.

    Con reanudacion las dos cosas no coinciden, y un manifiesto que suma lo de
    una corrida mientras cuenta los ficheros de todas declara mal su alcance.
    """
    import torch
    from pathlib import Path

    salida = Path(salida)
    ficheros, rellenadas, fracciones = {}, 0, []
    for split in ("train", "val", "test"):
        fs = sorted((salida / split).glob("fuego_*.pt")) if (salida / split).exists() else []
        ficheros[split] = len(fs)
        for f in fs:
            d = torch.load(f, weights_only=False)
            rellenadas += int(d["rellenadas"])
            fracciones.append(float(d["fraccion_rellenada"]))

    fr = np.array(fracciones) if fracciones else np.zeros(1)
    return {
        "ficheros_por_split": ficheros,
        "muestras": int(sum(ficheros.values())),
        "celdas_rellenadas": int(rellenadas),
        "muestras_sin_huecos": int((fr == 0).sum()) if fracciones else 0,
        "fraccion_rellenada": {
            "p50": float(np.percentile(fr, 50)),
            "p90": float(np.percentile(fr, 90)),
            "p99": float(np.percentile(fr, 99)),
            "max": float(fr.max()),
        },
    }
