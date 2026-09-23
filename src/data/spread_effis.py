"""Muestras de propagacion construidas sobre el inventario de area quemada de EFFIS.

La unidad de muestra es UN incendio, no un dia. La etiqueta son las celdas que
ese incendio quemo y que no ardian todavia: las casillas nuevas.

El porque esta en docs/auditoria_propagacion.md y en la spec
docs/superpowers/specs/2026-09-23-modelo-y-protocolo-propagacion-design.md.
"""
import numpy as np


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


def construir_indice(effis, fuego_en, radio: int = 16):
    """Convierte el inventario de EFFIS en muestras utilizables.

    `fuego_en(t)` devuelve la mascara `is_fire` completa de ese paso de tiempo.

    Devuelve `(muestras, descartes)`. Los descartes se CUENTAN por motivo: una
    muestra que desaparece sin dejar rastro es una muestra sobre la que nadie
    sabe si se entreno.
    """
    muestras = []
    descartes = {"sin_deteccion": 0, "no_cabe": 0}

    for fire_id, d in effis.groupby("fire_id", sort=True):
        t = int(d["t_idx"].iloc[0])
        ys = d["y_idx"].to_numpy()
        xs = d["x_idx"].to_numpy()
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
