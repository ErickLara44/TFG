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


def mascara_de_evaluacion(fuego_hoy: np.ndarray) -> np.ndarray:
    """Las celdas sobre las que tiene sentido puntuar: las que hoy no arden."""
    return ~fuego_hoy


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
