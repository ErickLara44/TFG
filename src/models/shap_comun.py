"""Lo que comparten las dos explicaciones SHAP, para que no diverjan.

Ignicion y propagacion son tareas distintas con parches, canales y contratos de
checkpoint distintos, pero la parte que convierte un tensor de valores SHAP en
las tres cifras que interesan es la misma. Vive aqui por el mismo motivo que el
lector del contrato vive junto al escritor: dos copias de la misma agregacion
se desincronizan sin fallar, y entonces las dos tablas del capitulo dejan de ser
comparables sin que nadie lo note.

Las TRES agregaciones, y por que son tres:

  por canal     cuanto pesa cada variable. Es lo que se compara con las
                importancias de XGBoost.
  por instante  si el modelo usa de verdad los tres dias o solo el ultimo. En
                ignicion, la escalera tabular mostro que anyadir los dos dias
                anteriores EMPEORA el modelo; esto dice si la ConvLSTM cae en lo
                mismo.
  por distancia cuanto de la atribucion cae fuera del pixel etiquetado. Si la
                ConvLSTM concentra su atribucion en el centro, queda explicado
                por que un XGBoost que solo ve el pixel central la alcanza.

Sobre el valor absoluto: se agrega |SHAP|, no SHAP. La media con signo de una
contribucion que empuja arriba en unas muestras y abajo en otras tiende a cero y
haria parecer irrelevante a una variable decisiva. |SHAP| mide magnitud de
influencia, que es la pregunta; el signo se mira aparte, por muestra.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np

BLOQUES_PARCHE = ("centro", "media", "maximo", "desv")


def sha256(ruta: Path | str) -> str:
    """Huella del checkpoint explicado. Sin ella, el JSON no dice de que modelo
    habla: 'ignition_convlstm_v2.pth' es un nombre, no una identidad."""
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def nombres_vista_parche(canales: list[str]) -> list[str]:
    """Los 444 nombres de `vector_completo`, en su orden exacto.

    El orden lo fija scripts/baselines_ignicion.py:

        [   0 : 111 ]  pixel central, 3 instantes x 37 canales
        [ 111 : 222 ]  media del parche
        [ 222 : 333 ]  maximo del parche
        [ 333 : 444 ]  desviacion tipica

    Se reconstruye aqui en vez de guardarse con el modelo porque el orden es una
    propiedad de esa funcion, no del ajuste; si alguien la cambia, lo que hay que
    actualizar es esto y no un fichero de nombres ya escrito que nadie revisaria.
    """
    return [f"{c}_t{t}_{b}" for b in BLOQUES_PARCHE for t in (-2, -1, 0)
            for c in canales]


def _comprobar(S: np.ndarray) -> np.ndarray:
    S = np.asarray(S)
    if S.ndim != 5:
        raise ValueError(
            f"se esperaba (N, T, C, H, W) y llego {S.shape}. Las agregaciones de "
            f"abajo promedian ejes por posicion: con otra forma devolverian "
            f"numeros plausibles y equivocados."
        )
    if not np.isfinite(S).all():
        raise ValueError(
            "hay valores no finitos en los SHAP. Promediarlos daria NaN o un "
            "numero contaminado; revisa la corrida antes de agregar."
        )
    return S


def por_canal(S: np.ndarray) -> np.ndarray:
    """(N, T, C, H, W) -> (C,)  media de |SHAP| por variable."""
    return np.abs(_comprobar(S)).mean(axis=(0, 1, 3, 4))


def por_instante(S: np.ndarray) -> np.ndarray:
    """(N, T, C, H, W) -> (T,)  media de |SHAP| por paso temporal."""
    return np.abs(_comprobar(S)).mean(axis=(0, 2, 3, 4))


def por_distancia(S: np.ndarray, D: np.ndarray, max_d: int = 12) -> dict:
    """Media de |SHAP| por anillo de distancia, sobre un mapa de distancias dado.

    `D` es (N, H, W) y lo aporta quien llama, porque la distancia pertinente
    cambia con la tarea: en ignicion es la distancia al pixel etiquetado (el
    centro) y en propagacion la distancia al fuego de hoy. Fijar una de las dos
    aqui obligaria a la otra tarea a usar la que no le sirve.

    Devuelve tambien, y esto es imprescindible para leerlo, la fraccion de
    CELDAS que hay dentro de cada radio. Sin esa referencia el perfil engaña:
    hay muchisimas mas celdas lejos que cerca, asi que una atribucion plana
    -- es decir, sin informacion -- tambien daria fracciones bajas cerca del
    centro. Lo que significa algo es el COCIENTE entre las dos fracciones: 1,0
    es "reparte como si todas las celdas pesaran igual" y >1 es concentracion.
    """
    S = _comprobar(S)
    D = np.asarray(D)
    if D.shape != (S.shape[0], S.shape[3], S.shape[4]):
        raise ValueError(
            f"el mapa de distancias es {D.shape} y los SHAP son {S.shape}: se "
            f"esperaba (N, H, W) = {(S.shape[0], S.shape[3], S.shape[4])}."
        )
    mag = np.abs(S).mean(axis=(1, 2))          # (N, H, W): magnitud por celda
    d = np.rint(D).astype(int)
    total = float(mag.sum())
    anillos, acum = {}, 0.0
    for r in range(max_d + 1):
        sel = d == r
        if not sel.any():
            continue
        anillos[r] = float(mag[sel].mean())
        acum += float(mag[sel].sum())
    resto = d > max_d
    n_celdas = d.size
    return {
        "media_por_anillo": anillos,
        "fraccion_hasta_radio": {
            r: float(mag[d <= r].sum() / total) for r in sorted(anillos)
        },
        "fraccion_celdas_hasta_radio": {
            r: float((d <= r).sum() / n_celdas) for r in sorted(anillos)
        },
        "concentracion_hasta_radio": {
            r: float((mag[d <= r].sum() / total) / ((d <= r).sum() / n_celdas))
            for r in sorted(anillos) if (d <= r).any()
        },
        "fraccion_mas_alla": float(mag[resto].sum() / total) if resto.any() else 0.0,
        "max_d": max_d,
    }


def distancias_al_centro(n: int, h: int, w: int) -> np.ndarray:
    """(N, H, W) con la distancia de Chebyshev al pixel central.

    Chebyshev y no euclidea porque es la que se corresponde con el crecimiento
    del campo receptivo de una convolucion 3x3: tras k capas, el pixel central
    ve exactamente el cuadrado de radio k.
    """
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.maximum(np.abs(yy - h // 2), np.abs(xx - w // 2))
    return np.broadcast_to(d, (n, h, w)).copy()


def ranking(nombres: list[str], valores: np.ndarray, top: int | None = None) -> dict:
    """Nombre -> valor, ordenado de mayor a menor y normalizado a suma 1.

    Normalizado porque lo que se compara entre dos modelos es el REPARTO de la
    atribucion, no su escala: los SHAP de una red y las ganancias de un arbol no
    estan en las mismas unidades y compararlas en crudo no significa nada.
    """
    v = np.asarray(valores, dtype=float)
    if v.sum() <= 0:
        raise ValueError("la importancia total es cero: no hay reparto que normalizar")
    v = v / v.sum()
    orden = np.argsort(-v)
    if top is not None:
        orden = orden[:top]
    return {nombres[i]: float(v[i]) for i in orden}


def spearman(a: dict, b: dict) -> dict:
    """Correlacion de rangos entre dos repartos de importancia por canal.

    Responde a la pregunta del capitulo con un solo numero: la ConvLSTM y el
    modelo tabular que la bate, miran las mismas variables? Se usa rangos y no
    valores porque las dos escalas no son comparables.
    """
    from scipy.stats import spearmanr
    comunes = sorted(set(a) & set(b))
    if len(comunes) < 3:
        raise ValueError(
            f"solo {len(comunes)} variables en comun entre los dos repartos; "
            f"una correlacion de rangos sobre eso no dice nada."
        )
    r, p = spearmanr([a[k] for k in comunes], [b[k] for k in comunes])
    return {"rho": float(r), "p_valor": float(p), "n_variables": len(comunes),
            "variables": comunes}


def escribir(ruta: Path | str, datos: dict) -> Path:
    """Escribe el JSON con su procedencia. Las figuras leen de aqui y no calculan."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    datos = {"generado": date.today().isoformat(), **datos}
    ruta.write_text(json.dumps(datos, indent=2, ensure_ascii=False))
    print(f"\n  ✓ {ruta}")
    return ruta
