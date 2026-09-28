#!/usr/bin/env python3
"""La puerta: reconstruye feb/jul/oct de 2024 y compara contra el cubo publicado.

    ./.venv/bin/python scripts/validar_puerta_2024.py

Codigo de salida 0 si pasa (con o sin aviso), 1 si para. Escribe el detalle en
outputs/validacion_2024_reconstruido.json.

LST se lee de DOS ficheros por mes de control (ver Task 5 y la revision de la
Task 8): el build de PRODUCCION (cubo_AAAAMM.nc, coleccion 3 km V3, el mismo
que usan las demas variables) y el build de CONTROL (cubo_AAAAMM_lst_control.nc,
coleccion 5 km V2, la que uso el autor del cubo original). El criterio que
puede parar la ejecucion es el de CONTROL, porque es la unica comparacion que
aisla si la cadena esta bien de si el producto cambio. El de PRODUCCION se
reporta en sigmas como informacion, nunca como criterio. Ambos ficheros los
produce scripts/construir_cubo.py --lst-coleccion {produccion,control}.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.ingesta.cubo import VARIABLES_DINAMICAS
from src.ingesta.puerta import (
    AVISO_SIGMA_LST_PRODUCCION, comparar_variable, exigir_stats_completas,
    medir_sigma_informativo, obtener_stats, veredicto,
)
from src.paths import processed_dir

MESES_DE_CONTROL = [(2024, 2), (2024, 7), (2024, 10)]


def _ruta_produccion(reconstruido: Path, anyo: int, mes: int) -> Path:
    return reconstruido / f"cubo_{anyo}{mes:02d}.nc"


def _ruta_control(reconstruido: Path, anyo: int, mes: int) -> Path:
    return reconstruido / f"cubo_{anyo}{mes:02d}_lst_control.nc"


def _linea_de_diagnostico(r: dict) -> str:
    """Los numeros que la spec, seccion 5, manda reportar, en una linea.

    El JSON los lleva todos; esto es lo que ve el operador mientras corre. Se
    imprimen pase o no pase la variable: un "pasa" con el sesgo pegado al
    umbral es lo que hay que mirar antes de la siguiente corrida.
    """
    partes = []
    if r.get("correlacion") is not None:
        partes.append(f"r={r['correlacion']:.6f}")
    if r.get("mediana_circular_grados") is not None:
        partes.append(f"mediana_circular={r['mediana_circular_grados']:.3f} grados")
    if r.get("desviacion_sigma") is not None:
        partes.append(f"desviacion={r['desviacion_sigma']:.3f} sigma")
    if r.get("sesgo") is not None:
        partes.append(f"sesgo={r['sesgo']:+.4g}")
    if r.get("ratio_std") is not None:
        partes.append(f"ratio_std={r['ratio_std']:.4g}")
    if r.get("mae") is not None:
        partes.append(f"MAE={r['mae']:.4g}")
    if r.get("p95") is not None:
        partes.append(f"p95={r['p95']:.4g}")
    return "  ".join(partes)


def _exigir(ruta: Path, anyo: int, mes: int, lst_coleccion: str) -> None:
    if ruta.exists():
        return
    etiqueta = f"{anyo}-{mes:02d}"
    raise SystemExit(
        f"Falta {ruta}. Reconstruye ese mes primero:\n"
        f"  ./.venv/bin/python scripts/construir_cubo.py --desde {etiqueta} "
        f"--hasta {etiqueta} --lst-coleccion {lst_coleccion}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reconstruido", default=None,
                    help="directorio con los cubo_2024MM*.nc de construir_cubo.py")
    args = ap.parse_args()

    reconstruido = Path(args.reconstruido) if args.reconstruido \
        else processed_dir() / "cubo_nuevo"
    # Las estadisticas primero, y completas, ANTES de abrir nada: el cubo
    # publicado son 30 GB en un disco externo y los meses reconstruidos otro
    # tanto. Descubrir en la variable doceava que falta un mean/std cuesta
    # veinte minutos de E/S por cada ausencia.
    stats = json.loads((processed_dir() / "ignition_stats.json").read_text())
    exigir_stats_completas(stats)
    referencia = xr.open_dataset(config.DATACUBE_PATH)
    # `> 0.5`, como src/firms.py, compute_ignition_stats.py,
    # precompute_data.py, baseline_persistence.py y
    # calibrate_cluster_filter.py. `.astype(bool)` metia dentro cualquier valor
    # fraccionario distinto de cero -- is_waterbody demuestra que las capas de
    # este cubo pueden serlo -- y convertia NaN en True, o sea medía la puerta
    # sobre un dominio distinto y mas grande que el que ve el modelo.
    mascara_espana = referencia["is_spain"].values > 0.5

    resultados: list[dict] = []
    informativos: list[dict] = []   # no entran en el veredicto, se reportan
    for anyo, mes in MESES_DE_CONTROL:
        etiqueta = f"{anyo}-{mes:02d}"

        ruta_produccion = _ruta_produccion(reconstruido, anyo, mes)
        _exigir(ruta_produccion, anyo, mes, "produccion")
        nuevo = xr.open_dataset(ruta_produccion)
        dias = nuevo.time.values

        ruta_control = _ruta_control(reconstruido, anyo, mes)
        _exigir(ruta_control, anyo, mes, "control")
        control = xr.open_dataset(ruta_control)

        for nombre in VARIABLES_DINAMICAS:
            # LST es la unica variable con dos colecciones (ver docstring del
            # modulo): el criterio lee el build de CONTROL, no el de produccion.
            fuente = control if nombre == "LST" else nuevo
            a = fuente[nombre].values
            b = referencia[nombre].sel(time=dias).values
            # La mascara 2D se repite por dia para casar con (time, y, x).
            mascara = np.broadcast_to(mascara_espana, a.shape)
            # `stats` entero, no `obtener_stats(stats, nombre)`: la busqueda es
            # perezosa a proposito (Critico C2). El fichero esta indexado por
            # CANAL y las dos direcciones de viento no figuran ahi con el nombre
            # de la variable -- buscarlas por adelantado mataba la puerta con un
            # KeyError antes de producir ningun veredicto.
            r = comparar_variable(a, b, mascara, nombre, stats)
            r["mes"] = etiqueta
            resultados.append(r)
            print(f"   {etiqueta}  {nombre:28s} {r['veredicto']:14s} "
                  f"{_linea_de_diagnostico(r)}")

        lst_produccion = nuevo["LST"].values
        b_lst = referencia["LST"].sel(time=dias).values
        mascara_lst = np.broadcast_to(mascara_espana, lst_produccion.shape)
        desviacion = medir_sigma_informativo(
            lst_produccion, b_lst, mascara_lst, obtener_stats(stats, "LST"))
        avisa = desviacion > AVISO_SIGMA_LST_PRODUCCION
        informativos.append({"mes": etiqueta, "variable": "LST (3 km V3, produccion)",
                             "desviacion_sigma": desviacion,
                             "umbral_de_aviso": AVISO_SIGMA_LST_PRODUCCION,
                             "aviso": bool(avisa), "veredicto": "informativo"})
        print(f"   {etiqueta}  {'LST (3 km V3, produccion)':28s} "
              f"{desviacion:.3f} sigma (informativo)")
        if avisa:
            # No para la ejecucion: no es un defecto de la cadena. Pero la spec
            # prohibe recalcular las estadisticas de normalizacion, asi que esta
            # desviacion viaja entera hasta el modelo.
            print(f"   *** AVISO ***  LST de produccion se desvia "
                  f"{desviacion:.3f} sigma del cubo publicado en {etiqueta}, por "
                  f"encima de {AVISO_SIGMA_LST_PRODUCCION} sigma. El cubo se "
                  "construyo con la coleccion V2 (5 km) y 2025-2026 usa la V3 "
                  "(3 km): el canal se normaliza con las estadisticas de "
                  "entrenamiento de V2, que la spec prohibe recalcular. El "
                  "cambio de producto V2->V3 debe declararse como limitacion "
                  "en la memoria.")

    global_ = veredicto(resultados)
    salida = config.OUTPUTS_DIR / "validacion_2024_reconstruido.json"
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(
        {"meses": [f"{a}-{m:02d}" for a, m in MESES_DE_CONTROL],
         "veredicto": global_, "variables": resultados,
         "informativos": informativos},
        indent=2, ensure_ascii=False))

    print(f"\nveredicto: {global_}  ->  {salida}")
    if global_ == "para":
        culpables = sorted({r["variable"] for r in resultados
                            if r["veredicto"] == "para"})
        print(f"Variables que paran la ejecucion: {', '.join(culpables)}")
        print("Si son NDVI o LAI, la spec manda pasar al enfoque B "
              "(homogeneizar 2023-26). Si son de ERA5, la cadena esta mal.")
        if "is_holiday" in culpables:
            print("is_holiday no cuadra: compara primero la VERSION del paquete "
                  "`holidays` con la que se construyo el cubo. Las tablas "
                  "regionales espanyolas cambian entre versiones y el cubo se "
                  "construyo con una mucho mas antigua, asi que una diferencia "
                  "aqui es mucho mas probable que sea eso que un error en el "
                  "mapa de codigos de comunidad autonoma, que es lo que sugiere "
                  "la spec.")
        if "RH_min" in culpables or "RH_max" in culpables:
            print("RH_min/RH_max no reproduce: sospecha primero la variante de la "
                  "constante de Magnus -- el paper dice 'formula de Magnus' sin fijar "
                  "constantes -- antes que el huso horario o la regrilla.")
    return 1 if global_ == "para" else 0


if __name__ == "__main__":
    raise SystemExit(main())
