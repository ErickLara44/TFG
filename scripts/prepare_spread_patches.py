#!/usr/bin/env python3
"""Genera las muestras de propagacion: una por incendio de EFFIS.

Sustituye a los dos generadores anteriores, que escribian en directorios
distintos (`spread_224` y `spread_224_fires_only`) de los que ninguno existe ya
en disco.

La etiqueta son las casillas NUEVAS: la huella del incendio menos lo que ya
ardia. Medido, el 74,6 % de una huella de EFFIS ya estaba ardiendo, y regalar
eso es lo que hacia que copiar el mapa de ayer batiera al modelo servido
(IoU 0,5523 contra 0,2695).

Todo lo que se descarta se CUENTA y aparece en el manifiesto. El proposito de
este script es que se sepa exactamente sobre que datos se ha entrenado.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.features import RETARDO_VEGETACION, SPREAD_FEATURES
from src.data.spread_effis import (
    LectorFirms,
    construir_indice,
    construir_muestra,
    nombre_de_fichero,
    pendientes,
    resumen_de_disco,
)

BLOQUE = 781   # troceado temporal del netCDF: leer fuera de orden lo multiplica


def _commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True,
            cwd=Path(__file__).resolve().parents[1]).strip()
    except subprocess.CalledProcessError:
        return "desconocido"


def mascaras_de_fuego(ds, t_necesarios, var="is_fire"):
    """`var` (por defecto `is_fire`) de los pasos que hacen falta, por bloques.

    Leer dia a dia descomprime un bloque de 781 pasos cada vez. Agrupando, el
    inventario entero se lee en segundos en vez de en minutos.
    """
    fuego = {}
    n_t = ds.sizes["time"]
    for b0 in range(0, n_t, BLOQUE):
        sel = [t for t in t_necesarios if b0 <= t < b0 + BLOQUE]
        if not sel:
            continue
        blo = ds[var].isel(time=slice(b0, min(b0 + BLOQUE, n_t))).values > 0
        for t in sel:
            fuego[int(t)] = blo[t - b0]
        del blo
    return fuego


def mascaras_de_firms(lector, t_necesarios):
    """Mascara de FIRMS de cada `t` del cubo que FIRMS cubre, un dia cada vez.

    `is_fire_firms.nc` no esta troceado en bloques de 781 dias, asi que leer un
    dia suelto no descomprime nada de mas. Se agrupa por t para leer cada dia
    una sola vez aunque haya varios incendios ese dia.
    """
    return {int(t): lector.mascara(int(t)) for t in sorted(set(t_necesarios))
            if lector.indice(int(t)) is not None}


def comprobar_reanudacion(salida, fuente, contexto, radio):
    """Aborta si el directorio ya tiene parches de otra fuente o geometria.

    Reanudar por identidad de fire_id mezclaria en un mismo directorio parches
    EFFIS y FIRMS sin que nada lo delate. Un manifiesto antiguo sin
    `fuente_estado` es de EFFIS, que era la unica fuente entonces.
    """
    f = Path(salida) / "manifiesto.json"
    if not f.exists():
        return
    previo = json.loads(f.read_text())
    # clc y retardo_vegetacion: un manifiesto sin ellos es anterior a A3 (03-12):
    # CLC por la regla vieja y vegetacion del mismo dia.
    mio = {"fuente_estado": fuente, "contexto": contexto, "radio": radio,
           "clc": "por_anyo", "retardo_vegetacion": RETARDO_VEGETACION}
    antes = {"fuente_estado": previo.get("fuente_estado", "effis"),
             "contexto": previo.get("contexto"), "radio": previo.get("radio"),
             "clc": previo.get("clc", "anterior_a_A3"),
             "retardo_vegetacion": previo.get("retardo_vegetacion", 0)}
    difieren = {k: (antes[k], mio[k]) for k in mio if antes[k] != mio[k]}
    if difieren:
        raise SystemExit(f"{f} no coincide con esta corrida (antes, ahora): {difieren}. "
                         f"Usa otra --salida; mezclar fuentes invalida el conjunto.")


def preparar_estado(args, ds, effis):
    """Indice de muestras y opciones de `construir_muestra` segun la fuente.

    Devuelve `(muestras, descartes, kw_muestra, fuente)`. Aparte de `main` para
    poder probar que el modo firms lleva `ya_ardio="contexto"`: perderlo
    produciria parches plausibles pero con la etiqueta equivocada.
    """
    forma = (ds.sizes["y"], ds.sizes["x"])
    if args.estado == "firms":
        # El cubo NO se recorta: t_idx indexa su eje completo. FIRMS se
        # traduce por fecha dentro del lector.
        lector = LectorFirms(args.firms, ds.time.values)
        print(f"📂 firms    : {args.firms}")
        fuego = mascaras_de_firms(lector, sorted(set(effis.t_idx)))
        muestras, descartes = construir_indice(
            effis, lambda t: fuego[t], radio=args.radio, forma=forma,
            cubre=lambda t0: lector.cubre(t0, args.contexto))
        kw_muestra = dict(leer_fuego=lector.ventana, ya_ardio="contexto")
    else:
        fuego = mascaras_de_fuego(ds, sorted(set(effis.t_idx)))
        muestras, descartes = construir_indice(effis, lambda t: fuego[t],
                                               radio=args.radio, forma=forma)
        kw_muestra = {}
    # Las mascaras de centrado (~1,3 GB) no hacen falta tras el indice y, si no,
    # se quedan residentes durante toda la generacion de horas.
    del fuego
    return muestras, descartes, kw_muestra, args.estado


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--radio", type=int, default=16, help="media ventana, en celdas")
    ap.add_argument("--contexto", type=int, default=3, help="dias de historia")
    ap.add_argument("--umbral-relleno", type=float, default=0.50,
                    help="detector de corrupcion, no filtro de calidad: medido "
                         "sobre 150 muestras, el 67%% no tiene ningun hueco, el "
                         "p99 esta en 26,6%% y el maximo en 31,2%%, asi que 50%% "
                         "no descarta ninguna muestra legitima. El filtro fino "
                         "se decide al entrenar con `rellenadas`, que va dentro "
                         "de cada .pt")
    ap.add_argument("--estado", choices=["effis", "firms"], default="effis",
                    help="de donde sale el fuego de t0 y del contexto: 'effis' es "
                         "is_fire del cubo (poligonos finales rasterizados, la "
                         "etiqueta acaba siendo su borde); 'firms' son las "
                         "detecciones reales de satelite")
    ap.add_argument("--firms", default=str(config.PROCESSED_DIR / "is_fire_firms.nc"))
    ap.add_argument("--salida", default=None,
                    help="por defecto patches/spread_effis o patches/spread_firms "
                         "segun --estado: nada se pisa")
    ap.add_argument("--limite", type=int, default=0, help="solo las N primeras (humo)")
    args = ap.parse_args()

    if args.salida is None:
        args.salida = str(config.PROCESSED_DIR / "patches"
                          / ("spread_firms" if args.estado == "firms" else "spread_effis"))
    salida = Path(args.salida)
    comprobar_reanudacion(salida, args.estado, args.contexto, args.radio)
    print(f"📂 datacubo : {config.DATACUBE_PATH}")
    print(f"📂 salida   : {salida}")

    ds = xr.open_dataset(config.DATACUBE_PATH)
    effis = pd.read_parquet(config.PROCESSED_DIR / "effis_fire_events.parquet")
    stats = json.loads((config.PROCESSED_DIR / "spread_stats.json").read_text())
    canales = list(SPREAD_FEATURES)

    print(f"\n🔥 {effis.fire_id.nunique()} incendios en el inventario de EFFIS")
    muestras, descartes, kw_muestra, fuente = preparar_estado(args, ds, effis)
    print(f"   utilizables : {len(muestras)}")
    print(f"   descartes   : {descartes}")

    # Ordenar por t_idx da localidad de bloque: muestras consecutivas caen en el
    # mismo trozo del netCDF y la cache de chunks no tiene que redescomprimirlo.
    muestras.sort(key=lambda m: m["t_idx"])

    for split in ("train", "val", "test"):
        (salida / split).mkdir(parents=True, exist_ok=True)

    por_hacer = []
    for m in muestras:
        if pendientes([m], salida / m["split"]):
            por_hacer.append(m)
    if args.limite:
        por_hacer = por_hacer[: args.limite]
    print(f"\n⚙️  por generar: {len(por_hacer)} de {len(muestras)}")

    rellenadas_tot, max_rellenadas, abortadas, fracciones = 0, 0, [], []
    t_ini = time.time()
    for i, m in enumerate(por_hacer):
        try:
            out = construir_muestra(ds, m, canales, stats,
                                    contexto=args.contexto, radio=args.radio,
                                    umbral_relleno=args.umbral_relleno, **kw_muestra)
        except RuntimeError as e:
            # Unica excepcion que se tolera, y NO en silencio: la muestra queda
            # registrada con su motivo y el manifiesto la declara.
            abortadas.append({"fire_id": m["fire_id"], "motivo": str(e)})
            continue

        rellenadas_tot += out["rellenadas"]
        max_rellenadas = max(max_rellenadas, out["rellenadas"])
        fracciones.append(out["rellenadas"] / out["x"][:, :-1].size)
        torch.save(
            {"x": torch.from_numpy(out["x"]),
             "y": torch.from_numpy(out["y"]).float().unsqueeze(0),
             "mascara": torch.from_numpy(out["mascara"]).unsqueeze(0),
             "fire_id": out["fire_id"],
             "t_idx": m["t_idx"],
             "canales": canales + ["fire_state"],
             # Cuantas celdas de la entrada llevan un valor inventado. Va aqui
             # para que el filtro se decida al entrenar y no en la generacion,
             # que no es reversible.
             "rellenadas": out["rellenadas"],
             "fraccion_rellenada": out["rellenadas"] / out["x"][:, :-1].size},
            salida / m["split"] / nombre_de_fichero(m["fire_id"]),
        )
        if i % 100 == 0:
            hecho = i + 1
            resto = (len(por_hacer) - hecho) * (time.time() - t_ini) / hecho
            print(f"   {hecho}/{len(por_hacer)}  quedan ~{resto/60:.0f} min", flush=True)

    # El resumen se lee del disco: con reanudacion, lo que produjo esta corrida
    # y lo que hay guardado no son lo mismo.
    print("\n📋 leyendo el disco para el manifiesto...")
    resumen = resumen_de_disco(salida)
    cuenta = resumen["ficheros_por_split"]
    manifiesto = {
        "fecha": pd.Timestamp.now().isoformat(timespec="seconds"),
        "commit": _commit(),
        "canales": canales + ["fire_state"],
        "fuente_estado": fuente,
        "clc": "por_anyo",
        "retardo_vegetacion": RETARDO_VEGETACION,
        "radio": args.radio,
        "contexto": args.contexto,
        "umbral_relleno": args.umbral_relleno,
        "incendios_en_effis": int(effis.fire_id.nunique()),
        "muestras_utilizables": len(muestras),
        "descartes_del_indice": descartes,
        "abortadas_por_relleno": abortadas,
        "generadas_en_esta_corrida": len(por_hacer) - len(abortadas),
        # Todo lo que sigue describe el DISCO, no esta corrida.
        "muestras": resumen["muestras"],
        "ficheros_por_split": cuenta,
        "celdas_rellenadas": resumen["celdas_rellenadas"],
        "muestras_sin_huecos": resumen["muestras_sin_huecos"],
        "fraccion_rellenada": resumen["fraccion_rellenada"],
    }
    (salida / "manifiesto.json").write_text(json.dumps(manifiesto, indent=2, ensure_ascii=False))

    print(f"\n✅ {sum(cuenta.values())} muestras en disco: {cuenta}")
    print(f"   celdas rellenadas : {resumen['celdas_rellenadas']} en disco "
          f"(sin huecos: {resumen['muestras_sin_huecos']} muestras)")
    print(f"   abortadas         : {len(abortadas)}")
    print(f"   manifiesto        : {salida / 'manifiesto.json'}")


if __name__ == "__main__":
    main()
