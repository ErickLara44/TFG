#!/usr/bin/env python3
"""Descarga el archivo historico de anomalias termicas de NASA FIRMS para España.

Por que hace falta
------------------
La variable `is_fire` del datacubo cambia de significado en 2015: antes de ese
anyo un incendio deja una sola marca (persistencia medida ~0%), y a partir de
2015 se marca el perimetro quemado cada dia que dura el incendio (persistencia
31-71%). Es decir, la etiqueta NO significa lo mismo en los primeros anyos de
entrenamiento que en validacion y test. FIRMS da una fuente homogenea para todo
el periodo con la que reconstruir la etiqueta.

Que fuente y por que
--------------------
Solo MODIS cubre 2009-2024:

    MODIS C6.1     desde 2000-11-01   pixel 1 km    <- unica que cubre todo
    VIIRS S-NPP    desde 2012-01-20   pixel 375 m
    VIIRS NOAA-20  desde 2018-04-01   pixel 375 m

Mezclar VIIRS a partir de 2012 volveria a introducir el mismo problema que
queremos eliminar: mas detecciones en la segunda mitad de la serie por cambio
de instrumento, no por cambio en los incendios. Para la ETIQUETA usamos MODIS
solo. Ademas su pixel de 1 km coincide con la rejilla del datacubo.

VIIRS sigue siendo util aparte, como validacion independiente sobre 2012+.

Uso
---
    export FIRMS_MAP_KEY=...        # gratis en firms.modaps.eosdis.nasa.gov/api/map_key/
    python scripts/download_firms.py --start 2009-01-01 --end 2024-12-31

Descarga en ventanas de 5 dias (el maximo que admite la API) y guarda cada
ventana en su propio fichero, asi que el proceso es reanudable: si se corta,
se vuelve a lanzar y solo pide lo que falta.
"""
import argparse
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import processed_dir

API = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
STATUS = "https://firms.modaps.eosdis.nasa.gov/mapserver/mapkey_status/"
BBOX = "-10,35,5,44"          # oeste,sur,este,norte — el mismo recuadro que valida la API
MAX_WINDOW = 5                # limite duro de la API
SOURCE_START = {              # primera fecha con datos de cada fuente
    "MODIS_SP": date(2000, 11, 1),
    "VIIRS_SNPP_SP": date(2012, 1, 20),
    "VIIRS_NOAA20_SP": date(2018, 4, 1),
}


def _windows(start, end, size=MAX_WINDOW):
    cur = start
    while cur <= end:
        yield cur, min(cur + timedelta(days=size - 1), end)
        cur += timedelta(days=size)


def cupo(map_key, session):
    """Transacciones consumidas y limite, o (None, None) si no se puede saber.

    El limite NO se cuenta en peticiones sino en transacciones, y una peticion
    de area consume del orden de diez. Medido: 495 ventanas agotaron las 5.000
    del intervalo. Sin consultar esto, el ritmo se elige a ciegas.
    """
    try:
        d = session.get(STATUS, params={"MAP_KEY": map_key}, timeout=30).json()
        return int(d["current_transactions"]), int(d["transaction_limit"])
    except Exception:
        return None, None


def esperar_cupo(map_key, session, margen=300, max_espera=900):
    """Bloquea hasta que quede sitio en la ventana de 10 minutos."""
    t0 = time.time()
    while time.time() - t0 < max_espera:
        usado, limite = cupo(map_key, session)
        if usado is None:
            time.sleep(60)
            return
        if usado < limite - margen:
            return
        restan = int(max_espera - (time.time() - t0))
        print(f"    cupo {usado}/{limite}: esperando 60s (quedan {restan}s de margen)")
        time.sleep(60)


def fetch(map_key, source, day, ndays, session, retries=4):
    url = f"{API}/{map_key}/{source}/{BBOX}/{ndays}/{day.isoformat()}"
    for attempt in range(retries):
        r = session.get(url, timeout=120)
        # El limite de transacciones llega como 400 con el motivo en el cuerpo,
        # no como 429. Tratarlo como error de cliente aborta la descarga a
        # mitad; es una espera, no un fallo. [R48]
        if r.status_code == 400 and "transaction limit" in r.text.lower():
            print(f"    limite de transacciones alcanzado en {day}")
            esperar_cupo(map_key, session)
            continue
        if r.status_code == 200:
            text = r.text.strip()
            # La API devuelve texto plano (no un 4xx) cuando rechaza la peticion.
            # Tratarlo como CSV valido guardaria ficheros basura que luego
            # parecerian ventanas sin incendios.
            if text.lower().startswith(("invalid", "error", "no data")):
                raise RuntimeError(f"{day}: la API respondio '{text[:120]}'")
            return text
        if r.status_code in (429, 500, 502, 503, 504):
            espera = 5 * (attempt + 1)
            print(f"    HTTP {r.status_code}, reintento en {espera}s")
            time.sleep(espera)
            continue
        r.raise_for_status()
    raise RuntimeError(f"{day}: {retries} intentos fallidos")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2009-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--source", default="MODIS_SP", choices=sorted(SOURCE_START))
    ap.add_argument("--outdir", default=None,
                    help="por defecto <PROCESSED_DIR>/firms/<source>")
    ap.add_argument("--pause", type=float, default=0.4,
                    help="segundos entre peticiones (limite: 5000 por 10 min)")
    args = ap.parse_args()

    map_key = os.environ.get("FIRMS_MAP_KEY")
    if not map_key:
        raise SystemExit(
            "Falta FIRMS_MAP_KEY. Pidela gratis (es instantanea) en\n"
            "  https://firms.modaps.eosdis.nasa.gov/api/map_key/\n"
            "y exportala:  export FIRMS_MAP_KEY=tu_clave"
        )

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    disponible = SOURCE_START[args.source]
    if start < disponible:
        # No se recorta en silencio: quien pide 2009 con VIIRS debe enterarse de
        # que los tres primeros anyos no existen, no recibir un fichero corto.
        raise SystemExit(
            f"{args.source} empieza el {disponible}, y has pedido desde {start}.\n"
            f"Para cubrir 2009 en adelante la unica fuente es MODIS_SP."
        )

    outdir = Path(args.outdir) if args.outdir else processed_dir() / "firms" / args.source
    outdir.mkdir(parents=True, exist_ok=True)

    ventanas = list(_windows(start, end))
    print(f"📡 {args.source}  {start} → {end}  ({len(ventanas)} peticiones de "
          f"hasta {MAX_WINDOW} dias)")
    print(f"   destino: {outdir}")

    session = requests.Session()
    nuevas = 0
    for i, (a, b) in enumerate(ventanas, 1):
        destino = outdir / f"{a.isoformat()}_{b.isoformat()}.csv"
        if destino.exists():
            continue
        ndays = (b - a).days + 1
        if nuevas and nuevas % 50 == 0:
            esperar_cupo(map_key, session)
        texto = fetch(map_key, args.source, a, ndays, session)
        destino.write_text(texto)
        nuevas += 1
        if nuevas % 25 == 0:
            print(f"   {i}/{len(ventanas)}  ({a} … {b})")
        time.sleep(args.pause)

    print(f"\n   {nuevas} ventanas nuevas, {len(ventanas) - nuevas} ya estaban")

    trozos = [pd.read_csv(f) for f in sorted(outdir.glob("*.csv")) if f.stat().st_size > 0]
    trozos = [t for t in trozos if not t.empty]
    if not trozos:
        raise SystemExit("No se descargo ningun registro.")
    df = pd.concat(trozos, ignore_index=True)
    final = outdir.parent / f"{args.source.lower()}_{start.year}_{end.year}.csv"
    df.to_csv(final, index=False)
    print(f"✅ {len(df):,} detecciones → {final}")
    if "acq_date" in df:
        print(f"   rango real: {df['acq_date'].min()} → {df['acq_date'].max()}")


if __name__ == "__main__":
    main()
