#!/usr/bin/env python3
"""¿NDVI y LAI del dia t0 ya ven el incendio del dia t0+1? (03-12)

NDVI y LAI del cubo vienen de productos decenales de Copernicus (compuestos de
10 dias; el LAI GEOV2 usa ademas una ventana centrada en su fecha). Si el cubo
asigna cada compuesto a dias ANTERIORES al final de su ventana, el valor de t0
incluye imagenes posteriores al fuego y la entrada de ignicion delata la
etiqueta.

Medida (estudio de evento): en los dias con mas celdas que empiezan a arder
(EFFIS `is_fire`, primer dia del anyo en la celda), se alinean las series de
NDVI y LAI de esas celdas en el dia del fuego (dia 0) y se promedian. Lo fisico
es que caigan DESPUES del dia 0. Si caen antes, de golpe, es mirar al futuro.
Como referencia, LST y SWI_001, diarios.

Control (diferencia en diferencias): la misma anomalia en las celdas de un
anillo de 8 celdas alrededor del incendio que no ardieron ese anyo, en las
mismas fechas. La deriva estacional y el tiempo que precede al fuego les llegan
igual; lo que mira al futuro solo a las quemadas. Se publica quemadas - anillo.

Ademas, en que dia del mes cambia cada variable (dekadas: 1, 11, 21).

Lee bloques espacio-temporales pequenyos (el cubo va en trozos de 521 dias x
77 x 99 celdas), nunca series punto a punto.
"""
import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

RAIZ = Path(__file__).resolve().parents[2]
CUBO = "/Volumes/Erick /fireeye/data/IberFire.nc"
ANYOS = range(2012, 2025)
DIAS_POR_ANYO = 4          # los dias con mas celdas nuevas de cada anyo
MIN_CELDAS = 40
VENTANA = 40               # dias a cada lado
VARS = ("NDVI", "LAI", "LST", "SWI_001")


def main():
    ds = xr.open_dataset(CUBO)
    esp = ds["is_spain"].values > 0.5
    anyo = ds["time.year"].values
    nt = ds.sizes["time"]
    eventos = []
    for a in ANYOS:
        idx = np.where(anyo == a)[0]
        bloque = ds["is_fire"].isel(time=slice(idx[0], idx[-1] + 1)).values > 0
        ardio = bloque.any(axis=0) & esp
        primero = np.where(ardio, bloque.argmax(axis=0), -1)   # primer dia del anyo
        del bloque
        dias, cuentas = np.unique(primero[primero >= 0], return_counts=True)
        for k in np.argsort(cuentas)[::-1][:DIAS_POR_ANYO]:
            if cuentas[k] < MIN_CELDAS:
                continue
            ys, xs = np.where(primero == dias[k])
            eventos.append({"t": int(idx[0] + dias[k]), "ys": ys, "xs": xs,
                            "ardio": ardio})
    print(f"{len(eventos)} eventos", flush=True)

    rel = np.arange(-VENTANA, VENTANA + 1)
    suma = {v: np.zeros(len(rel)) for v in VARS}
    n = {v: np.zeros(len(rel)) for v in VARS}
    detalle = []
    for ev in eventos:
        t0, t1 = ev["t"] - VENTANA, ev["t"] + VENTANA + 1
        if t0 < 0 or t1 > nt:
            continue
        A = 8
        y0, y1 = max(ev["ys"].min() - A, 0), min(ev["ys"].max() + 1 + A, esp.shape[0])
        x0, x1 = max(ev["xs"].min() - A, 0), min(ev["xs"].max() + 1 + A, esp.shape[1])
        anillo = esp[y0:y1, x0:x1] & ~ev["ardio"][y0:y1, x0:x1]
        fila = {"fecha": str(ds.time.values[ev["t"]])[:10], "celdas": int(len(ev["ys"]))}
        for v in VARS:
            caja = ds[v].isel(time=slice(t0, t1), y=slice(y0, y1), x=slice(x0, x1)).values
            def anomalia(serie):                                   # (dias, celdas)
                # Respecto a la media de los dias -40..-21, por celda.
                return np.nanmean(serie - np.nanmean(serie[:20], axis=0), axis=1)
            m = anomalia(caja[:, ev["ys"] - y0, ev["xs"] - x0]) - anomalia(caja[:, anillo])
            ok = ~np.isnan(m)
            suma[v][ok] += m[ok]
            n[v][ok] += 1
            fila[v] = {int(d): round(float(x), 4) for d, x in zip(rel, m) if -15 <= d <= 15}
        detalle.append(fila)
        print(fila["fecha"], fila["celdas"], flush=True)

    media = {v: (suma[v] / np.maximum(n[v], 1)).tolist() for v in VARS}
    # Dia del mes en que cambia el valor: 20 celdas de Espanya, 2019 y 2022.
    cambios = {}
    ys, xs = np.where(esp)
    sel = np.random.default_rng(0).choice(len(ys), 20, replace=False)
    for v in ("NDVI", "LAI"):
        dias_mes = []
        for a in (2019, 2022):
            idx = np.where(anyo == a)[0]
            for k in sel:
                s_ = ds[v].isel(time=slice(idx[0], idx[-1] + 1), y=int(ys[k]), x=int(xs[k])).values
                d = np.where(np.abs(np.diff(s_)) > 1e-6)[0] + 1
                dias_mes += [int(x) for x in ds.time.dt.day.values[idx[0] + d]]
        u, c = np.unique(dias_mes, return_counts=True)
        cambios[v] = {int(a): int(b) for a, b in zip(u, c)}
        print(v, "cambia el dia del mes:", cambios[v], flush=True)
    res = {"medida": "anomalia quemadas - anillo de 8 celdas no quemadas",
           "dias_relativos": rel.tolist(), "anomalia_media": media,
           "dia_del_mes_de_los_cambios": cambios, "eventos": detalle}
    out = RAIZ / "outputs" / "fuga_composites_vegetacion.json"
    out.write_text(json.dumps(res, indent=1))
    print("dia   " + "  ".join(f"{v:>8}" for v in VARS))
    for i, d in enumerate(rel):
        if -20 <= d <= 20:
            print(f"{d:+4d}  " + "  ".join(f"{media[v][i]:+8.4f}" for v in VARS))
    print(f"Escrito {out}")


if __name__ == "__main__":
    sys.exit(main())
