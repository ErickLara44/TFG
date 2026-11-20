"""Lectura y filtrado de las anomalias termicas de FIRMS.

Fuente unica de la logica que construye la etiqueta de ignicion, para que el
script que la genera y el que calibra el umbral no puedan divergir. Es el mismo
principio que src/features.py aplica a las variables. [F-01]

Decisiones y sus medidas, todas sobre 2012-2024 en el dominio de is_spain:

  type == 0 (fuego de vegetacion). Los demas tipos son fuentes fijas terrestres
  (industria, antorchas de gas) o mar: el 13,5% de MODIS y el 30% de VIIRS.

  Confianza. MODIS la da numerica 0-100 y VIIRS categorica l/n/h; se traducen
  por sensor en vez de compararlas como si fueran la misma escala.

  Sitios fijos: una celda con detecciones en 8 o mas anyos distintos no es un
  incendio, es una instalacion. Son 234 celdas (0,13%) que aportan el 4,8% de
  las detecciones, con mediana de 14 deteciones cada una frente a 1 en el resto.
  Verificado a posteriori con CLC: las mas repetidas tienen proporcion industrial
  entre 0,77 y 1,00. CLC se usa para COMPROBAR el criterio, nunca para definirlo:
  es una variable de entrada del modelo y definir la etiqueta con ella seria
  circular.

  Agrupacion minima de 2 celdas-dia. Una quema de rastrojo es una deteccion
  suelta; un incendio produce varias contiguas o repetidas en pasadas sucesivas.
  Calibrado contra EFFIS >=30 ha sobre 2012-2015 y verificado sobre 2016-2019:
  conserva el 89,3% / 84,4% de los incendios catalogados eliminando el 74% del
  resto, con solo 4,9 pp de diferencia entre periodos. A partir de >=3 la
  diferencia sube a 11,6 pp: el umbral deja de significar lo mismo. [R51]
"""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

TIPO_VEGETACION = 0
MODIS_CONF_MIN = 30
VIIRS_CONF_OK = frozenset({"n", "h"})
ANYOS_SITIO_FIJO = 8
GRUPO_MINIMO = 2

FICHEROS = (("modis_sp_2009_2024.csv", "MODIS"),
            ("viirs_snpp_sp_2012_2024.csv", "VIIRS"))


def cargar(firms_dir, verbose=True):
    """Detecciones utiles de ambos sensores, ya filtradas por tipo y confianza."""
    trozos = []
    for nombre, sensor in FICHEROS:
        p = firms_dir / nombre
        if not p.exists():
            raise FileNotFoundError(
                f"falta {p}. Descarga primero con scripts/download_firms.py"
            )
        df = pd.read_csv(p, usecols=lambda c: c in {
            "latitude", "longitude", "acq_date", "confidence", "type", "frp"})
        df = df[df["type"] == TIPO_VEGETACION]
        if sensor == "MODIS":
            df = df[pd.to_numeric(df["confidence"], errors="coerce") >= MODIS_CONF_MIN]
        else:
            df = df[df["confidence"].astype(str).str.lower().isin(VIIRS_CONF_OK)]
        df = df.assign(sensor=sensor)
        trozos.append(df[["latitude", "longitude", "acq_date", "frp", "sensor"]])
        if verbose:
            print(f"  {sensor}: {len(df):,} detecciones utiles")
    df = pd.concat(trozos, ignore_index=True)
    df["acq_date"] = pd.to_datetime(df["acq_date"])
    return df


def a_rejilla(df, ds, verbose=True):
    """Anyade (t, fil, col) y descarta lo que cae fuera de la rejilla o de España.

    El recuadro de descarga incluye Francia, Argelia, Marruecos y Portugal.
    Restringir a is_spain aqui es la misma correccion que F-01 aplico al
    muestreo de negativos.
    """
    from src.grid import celdas_desde_xy

    tr = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    x, y = tr.transform(df["longitude"].values, df["latitude"].values)
    fil, col = celdas_desde_xy(ds, x, y)
    t = pd.DatetimeIndex(ds.time.values).get_indexer(pd.DatetimeIndex(df["acq_date"]))

    ok = ((col >= 0) & (col < ds.sizes["x"]) &
          (fil >= 0) & (fil < ds.sizes["y"]) & (t >= 0))
    spain = ds["is_spain"].values > 0.5
    ok &= spain[np.clip(fil, 0, ds.sizes["y"] - 1), np.clip(col, 0, ds.sizes["x"] - 1)]
    if verbose:
        print(f"  dentro de la rejilla y de España: {ok.sum():,} de {len(df):,}")

    d = df[ok].copy()
    d["t"], d["fil"], d["col"] = t[ok], fil[ok], col[ok]
    return d


def celdas_de_sitios_fijos(d, anyos_min=ANYOS_SITIO_FIJO):
    """Celdas (fil, col) con detecciones en `anyos_min` o mas anyos distintos.

    Una celda asi no es un incendio, es una instalacion. Se separa de
    `quitar_sitios_fijos` porque el proxy de FIRMS en vivo necesita la LISTA
    --que se exporta una vez a data/firms_sitios_fijos.json-- y no el
    DataFrame filtrado: los CSV historicos de los que sale ocupan cientos de
    MB y viven en el disco externo, asi que la API no puede recalcularla.

    Definir y aplicar tienen que salir del mismo sitio o acaban divergiendo.
    """
    d = d.copy()
    d["celda"] = d["fil"].values * 100000 + d["col"].values
    anyos = d.groupby("celda")["acq_date"].apply(lambda s: s.dt.year.nunique())
    return {(int(c // 100000), int(c % 100000))
            for c in anyos[anyos >= anyos_min].index}


def quitar_sitios_fijos(d, anyos_min=ANYOS_SITIO_FIJO, verbose=True):
    d = d.copy()
    d["celda"] = d["fil"].values * 100000 + d["col"].values
    fijos = {f * 100000 + c for f, c in celdas_de_sitios_fijos(d, anyos_min)}
    quita = d["celda"].isin(fijos)
    if verbose:
        print(f"  sitios fijos ({anyos_min}+ anyos): {len(fijos)} celdas, "
              f"{quita.sum():,} detecciones ({100*quita.mean():.1f}%)")
    return d[~quita]


def agrupar(puntos):
    """Grupos conexos de (t, fil, col) con vecindad +/-1 en los tres ejes.

    Union-find sobre las coordenadas y no etiquetado sobre la rejilla completa:
    un anyo son 400 millones de celdas y las detecciones unas decenas de miles.
    """
    idx = {p: i for i, p in enumerate(puntos)}
    padre = list(range(len(puntos)))

    def find(a):
        while padre[a] != a:
            padre[a] = padre[padre[a]]
            a = padre[a]
        return a

    vecinos = [(dt, dy, dx)
               for dt in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
               if (dt, dy, dx) > (0, 0, 0)]

    for p, i in idx.items():
        t, y, x = p
        for dt, dy, dx in vecinos:
            j = idx.get((t + dt, y + dy, x + dx))
            if j is not None:
                ra, rb = find(i), find(j)
                if ra != rb:
                    padre[rb] = ra

    grupos = defaultdict(list)
    for p, i in idx.items():
        grupos[find(i)].append(p)
    return list(grupos.values())


def filtrar_por_grupo(puntos, minimo=GRUPO_MINIMO):
    """Conserva solo las celdas-dia que pertenecen a un grupo de >= `minimo`."""
    vivos = set()
    for g in agrupar(puntos):
        if len(g) >= minimo:
            vivos.update(g)
    return vivos


ETIQUETA_POR_DEFECTO = "is_fire_firms"


def abrir_con_etiqueta(datacube_path, etiqueta_path, var=ETIQUETA_POR_DEFECTO):
    """Datacubo con la etiqueta de FIRMS incorporada como una variable mas.

    Se incorpora la variable de PRESENCIA (`is_fire_firms`), no la de arranques.
    El dataset deriva el fuego nuevo por su cuenta restando el dia anterior, y
    esa derivacion debe seguir siendo la unica implementacion [R46]. La variable
    `is_new_fire_firms` que el .nc tambien guarda queda como comprobacion
    cruzada: si las dos vias no coinciden, algo esta mal en una.

    Falla si el fichero no existe o no cubre el periodo pedido, en vez de
    devolver un datacubo con NaN donde deberia haber etiqueta.
    """
    import xarray as xr

    etiqueta_path = Path(etiqueta_path)
    if not etiqueta_path.exists():
        raise FileNotFoundError(
            f"No existe {etiqueta_path}. Generala con scripts/build_firms_label.py"
        )
    ds = xr.open_dataset(datacube_path)
    lab = xr.open_dataset(etiqueta_path)
    if var not in lab:
        raise KeyError(f"{etiqueta_path} no contiene {var}: tiene {list(lab.data_vars)}")

    ds = ds.sel(time=slice(lab.time.values[0], lab.time.values[-1]))
    ds[var] = lab[var].sel(time=ds.time)
    return ds


def periodo_etiqueta(etiqueta_path):
    """(primer dia, ultimo dia) que cubre la etiqueta, para validar los splits."""
    import xarray as xr

    with xr.open_dataset(etiqueta_path) as lab:
        return pd.Timestamp(lab.time.values[0]), pd.Timestamp(lab.time.values[-1])
