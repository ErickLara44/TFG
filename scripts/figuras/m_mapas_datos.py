#!/usr/bin/env python3
"""Mapas del capitulo de Desarrollo: grandes incendios, elevacion, usos del suelo y humedad.

Sustituyen a cinco capturas del cuaderno de exploracion que llevaban errores dentro de la
imagen: el SWI rotulado en W/m2, las proporciones en metros, un caracter roto en el titulo
y Canarias en un mapa titulado "Peninsula y Baleares". Aqui el texto va en castellano y con
coma decimal, y lo que describe la figura va en el pie, no dibujado encima.

Fuentes, todas locales (no hace falta el disco del datacubo):
    data/datacube_static.nc         elevacion, usos del suelo, comunidades, mascara de Espanya
    data/local/recorte/SWI_*/       ultimos dias del cubo, copiados por scripts/copia_local_api.py
    fe.json                         base de datos de EFFIS descargada el 01-10-2025

    .venv/bin/python scripts/figuras/m_mapas_datos.py --estaticas RUTA --effis RUTA
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import xarray as xr
from rasterio.features import shapes
from rasterio.transform import from_origin
from shapely.geometry import shape

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import _estilo as E
from src.ingesta.recorte import leer_item

FECHA_SWI = "2024-12-31"
UMBRAL_GIF_HA = 500
MAR = "#ffffff"


def contornos(ds: xr.Dataset) -> gpd.GeoDataFrame:
    """Comunidades autonomas como poligonos, a partir del raster del propio cubo."""
    codigos = np.nan_to_num(ds["AutonomousCommunities"].values).astype("int16")
    x, y = ds.x.values, ds.y.values
    origen = from_origin(x[0] - 500, y[0] + 500, 1000, 1000)
    piezas = [(int(v), shape(g)) for g, v in shapes(codigos, codigos > 0, transform=origen)]
    gdf = gpd.GeoDataFrame({"codigo": [c for c, _ in piezas]},
                           geometry=[g for _, g in piezas], crs="EPSG:3035")
    gdf = gdf.dissolve("codigo").reset_index()
    gdf["geometry"] = gdf.geometry.simplify_coverage(1500)   # quita el escalonado de la rejilla
    gdf["nombre"] = [ds["AutonomousCommunities"].attrs[f"{c:02d}"] for c in gdf.codigo]
    return gdf


def lienzo(ax, ccaa, limites) -> None:
    ccaa.boundary.plot(ax=ax, color=E.TINTA_2, linewidth=0.5, zorder=4)
    x0, y0, x1, y1 = limites
    ax.set_xlim(x0 - 12e3, x1 + 12e3)
    ax.set_ylim(y0 - 12e3, y1 + 12e3)
    ax.set_aspect("equal")
    ax.axis("off")


def pintar(ax, ds, valores, ccaa, mapa, vmin, vmax):
    espanya = ds["is_spain"].values > 0
    x, y = ds.x.values, ds.y.values
    im = ax.imshow(np.where(espanya, valores, np.nan), cmap=mapa, vmin=vmin, vmax=vmax,
                   extent=(x[0] - 500, x[-1] + 500, y[-1] - 500, y[0] + 500),
                   interpolation="nearest", zorder=2)
    lienzo(ax, ccaa, ccaa.total_bounds)
    return im


def barra(fig, im, ejes, rotulo, marcas=None, etiquetas=None, **kw) -> None:
    cb = fig.colorbar(im, ax=ejes, **{"shrink": 0.75, "pad": 0.02, "aspect": 25, **kw})
    cb.set_label(rotulo)
    cb.outline.set_visible(False)
    if marcas is not None:
        cb.set_ticks(marcas, labels=etiquetas)


def grandes_incendios(ds, ccaa, effis: Path) -> None:
    g = gpd.read_file(effis)
    g = g[(g.iso2 == "ES") & (g.area_ha.astype(float) > UMBRAL_GIF_HA)].to_crs(3035)
    g["area_ha"] = g.area_ha.astype(float)
    x0, y0, x1, y1 = ccaa.total_bounds
    dentro = g.representative_point().cx[x0:x1, y0:y1].index
    g = g.loc[dentro]
    # A esta escala 200 m no se ven, y el PDF pasa de 3 MB a unos cientos de KB.
    g["geometry"] = g.geometry.simplify(200)
    por_ccaa = g.groupby("admlvl2").area_ha.sum().sort_values(ascending=False)
    print(f"  GIF > {UMBRAL_GIF_HA} ha: {len(g)}, {por_ccaa.sum():,.0f} ha, "
          f"{g.initialdate.min()} a {g.initialdate.max()}")
    print((por_ccaa / por_ccaa.sum()).round(3).head(6).to_string())

    fig, ax = E.plt.subplots(figsize=(E.ANCHO, 4.3))
    ccaa.plot(ax=ax, color="#f1f0ec", zorder=1)
    # Todos los perimetros en un solo tono oscuro: lo que se lee es donde estan.
    g.plot(ax=ax, color="#b3261e", edgecolor="#b3261e", linewidth=0.5, zorder=5)
    lienzo(ax, ccaa, ccaa.total_bounds)
    for nombre in ("Galicia", "Castilla y León"):
        fila = ccaa[ccaa.nombre == nombre].iloc[0]
        p = fila.geometry.representative_point()
        dx, dy = (0, 0) if nombre == "Galicia" else (45e3, 0)
        ax.text(p.x + dx, p.y + dy,
                f"{nombre}\n{E.coma(100 * por_ccaa[nombre] / por_ccaa.sum(), 0)} %",
                ha="center", va="center", fontsize=8.5, color=E.TINTA, zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5))
    E.guardar(fig, "m1_grandes_incendios", effis.name)


def elevacion(ds, ccaa) -> None:
    # Sombreado del relieve: la luz llega del noroeste, como en la cartografia habitual.
    from matplotlib.colors import LightSource, LinearSegmentedColormap
    mapa = LinearSegmentedColormap.from_list("relieve", ["#eef3e2", "#d9d2a0", "#c29a5b", "#8a5a33", "#4a2c1c"])
    cota = np.nan_to_num(ds["elevation_mean"].values)
    fig, ax = E.plt.subplots(figsize=(E.ANCHO, 4.0))
    im = pintar(ax, ds, cota, ccaa, mapa, 0, 2500)
    sombra = LightSource(azdeg=315, altdeg=45).hillshade(cota, vert_exag=12, dx=1000, dy=1000)
    dentro = ds["is_spain"].values > 0
    velo = np.zeros((*cota.shape, 4))
    velo[..., 3] = np.where(dentro, np.clip(0.75 - sombra, 0, 1) * 0.55, 0)
    ax.imshow(velo, extent=im.get_extent(), interpolation="nearest", zorder=3)
    barra(fig, im, ax, "Elevación media de la celda (m)",
          [0, 500, 1000, 1500, 2000, 2500], ["0", "500", "1000", "1500", "2000", "2500"])
    E.guardar(fig, "m2_elevacion", "datacube_static.nc")


def usos_del_suelo(ds, ccaa) -> None:
    fig, ejes = E.plt.subplots(1, 2, figsize=(E.ANCHO * 1.15, 2.9), constrained_layout=True)
    for ax, clave, titulo in zip(ejes, ("artificial", "agricultural"),
                                 ("Superficie artificial", "Superficie agrícola")):
        im = pintar(ax, ds, ds[f"CLC_2018_{clave}_proportion"].values, ccaa, "Blues", 0, 1)
        ax.set_title(titulo)
    barra(fig, im, ejes, "Proporción de la celda", [0, 0.25, 0.5, 0.75, 1],
          ["0", "0,25", "0,50", "0,75", "1"])
    E.guardar(fig, "m3_usos_suelo", "datacube_static.nc")


def humedad(ds, ccaa, recorte: Path) -> None:
    fig, ejes = E.plt.subplots(1, 2, figsize=(E.ANCHO * 1.15, 2.9), constrained_layout=True)
    for ax, variable, titulo in zip(ejes, ("SWI_001", "SWI_020"),
                                    ("Escala de 1 día", "Escala de 20 días")):
        # Los ficheros van comprimidos por diferencias: hay que leerlos con su lector.
        valores, _ = leer_item(recorte, variable, FECHA_SWI)
        assert valores.shape == ds["is_spain"].shape, valores.shape
        im = pintar(ax, ds, valores, ccaa, "YlGnBu", 0, 100)
        ax.set_title(titulo)
    barra(fig, im, ejes, "Índice de humedad del suelo (%)")
    E.guardar(fig, "m4_humedad_suelo", f"recorte del datacubo, {FECHA_SWI}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--estaticas", type=Path, default=E.RAIZ / "data" / "datacube_static.nc")
    ap.add_argument("--recorte", type=Path, default=E.RAIZ / "data" / "local" / "recorte")
    ap.add_argument("--effis", type=Path, required=True)
    a = ap.parse_args()
    E.aplicar_estilo()
    E.plt.rcParams.update({"figure.facecolor": MAR, "savefig.facecolor": MAR, "savefig.dpi": 300})
    with xr.open_dataset(a.estaticas) as ds:
        ds = ds.load()
    ccaa = contornos(ds)
    grandes_incendios(ds, ccaa, a.effis)
    elevacion(ds, ccaa)
    usos_del_suelo(ds, ccaa)
    humedad(ds, ccaa, a.recorte)


if __name__ == "__main__":
    main()
