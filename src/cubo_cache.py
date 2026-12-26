"""Lectura del cubo por meses sin descomprimir lo mismo una y otra vez.

Las variables dinamicas de IberFire.nc estan troceadas en bloques de 521 dias:
leer un mes obliga a descomprimir año y medio, y el mes siguiente lo repite.
Aqui cada variable se descomprime una sola vez, hasta el final de su bloque, a
un .npy sin comprimir del que se leen los meses. En disco solo queda la ventana
en uso (unos 45 GB con las variables de ignicion). Los valores son los mismos.
"""
import multiprocessing
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np
import xarray as xr

PREFIJO = ".ventana.npy"


def _volcar(ruta_nc, var, viejo, nuevo, ini, fin, viejo_ini, viejo_fin):
    """Escribe en `nuevo` los dias [ini, fin) de `var`. Lo que ya esta en
    `viejo` se copia y el resto se descomprime. Devuelve lo descomprimido."""
    desde = ini
    with netCDF4.Dataset(ruta_nc) as nc:
        v = nc[var]
        v.set_auto_maskandscale(False)
        _, alto, ancho = v.shape
        _, paso_y, _ = v.chunking()
        sale = np.lib.format.open_memmap(nuevo, mode="w+", dtype=v.dtype,
                                         shape=(fin - ini, alto, ancho))
        if viejo is not None and viejo_ini <= ini < viejo_fin:
            desde = min(viejo_fin, fin)
            entra = np.load(viejo, mmap_mode="r")
            sale[:desde - ini] = entra[ini - viejo_ini:desde - viejo_ini]
            del entra
        for y in range(0, alto, paso_y):
            if desde < fin:
                sale[desde - ini:, y:y + paso_y] = v[desde:fin, y:y + paso_y]
        sale.flush()
        del sale
    if viejo is not None:
        Path(viejo).unlink()
    return desde, fin


def _leer_dias(ruta, ini, fin):
    """Dias [ini, fin) de un .npy, con lectura directa: copiarlos desde el mmap
    va pagina a pagina y tardaba 30 s por mes."""
    m = np.load(ruta, mmap_mode="r")
    dia = m.shape[1] * m.shape[2]
    return np.fromfile(ruta, m.dtype, count=(fin - ini) * dia,
                       offset=m.offset + ini * dia * m.itemsize
                       ).reshape(fin - ini, *m.shape[1:])


class CuboPorVentanas:
    """Sustituye a `abrir_con_etiqueta(...)[vars].sel(time=slice(a, b)).load()`."""

    def __init__(self, ruta_cubo, ruta_etiqueta, cache_dir, trabajadores=1):
        self.ruta_cubo, self.ruta_etiqueta = str(ruta_cubo), str(ruta_etiqueta)
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        for resto in self.cache.glob(f"*{PREFIJO}"):
            resto.unlink()
        self.trabajadores = trabajadores
        self.ventanas = {}        # var -> (ruta, primer dia, siguiente al ultimo)
        self.estaticas = {}
        self.descomprimido = []   # (var, primer dia, siguiente al ultimo)

    def _asegurar(self, pedidos, dias_cubo):
        """Que cada var de `pedidos` {var: (dias por bloque, a, b, bytes por dia)}
        cubra los dias [a, b) del cubo."""
        tareas, hacen_falta, mayor = {}, 0, 0
        for var, (bloque, a, b, dia) in pedidos.items():
            viejo, v_ini, v_fin = self.ventanas.get(var, (None, 0, 0))
            if viejo is not None and v_ini <= a and b <= v_fin:
                continue
            fin = min(dias_cubo, -(-b // bloque) * bloque)
            nuevo = self.cache / f"{var}.{a}-{fin}{PREFIJO}"
            tareas[var] = (self.ruta_cubo, var, viejo, nuevo, a, fin, v_ini, v_fin)
            hacen_falta += (fin - a - (v_fin - v_ini)) * dia
            mayor = max(mayor, (v_fin - v_ini) * dia)
        if not tareas:
            return
        # La ventana vieja de cada variable se borra al terminar la nueva, asi
        # que conviven tantas parejas como trabajadores.
        hacen_falta += mayor * self.trabajadores
        libres = shutil.disk_usage(self.cache).free
        if libres < hacen_falta:
            raise RuntimeError(f"La cache del cubo necesita {hacen_falta / 1e9:.1f} GB libres "
                               f"en {self.cache} y hay {libres / 1e9:.1f}.")
        if self.trabajadores > 1:
            # spawn y no fork: HDF5 no sobrevive a un fork con ficheros abiertos.
            with ProcessPoolExecutor(self.trabajadores,
                                     mp_context=multiprocessing.get_context("spawn")) as ex:
                hechas = list(ex.map(_volcar, *zip(*tareas.values())))
        else:
            hechas = [_volcar(*t) for t in tareas.values()]
        for (var, t), (desde, fin) in zip(tareas.items(), hechas):
            self.ventanas[var] = (t[3], t[4], t[5])
            self.descomprimido.append((var, desde, fin))

    def trozo(self, variables, desde, hasta):
        from src.firms import abrir_con_etiqueta

        ds = abrir_con_etiqueta(self.ruta_cubo, self.ruta_etiqueta)
        try:
            ds = ds[list(variables)].sel(time=slice(desde, hasta))
            with xr.open_dataset(self.ruta_cubo) as cubo:
                tiempos = cubo.indexes["time"]
                trozos = {v: (cubo[v].encoding["chunksizes"][0], cubo[v][0].nbytes)
                          for v in variables
                          if v in cubo and "time" in cubo[v].dims}
            if ds.sizes["time"]:
                a = tiempos.get_loc(ds.indexes["time"][0])
                b = a + ds.sizes["time"]
                self._asegurar({v: (n, a, b, dia) for v, (n, dia) in trozos.items()},
                               len(tiempos))
                for v in trozos:
                    ruta, ini, _ = self.ventanas[v]
                    ds[v] = ds[v].copy(data=_leer_dias(ruta, a - ini, b - ini))
            for v in ds.data_vars:
                if "time" not in ds[v].dims:
                    # 1 GB en total: se comparte entre meses, de solo lectura.
                    if v not in self.estaticas:
                        self.estaticas[v] = ds[v].values
                        self.estaticas[v].flags.writeable = False
                    ds[v] = ds[v].copy(data=self.estaticas[v])
            return ds.load()
        finally:
            ds.close()
