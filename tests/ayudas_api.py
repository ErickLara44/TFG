"""Dobles compartidos por los tests de la API: clima falso y fetcher sin disco ni red.

No es un conftest a proposito: son funciones que se importan por su nombre, asi
que un test dice de donde saca sus datos en vez de recibirlos por magia.
"""
import datetime
import json

from src import features as F
from src.api import data_fetcher as df

# Centro de la celda (fil 40, col 40) del cubo sintetico de tests/conftest.py:
# x = 3_040_500, y = 2_038_500 en EPSG:3035. Con media ventana de 32 celdas el
# parche de 64x64 cabe entero (filas y columnas 8..72), sin relleno.
LAT, LON = 40.2900811502625, -5.096254826536383
FIL, COL = 40, 40

# El cubo sintetico cubre 2020-06-01..2020-07-10. El 15 de junio es su indice 14.
ULTIMO_DIA = "2020-06-15"


def registros_de_clima(ultimo_dia: str, n: int = 7, **cambios) -> list[dict]:
    """`n` dias de meteo que terminan en `ultimo_dia`, todos iguales salvo `cambios`."""
    fin = datetime.date.fromisoformat(ultimo_dia)
    registros = []
    for i in range(n):
        dia = fin - datetime.timedelta(days=n - 1 - i)
        registro = {
            "date": dia.isoformat(), "fuente": "archivo",
            "t2m_mean": 18.0, "t2m_max": 24.0, "t2m_range": 9.0,
            "RH_min": 35.0, "RH_max": 70.0,
            "wind_speed_mean": 4.0, "wind_speed_max": 9.0,
            "wind_direction_mean": 45.0, "wind_direction_at_max_speed": 90.0,
            "surface_pressure_mean": 950.0, "total_precipitation_mean": 0.0,
        }
        registro.update(cambios)
        registros.append(registro)
    return registros


def preparar_fetcher(monkeypatch, tmp_path, ds, registros=registros_de_clima):
    """Deja `data_fetcher` leyendo `ds`, sin red y con estadisticas neutras.

    Con media 0 y desviacion 1 el tensor normalizado es el crudo, asi que un
    test puede comparar contra el valor del cubo sin deshacer nada.
    """
    stats = {nombre: {"mean": 0.0, "std": 1.0} for nombre in F.IGNITION_CHANNELS}
    ruta = tmp_path / "ignition_stats.json"
    ruta.write_text(json.dumps(stats))
    monkeypatch.setattr(df, "IGNITION_STATS_PATH", ruta)
    monkeypatch.setattr(df, "__ignition_stats_cache", None)
    monkeypatch.setattr(df, "get_datacube", lambda: ds)

    async def clima_falso(lat, lon, end_date, n_days=7):
        return registros(end_date, n_days)

    monkeypatch.setattr(df, "fetch_climate_window", clima_falso)


def estaticas_de(ds):
    """Lo que seria `data/datacube_static.nc` para el cubo sintetico `ds`.

    Las variables sin eje temporal, con el atributo `end_date` del que la API
    saca el ultimo dia del cubo para decidir la ruta.
    """
    sin_tiempo = [v for v in ds.data_vars if "time" not in ds[v].dims]
    estaticas = ds[sin_tiempo].drop_vars("time", errors="ignore")
    estaticas.attrs["end_date"] = str(ds.time.values[-1])[:10]
    return estaticas


def sembrar(almacen, ds, variable, fecha, valor, fuente="CLMS"):
    """Un item del recorte sobre la rejilla de `ds`, con el mismo `valor` en todas las celdas."""
    import numpy as np

    from src.ingesta import recorte

    campo = np.full((ds.sizes["y"], ds.sizes["x"]), valor, dtype=np.float32)
    return recorte.escribir_item(almacen, variable, fecha, campo,
                                 ds.y.values, ds.x.values, fuente)
