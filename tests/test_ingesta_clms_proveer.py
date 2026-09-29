"""`proveer_mes` de CLMS: cuatro productos, dos cadencias, 531 GB de crudo.

El patron descarga->recorta->borra no es una optimizacion. Medido: NDVI son
2,75 GiB por fichero y los cuatro productos ~531 GB en la ventana de
produccion, contra 474 GB libres en el disco externo y 13 GB en el local.
"""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

LAT = np.array([43.75, 43.5, 43.25])
LON = np.array([-10.75, -10.5, -10.25])


@pytest.fixture
def estaticas():
    return xr.Dataset(coords={
        "y": np.array([2_492_195.9911, 2_491_195.9911]),
        "x": np.array([2_674_734.3466, 2_675_734.3466, 2_676_734.3466])})


def _escribir(ruta, **variables):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset({k: (("lat", "lon"), v) for k, v in variables.items()},
               coords={"lat": LAT, "lon": LON}).to_netcdf(ruta)
    return ruta


def _descargador(registro, area):
    """Doble de `descargar_item` que escribe un NetCDF plausible y anota."""
    def descargar(item, destino, cache=None, **kw):
        registro.append(item["id"])
        destino = area / destino.name if area else destino
        campo = np.full((len(LAT), len(LON)), 1.0)
        if "SWI" in item["id"]:
            _escribir(destino, **{f"SWI_{n:03d}": campo * n for n in
                                  (1, 5, 10, 15, 20, 40, 60, 100)})
        elif "NDVI" in item["id"]:
            _escribir(destino, NDVI=campo * 0.5)
        elif "LAI" in item["id"]:
            _escribir(destino, LAI=campo * 2.0)
        else:
            _escribir(destino, LST=campo * 300.0)
        return destino
    return descargar


def _buscador(items_por_coleccion):
    def buscar(coleccion, inicio, fin, **kw):
        return [i for i in items_por_coleccion.get(coleccion, [])
                if inicio <= i["fecha"] <= fin]
    return buscar


def _items(prefijo, fechas):
    return [{"id": f"{prefijo}_{f:%Y%m%d}", "fecha": f, "href": "https://x",
             "bytes": 1} for f in fechas]


@pytest.fixture
def fuentes():
    from src.ingesta.clms import (COLECCION_LAI, COLECCION_LST_PRODUCCION,
                                  COLECCION_NDVI, COLECCION_SWI)
    dias = pd.date_range("2024-01-25", "2024-02-05", freq="D").date
    decenas = [d.date() for d in pd.to_datetime(
        ["2024-01-21", "2024-02-01", "2024-02-11"])]
    horas = [d.date() for d in pd.date_range("2024-02-01", "2024-02-05", freq="D")]
    return {COLECCION_SWI: _items("c_gls_SWI", dias),
            COLECCION_NDVI: _items("c_gls_NDVI300", decenas),
            COLECCION_LAI: _items("c_gls_LAI300", decenas),
            COLECCION_LST_PRODUCCION: _items("c_gls_LST", horas)}


def test_el_area_de_paso_nunca_acumula_mas_de_un_fichero(tmp_path, estaticas, fuentes):
    """Medido: NDVI son 2,75 GiB por fichero y los cuatro productos ~531 GB en
    la ventana, contra 474 GB libres. Acumular no es una opcion.

    Se mira DURANTE el proceso, no al final: un `proveer_mes` que bajase los
    tres NDVI del mes y luego borrase los tres pasaria un test que solo mirase
    el estado final, y aun asi habria tenido 8,25 GiB en vuelo.
    """
    from src.ingesta.clms import proveer_mes

    area = tmp_path / "paso"
    area.mkdir()
    maximo = {"n": 0}
    registro = []
    base = _descargador(registro, area)

    def espiar(item, destino, cache=None, **kw):
        maximo["n"] = max(maximo["n"], len(list(area.glob("*.nc"))))
        return base(item, destino, cache, **kw)

    dias = pd.date_range("2024-02-01", "2024-02-05", freq="D")
    proveer_mes(2024, 2, estaticas, area_de_paso=area, _dias=dias,
                _buscar=_buscador(fuentes), _descargar=espiar)

    assert maximo["n"] <= 1, f"llego a haber {maximo['n']} ficheros a la vez"
    assert list(area.glob("*.nc")) == [], "y al final no queda ninguno"


def test_swi_001_y_swi_020_salen_del_mismo_fichero(tmp_path, estaticas, fuentes):
    """Verificado contra un item real: el NetCDF diario de SWI trae las 8
    capas (SWI_001..SWI_100). Bajarlo dos veces duplicaria trafico y tiempo."""
    from src.ingesta.clms import proveer_mes

    area = tmp_path / "paso"
    area.mkdir()
    registro = []
    dias = pd.date_range("2024-02-01", "2024-02-05", freq="D")

    salida = proveer_mes(2024, 2, estaticas, area_de_paso=area, _dias=dias,
                         _buscar=_buscador(fuentes),
                         _descargar=_descargador(registro, area))

    de_swi = [i for i in registro if "SWI" in i]
    assert len(de_swi) == 5, f"{len(de_swi)} descargas de SWI para 5 dias"
    assert {"SWI_001", "SWI_020"} <= set(salida)
    assert float(salida["SWI_020"].isel(time=0, y=0, x=0)) == pytest.approx(20.0)


def test_produce_las_cinco_variables_de_clms(tmp_path, estaticas, fuentes):
    from src.ingesta.clms import VARIABLES_QUE_PRODUCE, proveer_mes

    area = tmp_path / "paso"
    area.mkdir()
    dias = pd.date_range("2024-02-01", "2024-02-05", freq="D")

    salida = proveer_mes(2024, 2, estaticas, area_de_paso=area, _dias=dias,
                         _buscar=_buscador(fuentes),
                         _descargar=_descargador([], area))

    assert set(salida) == set(VARIABLES_QUE_PRODUCE)
    for n, da in salida.items():
        assert da.dims == ("time", "y", "x"), n
        assert da.shape == (5, 2, 3), f"{n}: {da.shape}"


def test_las_decenas_se_piden_flanqueando_el_mes(tmp_path, estaticas, fuentes):
    """`decadal_a_diario` EXIGE que los dias pedidos esten flanqueados por
    observaciones a los dos lados y se para si no: no extrapola, por disenyo.
    Pedir solo las decenas del propio mes deja el dia 1 sin flanco por la
    izquierda y aborta el mes entero.
    """
    from src.ingesta.clms import COLECCION_NDVI, proveer_mes

    area = tmp_path / "paso"
    area.mkdir()
    pedidos = []

    def buscar(coleccion, inicio, fin, **kw):
        if coleccion == COLECCION_NDVI:
            pedidos.append((inicio, fin))
        return _buscador(fuentes)(coleccion, inicio, fin)

    dias = pd.date_range("2024-02-01", "2024-02-05", freq="D")
    proveer_mes(2024, 2, estaticas, area_de_paso=area, _dias=dias,
                _buscar=buscar, _descargar=_descargador([], area))

    inicio, fin = pedidos[0]
    assert inicio < pd.Timestamp("2024-02-01").date(), (
        "hay que pedir la decena ANTERIOR para flanquear el dia 1")
    assert fin > pd.Timestamp("2024-02-05").date(), (
        "y la posterior para flanquear el ultimo dia")
