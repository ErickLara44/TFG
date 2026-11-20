"""El FWI de CEMS al recorte diario: reanudable por mes y por dia, sin red.

`proveer` se sustituye por un doble; la descarga de verdad la prueba
tests/test_ingesta_fwi_ewds.py y aqui no se repite.
"""
import datetime

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from scripts import recorte_fwi as G
from src.ingesta import fwi_ewds, recorte

Y = np.array([2_492_195.9911, 2_491_195.9911])
X = np.array([2_674_734.3466, 2_675_734.3466, 2_676_734.3466])
HOY = datetime.date(2025, 3, 10)


@pytest.fixture
def estaticas():
    return xr.Dataset(coords={"y": Y, "x": X})


def _proveedor(registro, hasta_dia=None, vacios=()):
    """Doble de `fwi_ewds.proveer_mes`: un campo constante por dia, igual a su dia del mes."""
    def proveer(anyo, mes, estaticas, cliente=None, destino=None, dataset_type=None):
        registro.append((anyo, mes, dataset_type))
        destino.mkdir(parents=True, exist_ok=True)
        (destino / f"fwi_{anyo}{mes:02d}.nc").write_bytes(b"crudo")
        dias = pd.date_range(f"{anyo}-{mes:02d}-01",
                             periods=pd.Period(f"{anyo}-{mes:02d}").days_in_month, freq="D")
        if hasta_dia:
            dias = dias[:hasta_dia]
        valores = np.stack([np.full((len(Y), len(X)),
                                    np.nan if d.day in vacios else float(d.day))
                            for d in dias])
        return {"FWI": xr.DataArray(valores, dims=("time", "y", "x"),
                                    coords={"time": dias, "y": Y, "x": X})}
    return proveer


def _mes(tmp_path, estaticas, anyo, mes, proveer, hasta=HOY, tipo=fwi_ewds.TIPO_CONSOLIDADO):
    return G.procesar_mes(anyo, mes, estaticas, tmp_path / "recorte", tmp_path / "crudos",
                          None, hasta, tipo, proveer=proveer)


def test_un_mes_escribe_un_item_por_dia_con_fuente_cems(tmp_path, estaticas):
    escritos = _mes(tmp_path, estaticas, 2025, 1, _proveedor([]))

    assert len(escritos) == 31
    valores, fuente = recorte.leer_item(tmp_path / "recorte", "FWI", "2025-01-17")
    assert fuente == "CEMS"
    assert valores == pytest.approx(np.full((2, 3), 17.0), abs=0.06)


def test_un_mes_completo_no_se_vuelve_a_pedir(tmp_path, estaticas):
    pedidos = []
    _mes(tmp_path, estaticas, 2025, 1, _proveedor(pedidos))
    assert _mes(tmp_path, estaticas, 2025, 1, _proveedor(pedidos)) == []
    assert len(pedidos) == 1


def test_de_un_mes_a_medias_solo_se_escriben_los_dias_nuevos(tmp_path, estaticas):
    """El mes en curso: la primera pasada trae hasta el dia 6, la segunda hasta el 9."""
    _mes(tmp_path, estaticas, 2025, 3, _proveedor([], hasta_dia=6))
    escritos = _mes(tmp_path, estaticas, 2025, 3, _proveedor([], hasta_dia=9))

    assert [d.day for d in escritos] == [7, 8, 9]
    assert G.dias_que_faltan(tmp_path / "recorte", 2025, 3, HOY) == [datetime.date(2025, 3, 10)]


def test_un_dia_que_llega_vacio_no_se_da_por_hecho(tmp_path, estaticas):
    escritos = _mes(tmp_path, estaticas, 2025, 1, _proveedor([], vacios={30, 31}))

    assert len(escritos) == 29
    assert [d.day for d in G.dias_que_faltan(tmp_path / "recorte", 2025, 1, HOY)] == [30, 31]


def test_no_se_piden_dias_que_todavia_no_han_pasado(tmp_path):
    assert G.dias_que_faltan(tmp_path, 2025, 3, HOY)[-1] == HOY
    assert G.dias_que_faltan(tmp_path, 2025, 4, HOY) == []


def test_el_crudo_mensual_se_borra_siempre(tmp_path, estaticas):
    _mes(tmp_path, estaticas, 2025, 1, _proveedor([]))
    assert list((tmp_path / "crudos").iterdir()) == []

    def revienta(anyo, mes, estaticas, cliente=None, destino=None, dataset_type=None):
        destino.mkdir(parents=True, exist_ok=True)
        (destino / f"fwi_{anyo}{mes:02d}.nc").write_bytes(b"truncado")
        raise RuntimeError("el EWDS se ha caido")

    with pytest.raises(RuntimeError):
        _mes(tmp_path, estaticas, 2025, 2, revienta)
    assert list((tmp_path / "crudos").iterdir()) == []


def test_el_intermedio_se_pide_como_tal_y_se_rotula(tmp_path, estaticas):
    pedidos = []
    _mes(tmp_path, estaticas, 2025, 3, _proveedor(pedidos, hasta_dia=3),
         tipo=fwi_ewds.TIPO_INTERMEDIO)

    assert pedidos == [(2025, 3, "intermediate_dataset")]
    assert recorte.leer_item(tmp_path / "recorte", "FWI", "2025-03-02")[1] == "CEMS · intermedio"


def test_los_meses_van_del_primero_al_de_hoy():
    assert G.meses_entre((2025, 11), datetime.date(2026, 2, 3)) == [
        (2025, 11), (2025, 12), (2026, 1), (2026, 2)]
    assert G.PRIMER_MES == (2025, 1)


def test_la_peticion_al_ewds_lleva_el_tipo_pedido():
    assert fwi_ewds.peticion_fwi(2025, 3)["dataset_type"] == "consolidated_dataset"
    assert fwi_ewds.peticion_fwi(2025, 3, fwi_ewds.TIPO_INTERMEDIO)["dataset_type"] == \
        "intermediate_dataset"


def test_el_item_queda_sobre_la_rejilla_del_cubo(tmp_path, estaticas):
    _mes(tmp_path, estaticas, 2025, 1, _proveedor([]))
    import xarray as xr
    with xr.open_dataset(recorte.ruta_item(tmp_path / "recorte", "FWI", "2025-01-05")) as ds:
        assert np.array_equal(ds.y.values, Y)
        assert np.array_equal(ds.x.values, X)


def test_un_fwi_sobre_otra_rejilla_no_se_escribe(tmp_path, estaticas):
    def desplazado(anyo, mes, estaticas, cliente=None, destino=None, dataset_type=None):
        fwi = _proveedor([])(anyo, mes, estaticas, destino=destino)["FWI"]
        return {"FWI": fwi.assign_coords(x=X + 1000.0)}

    with pytest.raises(ValueError, match="otro eje x"):
        _mes(tmp_path, estaticas, 2025, 1, desplazado)
    assert recorte.fechas_disponibles(tmp_path / "recorte", "FWI") == []


def test_un_corte_a_mitad_no_deja_items_truncados(tmp_path, estaticas, monkeypatch):
    escritos_ok = []
    original = recorte.escribir_item

    def corta_al_tercero(*a, **k):
        if len(escritos_ok) == 2:
            raise OSError("se acabo el disco")
        escritos_ok.append(original(*a, **k))

    monkeypatch.setattr(recorte, "escribir_item", corta_al_tercero)
    with pytest.raises(OSError):
        _mes(tmp_path, estaticas, 2025, 1, _proveedor([]))
    monkeypatch.undo()

    assert [d.day for d in recorte.fechas_disponibles(tmp_path / "recorte", "FWI")] == [1, 2]
    assert list((tmp_path / "recorte" / "FWI").glob("*.tmp*")) == []
    recorte.leer_item(tmp_path / "recorte", "FWI", "2025-01-02")   # se lee entero


def test_la_clave_del_ewds_no_sale_en_el_mensaje_de_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("EWDS_API_KEY", "clave-super-secreta")
    monkeypatch.setattr(G.fwi_ewds, "cliente_ewds", lambda: object())
    ruta = tmp_path / "estaticas.nc"
    xr.Dataset(coords={"y": Y, "x": X}).to_netcdf(ruta)
    monkeypatch.setattr(G, "RUTA_ESTATICAS", ruta)
    monkeypatch.setattr(G, "local_dir", lambda: tmp_path)
    monkeypatch.setattr(G.recorte, "directorio_por_defecto", lambda: tmp_path / "recorte")

    def falla(*a, **k):
        raise RuntimeError("401 con la cabecera PRIVATE-TOKEN: clave-super-secreta")

    monkeypatch.setattr(G, "procesar_mes", falla)
    monkeypatch.setattr("sys.argv", ["recorte_fwi.py"])

    assert G.main() == 2
    salida = capsys.readouterr()
    assert "clave-super-secreta" not in salida.out + salida.err
    assert "***" in salida.out
