"""El guion que deja en el disco interno lo que la API necesita sin el externo.

Se prueba con el cubo sintetico escrito a un NetCDF troceado, como el real. El
guion de verdad lo lanza el controlador una vez, con el disco conectado.
"""
import datetime
import json

import numpy as np
import pytest
import xarray as xr

from scripts import copia_local_api as C
from src.ingesta import recorte
from tests.ayudas_api import estaticas_de

# Los tres ultimos dias del cubo sintetico (acaba el 2020-07-10).
DIAS = ["2020-07-08", "2020-07-09", "2020-07-10"]
FIN = DIAS[-1]


@pytest.fixture
def cubo_troceado(synthetic_datacube, tmp_path):
    """El cubo sintetico en disco, con las dinamicas troceadas en (10, 30, 30)."""
    ruta = tmp_path / "cubo.nc"
    codificacion = {v: {"chunksizes": (10, 30, 30), "zlib": True}
                    for v in recorte.VARIABLES}
    synthetic_datacube.to_netcdf(ruta, encoding=codificacion)
    with xr.open_dataset(ruta) as ds:
        yield ds


def _espiar_lecturas(monkeypatch):
    """Anota cada llamada a `leer_ultimos_dias` y deja que se ejecute."""
    leidas = []
    original = C.leer_ultimos_dias
    monkeypatch.setattr(
        C, "leer_ultimos_dias",
        lambda ds, v, indices: leidas.append((v, list(indices))) or original(ds, v, indices))
    return leidas


def _dias_de(variable):
    """Las fechas que se copian de `variable`: la ventana y, en la vegetacion, su retardo."""
    n = C.dias_a_copiar(variable)
    fin = datetime.date.fromisoformat(FIN)
    return [(fin - datetime.timedelta(days=n - 1 - i)).isoformat() for i in range(n)]


def test_copia_los_ultimos_dias_de_las_seis_variables(
        cubo_troceado, synthetic_datacube, tmp_path):
    almacen = tmp_path / "recorte"

    copiadas = C.copiar_ultimos_dias(cubo_troceado, almacen, avisar=lambda _: None)

    assert copiadas == [(v, d) for v in recorte.VARIABLES for d in _dias_de(v)]
    # Tres dias de todo; de NDVI y LAI, ademas, los veinte del retardo.
    assert {v: len(_dias_de(v)) for v in recorte.VARIABLES} == {
        "NDVI": 23, "LAI": 23, "SWI_001": 3, "SWI_020": 3, "LST": 3, "FWI": 3}
    for variable in recorte.VARIABLES:
        assert recorte.fechas_disponibles(almacen, variable) == [
            datetime.date.fromisoformat(d) for d in _dias_de(variable)]
        escala, _ = recorte.EMPAQUETADO[variable]
        for indice, dia in zip((-3, -2, -1), DIAS):
            leido, fuente = recorte.leer_item(almacen, variable, dia)
            esperado = synthetic_datacube[variable].values[indice]
            assert fuente == "IberFire"
            assert np.abs(leido - esperado).max() <= escala / 2 + 1e-4


def test_el_troceado_se_lee_del_fichero_y_los_bloques_cubren_la_rejilla(cubo_troceado):
    assert C._troceado_espacial(cubo_troceado["NDVI"]) == (30, 30)

    cubierto = np.zeros((80, 80), dtype=int)
    for y0, y1, x0, x1 in C._bloques(80, 80, 30, 30):
        cubierto[y0:y1, x0:x1] += 1
    assert (cubierto == 1).all(), "cada celda, una vez y solo una"


def _espiar_acceso_temporal(monkeypatch):
    """Anota el `time` de cada `DataArray.isel` y deja que se ejecute."""
    accesos = []
    original = xr.DataArray.isel

    def isel(self, *args, **kwargs):
        if "time" in kwargs:
            accesos.append(kwargs["time"])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(xr.DataArray, "isel", isel)
    return accesos


def test_los_tres_dias_se_leen_con_un_slice_contiguo_por_bloque(
        cubo_troceado, synthetic_datacube, monkeypatch):
    accesos = _espiar_acceso_temporal(monkeypatch)

    campos = C.leer_ultimos_dias(cubo_troceado, "NDVI", [-3, -2, -1])

    assert campos.shape == (3, 80, 80)
    assert np.allclose(campos, synthetic_datacube["NDVI"].values[-3:], atol=1e-6)
    bloques = len(list(C._bloques(80, 80, 30, 30)))
    assert len(accesos) == bloques, "una lectura por bloque espacial"
    assert all(isinstance(t, slice) for t in accesos), "nunca una lista de indices"
    assert all((t.start, t.stop) == (37, 40) for t in accesos)


def test_dos_dias_no_contiguos_se_leen_con_el_slice_minimo_que_los_cubre(
        cubo_troceado, synthetic_datacube, monkeypatch):
    accesos = _espiar_acceso_temporal(monkeypatch)

    campos = C.leer_ultimos_dias(cubo_troceado, "NDVI", [-3, -1])

    assert campos.shape == (2, 80, 80)
    assert np.allclose(campos, synthetic_datacube["NDVI"].values[[-3, -1]], atol=1e-6)
    assert all(isinstance(t, slice) and (t.start, t.stop) == (37, 40) for t in accesos)


def test_si_faltan_el_primero_y_el_tercero_se_escriben_solo_esos_dos(
        cubo_troceado, tmp_path):
    almacen = tmp_path / "recorte"
    # Con LST, que no lleva retardo: sus dias son justo los tres de la ventana.
    C.copiar_ultimos_dias(cubo_troceado, almacen, variables=("LST",), avisar=lambda _: None)
    for dia in (DIAS[0], DIAS[2]):
        recorte.ruta_item(almacen, "LST", dia).unlink()

    copiadas = C.copiar_ultimos_dias(cubo_troceado, almacen, variables=("LST",),
                                     avisar=lambda _: None)

    assert copiadas == [("LST", DIAS[0]), ("LST", DIAS[2])]
    assert recorte.fechas_disponibles(almacen, "LST") == [
        datetime.date.fromisoformat(d) for d in DIAS]


def test_volver_a_lanzarlo_no_relee_lo_que_ya_esta(cubo_troceado, tmp_path, monkeypatch):
    almacen = tmp_path / "recorte"
    C.copiar_ultimos_dias(cubo_troceado, almacen, avisar=lambda _: None)

    leidas = _espiar_lecturas(monkeypatch)
    # Como si el disco se hubiera caido antes de terminar LST.
    for dia in DIAS:
        recorte.ruta_item(almacen, "LST", dia).unlink()

    copiadas = C.copiar_ultimos_dias(cubo_troceado, almacen, avisar=lambda _: None)

    assert copiadas == [("LST", d) for d in DIAS]
    assert leidas == [("LST", [-3, -2, -1])]


def test_si_ya_estan_dos_de_los_tres_solo_se_lee_y_se_escribe_el_que_falta(
        cubo_troceado, tmp_path, monkeypatch):
    almacen = tmp_path / "recorte"
    C.copiar_ultimos_dias(cubo_troceado, almacen, variables=("NDVI",), avisar=lambda _: None)
    recorte.ruta_item(almacen, "NDVI", DIAS[1]).unlink()

    leidas = _espiar_lecturas(monkeypatch)
    escritas = []
    escribir = recorte.escribir_item
    monkeypatch.setattr(
        recorte, "escribir_item",
        lambda raiz, v, fecha, *resto: escritas.append((v, fecha)) or escribir(raiz, v, fecha, *resto))

    copiadas = C.copiar_ultimos_dias(cubo_troceado, almacen, variables=("NDVI",),
                                     avisar=lambda _: None)

    assert copiadas == [("NDVI", DIAS[1])]
    assert leidas == [("NDVI", [-2])]
    assert escritas == [("NDVI", DIAS[1])]


def test_un_item_truncado_se_rehace(cubo_troceado, tmp_path):
    almacen = tmp_path / "recorte"
    C.copiar_ultimos_dias(cubo_troceado, almacen, avisar=lambda _: None)
    recorte.ruta_item(almacen, "FWI", DIAS[0]).write_bytes(b"medio fichero")

    assert C.copiar_ultimos_dias(cubo_troceado, almacen, avisar=lambda _: None) == [
        ("FWI", DIAS[0])]
    recorte.leer_item(almacen, "FWI", DIAS[0])


def test_las_estadisticas_se_copian_byte_a_byte(tmp_path):
    origen, destino = tmp_path / "externo" / "ignition_stats.json", tmp_path / "local" / "ignition_stats.json"
    origen.parent.mkdir()
    origen.write_text(json.dumps({"NDVI": {"mean": 0.5, "std": 0.2}}))

    assert C.copiar_estadisticas(origen, destino) is True
    assert destino.read_bytes() == origen.read_bytes()
    assert C.copiar_estadisticas(origen, destino) is False, "la segunda vez no hay nada que hacer"

    origen.write_text(json.dumps({"NDVI": {"mean": 0.6, "std": 0.2}}))
    assert C.copiar_estadisticas(origen, destino) is True, "si el original cambia, se actualiza"
    assert list(destino.parent.iterdir()) == [destino], "y no queda ningun temporal"


def test_sin_estadisticas_que_copiar_se_para(tmp_path):
    with pytest.raises(FileNotFoundError, match="compute_ignition_stats"):
        C.copiar_estadisticas(tmp_path / "no_existe.json", tmp_path / "destino.json")


def test_las_estaticas_del_repo_se_comprueban_contra_el_cubo(synthetic_datacube):
    ds = synthetic_datacube
    assert C.comprobar_estaticas(ds, estaticas_de(ds)) == []

    otras = estaticas_de(ds).copy(deep=True)
    otras["elevation_mean"].values[3, 3] += 1.0
    otras.attrs["end_date"] = "2019-12-31"
    diferencias = C.comprobar_estaticas(ds, otras)
    assert "elevation_mean" in diferencias
    assert any("end_date" in d for d in diferencias)

    desplazadas = estaticas_de(ds).assign_coords(x=ds.x.values + 500.0)
    assert "eje x" in C.comprobar_estaticas(ds, desplazadas)


def test_se_comprueban_las_estaticas_que_usa_la_ruta_en_vivo():
    assert len(C.ESTATICAS_QUE_SE_USAN) == 16
    assert {"is_spain", "AutonomousCommunities", "elevation_mean",
            "popdens_2020"} <= set(C.ESTATICAS_QUE_SE_USAN)


def test_con_la_copia_hecha_la_ruta_en_vivo_lee_el_ultimo_dia_del_cubo(
        cubo_troceado, synthetic_datacube, tmp_path):
    from src.api import data_fetcher as df

    almacen = tmp_path / "recorte"
    C.copiar_ultimos_dias(cubo_troceado, almacen, avisar=lambda _: None)

    fuente = df.FuenteEnVivo(estaticas_de(synthetic_datacube), almacen, "2026-11-19")
    bloque = fuente.dinamica("NDVI", 3, 8, 72, 8, 72)

    assert bloque.fechas == [FIN] * 3
    assert bloque.fuentes == ["IberFire"] * 3
    esperado = synthetic_datacube["NDVI"].values[-1, 8:72, 8:72]
    assert np.abs(bloque.valores[2] - esperado).max() <= 0.0005 + 1e-4


def test_la_primera_fecha_en_vivo_tiene_ventana_completa_con_la_copia(
        cubo_troceado, synthetic_datacube, tmp_path):
    """La primera fecha en vivo pide, como primer dia de la ventana, uno anterior al ultimo."""
    from src.api import data_fetcher as df

    almacen = tmp_path / "recorte"
    C.copiar_ultimos_dias(cubo_troceado, almacen, avisar=lambda _: None)

    # Ultimo dia de la ventana: el 11 de julio; la ventana son el 9, el 10 y el 11.
    fuente = df.FuenteEnVivo(estaticas_de(synthetic_datacube), almacen, "2020-07-11")
    bloque = fuente.dinamica("NDVI", 3, 8, 72, 8, 72)

    assert bloque.fechas == ["2020-07-09", "2020-07-10", "2020-07-10"]
    assert bloque.fuentes == ["IberFire"] * 3


def test_con_la_copia_la_primera_fecha_en_vivo_tiene_vegetacion_con_retardo(
        cubo_troceado, synthetic_datacube, tmp_path):
    """Un modelo que lee NDVI y LAI con 20 dias de retardo los busca, en las
    primeras fechas en vivo, DENTRO del cubo: tienen que estar copiados.

    Con solo los tres ultimos dias, las consultas de las tres primeras semanas
    de 2025 fallaban con «No hay ningun dato de NDVI en o antes del...».
    (Lo encontro la revision del anexo de la web, 03-12-2026.)
    """
    from src.api import data_fetcher as df
    from src.features import RETARDO_VEGETACION

    almacen = tmp_path / "recorte"
    C.copiar_ultimos_dias(cubo_troceado, almacen, avisar=lambda _: None)

    # Primera fecha en vivo: la ventana acaba el dia siguiente al ultimo del cubo.
    fuente = df.FuenteEnVivo(estaticas_de(synthetic_datacube), almacen, "2020-07-11")
    for variable in ("NDVI", "LAI"):
        bloque = fuente.dinamica(variable, 3, 8, 72, 8, 72, retardo=RETARDO_VEGETACION)
        assert bloque.fechas == ["2020-06-19", "2020-06-20", "2020-06-21"]
        assert bloque.fuentes == ["IberFire"] * 3
    ndvi = fuente.dinamica("NDVI", 3, 8, 72, 8, 72, retardo=RETARDO_VEGETACION)
    esperado = synthetic_datacube["NDVI"].sel(time="2020-06-21").values[8:72, 8:72]
    assert np.abs(ndvi.valores[2] - esperado).max() <= 0.0005 + 1e-4


def test_solo_la_vegetacion_lleva_los_dias_del_retardo():
    from src.features import RETARDO_VEGETACION

    assert C.dias_a_copiar("NDVI") == C.DIAS_A_COPIAR + RETARDO_VEGETACION
    assert C.dias_a_copiar("LAI") == C.DIAS_A_COPIAR + RETARDO_VEGETACION
    for variable in ("FWI", "SWI_001", "SWI_020", "LST"):
        assert C.dias_a_copiar(variable) == C.DIAS_A_COPIAR
