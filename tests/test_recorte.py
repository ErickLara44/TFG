"""El almacen del recorte diario: un fichero por variable y fecha, en int16.

Nada de esto toca la red ni el disco externo: todo va a `tmp_path`.
"""
import datetime

import numpy as np
import pytest

from src.ingesta import recorte as R

Y = 2_079_000.0 - np.arange(8, dtype=np.float64) * 1000.0
X = 3_000_000.0 + np.arange(10, dtype=np.float64) * 1000.0


def _campo(valor=0.5):
    return np.full((len(Y), len(X)), valor, dtype=np.float32)


def _guardar(raiz, variable, fecha, valor=0.5, fuente="CLMS"):
    return R.escribir_item(raiz, variable, fecha, _campo(valor), Y, X, fuente)


# --- Ida y vuelta ---

@pytest.mark.parametrize("variable,valores", [
    ("NDVI", [-0.2, 0.0, 0.41237, 1.0]),
    ("LAI", [0.0, 2.7541, 7.999]),
    ("SWI_001", [0.0, 55.4547, 100.0]),
    ("SWI_020", [12.33]),
    ("LST", [258.6359, 300.2066, 329.0758]),
    ("FWI", [0.0, 14.457, 90.234, 150.0]),
])
def test_el_error_de_guardar_es_media_escala_como_mucho(tmp_path, variable, valores):
    escala, _ = R.EMPAQUETADO[variable]
    campo = np.resize(np.array(valores, dtype=np.float32), (len(Y), len(X)))

    R.escribir_item(tmp_path, variable, "2025-03-01", campo, Y, X, "CLMS")
    leido, _ = R.leer_item(tmp_path, variable, "2025-03-01")

    assert leido.dtype == np.float32
    assert np.abs(leido - campo).max() <= escala / 2 + 1e-6


def test_un_hueco_vuelve_como_nan_no_como_un_numero(tmp_path):
    campo = _campo(0.3)
    campo[2, 3] = np.nan
    R.escribir_item(tmp_path, "NDVI", "2025-03-01", campo, Y, X, "CLMS")

    leido, _ = R.leer_item(tmp_path, "NDVI", "2025-03-01")

    assert np.isnan(leido[2, 3])
    assert np.isnan(leido).sum() == 1


def test_lo_que_no_cabe_satura_fuera_del_rango_fisico(tmp_path):
    """Un relleno de sensor no puede dar la vuelta y aparecer como un valor
    plausible. Satura en el extremo de lo que cabe, que para todas las
    variables cae fuera del rango fisico: `clip_fill` lo recorta igual al leer."""
    from src.features import REGISTRY

    campo = _campo(300.0)
    campo[0, 0], campo[0, 1] = -8000.0, 9999.0
    R.escribir_item(tmp_path, "LST", "2025-03-01", campo, Y, X, "CLMS")

    leido, _ = R.leer_item(tmp_path, "LST", "2025-03-01")

    assert leido[0, 0] < REGISTRY["LST"].vmin
    assert leido[0, 1] > REGISTRY["LST"].vmax
    assert not np.isnan(leido[0, :2]).any(), "saturar no es lo mismo que perder el dato"


@pytest.mark.parametrize("variable", R.VARIABLES)
def test_los_extremos_de_cada_variable_caen_fuera_de_su_rango_fisico(variable):
    from src.features import REGISTRY

    escala, desplazamiento = R.EMPAQUETADO[variable]
    assert -32767 * escala + desplazamiento < REGISTRY[variable].vmin
    assert 32767 * escala + desplazamiento > REGISTRY[variable].vmax


def test_se_puede_leer_solo_una_ventana(tmp_path):
    campo = np.arange(len(Y) * len(X), dtype=np.float32).reshape(len(Y), len(X)) / 100.0
    R.escribir_item(tmp_path, "FWI", "2025-03-01", campo, Y, X, "CEMS")

    ventana, _ = R.leer_item(tmp_path, "FWI", "2025-03-01", y_s=2, y_e=5, x_s=1, x_e=4)

    assert ventana.shape == (3, 3)
    assert ventana == pytest.approx(campo[2:5, 1:4], abs=0.0501)
    entero, _ = R.leer_item(tmp_path, "FWI", "2025-03-01")
    assert np.array_equal(ventana, entero[2:5, 1:4]), "la ventana es un trozo del entero"


def test_las_diferencias_se_deshacen_bit_a_bit():
    """Tambien con saltos que desbordan 16 bits: de `SIN_DATO` al maximo y vuelta."""
    rng = np.random.default_rng(3)
    enteros = rng.integers(-32768, 32768, (6, 9)).astype(np.int16)
    enteros[2, 3:6] = R.SIN_DATO
    enteros[2, 6] = 32767

    assert np.array_equal(R._de_diferencias(R._a_diferencias(enteros)), enteros)


def test_el_item_recuerda_de_donde_sale(tmp_path):
    _guardar(tmp_path, "FWI", "2025-03-01", 12.0, fuente="CEMS")
    _guardar(tmp_path, "FWI", "2024-12-31", 12.0, fuente=R.FUENTE_CUBO)

    assert R.leer_item(tmp_path, "FWI", "2025-03-01")[1] == "CEMS"
    assert R.leer_item(tmp_path, "FWI", "2024-12-31")[1] == "IberFire"


# --- El ultimo dato en o antes ---

def test_el_ultimo_en_o_antes_nunca_es_posterior(tmp_path):
    for fecha in ("2024-12-31", "2025-03-01", "2025-03-11", "2025-03-21"):
        _guardar(tmp_path, "NDVI", fecha)

    d = datetime.date
    assert R.ultimo_en_o_antes(tmp_path, "NDVI", "2025-03-10") == d(2025, 3, 1)
    assert R.ultimo_en_o_antes(tmp_path, "NDVI", "2025-03-11") == d(2025, 3, 11)
    assert R.ultimo_en_o_antes(tmp_path, "NDVI", d(2025, 3, 20)) == d(2025, 3, 11)
    assert R.ultimo_en_o_antes(tmp_path, "NDVI", "2026-11-19") == d(2025, 3, 21)
    assert R.ultimo_en_o_antes(tmp_path, "NDVI", "2025-01-15") == d(2024, 12, 31)


def test_sin_nada_anterior_no_hay_ultimo(tmp_path):
    _guardar(tmp_path, "NDVI", "2025-03-01")

    assert R.ultimo_en_o_antes(tmp_path, "NDVI", "2025-02-28") is None
    assert R.ultimo_en_o_antes(tmp_path, "LAI", "2025-03-01") is None, "cada variable es suya"
    assert R.fechas_disponibles(tmp_path / "no_existe", "NDVI") == []


def test_un_temporal_de_una_escritura_cortada_no_cuenta(tmp_path):
    """Lo que deja un corte a mitad de escritura no puede servirse como dato."""
    _guardar(tmp_path, "NDVI", "2025-03-01")
    (tmp_path / "NDVI" / "2025-03-11.nc.tmp-4242").write_bytes(b"medio fichero")
    (tmp_path / "NDVI" / "notas.nc").write_bytes(b"no es una fecha")

    assert R.fechas_disponibles(tmp_path, "NDVI") == [datetime.date(2025, 3, 1)]


def test_si_la_escritura_falla_no_queda_ni_el_item_ni_el_temporal(tmp_path, monkeypatch):
    import xarray as xr

    def revienta(self, *args, **kwargs):
        raise OSError("disco lleno")

    monkeypatch.setattr(xr.Dataset, "to_netcdf", revienta)
    with pytest.raises(OSError):
        _guardar(tmp_path, "NDVI", "2025-03-01")

    assert list((tmp_path / "NDVI").iterdir()) == []


def test_el_temporal_se_vuelca_a_disco_antes_de_renombrarlo(tmp_path, monkeypatch):
    """Ante un apagado, el renombrado no puede llegar a disco antes que los
    datos: eso dejaria un .nc vacio o truncado con nombre valido."""
    import os

    eventos = []
    fsync_real, replace_real = os.fsync, os.replace

    def fsync(fd):
        eventos.append("fsync")
        return fsync_real(fd)

    def replace(origen, destino):
        eventos.append("replace")
        return replace_real(origen, destino)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)

    _guardar(tmp_path, "NDVI", "2025-03-01")

    assert eventos and eventos[-1] == "replace"
    assert "fsync" in eventos[:-1], "el temporal tiene que volcarse antes del replace"


def test_si_el_volcado_falla_no_queda_ni_el_item_ni_el_temporal(tmp_path, monkeypatch):
    import os

    def revienta(fd):
        raise OSError("fallo de disco")

    monkeypatch.setattr(os, "fsync", revienta)
    with pytest.raises(OSError, match="fallo de disco"):
        _guardar(tmp_path, "NDVI", "2025-03-01")

    assert list((tmp_path / "NDVI").iterdir()) == []


def test_un_sistema_de_ficheros_sin_fullfsync_no_impide_guardar(tmp_path, monkeypatch):
    """F_FULLFSYNC falla con ENOTSUP en exFAT, SMB y algunos discos externos:
    el `fsync` ya hecho es el minimo y la escritura sigue."""
    fcntl = pytest.importorskip("fcntl")

    def no_soportado(fd, orden, *args):
        raise OSError(45, "Operation not supported")

    monkeypatch.setattr(R, "fcntl", fcntl)
    monkeypatch.setattr(fcntl, "F_FULLFSYNC", 51, raising=False)
    monkeypatch.setattr(fcntl, "fcntl", no_soportado)

    _guardar(tmp_path, "NDVI", "2025-03-01", 0.25)

    leido, _ = R.leer_item(tmp_path, "NDVI", "2025-03-01")
    assert leido == pytest.approx(0.25, abs=0.0006)
    assert [p.name for p in (tmp_path / "NDVI").iterdir()] == ["2025-03-01.nc"]


# --- Guardas ---

def test_una_variable_que_no_es_del_recorte_se_rechaza(tmp_path):
    with pytest.raises(KeyError, match="EMPAQUETADO"):
        R.ruta_item(tmp_path, "t2m_mean", "2025-03-01")


def test_un_campo_que_no_es_de_la_rejilla_no_se_guarda(tmp_path):
    with pytest.raises(ValueError, match="rejilla"):
        R.escribir_item(tmp_path, "NDVI", "2025-03-01", np.zeros((3, 3)), Y, X, "CLMS")


def test_leer_un_item_que_no_existe_lo_dice(tmp_path):
    with pytest.raises(FileNotFoundError, match="NDVI"):
        R.leer_item(tmp_path, "NDVI", "2025-03-01")


# --- Tamanyo: el tope de ~2 GB del diseno ---
#
# Campos sinteticos del tamanyo de la rejilla real, hechos para ser PEORES que
# los de verdad: nodos independientes entre si (un SWI real varia mucho menos
# de un nodo al vecino) y sin mar (un tercio de la rejilla real es NaN y no
# ocupa). Medido el 20-11-2026 con estos mismos campos:
#
#     SWI 0,50 MB   FWI 0,29 MB   LST 1,22 MB   NDVI (ruido puro) 1,57 MB
#
# Con los ficheros que caben en 2025-01-01..2026-09 (64 decenas de NDVI y de
# LAI, 640 dias de SWI_001, SWI_020 y LST, 690 de FWI), el peor caso suma
# 128 x 1,57 + 1280 x 0,50 + 640 x 1,22 + 690 x 0,29 = 1,82 GB. Cabe en el
# tope de 2 GB incluso asi; el guion del relleno vuelve a medirlo con los
# datos reales antes de seguir (scripts/recorte_clms.py).

N_Y, N_X = 920, 1188   # la rejilla real


def _suave(rng, celdas_por_lado, minimo, maximo):
    """Un campo de resolucion gruesa llevado a 1 km por interpolacion bilineal:
    lo que es un SWI de 12,5 km, un FWI de 0,25 grados o un LST de 3 km."""
    from scipy.ndimage import zoom

    grueso = rng.uniform(minimo, maximo, (N_Y // celdas_por_lado + 2, N_X // celdas_por_lado + 2))
    return zoom(grueso, celdas_por_lado, order=1)[:N_Y, :N_X].astype(np.float32)


@pytest.mark.parametrize("variable,celdas,rango,tope_mb", [
    ("SWI_001", 12, (0.0, 100.0), 0.60),
    ("FWI", 25, (0.0, 90.0), 0.40),
    ("LST", 3, (270.0, 330.0), 1.35),
])
def test_un_campo_interpolado_cabe_en_su_tope(tmp_path, variable, celdas, rango, tope_mb):
    rng = np.random.default_rng(7)
    y = np.arange(N_Y, dtype=np.float64)
    x = np.arange(N_X, dtype=np.float64)

    ruta = R.escribir_item(tmp_path, variable, "2025-03-01",
                           _suave(rng, celdas, *rango), y, x, "CLMS")

    assert ruta.stat().st_size / 1e6 <= tope_mb


def test_el_peor_caso_de_vegetacion_cabe_en_su_tope(tmp_path):
    """NDVI y LAI vienen de 300 m promediados a 1 km: no son rampas, y la
    diferencia no les ayuda. El peor caso es ruido puro."""
    rng = np.random.default_rng(7)
    y = np.arange(N_Y, dtype=np.float64)
    x = np.arange(N_X, dtype=np.float64)
    ruido = rng.uniform(-0.2, 1.0, (N_Y, N_X)).astype(np.float32)

    ruta = R.escribir_item(tmp_path, "NDVI", "2025-03-01", ruido, y, x, "CLMS")

    assert ruta.stat().st_size / 1e6 <= 1.80
    assert R.tamanyo_total(tmp_path) == ruta.stat().st_size


def test_guardar_las_diferencias_ahorra_de_verdad(tmp_path):
    """Sin la diferencia, este mismo SWI ocupa 1,33 MB. Si alguien la quita
    "para simplificar", el relleno deja de caber en el disco interno."""
    import xarray as xr

    rng = np.random.default_rng(7)
    y = np.arange(N_Y, dtype=np.float64)
    x = np.arange(N_X, dtype=np.float64)
    campo = _suave(rng, 12, 0.0, 100.0)

    con = R.escribir_item(tmp_path, "SWI_001", "2025-03-01", campo, y, x, "CLMS")
    sin = tmp_path / "sin_diferencias.nc"
    xr.Dataset({"v": (("y", "x"), R.empaquetar("SWI_001", campo))}).to_netcdf(
        sin, encoding={"v": {"zlib": True, "complevel": 5, "shuffle": True}})

    assert con.stat().st_size < 0.6 * sin.stat().st_size
