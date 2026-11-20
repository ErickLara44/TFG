"""El relleno y el proceso diario de CLMS, item a item, sin red.

Los dobles son los de tests/test_ingesta_clms_proveer.py: un buscador que
devuelve items inventados y un descargador que escribe un NetCDF plausible.
"""
import datetime

import numpy as np
import pytest
import xarray as xr

from src.ingesta import recorte
from src.ingesta import recorte_clms as C

LAT = np.array([43.75, 43.5, 43.25])
LON = np.array([-10.75, -10.5, -10.25])
# Origen FINO para NDVI y LAI (300 m en la realidad): puntos cada 0,003 grados
# alrededor de las celdas del destino (que son de 1 km: ~0,009 x 0,012 grados),
# para que `remallar_media` tenga con que promediar. Con el origen de 0,25 grados
# de LAT/LON ningun punto cae en esas celdas y todo sale NaN.
FINA_LAT = np.arange(43.50, 43.46, -0.003)
FINA_LON = np.arange(-10.60, -10.54, 0.003)
D = datetime.date


@pytest.fixture
def rejilla():
    return C.Rejilla(xr.Dataset(coords={
        "y": np.array([2_492_195.9911, 2_491_195.9911]),
        "x": np.array([2_674_734.3466, 2_675_734.3466, 2_676_734.3466])}))


def _items(prefijo, fechas, por_dia=1):
    return [{"id": f"{prefijo}_{f:%Y%m%d}_{h:02d}", "fecha": f, "href": "https://x",
             "bytes": 10_000_000}
            for f in fechas for h in range(por_dia)]


def _descargador(registro, valores=None, falla_en=None):
    """Doble de `descargar_item`. `valores[id]` fija el valor del campo de ese item."""
    def descargar(item, destino):
        if falla_en is not None and len(registro) == falla_en:
            raise ConnectionError("el portatil se ha ido de la red")
        registro.append(item["id"])
        valor = (valores or {}).get(item["id"], 300.0 if "LST" in item["id"] else 1.0)
        campo = np.full((1, len(LAT), len(LON)), valor)
        fino = np.full((1, len(FINA_LAT), len(FINA_LON)), valor)
        if "NDVI" in item["id"] or "LAI" in item["id"]:
            nombre, factor = ("NDVI", 0.5) if "NDVI" in item["id"] else ("LAI", 2.0)
            destino.parent.mkdir(parents=True, exist_ok=True)
            xr.Dataset({nombre: (("time", "lat", "lon"), fino * factor)},
                       coords={"time": [0], "lat": FINA_LAT, "lon": FINA_LON}).to_netcdf(destino)
            return destino
        if "SWI" in item["id"]:
            variables = {f"SWI_{n:03d}": campo * n for n in (1, 20)}
        elif "NDVI" in item["id"]:
            variables = {"NDVI": campo * 0.5}
        elif "LAI" in item["id"]:
            variables = {"LAI": campo * 2.0}
        else:
            variables = {"LST": campo}
        destino.parent.mkdir(parents=True, exist_ok=True)
        xr.Dataset({k: (("time", "lat", "lon"), v) for k, v in variables.items()},
                   coords={"time": [0], "lat": LAT, "lon": LON}).to_netcdf(destino)
        return destino
    return descargar


def _procesar(tmp_path, rejilla, nombre, items, descargar, **kw):
    return C.procesar_producto(C.PRODUCTOS[nombre], items, rejilla, tmp_path / "recorte",
                               tmp_path / "paso", descargar, avisar=lambda _: None, **kw)


# --- Un item, un fichero por variable ---

def test_swi_001_y_swi_020_salen_de_la_misma_descarga(tmp_path, rejilla):
    bajados = []
    _procesar(tmp_path, rejilla, "SWI", _items("c_gls_SWI", [D(2025, 1, 1)]),
              _descargador(bajados))

    assert len(bajados) == 1
    for variable, esperado in (("SWI_001", 1.0), ("SWI_020", 20.0)):
        valores, fuente = recorte.leer_item(tmp_path / "recorte", variable, "2025-01-01")
        assert fuente == "CLMS"
        assert valores == pytest.approx(np.full((2, 3), esperado), abs=0.06)


def test_ndvi_se_guarda_por_decena_no_expandido_a_diario(tmp_path, rejilla):
    decenas = [D(2025, 1, 1), D(2025, 1, 11), D(2025, 1, 21)]
    _procesar(tmp_path, rejilla, "NDVI", _items("c_gls_NDVI300", decenas), _descargador([]))

    assert recorte.fechas_disponibles(tmp_path / "recorte", "NDVI") == [
        D(2025, 1, 10), D(2025, 1, 20), D(2025, 1, 31)], "con el dia en que acaba cada decena"


# --- Reanudable por item ---

def test_un_item_que_ya_esta_no_se_vuelve_a_bajar(tmp_path, rejilla):
    items = _items("c_gls_SWI", [D(2025, 1, d) for d in (1, 2, 3)])
    bajados = []
    assert _procesar(tmp_path, rejilla, "SWI", items, _descargador(bajados)).hechos == 3

    assert _procesar(tmp_path, rejilla, "SWI", items, _descargador(bajados)).hechos == 0
    assert len(bajados) == 3


def test_tras_un_corte_solo_se_baja_lo_que_faltaba(tmp_path, rejilla):
    items = _items("c_gls_SWI", [D(2025, 1, d) for d in (1, 2, 3, 4)])
    bajados = []
    with pytest.raises(ConnectionError):
        _procesar(tmp_path, rejilla, "SWI", items, _descargador(bajados, falla_en=2))

    _procesar(tmp_path, rejilla, "SWI", items, _descargador(bajados))

    assert [b[-11:-3] for b in bajados] == ["20250101", "20250102", "20250103", "20250104"]


def test_el_proceso_diario_solo_baja_lo_nuevo(tmp_path, rejilla):
    """Es el relleno aplicado a lo que falte: mismo codigo, catalogo mas largo."""
    ayer = _items("c_gls_SWI", [D(2025, 1, 1), D(2025, 1, 2)])
    hoy = ayer + _items("c_gls_SWI", [D(2025, 1, 3)])
    bajados = []
    _procesar(tmp_path, rejilla, "SWI", ayer, _descargador(bajados))
    _procesar(tmp_path, rejilla, "SWI", hoy, _descargador(bajados))

    assert bajados[-1] == "c_gls_SWI_20250103_00" and len(bajados) == 3


# --- El crudo no se queda ---

def test_el_area_de_paso_queda_vacia_tambien_si_la_extraccion_falla(tmp_path, rejilla):
    def descarga_rota(item, destino):
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_bytes(b"esto no es un NetCDF")
        return destino

    with pytest.raises(Exception):
        _procesar(tmp_path, rejilla, "SWI", _items("c_gls_SWI", [D(2025, 1, 1)]), descarga_rota)

    assert list((tmp_path / "paso").iterdir()) == []
    assert recorte.fechas_disponibles(tmp_path / "recorte", "SWI_001") == []


def test_nunca_hay_mas_de_un_crudo_a_la_vez(tmp_path, rejilla):
    maximo = {"n": 0}
    base = _descargador([])

    def espia(item, destino):
        maximo["n"] = max(maximo["n"], len(list(destino.parent.glob("*.nc")))
                          if destino.parent.exists() else 0)
        return base(item, destino)

    _procesar(tmp_path, rejilla, "NDVI",
              _items("c_gls_NDVI300", [D(2025, 1, 1), D(2025, 1, 11)]), espia)

    assert maximo["n"] == 0, "al empezar a bajar uno, el anterior ya no esta"


# --- LST: horas que se acumulan ---

def _lst(dias, horas=3):
    return _items("c_gls_LST", dias, por_dia=horas)


def test_la_media_diaria_de_lst_es_la_de_sus_horas(tmp_path, rejilla):
    items = _lst([D(2025, 1, 1), D(2025, 1, 2)])
    valores = {"c_gls_LST_20250101_00": 290.0, "c_gls_LST_20250101_01": 300.0,
               "c_gls_LST_20250101_02": 310.0}
    _procesar(tmp_path, rejilla, "LST", items, _descargador([], valores))

    media, fuente = recorte.leer_item(tmp_path / "recorte", "LST", "2025-01-01")
    assert fuente == "CLMS"
    assert media == pytest.approx(np.full((2, 3), 300.0), abs=0.06)


def test_el_ultimo_dia_del_catalogo_no_se_cierra(tmp_path, rejilla):
    """La fuente puede seguir publicandole horas, y un dia cerrado no se reabre."""
    items = _lst([D(2025, 1, 1), D(2025, 1, 2)])
    _procesar(tmp_path, rejilla, "LST", items, _descargador([]))

    assert recorte.fechas_disponibles(tmp_path / "recorte", "LST") == [D(2025, 1, 1)]
    _, _, apuntadas = C.leer_parcial(tmp_path / "recorte", D(2025, 1, 2))
    assert len(apuntadas) == 3, "sus horas estan bajadas y apuntadas, esperando"


def test_una_hora_ya_bajada_no_se_repite_aunque_el_dia_no_haya_cerrado(tmp_path, rejilla):
    items = _lst([D(2025, 1, 1), D(2025, 1, 2)], horas=4)
    bajados = []
    with pytest.raises(ConnectionError):
        _procesar(tmp_path, rejilla, "LST", items, _descargador(bajados, falla_en=2))
    assert recorte.fechas_disponibles(tmp_path / "recorte", "LST") == []

    _procesar(tmp_path, rejilla, "LST", items, _descargador(bajados))

    assert len(bajados) == 8 and len(set(bajados)) == 8, "ocho horas, ninguna dos veces"
    assert recorte.fechas_disponibles(tmp_path / "recorte", "LST") == [D(2025, 1, 1)]


def test_cuando_llega_un_dia_nuevo_el_anterior_se_cierra_con_las_horas_nuevas(tmp_path, rejilla):
    primero = _lst([D(2025, 1, 1)], horas=2)
    _procesar(tmp_path, rejilla, "LST", primero, _descargador([]))
    assert recorte.fechas_disponibles(tmp_path / "recorte", "LST") == []

    despues = _lst([D(2025, 1, 1)], horas=3) + _lst([D(2025, 1, 2)], horas=1)
    bajados = []
    _procesar(tmp_path, rejilla, "LST", despues, _descargador(bajados))

    assert sorted(bajados) == ["c_gls_LST_20250101_02", "c_gls_LST_20250102_00"]
    assert recorte.fechas_disponibles(tmp_path / "recorte", "LST") == [D(2025, 1, 1)]
    assert not (tmp_path / "recorte" / "LST" / ".parcial" / "2025-01-01.npz").exists()


def test_una_celda_sin_ninguna_hora_valida_queda_en_nan(tmp_path, rejilla):
    campo = np.full((2, 3), 300.0)
    hueco = campo.copy()
    hueco[0, 0] = np.nan
    C.acumular_hora(tmp_path, D(2025, 1, 1), "a", hueco)
    C.acumular_hora(tmp_path, D(2025, 1, 1), "b", hueco)
    C.cerrar_dia(tmp_path, D(2025, 1, 1), rejilla)

    media, _ = recorte.leer_item(tmp_path, "LST", "2025-01-01")
    assert np.isnan(media[0, 0]) and media[1, 1] == pytest.approx(300.0, abs=0.06)


def test_un_parcial_ilegible_se_tira_y_el_dia_empieza_de_cero(tmp_path):
    ruta = tmp_path / "LST" / ".parcial" / "2025-01-01.npz"
    ruta.parent.mkdir(parents=True)
    ruta.write_bytes(b"medio fichero")

    assert C.leer_parcial(tmp_path, D(2025, 1, 1)) is None
    assert not ruta.exists()


# --- Tope y proyeccion ---

def test_al_llegar_al_tope_no_se_baja_nada_mas(tmp_path, rejilla):
    items = _items("c_gls_SWI", [D(2025, 1, d) for d in (1, 2, 3)])
    bajados, avisos = [], []
    C.procesar_producto(C.PRODUCTOS["SWI"], items, rejilla, tmp_path / "recorte",
                        tmp_path / "paso", _descargador(bajados), tope_bytes=1,
                        avisar=avisos.append)

    assert len(bajados) == 1, "el primero entra con el recorte vacio; el segundo ya no"
    assert "tope" in avisos[0]


def test_medir_baja_solo_los_primeros(tmp_path, rejilla):
    items = _items("c_gls_SWI", [D(2025, 1, d) for d in range(1, 10)])
    bajados = []
    assert _procesar(tmp_path, rejilla, "SWI", items, _descargador(bajados), limite=2).hechos == 2
    assert len(bajados) == 2


def test_la_proyeccion_extrapola_el_tamanyo_medio_de_cada_variable(tmp_path, rejilla):
    _procesar(tmp_path, rejilla, "SWI", _items("c_gls_SWI", [D(2025, 1, 1), D(2025, 1, 2)]),
              _descargador([]))
    almacen = tmp_path / "recorte"
    medio = sum(f.stat().st_size for f in (almacen / "SWI_001").glob("*.nc")) / 2

    assert C.proyeccion(almacen, {"SWI_001": 640}) == int(640 * medio)
    assert C.proyeccion(almacen, {"LST": 640}) == 0, "sin ficheros de LST no hay con que proyectar"


def test_lst_va_el_ultimo():
    assert C.ORDEN[-1] == "LST"
    assert set(C.ORDEN) == set(C.PRODUCTOS)


# --- El guion ---

def test_el_proceso_diario_pregunta_desde_lo_ultimo_que_tiene(tmp_path, rejilla):
    from scripts import recorte_clms as G

    desde = D(2025, 1, 1)
    assert G.inicio_de(C.PRODUCTOS["SWI"], tmp_path / "recorte", desde, diario=True) == desde

    _procesar(tmp_path, rejilla, "SWI", _items("c_gls_SWI", [D(2025, 3, 4), D(2025, 3, 5)]),
              _descargador([]))
    assert G.inicio_de(C.PRODUCTOS["SWI"], tmp_path / "recorte", desde, diario=True) == D(2025, 3, 5)
    assert G.inicio_de(C.PRODUCTOS["SWI"], tmp_path / "recorte", desde, diario=False) == desde


def test_la_copia_del_cubo_no_cuenta_como_ultimo_dato_del_proceso_diario(tmp_path, rejilla):
    """El respaldo del 2024-12-31 esta en el mismo almacen, pero es anterior a
    `desde`: el diario tiene que empezar en 2025-01-01, no saltarse el anyo."""
    from scripts import recorte_clms as G

    recorte.escribir_item(tmp_path, "SWI_001", "2024-12-31", np.zeros((2, 3)),
                          rejilla.y, rejilla.x, recorte.FUENTE_CUBO)
    assert G.inicio_de(C.PRODUCTOS["SWI"], tmp_path, D(2025, 1, 1), diario=True) == D(2025, 1, 1)


def test_la_proyeccion_cuenta_una_vez_la_decena_guardada_con_su_fin(tmp_path, rejilla):
    """NDVI se guarda con el ultimo dia de la decena y el catalogo lo fecha por el primero."""
    from scripts import recorte_clms as G

    almacen = tmp_path / "recorte"
    recorte.escribir_item(almacen, "NDVI", D(2025, 1, 10), np.zeros((2, 3)),
                          rejilla.y, rejilla.x, "CLMS")
    items = _items("c_gls_NDVI300", [D(2025, 1, 1), D(2025, 1, 11)])
    assert G.fechas_esperadas(C.PRODUCTOS["NDVI"], items, almacen, "NDVI") == 2


def test_la_proyeccion_de_un_producto_diario_no_cambia(tmp_path, rejilla):
    from scripts import recorte_clms as G

    almacen = tmp_path / "recorte"
    recorte.escribir_item(almacen, "SWI_001", D(2025, 1, 1), np.zeros((2, 3)),
                          rejilla.y, rejilla.x, "CLMS")
    recorte.escribir_item(almacen, "SWI_001", D(2024, 12, 31), np.zeros((2, 3)),
                          rejilla.y, rejilla.x, recorte.FUENTE_CUBO)
    items = _items("c_gls_SWI", [D(2025, 1, 1), D(2025, 1, 2)])
    assert G.fechas_esperadas(C.PRODUCTOS["SWI"], items, almacen, "SWI_001") == 2


def test_medir_baja_dias_enteros_de_lst():
    """Tres HORAS de LST no cierran ningun dia, y sin fichero no hay tamanyo
    que proyectar: la medida diria que LST no ocupa nada."""
    from scripts import recorte_clms as G

    assert G.limite_de(C.PRODUCTOS["LST"], 3) == 72
    assert G.limite_de(C.PRODUCTOS["SWI"], 3) == 3
    assert G.limite_de(C.PRODUCTOS["LST"], None) is None


def _con_ganchos(tmp_path, rejilla, items, descargar, nombre="SWI", **kw):
    """`procesar_producto` como lo llama el guion: fallos de item capturados."""
    fallos = []
    kw.setdefault("avisar", lambda _: None)
    kw.setdefault("al_fallar", lambda item, error: fallos.append(item["id"]))
    r = C.procesar_producto(C.PRODUCTOS[nombre], items, rejilla, tmp_path / "recorte",
                            tmp_path / "paso", descargar, **kw)
    return r, fallos


def test_un_item_que_falla_se_apunta_y_la_pasada_sigue(tmp_path, rejilla):
    items = _items("c_gls_SWI", [D(2025, 1, 1), D(2025, 1, 2), D(2025, 1, 3)])
    bien = _descargador([])

    def descargar(item, destino):
        if item["fecha"] == D(2025, 1, 2):
            raise ConnectionError("se cayo la red")
        return bien(item, destino)

    r, avisados = _con_ganchos(tmp_path, rejilla, items, descargar)

    assert r.hechos == 2 and r.parada is None
    assert [i for i, _ in r.fallos] == ["c_gls_SWI_20250102_00"] == avisados
    assert "se cayo la red" in str(r.fallos[0][1])
    assert recorte.fechas_disponibles(tmp_path / "recorte", "SWI_001") == [D(2025, 1, 1), D(2025, 1, 3)]
    assert list((tmp_path / "paso").iterdir()) == []
    # Al relanzar solo se pide lo que fallo.
    pedidos = []
    r2, _ = _con_ganchos(tmp_path, rejilla, items, _descargador(pedidos))
    assert pedidos == ["c_gls_SWI_20250102_00"] and r2.fallos == []


def test_sin_gancho_de_fallo_el_primer_error_sube_como_antes(tmp_path, rejilla):
    with pytest.raises(ConnectionError):
        _procesar(tmp_path, rejilla, "SWI", _items("c_gls_SWI", [D(2025, 1, 1)]),
                  _descargador([], falla_en=0))


@pytest.mark.parametrize("error", [TypeError("bug"), AttributeError("bug"),
                                   NameError("bug"), AssertionError("bug"),
                                   ImportError("bug"), KeyError("bug")])
def test_un_error_de_programacion_sale_de_la_pasada_y_no_se_apunta_como_fallo(
        tmp_path, rejilla, error):
    """Un bug no es un fallo del item: repetido en 15.800 items costaria 500 GB de nada."""
    items = _items("c_gls_SWI", [D(2025, 1, 1), D(2025, 1, 2)])

    def descargar(item, destino):
        raise error

    with pytest.raises(type(error)):
        _con_ganchos(tmp_path, rejilla, items, descargar)


def test_un_token_que_no_se_obtiene_para_la_pasada_entera(tmp_path, rejilla):
    from src.ingesta.cdse import ErrorDeToken

    pedidos = []

    def descargar(item, destino):
        pedidos.append(item["id"])
        raise ErrorDeToken("CDSE no ha dado el token de usuario (HTTP 401).")

    items = _items("c_gls_SWI", [D(2025, 1, d) for d in (1, 2, 3)])
    with pytest.raises(ErrorDeToken):
        _con_ganchos(tmp_path, rejilla, items, descargar)
    assert len(pedidos) == 1, "pasar al item siguiente con la misma clave mala no la arregla"


def test_una_rejilla_que_no_casa_para_la_pasada_entera(tmp_path, rejilla, monkeypatch):
    real = tmp_path / "recorte"
    monkeypatch.setattr(recorte, "directorio_por_defecto", lambda: real)
    items = _items("c_gls_SWI", [D(2025, 1, 1), D(2025, 1, 2)])
    pedidos = []
    with pytest.raises(C.RejillaNoContrastada):
        C.procesar_producto(C.PRODUCTOS["SWI"], items, rejilla, real, tmp_path / "paso",
                            _descargador(pedidos), al_fallar=lambda i, e: None,
                            avisar=lambda _: None)
    assert pedidos == []


def test_cinco_fallos_seguidos_cortan_la_pasada_y_un_acierto_reinicia_la_cuenta(tmp_path, rejilla):
    bien = _descargador([])
    pedidos = []

    def descargar(item, destino):
        pedidos.append(item["id"])
        if item["fecha"].day in (4, 5):          # dos fallos, un acierto, y luego todo cae
            raise ConnectionError("red")
        if item["fecha"].day >= 7:
            raise ConnectionError("red")
        return bien(item, destino)

    items = _items("c_gls_SWI", [D(2025, 1, d) for d in range(1, 20)])
    mensajes = []
    r, _ = _con_ganchos(tmp_path, rejilla, items, descargar, avisar=mensajes.append)

    assert r.parada == "racha"
    assert len(r.fallos) == 2 + 5
    assert pedidos[-1] == "c_gls_SWI_20250111_00", "para tras el quinto seguido (dias 7 a 11)"
    assert any("seguidos" in m for m in mensajes)


def test_el_gancho_antes_de_bajar_puede_parar_la_pasada(tmp_path, rejilla):
    pedidos = []
    items = _items("c_gls_SWI", [D(2025, 1, 1), D(2025, 1, 2)])
    r, _ = _con_ganchos(tmp_path, rejilla, items, _descargador(pedidos),
                        antes_de_bajar=lambda item: "espacio")
    assert r.parada == "espacio" and r.hechos == 0 and pedidos == []


def test_el_guion_para_antes_de_llenar_el_disco(tmp_path, rejilla, monkeypatch):
    from collections import namedtuple

    from scripts import recorte_clms as G

    Uso = namedtuple("Uso", "total used free")
    monkeypatch.setattr(G.shutil, "disk_usage", lambda ruta: Uso(100e9, 99e9, 1e9))
    mensajes = []
    gancho = G.sin_sitio_para(4.0, tmp_path / "paso", avisar=mensajes.append)

    assert gancho({"id": "x"}) == "espacio"
    assert "1.0 GB libres" in mensajes[0] and "4.0" in mensajes[0]
    monkeypatch.setattr(G.shutil, "disk_usage", lambda ruta: Uso(100e9, 90e9, 10e9))
    assert gancho({"id": "x"}) is None


def test_se_para_al_llegar_al_tope_y_lo_dice(tmp_path, rejilla):
    pedidos = []
    items = _items("c_gls_SWI", [D(2025, 1, 1), D(2025, 1, 2)])
    r, _ = _con_ganchos(tmp_path, rejilla, items, _descargador(pedidos), tope_bytes=1)
    assert r.hechos == 1 and r.parada == "tope" and len(pedidos) == 1


def _entorno_de_guion(tmp_path, rejilla, monkeypatch, descargar, catalogo):
    """Todo lo que `main` toca fuera del repo, en tmp_path y con dobles."""
    from scripts import recorte_clms as G
    from src.ingesta import cdse

    monkeypatch.setattr(G, "local_dir", lambda: tmp_path)
    monkeypatch.setattr(recorte, "directorio_por_defecto", lambda: tmp_path / "recorte")
    rejilla.contrastada_con_el_cubo = True   # lo que haria el `del_cubo` real
    monkeypatch.setattr(C.Rejilla, "del_cubo", classmethod(lambda cls, ruta=None: rejilla))
    monkeypatch.setattr(cdse, "token_cdse_usuario", lambda: ("TOKEN-SECRETO", 600.0))
    monkeypatch.setattr(cdse, "buscar_items",
                        lambda coleccion, inicio, fin, **kw: catalogo.get(coleccion, []))
    monkeypatch.setattr(cdse, "descargar_item", lambda item, destino, cache: descargar(item, destino))
    return G


def test_sin_credenciales_dice_las_dos_variables_y_no_escribe_nada(tmp_path, rejilla,
                                                                   monkeypatch, capsys):
    G = _entorno_de_guion(tmp_path, rejilla, monkeypatch, _descargador([]), {})
    from src.ingesta import cdse

    def no_debe_llamarse(*a, **k):
        raise AssertionError("no se busca sin credenciales")

    monkeypatch.setattr(cdse, "buscar_items", no_debe_llamarse)
    monkeypatch.delenv("CDSE_USERNAME", raising=False)
    monkeypatch.delenv("CDSE_PASSWORD", raising=False)

    assert G.main(["--productos", "SWI"]) == 1

    salida = capsys.readouterr().out
    assert "CDSE_USERNAME" in salida and "CDSE_PASSWORD" in salida
    assert list(tmp_path.iterdir()) == []


def test_una_pasada_con_un_fallo_sale_distinta_de_cero_y_lo_nombra_sin_secretos(
        tmp_path, rejilla, monkeypatch, capsys):
    from src.ingesta.clms import COLECCION_SWI

    items = _items("c_gls_SWI", [D(2025, 1, 1), D(2025, 1, 2)])
    bien = _descargador([])

    def descargar(item, destino):
        if item["fecha"] == D(2025, 1, 1):
            raise ConnectionError("fallo con la clave-muy-secreta de alguien@example.org")
        return bien(item, destino)

    G = _entorno_de_guion(tmp_path, rejilla, monkeypatch, descargar, {COLECCION_SWI: items})
    monkeypatch.setenv("CDSE_USERNAME", "alguien@example.org")
    monkeypatch.setenv("CDSE_PASSWORD", "clave-muy-secreta")

    assert G.main(["--productos", "SWI"]) == 2

    salida = capsys.readouterr().out
    assert "FALLARON 1" in salida and "c_gls_SWI_20250101_00" in salida
    for secreto in ("clave-muy-secreta", "alguien@example.org", "TOKEN-SECRETO"):
        assert secreto not in salida
    assert recorte.fechas_disponibles(tmp_path / "recorte", "SWI_001") == [D(2025, 1, 2)]


def test_un_bug_en_la_pasada_sale_con_su_traza_y_no_como_fallo_de_item(
        tmp_path, rejilla, monkeypatch):
    from src.ingesta.clms import COLECCION_SWI

    def descargar(item, destino):
        raise TypeError("bug de programacion")

    G = _entorno_de_guion(tmp_path, rejilla, monkeypatch, descargar,
                          {COLECCION_SWI: _items("c_gls_SWI", [D(2025, 1, 1)])})
    monkeypatch.setenv("CDSE_USERNAME", "u")
    monkeypatch.setenv("CDSE_PASSWORD", "p")
    with pytest.raises(TypeError):
        G.main(["--productos", "SWI"])


def test_una_clave_revocada_a_mitad_de_pasada_sale_con_1_sin_insistir(
        tmp_path, rejilla, monkeypatch, capsys):
    from src.ingesta.cdse import ErrorDeToken
    from src.ingesta.clms import COLECCION_SWI

    pedidos = []

    def descargar(item, destino):
        pedidos.append(item["id"])
        raise ErrorDeToken("CDSE no ha dado el token de usuario (HTTP 401). Revisa CDSE_USERNAME.")

    G = _entorno_de_guion(tmp_path, rejilla, monkeypatch, descargar,
                          {COLECCION_SWI: _items("c_gls_SWI", [D(2025, 1, d) for d in (1, 2, 3)])})
    monkeypatch.setenv("CDSE_USERNAME", "u")
    monkeypatch.setenv("CDSE_PASSWORD", "p")

    assert G.main(["--productos", "SWI"]) == 1
    assert len(pedidos) == 1 and "HTTP 401" in capsys.readouterr().out


def test_una_racha_de_fallos_sale_con_5(tmp_path, rejilla, monkeypatch, capsys):
    from src.ingesta.clms import COLECCION_SWI

    def descargar(item, destino):
        raise ConnectionError("red")

    G = _entorno_de_guion(tmp_path, rejilla, monkeypatch, descargar,
                          {COLECCION_SWI: _items("c_gls_SWI", [D(2025, 1, d) for d in range(1, 12)])})
    monkeypatch.setenv("CDSE_USERNAME", "u")
    monkeypatch.setenv("CDSE_PASSWORD", "p")

    assert G.main(["--productos", "SWI"]) == 5
    assert "FALLARON 5" in capsys.readouterr().out


def test_ctrl_c_deja_lo_guardado_y_al_relanzar_no_se_repite(tmp_path, rejilla, monkeypatch, capsys):
    from src.ingesta.clms import COLECCION_SWI

    items = _items("c_gls_SWI", [D(2025, 1, 1), D(2025, 1, 2), D(2025, 1, 3)])
    pedidos = []
    bien = _descargador(pedidos)
    cortar = {"si": True}

    def descargar(item, destino):
        if cortar["si"] and item["fecha"] == D(2025, 1, 2):
            raise KeyboardInterrupt
        return bien(item, destino)

    G = _entorno_de_guion(tmp_path, rejilla, monkeypatch, descargar, {COLECCION_SWI: items})
    monkeypatch.setenv("CDSE_USERNAME", "u")
    monkeypatch.setenv("CDSE_PASSWORD", "p")

    assert G.main(["--productos", "SWI"]) == 130
    assert recorte.fechas_disponibles(tmp_path / "recorte", "SWI_001") == [D(2025, 1, 1)]
    assert list((tmp_path / "crudos_clms").iterdir()) == []

    cortar["si"] = False
    pedidos.clear()
    G.main(["--productos", "SWI"])
    assert pedidos == ["c_gls_SWI_20250102_00", "c_gls_SWI_20250103_00"]


def test_listar_no_pide_token_ni_escribe(tmp_path, rejilla, monkeypatch, capsys):
    from src.ingesta import cdse
    from src.ingesta.clms import COLECCION_SWI

    G = _entorno_de_guion(tmp_path, rejilla, monkeypatch, _descargador([]),
                          {COLECCION_SWI: _items("c_gls_SWI", [D(2025, 1, 1)])})
    monkeypatch.setattr(cdse, "token_cdse_usuario",
                        lambda: (_ for _ in ()).throw(AssertionError("no se pide token")))
    monkeypatch.delenv("CDSE_USERNAME", raising=False)

    assert G.main(["--listar", "--productos", "SWI"]) == 0
    assert "SWI: 1 ítems" in capsys.readouterr().out
    assert not (tmp_path / "recorte").exists()


# --- El token de descarga ---

def test_el_token_de_descarga_se_pide_con_usuario_y_el_cliente_publico(monkeypatch):
    import requests

    from src.ingesta.cdse import URL_TOKEN, token_cdse_usuario

    visto = {}

    class Respuesta:
        def raise_for_status(self):
            pass

        def json(self):
            return {"access_token": "abc", "expires_in": 600}

    def post(url, timeout=None, data=None):
        visto.update(url=url, data=data)
        return Respuesta()

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setenv("CDSE_USERNAME", "alguien@example.org")
    monkeypatch.setenv("CDSE_PASSWORD", "secreto")

    assert token_cdse_usuario() == ("abc", 600.0)
    assert visto["url"] == URL_TOKEN
    assert visto["data"] == {"grant_type": "password", "client_id": "cdse-public",
                             "username": "alguien@example.org", "password": "secreto"}


@pytest.mark.parametrize("falta", ["CDSE_USERNAME", "CDSE_PASSWORD"])
def test_sin_credenciales_de_usuario_se_dice_cual_falta(monkeypatch, falta):
    from src.ingesta.cdse import token_cdse_usuario

    monkeypatch.setenv("CDSE_USERNAME", "alguien@example.org")
    monkeypatch.setenv("CDSE_PASSWORD", "secreto")
    monkeypatch.delenv(falta)

    with pytest.raises(RuntimeError, match=falta):
        token_cdse_usuario()


# --- Unidades ---

def test_un_producto_empaquetado_se_escribe_en_unidades_fisicas(tmp_path, rejilla):
    """El SWI de origen viene en enteros con scale_factor; el recorte lo guarda en porcentaje."""
    def descarga_empaquetada(item, destino):
        fisico = np.full((1, len(LAT), len(LON)), 42.0)   # se guarda como 1400 * 0.03 + 0
        ds = xr.Dataset({"SWI_001": (("time", "lat", "lon"), fisico),
                         "SWI_020": (("time", "lat", "lon"), fisico)},
                        coords={"time": [0], "lat": LAT, "lon": LON})
        destino.parent.mkdir(parents=True, exist_ok=True)
        codificacion = {n: {"dtype": "int16", "scale_factor": 0.03, "add_offset": 0.0,
                            "_FillValue": -32768} for n in ("SWI_001", "SWI_020")}
        ds.to_netcdf(destino, encoding=codificacion)
        return destino

    _procesar(tmp_path, rejilla, "SWI", _items("c_gls_SWI", [D(2025, 1, 1)]),
              descarga_empaquetada)

    valores, _ = recorte.leer_item(tmp_path / "recorte", "SWI_001", "2025-01-01")
    assert valores == pytest.approx(np.full((2, 3), 42.0), abs=0.06)


def test_un_campo_que_no_esta_en_las_unidades_del_canal_no_se_escribe(tmp_path, rejilla):
    """LST en grados Celsius (o NDVI sin desempaquetar) entraria al modelo como otra cosa."""
    with pytest.raises(ValueError, match="unidades"):
        _procesar(tmp_path, rejilla, "LST", _items("c_gls_LST", [D(2025, 1, 1)], por_dia=1),
                  _descargador([], {"c_gls_LST_20250101_00": 25.0}))

    assert recorte.fechas_disponibles(tmp_path / "recorte", "LST") == []
    assert not (tmp_path / "recorte" / "LST" / ".parcial").exists()
    assert list((tmp_path / "paso").iterdir()) == []


# --- Rejilla ---

def test_los_ejes_escritos_son_los_de_la_rejilla_del_cubo(tmp_path, rejilla):
    _procesar(tmp_path, rejilla, "SWI", _items("c_gls_SWI", [D(2025, 1, 1)]), _descargador([]))

    with xr.open_dataset(recorte.ruta_item(tmp_path / "recorte", "SWI_001", "2025-01-01")) as ds:
        assert np.array_equal(ds.y.values, rejilla.y) and np.array_equal(ds.x.values, rejilla.x)


def test_una_rejilla_con_los_ejes_al_reves_se_rechaza():
    estaticas = xr.Dataset(coords={"y": np.array([1.0e6, 2.0e6]),
                                   "x": np.array([2_674_734.3466, 2_675_734.3466])})
    with pytest.raises(ValueError, match="eje y"):
        C.Rejilla(estaticas)


def test_un_campo_de_otra_forma_que_la_rejilla_no_se_escribe(rejilla):
    campo = np.full((3, 3), 0.5)
    with pytest.raises(ValueError, match="No se escribe nada"):
        C._exigir_unidades("NDVI", campo, rejilla)


# --- Cortes: un crudo superviviente no se da por bueno ---

def test_un_crudo_superviviente_de_una_ejecucion_muerta_se_borra_antes_de_bajar(tmp_path, rejilla):
    paso = tmp_path / "paso"
    paso.mkdir()
    viejo = paso / "c_gls_SWI_20250101_00.nc"
    viejo.write_bytes(b"un crudo a medias")
    (paso / "c_gls_SWI_20250101_00.nc.tmp").write_bytes(b"x")
    visto = {}
    base = _descargador([])

    def descargar(item, destino):
        visto["existia"] = destino.exists()
        return base(item, destino)

    _procesar(tmp_path, rejilla, "SWI", _items("c_gls_SWI", [D(2025, 1, 1)]), descargar)

    assert visto["existia"] is False
    assert list(paso.iterdir()) == []


# --- Secretos ---

def test_el_token_de_usuario_no_deja_las_credenciales_en_ningun_error(monkeypatch):
    import traceback

    import requests

    from src.ingesta.cdse import token_cdse_usuario

    class Fallo(Exception):
        pass

    def post(url, timeout=None, data=None):
        raise Fallo(f"conexion rota con {data}")   # una libreria que vuelca el cuerpo

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setenv("CDSE_USERNAME", "alguien@example.org")
    monkeypatch.setenv("CDSE_PASSWORD", "clave-muy-secreta")

    with pytest.raises(RuntimeError) as visto:
        token_cdse_usuario()

    volcado = "".join(traceback.format_exception(visto.value))
    assert "clave-muy-secreta" not in volcado and "alguien@example.org" not in volcado


def test_un_401_del_token_no_deja_las_credenciales_y_dice_el_codigo(monkeypatch):
    import requests

    from src.ingesta.cdse import token_cdse_usuario

    class Respuesta:
        status_code = 401

        def raise_for_status(self):
            error = requests.HTTPError("401 Client Error: Unauthorized for url: https://x")
            error.response = self
            raise error

    monkeypatch.setattr(requests, "post", lambda *a, **k: Respuesta())
    monkeypatch.setenv("CDSE_USERNAME", "alguien@example.org")
    monkeypatch.setenv("CDSE_PASSWORD", "clave-muy-secreta")

    with pytest.raises(RuntimeError, match="HTTP 401") as visto:
        token_cdse_usuario()
    assert "clave-muy-secreta" not in str(visto.value)


def test_ni_el_token_ni_las_credenciales_salen_por_pantalla_ni_en_un_fallo_de_descarga(
        tmp_path, rejilla, monkeypatch, capsys):
    """Recorrido real de la descarga: token de usuario -> TokenCache -> descargar_item."""
    import traceback

    import requests

    from src.ingesta import cdse

    class Respuesta:
        status_code = 401
        headers = {}

        def raise_for_status(self):
            raise requests.HTTPError("401 Client Error: Unauthorized for url: https://x/zip")

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class Sesion:
        def get(self, url, headers=None, **kw):
            return Respuesta()

    class Requests:
        @staticmethod
        def post(url, timeout=None, data=None):
            class R:
                def raise_for_status(self):
                    pass

                def json(self):
                    return {"access_token": "TOKEN-QUE-NO-DEBE-SALIR", "expires_in": 600}
            return R()

    monkeypatch.setattr(requests, "post", Requests.post)
    monkeypatch.setenv("CDSE_USERNAME", "alguien@example.org")
    monkeypatch.setenv("CDSE_PASSWORD", "clave-muy-secreta")
    cache = cdse.TokenCache(cdse.token_cdse_usuario)

    def descargar(item, destino):
        return cdse.descargar_item(item, destino, cache, sesion=Sesion(), dormir=lambda s: None)

    with pytest.raises(requests.HTTPError) as visto:
        C.procesar_producto(C.PRODUCTOS["SWI"], _items("c_gls_SWI", [D(2025, 1, 1)]), rejilla,
                            tmp_path / "recorte", tmp_path / "paso", descargar)

    todo = "".join(traceback.format_exception(visto.value)) + "".join(capsys.readouterr())
    for secreto in ("TOKEN-QUE-NO-DEBE-SALIR", "clave-muy-secreta", "alguien@example.org"):
        assert secreto not in todo


# === Ronda de arreglos 1 ===

def test_el_error_del_token_no_cuelga_el_original_ni_como_contexto_ni_como_causa(monkeypatch):
    """`from None` solo oculta el contexto al imprimir: `__context__` sigue ahi, con el cuerpo."""
    import requests

    from src.ingesta.cdse import token_cdse_usuario

    class Respuesta:
        status_code = 401

        def raise_for_status(self):
            error = requests.HTTPError("401")
            error.request = type("P", (), {"body": "password=clave-muy-secreta"})()
            error.response = self
            raise error

    monkeypatch.setattr(requests, "post", lambda *a, **k: Respuesta())
    monkeypatch.setenv("CDSE_USERNAME", "alguien@example.org")
    monkeypatch.setenv("CDSE_PASSWORD", "clave-muy-secreta")

    with pytest.raises(RuntimeError) as visto:
        token_cdse_usuario()

    assert visto.value.__context__ is None and visto.value.__cause__ is None
    assert "HTTP 401" in str(visto.value)


def test_un_entero_sin_desempaquetar_se_para_aunque_su_mediana_quepa(tmp_path, rejilla):
    """SWI crudo en 0-200 con escala 0,5: la mediana de un verano seco cabe en 0-100."""
    def descarga_sin_atributos(item, destino):
        crudo = np.full((1, len(LAT), len(LON)), 60, dtype=np.int16)
        destino.parent.mkdir(parents=True, exist_ok=True)
        xr.Dataset({n: (("time", "lat", "lon"), crudo) for n in ("SWI_001", "SWI_020")},
                   coords={"time": [0], "lat": LAT, "lon": LON}).to_netcdf(destino)
        return destino

    with pytest.raises(ValueError, match="empaquet"):
        _procesar(tmp_path, rejilla, "SWI", _items("c_gls_SWI", [D(2025, 1, 1)]),
                  descarga_sin_atributos)

    assert recorte.fechas_disponibles(tmp_path / "recorte", "SWI_001") == []


def test_una_pasada_de_lst_no_deja_mas_de_un_parcial_vivo(tmp_path, rejilla):
    """Un parcial son ~10 MB y cuenta para el tope: los dias se cierran segun avanza la pasada."""
    items = _lst([D(2025, 1, d) for d in range(1, 7)], horas=2)
    vivos = []
    base = _descargador([])

    def espia(item, destino):
        vivos.append(len(list((tmp_path / "recorte" / "LST" / ".parcial").glob("*.npz")))
                     if (tmp_path / "recorte" / "LST" / ".parcial").exists() else 0)
        return base(item, destino)

    _procesar(tmp_path, rejilla, "LST", items, espia)

    assert max(vivos) <= 1, vivos
    assert len(recorte.fechas_disponibles(tmp_path / "recorte", "LST")) == 5


# --- Hallazgo 4: NDVI y LAI llevan la fecha del FIN de su decena ---

@pytest.mark.parametrize("inicio, fin", [
    (D(2025, 1, 1), D(2025, 1, 10)), (D(2025, 1, 11), D(2025, 1, 20)),
    (D(2025, 1, 21), D(2025, 1, 31)),
    (D(2025, 2, 21), D(2025, 2, 28)), (D(2024, 2, 21), D(2024, 2, 29)),
    (D(2025, 4, 21), D(2025, 4, 30))])
def test_la_decena_se_guarda_con_el_dia_en_que_acaba(tmp_path, rejilla, inicio, fin):
    _procesar(tmp_path, rejilla, "LAI", _items("c_gls_LAI300", [inicio]), _descargador([]))

    assert recorte.fechas_disponibles(tmp_path / "recorte", "LAI") == [fin]


def test_una_consulta_anterior_al_fin_de_la_decena_no_la_usa(tmp_path, rejilla):
    """El compuesto del 1 al 10 trae observaciones del 10 y se publica despues."""
    _procesar(tmp_path, rejilla, "NDVI", _items("c_gls_NDVI300", [D(2025, 1, 1)]),
              _descargador([]))
    almacen = tmp_path / "recorte"

    assert recorte.ultimo_en_o_antes(almacen, "NDVI", D(2025, 1, 5)) is None
    assert recorte.ultimo_en_o_antes(almacen, "NDVI", D(2025, 1, 9)) is None
    assert recorte.ultimo_en_o_antes(almacen, "NDVI", D(2025, 1, 10)) == D(2025, 1, 10)


def test_la_decena_guardada_con_la_fecha_nueva_se_reconoce_como_hecha(tmp_path, rejilla):
    items = _items("c_gls_NDVI300", [D(2025, 1, 1), D(2025, 1, 11)])
    bajados = []
    assert _procesar(tmp_path, rejilla, "NDVI", items, _descargador(bajados)).hechos == 2
    assert _procesar(tmp_path, rejilla, "NDVI", items, _descargador(bajados)).hechos == 0
    assert len(bajados) == 2


# --- Hallazgo 2: un item vacio no se escribe ---

def test_ndvi_y_lai_con_origen_fino_llevan_valores_y_pasan_por_la_media(
        tmp_path, rejilla, monkeypatch):
    from src.ingesta import rejilla as R

    llamadas = []
    real = R.remallar_media
    monkeypatch.setattr(R, "remallar_media", lambda *a, **k: llamadas.append(1) or real(*a, **k))
    _procesar(tmp_path, rejilla, "NDVI", _items("c_gls_NDVI300", [D(2025, 1, 1)]), _descargador([]))
    _procesar(tmp_path, rejilla, "LAI", _items("c_gls_LAI300", [D(2025, 1, 1)]), _descargador([]))

    assert len(llamadas) == 2, "NDVI y LAI se remallan por media, no por interpolacion"
    for variable, esperado in (("NDVI", 0.5), ("LAI", 2.0)):
        valores, fuente = recorte.leer_item(tmp_path / "recorte", variable, "2025-01-10")
        assert fuente == "CLMS"
        assert valores == pytest.approx(np.full((2, 3), esperado), abs=0.01)


def test_la_rama_de_media_es_la_de_ndvi_y_lai_y_no_la_de_swi_ni_lst():
    assert {n for n, p in C.PRODUCTOS.items() if p.por_media} == {"NDVI", "LAI"}


def test_un_ndvi_entero_en_nan_no_se_escribe_y_el_error_dice_variable_fecha_y_fraccion(
        tmp_path, rejilla):
    """Con el origen de 0,25 grados ningun punto cae en las celdas: todo NaN."""
    def descarga_gruesa(item, destino):
        destino.parent.mkdir(parents=True, exist_ok=True)
        xr.Dataset({"NDVI": (("time", "lat", "lon"), np.full((1, 3, 3), 0.5))},
                   coords={"time": [0], "lat": LAT, "lon": LON}).to_netcdf(destino)
        return destino

    with pytest.raises(ValueError) as visto:
        _procesar(tmp_path, rejilla, "NDVI", _items("c_gls_NDVI300", [D(2025, 1, 1)]),
                  descarga_gruesa)

    mensaje = str(visto.value)
    assert "NDVI" in mensaje and "2025-01-10" in mensaje and "0%" in mensaje
    assert recorte.fechas_disponibles(tmp_path / "recorte", "NDVI") == []
    assert list((tmp_path / "paso").iterdir()) == []


def test_la_fraccion_minima_se_mide_dentro_de_espanya(rejilla):
    campo = np.full((2, 3), np.nan)
    campo[0, :] = 0.5                      # la fila de arriba (la de Espanya) llena
    rejilla.mascara_espana = np.array([[True, True, True], [False, False, False]])
    C._exigir_cobertura("NDVI", D(2025, 1, 10), campo, rejilla)

    rejilla.mascara_espana = np.array([[False, False, False], [True, True, True]])
    with pytest.raises(ValueError, match="NDVI.*2025-01-10"):
        C._exigir_cobertura("NDVI", D(2025, 1, 10), campo, rejilla)


def test_un_swi_diario_normal_no_se_rechaza_pero_uno_muerto_si(rejilla):
    """El SWI diario cubre por diseno entre el 46 y el 73 % de las celdas (franjas de pasada)."""
    campo = np.full((2, 3), np.nan)
    campo.flat[:3] = 50.0                  # 50 %
    C._exigir_cobertura("SWI_001", D(2025, 1, 1), campo, rejilla)
    campo.flat[:] = np.nan
    campo.flat[0] = 50.0                   # 17 %
    with pytest.raises(ValueError, match="SWI_001"):
        C._exigir_cobertura("SWI_001", D(2025, 1, 1), campo, rejilla)
    with pytest.raises(ValueError):
        C._exigir_cobertura("NDVI", D(2025, 1, 10), np.where(np.arange(6).reshape(2, 3) < 2, 0.5, np.nan), rejilla)


# --- Hallazgo 1: la rejilla se contrasta con la del cubo ---

def test_una_rejilla_con_el_origen_desplazado_se_rechaza():
    """Mismo tamanyo, ejes en convencion de centro: escribiria el campo medio kilometro corrido."""
    estaticas = xr.Dataset(coords={"y": np.array([2_492_195.9911, 2_491_195.9911]) - 500.0,
                                   "x": np.array([2_674_734.3466, 2_675_734.3466,
                                                  2_676_734.3466]) + 500.0})
    with pytest.raises(ValueError, match="eje"):
        C.Rejilla(estaticas)


def test_una_rejilla_con_otra_resolucion_se_rechaza():
    estaticas = xr.Dataset(coords={"y": np.array([2_492_195.9911, 2_491_695.9911]),
                                   "x": np.array([2_674_734.3466, 2_675_734.3466])})
    with pytest.raises(ValueError, match="eje"):
        C.Rejilla(estaticas)


def test_la_rejilla_del_cubo_real_es_la_de_datacube_static():
    if not C.RUTA_ESTATICAS.exists():
        pytest.skip("data/datacube_static.nc no esta en este arbol")
    r = C.Rejilla.del_cubo()
    assert r.contrastada_con_el_cubo and r.mascara_espana is not None
    assert r.mascara_espana.shape == (920, 1188) and r.mascara_espana.any()


def test_contrastar_con_un_fichero_de_otra_forma_dice_que_no_casa(tmp_path, rejilla):
    ruta = tmp_path / "otro.nc"
    xr.Dataset(coords={"y": rejilla.y, "x": rejilla.x}).to_netcdf(ruta)

    with pytest.raises(ValueError, match=r"920.*1188|forma"):
        rejilla.contrastar_con_el_cubo(ruta)


def test_el_almacen_real_exige_una_rejilla_contrastada(tmp_path, rejilla, monkeypatch):
    real = tmp_path / "real"
    monkeypatch.setattr(recorte, "directorio_por_defecto", lambda: real)

    with pytest.raises(C.RejillaNoContrastada, match="contrast"):
        C.procesar_item(C.PRODUCTOS["SWI"], _items("c_gls_SWI", [D(2025, 1, 1)])[0], rejilla,
                        real, tmp_path / "paso", _descargador([]))
    assert not real.exists()

    rejilla.contrastada_con_el_cubo = True
    C.procesar_item(C.PRODUCTOS["SWI"], _items("c_gls_SWI", [D(2025, 1, 1)])[0], rejilla,
                    real, tmp_path / "paso", _descargador([]))
    assert recorte.fechas_disponibles(real, "SWI_001") == [D(2025, 1, 1)]
