"""El filtrado de FIRMS en vivo, y la mascara que lo alimenta."""
import numpy as np
import pandas as pd
import pytest


def _detecciones(filas):
    """DataFrame con la forma que devuelve src.firms.a_rejilla."""
    return pd.DataFrame(
        {
            "fil": [f for f, _, _ in filas],
            "col": [c for _, c, _ in filas],
            "acq_date": pd.to_datetime([a for _, _, a in filas]),
        }
    )


def test_una_celda_con_ocho_anyos_es_sitio_fijo():
    """Una celda con detecciones en 8 anyos distintos es una instalacion.

    Son 234 celdas (0,13%) que aportan el 4,8% de las detecciones, con mediana
    de 14 cada una frente a 1 en el resto. Ver el docstring de src/firms.py.
    """
    from src.firms import celdas_de_sitios_fijos

    fija = [(10, 20, f"{anyo}-07-15") for anyo in range(2012, 2020)]   # 8 anyos
    ocasional = [(30, 40, f"{anyo}-07-15") for anyo in range(2012, 2015)]  # 3

    fijos = celdas_de_sitios_fijos(_detecciones(fija + ocasional))
    assert fijos == {(10, 20)}


def test_varias_detecciones_del_mismo_anyo_no_hacen_un_sitio_fijo():
    """El criterio son ANYOS distintos, no numero de detecciones."""
    from src.firms import celdas_de_sitios_fijos

    muchas = [(10, 20, f"2015-07-{dia:02d}") for dia in range(1, 21)]
    assert celdas_de_sitios_fijos(_detecciones(muchas)) == set()


def test_quitar_sitios_fijos_usa_la_misma_lista():
    """Las dos funciones no pueden divergir: una define y la otra aplica."""
    from src.firms import celdas_de_sitios_fijos, quitar_sitios_fijos

    fija = [(10, 20, f"{anyo}-07-15") for anyo in range(2012, 2020)]
    ocasional = [(30, 40, "2015-07-15")]
    d = _detecciones(fija + ocasional)

    fijos = celdas_de_sitios_fijos(d)
    quedan = quitar_sitios_fijos(d, verbose=False)

    assert (10, 20) in fijos
    assert set(zip(quedan["fil"], quedan["col"])) == {(30, 40)}


# --- El filtrado en vivo ---

@pytest.fixture
def mascara():
    from src.api.firms_live import Mascara

    # Mismo origen y convencion que data/firms_sitios_fijos.json, con una
    # unica celda marcada como instalacion.
    return Mascara(
        origen_x=2674734.3466,
        origen_y=2492195.9911,
        res=1000.0,
        celdas=frozenset({(457, 361)}),
    )


def _fila(lat, lon, confidence="n", frp=12.0, acq_date="2026-09-21"):
    return {"latitude": str(lat), "longitude": str(lon), "confidence": confidence,
            "frp": str(frp), "acq_date": acq_date}


def test_indice_celda_y_centro_celda_son_inversos(mascara):
    """Fija la convencion: floor desde el origen tratado como borde."""
    from src.api.firms_live import centro_celda, indice_celda

    lat, lon = centro_celda(mascara, 457, 361)
    assert indice_celda(mascara, lat, lon) == (457, 361)


def test_descarta_la_confianza_baja(mascara):
    """VIIRS da la confianza como l/n/h. Solo valen n y h."""
    from src.api.firms_live import centro_celda, filtrar

    a = centro_celda(mascara, 500, 300)
    b = centro_celda(mascara, 500, 301)
    filas = [_fila(*a, confidence="l"), _fila(*b, confidence="l")]
    assert filtrar(filas, mascara) == []


def test_descarta_una_deteccion_suelta(mascara):
    """Una quema de rastrojo es una deteccion aislada; un incendio produce
    varias contiguas. El minimo de 2 celdas-dia esta calibrado contra
    EFFIS >=30 ha. [R51]"""
    from src.api.firms_live import centro_celda, filtrar

    sola = centro_celda(mascara, 500, 300)
    assert filtrar([_fila(*sola)], mascara) == []


def test_conserva_dos_celdas_contiguas(mascara):
    from src.api.firms_live import centro_celda, filtrar

    a = centro_celda(mascara, 500, 300)
    b = centro_celda(mascara, 500, 301)
    focos = filtrar([_fila(*a), _fila(*b)], mascara)
    assert len(focos) == 2
    assert {f["confianza"] for f in focos} == {"n"}


def test_descarta_las_celdas_de_la_mascara(mascara):
    """El sitio fijo se cae aunque tenga vecino: no es un incendio."""
    from src.api.firms_live import centro_celda, filtrar

    fijo = centro_celda(mascara, 457, 361)
    vecino = centro_celda(mascara, 457, 362)
    otro = centro_celda(mascara, 457, 363)

    focos = filtrar([_fila(*fijo), _fila(*vecino), _fila(*otro)], mascara)
    celdas = {(round(f["lat"], 4), round(f["lon"], 4)) for f in focos}
    assert (round(fijo[0], 4), round(fijo[1], 4)) not in celdas
    assert len(focos) == 2


def test_una_fila_ilegible_no_tumba_la_capa(mascara):
    """El CSV del NRT llega a veces con filas truncadas."""
    from src.api.firms_live import centro_celda, filtrar

    a = centro_celda(mascara, 500, 300)
    b = centro_celda(mascara, 500, 301)
    # Confianza valida para que la fila llegue al parseo de coordenadas.
    filas = [_fila(*a), {"latitude": "", "longitude": "x", "confidence": "n"}, _fila(*b)]
    assert len(filtrar(filas, mascara)) == 2


def test_el_rotulo_no_dice_incendios():
    """El filtro type==0 (fuego de vegetacion) no existe en los productos NRT
    y es el que mas descarta: 13,5% de MODIS y 30% de VIIRS. Rotular esto como
    "incendios activos" seria afirmar algo que los datos no sostienen."""
    from src.api.firms_live import ROTULO

    assert "anomal" in ROTULO.lower()
    assert "incendio" not in ROTULO.lower()


def test_la_mascara_versionada_se_lee_y_trae_las_234_celdas():
    from src.api.firms_live import MASCARA_PATH, Mascara

    if not MASCARA_PATH.exists():
        pytest.skip("falta data/firms_sitios_fijos.json: correr scripts/export_fixed_sites.py")
    m = Mascara.desde_json(MASCARA_PATH)
    assert m.res == 1000.0
    assert len(m.celdas) == 234


# --- El endpoint, la cache y el secreto ---

CLAVE = "CLAVE-SECRETA-DE-PRUEBA-0123456789"


@pytest.fixture
def entorno_firms(monkeypatch, mascara):
    """Cliente de pruebas con cache vacia, mascara sintetica y clave en el entorno."""
    from fastapi.testclient import TestClient

    from src.api import firms_live, main

    monkeypatch.setattr(firms_live, "_cache", None)
    monkeypatch.setattr(firms_live, "_mascara", mascara)
    monkeypatch.setenv("FIRMS_MAP_KEY", CLAVE)
    return TestClient(main.app), firms_live, mascara


def _csv(mascara, *celdas):
    from src.api.firms_live import centro_celda

    lineas = ["latitude,longitude,confidence,frp,acq_date"]
    for fil, col in celdas:
        lat, lon = centro_celda(mascara, fil, col)
        lineas.append(f"{lat},{lon},n,10.0,2026-11-20")
    return "\n".join(lineas)


def _simular_firms(monkeypatch, firms_live, respuesta):
    """Sustituye httpx.AsyncClient por un doble que cuenta las peticiones."""
    import httpx

    llamadas = []

    class Doble:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url):
            llamadas.append(url)
            return respuesta(url)

    monkeypatch.setattr(firms_live.httpx, "AsyncClient", Doble)
    return llamadas


def test_el_endpoint_sirve_los_focos_con_su_rotulo(monkeypatch, entorno_firms):
    import httpx

    cliente, firms_live, mascara = entorno_firms
    texto = _csv(mascara, (500, 300), (500, 301), (457, 361))
    _simular_firms(monkeypatch, firms_live,
                   lambda url: httpx.Response(200, text=texto, request=httpx.Request("GET", url)))

    d = cliente.get("/fires/active").json()

    assert len(d["focos"]) == 2
    assert d["rotulo"] == "anomalías térmicas 24 h"
    assert d["sensor"] == firms_live.SENSOR
    assert d["ventana_horas"] == 24


def test_la_cache_evita_una_segunda_peticion(monkeypatch, entorno_firms):
    import httpx

    cliente, firms_live, mascara = entorno_firms
    texto = _csv(mascara, (500, 300), (500, 301))
    llamadas = _simular_firms(monkeypatch, firms_live,
                              lambda url: httpx.Response(200, text=texto, request=httpx.Request("GET", url)))

    cliente.get("/fires/active")
    cliente.get("/fires/active")
    assert len(llamadas) == 1

    # Caducada la cache, vuelve a pedir.
    monkeypatch.setattr(firms_live, "_cache", (firms_live._cache[0] - firms_live.TTL_SEGUNDOS - 1,
                                               firms_live._cache[1]))
    cliente.get("/fires/active")
    assert len(llamadas) == 2


def test_sin_clave_devuelve_error_legible(monkeypatch, entorno_firms):
    cliente, _, _ = entorno_firms
    monkeypatch.delenv("FIRMS_MAP_KEY")

    d = cliente.get("/fires/active").json()

    assert "FIRMS_MAP_KEY" in d["error"]


def test_la_clave_no_sale_en_la_respuesta_ni_en_el_registro(monkeypatch, entorno_firms, capsys):
    """Un 500 de FIRMS: el mensaje de httpx lleva la URL, y la URL lleva la clave."""
    import httpx

    cliente, firms_live, _ = entorno_firms
    _simular_firms(monkeypatch, firms_live,
                   lambda url: httpx.Response(500, text="fallo", request=httpx.Request("GET", url)))

    r = cliente.get("/fires/active")
    salida = capsys.readouterr()

    assert "error" in r.json()
    assert CLAVE not in r.text
    assert CLAVE not in salida.out + salida.err
