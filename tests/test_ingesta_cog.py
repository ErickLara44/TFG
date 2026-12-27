"""La via COG tiene que dar lo mismo que la NetCDF, leyendo solo la ventana."""
import datetime
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd
import pytest
import xarray as xr

rasterio = pytest.importorskip("rasterio")

from src.ingesta import cdse, clms, cog

ESCALA, NODATA = 0.5, 255


def _campo(semilla=0):
    """uint8 global a 0,1 grados, como el SWI, con un 5 % de huecos."""
    rng = np.random.default_rng(semilla)
    a = rng.integers(0, 201, (1800, 3600), dtype=np.uint8)
    a[rng.random(a.shape) < 0.05] = NODATA
    return a


def _escribir_cog(ruta, a):
    from rasterio.io import MemoryFile
    from rasterio.shutil import copy
    perfil = dict(driver="GTiff", dtype="uint8", count=1, height=a.shape[0], width=a.shape[1],
                  crs="EPSG:4326", transform=rasterio.transform.from_origin(-180, 90, 0.1, 0.1),
                  nodata=NODATA)
    with MemoryFile() as m:
        with m.open(**perfil) as d:
            d.write(a, 1)
        with m.open() as d:
            copy(d, ruta, driver="COG", compress="DEFLATE", blocksize=256)


def _escribir_nc(ruta, campos):
    lat = 90 - (np.arange(1800) + 0.5) * 0.1
    lon = -180 + (np.arange(3600) + 0.5) * 0.1
    ds = xr.Dataset({n: (("lat", "lon"), a) for n, a in campos.items()},
                    coords={"lat": lat, "lon": lon})
    for n in campos:
        ds[n].attrs = {"scale_factor": ESCALA, "add_offset": 0.0, "_FillValue": np.uint8(NODATA)}
    ds.to_netcdf(ruta)


def _banda(href):
    return {"href": str(href), "escala": ESCALA, "offset": 0.0, "nodata": NODATA}


def test_la_ventana_es_la_misma_que_la_del_netcdf(tmp_path):
    a = _campo()
    _escribir_cog(tmp_path / "a.tiff", a)
    _escribir_nc(tmp_path / "a.nc", {"SWI_001": a})
    valores, lat, lon = cog.leer_ventana(_banda(tmp_path / "a.tiff"))
    with xr.open_dataset(tmp_path / "a.nc") as ds:
        r = clms._recortar_a_iberia(ds)
        np.testing.assert_allclose(lat, r.lat.values, atol=1e-9)
        np.testing.assert_allclose(lon, r.lon.values, atol=1e-9)
        np.testing.assert_allclose(valores, r["SWI_001"].values, atol=1e-6)
    assert np.isnan(valores).any()


@pytest.fixture
def s3_falso(tmp_path, monkeypatch):
    """Un servidor con la forma de S3: rutas /cubo/clave, HEAD y Range."""
    pedidos = []

    class S3(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _servir(self, cuerpo):
            ruta = tmp_path / self.path.split("?")[0].lstrip("/")
            pedidos.append([self.command, self.path, self.headers.get("Authorization", ""), 0])
            if not ruta.is_file():
                self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers()
                return
            datos = ruta.read_bytes()
            m = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
            if m:
                ini, fin = int(m[1]), min(int(m[2] or len(datos) - 1), len(datos) - 1)
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {ini}-{fin}/{len(datos)}")
                datos = datos[ini:fin + 1]
            else:
                self.send_response(200)
            self.send_header("Content-Length", str(len(datos)))
            self.end_headers()
            if cuerpo:
                pedidos[-1][3] = len(datos)
                self.wfile.write(datos)

        def do_GET(self): self._servir(True)
        def do_HEAD(self): self._servir(False)
        def log_message(self, *a): pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), S3)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("CDSE_S3_ENDPOINT", f"127.0.0.1:{srv.server_port}")
    monkeypatch.setenv("CDSE_S3_ACCESS_KEY", "clave")
    monkeypatch.setenv("CDSE_S3_SECRET_KEY", "secreta")
    yield tmp_path, pedidos
    srv.shutdown()


def test_por_s3_solo_se_leen_trozos_y_van_firmados(s3_falso):
    raiz, pedidos = s3_falso
    a = _campo(1)
    (raiz / "eodata").mkdir()
    _escribir_cog(raiz / "eodata" / "a.tiff", a)
    valores, _, _ = cog.leer_ventana(_banda("s3://eodata/a.tiff"))
    local, _, _ = cog.leer_ventana(_banda(raiz / "eodata" / "a.tiff"))
    np.testing.assert_array_equal(valores, local)
    assert all(p[1].startswith("/eodata/a.tiff") for p in pedidos)
    assert all("Credential=clave/" in p[2] for p in pedidos)
    assert not any("secreta" in " ".join(map(str, p)) for p in pedidos)
    assert sum(p[3] for p in pedidos) < 0.15 * (raiz / "eodata" / "a.tiff").stat().st_size


def test_sin_claves_se_para_diciendo_cuales(monkeypatch):
    monkeypatch.delenv("CDSE_S3_ACCESS_KEY", raising=False)
    monkeypatch.setenv("CDSE_S3_SECRET_KEY", "x")
    with pytest.raises(RuntimeError, match="CDSE_S3_ACCESS_KEY"):
        cog.leer_ventana(_banda("s3://eodata/a.tiff"))


def test_un_fichero_que_no_existe_no_deja_nada_a_medias(tmp_path):
    item = {"id": "x", "bandas": {"NDVI": _banda(tmp_path / "no.tiff")}}
    with pytest.raises(Exception):
        cog.descargar(item, tmp_path / "x.nc", dormir=lambda s: None)
    assert not list(tmp_path.glob("x.nc*"))


def test_de_cada_decena_de_lai_se_queda_la_version_mas_alta():
    f1, f2 = datetime.date(2025, 8, 1), datetime.date(2025, 8, 11)
    items = [{"id": f"c_gls_LAI300-RT{v}_2025{n}0000_GLOBE", "fecha": f}
             for f, n, v in ((f2, "0820", 2), (f1, "0810", 6), (f2, "0820", 6), (f1, "0810", 0))]
    assert [i["id"].split("_")[2] for i in cdse.ultimas_versiones(items)] == ["LAI300-RT6"] * 2
    lst = [{"id": f"c_gls_LST_{h}", "fecha": f1} for h in range(24)]
    assert len(cdse.ultimas_versiones(lst)) == 24


def test_el_swi_se_fecha_por_el_fin_y_lleva_sus_dos_bandas():
    activo = {"href": "s3://eodata/x.tiff", "nodata": 255.0, "raster:scale": 0.5}
    crudo = {"id": "c_gls_SWI_202508121200", "assets": {"swi001": activo, "swi020": activo},
             "properties": {"datetime": "2025-08-11T12:00:00Z", "end_datetime": "2025-08-12T12:00:00Z"}}

    class Sesion:
        def post(self, url, json, timeout):
            assert json["collections"] == ["clms_swi_global_12.5km_daily_v4_cog"]

            class R:
                status_code = 200
                def raise_for_status(self): pass
                def json(self): return {"features": [crudo], "links": []}
            return R()

    dia = datetime.date(2025, 8, 12)
    (item,) = cog.buscar(clms.COLECCION_SWI, dia, dia, sesion=Sesion())
    assert item["fecha"] == dia and set(item["bandas"]) == {"SWI_001", "SWI_020"}
    assert item["bandas"]["SWI_001"]["offset"] == 0.0
    sin_escala = {**crudo, "assets": {**crudo["assets"], "swi001": {"href": "s3://x"}}}
    with pytest.raises(KeyError, match="escala"):
        cog._normalizar(sin_escala, clms.COLECCION_SWI, {"SWI_001": "swi001"})


def test_el_swi_v3_va_al_dia_siguiente_del_fichero_como_en_iberfire():
    activo = {"href": "s3://eodata/x.tiff", "nodata": 255.0, "raster:scale": 0.5}
    pedido = {}

    def crudo(fin):
        ini = fin - datetime.timedelta(days=1)
        return {"id": f"c_gls_SWI_{fin:%Y%m%d}1200", "assets": {"swi001": activo, "swi020": activo},
                "properties": {"datetime": f"{ini}T12:00:00Z", "end_datetime": f"{fin}T12:00:00Z"}}

    class Sesion:
        def post(self, url, json, timeout):
            pedido.update(json)

            class R:
                status_code = 200
                def raise_for_status(self): pass
                def json(self):
                    return {"features": [crudo(datetime.date(2025, 6, d)) for d in (29, 30)]
                            + [crudo(datetime.date(2025, 7, d)) for d in (1, 2)], "links": []}
            return R()

    d1, d2 = datetime.date(2025, 7, 1), datetime.date(2025, 7, 2)
    items = cog.buscar(clms.COLECCION_SWI_V3, d1, d2, sesion=Sesion())
    assert pedido["collections"] == ["clms_swi_global_12.5km_daily_v3_cog"]
    # El 1 de julio lleva el fichero del 30 de junio: hay que pedir desde ahi.
    assert pedido["datetime"].startswith("2025-06-30T")
    assert {i["fecha"]: i["id"][10:18] for i in items} == {d1: "20250630", d2: "20250701"}


def test_proveer_mes_da_lo_mismo_por_las_dos_vias(tmp_path, monkeypatch):
    est = xr.Dataset(coords={"y": 2400000.0 - 1000.0 * np.arange(60),
                             "x": 3100000.0 + 1000.0 * np.arange(70)})
    dias = pd.date_range("2025-08-01", periods=3)
    for i, d in enumerate(dias):
        a, b = _campo(10 + i), _campo(20 + i)
        _escribir_cog(tmp_path / f"a{i}.tiff", a)
        _escribir_cog(tmp_path / f"b{i}.tiff", b)
        _escribir_nc(tmp_path / f"{i}.nc", {"SWI_001": a, "SWI_020": b})
    items = [{"id": str(i), "fecha": d.date(),
              "bandas": {"SWI_001": _banda(tmp_path / f"a{i}.tiff"),
                         "SWI_020": _banda(tmp_path / f"b{i}.tiff")}} for i, d in enumerate(dias)]

    def copiar(item, destino, **_):
        import shutil
        return shutil.copyfile(tmp_path / f"{item['id']}.nc", destino)

    comun = dict(variables=("SWI_001", "SWI_020"), _dias=dias)
    por_nc = clms.proveer_mes(2025, 8, est, area_de_paso=tmp_path / "p1",
                              _buscar=lambda *a: items, _descargar=copiar, **comun)
    monkeypatch.setattr(cog, "buscar", lambda *a, **k: items)
    por_cog = cog.proveer_mes(2025, 8, est, area_de_paso=tmp_path / "p2", **comun)
    for n in ("SWI_001", "SWI_020"):
        assert np.isfinite(por_cog[n].values).mean() > 0.9
        np.testing.assert_allclose(por_cog[n].values, por_nc[n].values, atol=1e-5)
    assert not list((tmp_path / "p2").iterdir())       # las ventanas se borran
