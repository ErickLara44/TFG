"""El fetcher no puede tapar NaN despues de normalizar.

Defecto que fija este test: `get_ignition_tensor` dedica quince lineas a
explicar por que los NaN se rellenan POR CANAL y en unidades CRUDAS, ANTES de
normalizar (contrato F-07)... y antes terminaba con
`np.nan_to_num(raw[np.newaxis, ...], nan=0.0)` sobre el tensor YA NORMALIZADO,
que es exactamente lo que el comentario dice que esta mal. Si el relleno por
canal se deja algo, ese `nan_to_num` lo tapaba y nadie se enteraba.

R22 (revision de esta tarea): la primera version de este test comprobaba la
ausencia de la subcadena "nan_to_num" en TODO el fichero, lo que prohibia
hasta nombrar la funcion en un comentario o en el propio mensaje de error --
obligando a rodeos artificiales sin probar nada sobre el comportamiento real.
Sustituido por un test DE COMPORTAMIENTO: se inyecta un NaN en un canal que
`nan_fill_values` no cubre de verdad (LAI es `nan_neutral`, pero si su media
en las estadisticas es NaN -- un fichero de stats corrupto o degenerado --
el relleno usa NaN como relleno y el hueco sobrevive) y se comprueba que
`get_ignition_tensor` lo detecta y falla con `ValueError` nombrando ese
canal, en vez de taparlo en silencio. El test de fichero que queda es un
guardia de regresion mas estrecho: ninguna llamada real a `np.nan_to_num(`.

Las Global Constraints del proyecto prohiben el valor por defecto plausible.
"""
import asyncio
import datetime
import json
import re
from pathlib import Path

import numpy as np
import pytest

from src import features as F
from src.api import data_fetcher as df

FUENTE = Path(__file__).resolve().parents[1] / "src" / "api" / "data_fetcher.py"


def test_no_hay_llamadas_reales_a_nan_to_num():
    """Guardia de fichero, mas estrecha que un simple grep de subcadena: solo
    prohibe la llamada real `np.nan_to_num(`, no que el nombre de la funcion
    aparezca en un comentario o en un mensaje de error explicando por que no
    se usa. [R22]"""
    texto = FUENTE.read_text()
    assert re.search(r"np\.nan_to_num\(", texto) is None, (
        "np.nan_to_num(...) sobre un tensor ya normalizado convierte un hueco "
        "en la media del canal y lo hace en silencio. El relleno va antes de "
        "normalizar, por canal (ver nan_fill_values)."
    )


def test_usa_la_rejilla_unica():
    """No solo el import: ningun `argmin` sobre ds.x/ds.y puede sobrevivir en
    el fichero, o una segunda convencion (como la que tenia get_spread_tensor
    hasta R21) pasaria este test sin ser detectada. [R21]"""
    texto = FUENTE.read_text()
    assert "from src.grid import" in texto, (
        "data_fetcher debe usar src.grid, no su propio argmin"
    )

    for linea in texto.splitlines():
        if "argmin" not in linea:
            continue
        # Los argmin sobre el eje temporal (ds.time / target_dt) no son la
        # convencion de rejilla que este test vigila -- solo x/y lo son.
        if "ds.x" in linea or "ds.y" in linea:
            pytest.fail(
                f"queda un argmin sobre ds.x/ds.y fuera de src.grid: {linea!r}. "
                "Usa celda_desde_xy/celdas_desde_xy de src.grid."
            )


def _fake_climate_records(end_date_str: str, n: int = 7) -> list[dict]:
    end = datetime.date.fromisoformat(end_date_str)
    records = []
    for i in range(n):
        d = end - datetime.timedelta(days=n - 1 - i)
        records.append({
            "date": d.isoformat(), "fuente": "archivo",
            "t2m_mean": 18.0, "t2m_max": 24.0, "t2m_range": 9.0,
            "RH_min": 35.0, "RH_max": 70.0,
            "wind_speed_mean": 4.0, "wind_speed_max": 9.0,
            "wind_direction_mean": 45.0, "wind_direction_at_max_speed": 90.0,
            "surface_pressure_mean": 950.0, "total_precipitation_mean": 0.0,
        })
    return records


def test_get_ignition_tensor_avisa_si_queda_nan_tras_el_relleno(
    monkeypatch, tmp_path, synthetic_datacube
):
    """Defecto que fija este test: el NaN que sobrevive al relleno por canal
    (contrato F-07) tiene que hacer fallar la peticion, nombrando el canal, no
    desaparecer en un `np.nan_to_num` silencioso sobre el tensor normalizado.

    LAI es el unico canal `nan_neutral` del registro: su relleno normal es su
    propia media. Aqui la media que trae el fichero de estadisticas es NaN
    (un fichero corrupto o degenerado, no imposible en produccion), asi que
    el relleno "cubre" el canal con NaN y el hueco sobrevive -- exactamente
    el caso que `nan_fill_values` no resuelve por si solo y que antes tapaba
    el `nan_to_num` final.
    """
    ds = synthetic_datacube.copy(deep=True)
    ds["LAI"] = (ds["LAI"].dims, np.full(ds["LAI"].shape, np.nan, dtype=np.float32))

    stats = {name: {"mean": 0.0, "std": 1.0} for name in F.IGNITION_CHANNELS}
    stats["LAI"] = {"mean": float("nan"), "std": 1.0}
    stats_path = tmp_path / "ignition_stats.json"
    stats_path.write_text(json.dumps(stats))
    monkeypatch.setattr(df, "IGNITION_STATS_PATH", stats_path)
    monkeypatch.setattr(df, "__ignition_stats_cache", None)
    monkeypatch.setattr(df, "get_datacube", lambda: ds)

    async def fake_fetch(lat, lon, end_date, n_days=7):
        return _fake_climate_records(end_date, n_days)

    monkeypatch.setattr(df, "fetch_climate_window", fake_fetch)

    # Mismo punto interior que el test de forma/orden de canales (celda
    # (fil, col) = (40, 40), sin padding).
    lat, lon = 40.2900811502625, -5.096254826536383
    date_str = "2020-06-15"

    with pytest.raises(ValueError, match="LAI"):
        asyncio.run(df.get_ignition_tensor(lat, lon, date_str))
