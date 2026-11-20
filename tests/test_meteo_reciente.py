"""La meteo de Open-Meteo: sin relleno silencioso y con respaldo de pronostico.

Defecto que fija este fichero: `fetch_climate_window` sustituia cada hueco por
un valor verosimil -- 20 grados de media, 25 de maxima, 40 % de humedad, 5 m/s
de viento -- y la prediccion salia igual, con datos que nadie habia medido. El
archivo de Open-Meteo contesta HTTP 200 con `null` cuando no tiene un dia, asi
que ese camino no era una rareza: era lo que pasaba con los dias recientes.

Nada de esto toca la red: `_pedir_open_meteo` se sustituye por un doble.
"""
import asyncio
import datetime

import pytest

from src.api import data_fetcher as df

HOY = datetime.date(2026, 11, 20)


def _carga(dias, sin_dato=(), horas=24, **cambios):
    """Respuesta de Open-Meteo para `dias` (ISO). Los de `sin_dato` llegan en null."""
    def serie(valor):
        return [None if d in sin_dato else valor for d in dias]

    diario = {
        "time": list(dias),
        "temperature_2m_mean": serie(12.0), "temperature_2m_max": serie(17.0),
        "temperature_2m_min": serie(7.0),
        "relative_humidity_2m_min": serie(55.0), "relative_humidity_2m_max": serie(90.0),
        "precipitation_sum": serie(0.0), "surface_pressure_mean": serie(955.0),
    }
    for campo, valores in cambios.items():
        diario[campo] = valores
    marcas, velocidad, direccion = [], [], []
    for d in dias:
        for h in range(horas):
            marcas.append(f"{d}T{h:02d}:00")
            velocidad.append(None if d in sin_dato else 3.0)
            direccion.append(None if d in sin_dato else 180.0)
    return {"daily": diario,
            "hourly": {"time": marcas, "wind_speed_10m": velocidad,
                       "wind_direction_10m": direccion}}


def _doble(monkeypatch, respuestas):
    """Sustituye la peticion: `respuestas[url]` es una funcion `(inicio, fin) -> carga`."""
    llamadas = []

    async def pedir(url, lat, lon, inicio, fin):
        llamadas.append((url, inicio.isoformat(), fin.isoformat()))
        return respuestas[url](inicio, fin)

    monkeypatch.setattr(df, "_pedir_open_meteo", pedir)
    return llamadas


def _dias(inicio, fin):
    n = (fin - inicio).days + 1
    return [(inicio + datetime.timedelta(days=i)).isoformat() for i in range(n)]


def _ventana(fin="2026-11-19", n=3):
    return asyncio.run(df.fetch_climate_window(40.0, -4.0, fin, n, hoy=HOY))


def test_con_el_archivo_completo_no_se_pide_nada_mas(monkeypatch):
    llamadas = _doble(monkeypatch, {
        df.URL_ARCHIVO: lambda a, b: _carga(_dias(a, b)),
    })

    registros = _ventana()

    assert llamadas == [(df.URL_ARCHIVO, "2026-11-17", "2026-11-19")]
    assert [r["date"] for r in registros] == ["2026-11-17", "2026-11-18", "2026-11-19"]
    assert {r["fuente"] for r in registros} == {"archivo"}


def test_lo_que_el_archivo_no_tiene_se_pide_al_pronostico_y_se_dice(monkeypatch):
    llamadas = _doble(monkeypatch, {
        df.URL_ARCHIVO: lambda a, b: _carga(_dias(a, b), sin_dato={"2026-11-18", "2026-11-19"}),
        df.URL_PRONOSTICO: lambda a, b: _carga(_dias(a, b), temperature_2m_mean=[30.0, 31.0]),
    })

    registros = _ventana()

    # Al pronostico solo se le piden los dias que faltan.
    assert llamadas[1] == (df.URL_PRONOSTICO, "2026-11-18", "2026-11-19")
    assert [r["fuente"] for r in registros] == ["archivo", "pronóstico", "pronóstico"]
    assert [r["t2m_mean"] for r in registros] == [12.0, 30.0, 31.0]


def test_si_tampoco_esta_en_el_pronostico_se_para_nombrando_el_dia(monkeypatch):
    _doble(monkeypatch, {
        df.URL_ARCHIVO: lambda a, b: _carga(_dias(a, b), sin_dato={"2026-11-19"}),
        df.URL_PRONOSTICO: lambda a, b: _carga(_dias(a, b), sin_dato={"2026-11-19"}),
    })

    with pytest.raises(df.MeteoIncompleta, match="19/11/2026"):
        _ventana()


def test_un_hueco_antiguo_no_se_pide_al_pronostico(monkeypatch):
    """Medido el 20-11-2026: el pronostico acepta fechas de hace tres meses y
    las contesta con HTTP 200 y todo en null. Pedirlas es gastar una peticion
    para llegar al mismo error."""
    llamadas = _doble(monkeypatch, {
        df.URL_ARCHIVO: lambda a, b: _carga(_dias(a, b), sin_dato={"2025-03-10"}),
    })

    with pytest.raises(df.MeteoIncompleta, match="10/03/2025"):
        _ventana(fin="2025-03-10")
    assert [url for url, _, _ in llamadas] == [df.URL_ARCHIVO]


def test_un_cero_de_verdad_no_es_un_hueco(monkeypatch):
    """0,0 grados y 0,0 mm son datos. `x or defecto` los convertia en 20 grados. [V-D]"""
    _doble(monkeypatch, {
        df.URL_ARCHIVO: lambda a, b: _carga(_dias(a, b),
                                            temperature_2m_mean=[0.0, 0.0, 0.0]),
    })

    registros = _ventana()

    assert [r["t2m_mean"] for r in registros] == [0.0, 0.0, 0.0]
    assert [r["total_precipitation_mean"] for r in registros] == [0.0, 0.0, 0.0]


def test_un_solo_campo_en_null_descalifica_el_dia_entero(monkeypatch):
    """Antes una presion ausente se convertia en 1013,25 hPa, el nivel del mar,
    para una celda que puede estar a 1.500 m."""
    llamadas = _doble(monkeypatch, {
        df.URL_ARCHIVO: lambda a, b: _carga(_dias(a, b),
                                            surface_pressure_mean=[955.0, 955.0, None]),
        df.URL_PRONOSTICO: lambda a, b: _carga(_dias(a, b), surface_pressure_mean=[940.0]),
    })

    registros = _ventana()

    assert llamadas[1] == (df.URL_PRONOSTICO, "2026-11-19", "2026-11-19")
    assert registros[-1]["surface_pressure_mean"] == 940.0
    assert registros[-1]["fuente"] == "pronóstico"


def test_un_dia_con_cinco_horas_de_viento_no_vale(monkeypatch):
    _doble(monkeypatch, {
        df.URL_ARCHIVO: lambda a, b: _carga(_dias(a, b), horas=5),
        df.URL_PRONOSTICO: lambda a, b: _carga(_dias(a, b), horas=5),
    })

    with pytest.raises(df.MeteoIncompleta):
        _ventana()


def test_el_viento_se_agrupa_por_fecha_no_por_bloques_de_24(monkeypatch):
    """El dia del cambio de hora no tiene 24 horas. Cortando a ciegas de 24 en
    24, la hora que sobra o que falta desplaza todos los dias siguientes."""
    def archivo(a, b):
        carga = _carga(_dias(a, b))
        horas = carga["hourly"]
        # Al primer dia se le quita su ultima hora: quedan 23.
        del horas["time"][23], horas["wind_speed_10m"][23], horas["wind_direction_10m"][23]
        # El segundo dia sopla a 9 m/s todo el dia.
        for i, marca in enumerate(horas["time"]):
            if marca.startswith("2026-11-18"):
                horas["wind_speed_10m"][i] = 9.0
        return carga

    _doble(monkeypatch, {df.URL_ARCHIVO: archivo})

    registros = _ventana()

    assert [r["wind_speed_mean"] for r in registros] == [3.0, 9.0, 3.0]


def test_el_rango_termico_es_maxima_menos_minima(monkeypatch):
    _doble(monkeypatch, {df.URL_ARCHIVO: lambda a, b: _carga(_dias(a, b))})
    assert _ventana()[0]["t2m_range"] == 10.0


def test_una_ventana_que_acaba_hoy_no_pide_al_archivo_mas_alla_de_hoy(monkeypatch):
    """El archivo contesta HTTP 400 si `end_date` pasa de hoy (medido)."""
    llamadas = _doble(monkeypatch, {df.URL_ARCHIVO: lambda a, b: _carga(_dias(a, b))})

    _ventana(fin="2026-11-20")

    assert llamadas == [(df.URL_ARCHIVO, "2026-11-18", "2026-11-20")]
