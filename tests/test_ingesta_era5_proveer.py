"""`proveer_mes` de ERA5-Land: de lo que baja el CDS a las 11 del cubo.

La estructura que imitan los dobles de aqui NO esta inventada: sale de una
descarga real de dos dias de febrero de 2024 hecha el 2026-09-28.

  - Diario: un NetCDF POR VARIABLE y POR ESTADISTICO, llamado
    `<variable>_0_daily-<estadistico>.nc`. Dentro, la variable corta (`t2m`,
    `sp`) se llama IGUAL en los tres estadisticos: el estadistico solo esta en
    el nombre del fichero.
  - Horario: un solo `data_0.nc` con `t2m`, `d2m`, `u10`, `v10` y `tp`.
  - Coordenada temporal `valid_time` (no `time`), espaciales `latitude` y
    `longitude`.
  - Unidades: K, Pa y m. Las tres conversiones que la puerta caza por sesgo y
    ratio, y que la correlacion sola no veia.
"""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# La rejilla de origen tiene que CUBRIR la de destino: `remallar_vecino` se
# para si una celda cae a mas de media celda de origen fuera, en vez de
# recortarla al borde en silencio (hallazgo I1 de la revision final). El
# destino del fixture reproyecta a lat ~43,48 y lon ~-10,59 a -10,55, asi que
# el origen los flanquea con paso de 0,1 grados, como ERA5-Land.
LAT = np.array([43.6, 43.5, 43.4])
LON = np.array([-10.7, -10.6, -10.5])


def _guardar(ds, ruta):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(ruta)


def _diario(nombre_corto, valores, dias):
    return xr.Dataset(
        {nombre_corto: (("valid_time", "latitude", "longitude"), valores)},
        coords={"valid_time": dias, "latitude": LAT, "longitude": LON})


def _horario(horas, **variables):
    return xr.Dataset(
        {k: (("valid_time", "latitude", "longitude"), v) for k, v in variables.items()},
        coords={"valid_time": horas, "latitude": LAT, "longitude": LON})


def _extraido_de_pega(tmp_path, dias, *, t2m_mean_K=288.0, t2m_max_K=295.0,
                      t2m_min_K=280.0, sp_Pa=101_300.0, tp_por_hora_m=0.0,
                      d2m_K=283.0, u=3.0, v=4.0, hora_de_maximo=None):
    """Escribe un mes sintetico con la estructura REAL del CDS."""
    raiz = tmp_path / "extraido" / "202402"
    forma = (len(dias), len(LAT), len(LON))

    for corto, largo, valor, etiqueta in [
            ("t2m", "2m_temperature", t2m_mean_K, "daily-mean"),
            ("t2m", "2m_temperature", t2m_max_K, "daily-max"),
            ("t2m", "2m_temperature", t2m_min_K, "daily-min"),
            ("sp", "surface_pressure", sp_Pa, "daily-mean")]:
        _guardar(_diario(corto, np.full(forma, valor, dtype="float64"), dias),
                 raiz / f"{largo}_0_{etiqueta}.nc")

    horas = pd.date_range(dias[0], periods=len(dias) * 24, freq="h")
    fh = (len(horas), len(LAT), len(LON))
    # `tp` es ACUMULADO desde las 00 UTC, no lluvia por hora: se construye
    # como la acumulacion real para que el test pueda distinguir "leer el
    # paso de cierre" de "sumar los pasos".
    tp = np.zeros(fh)
    for i, h in enumerate(horas):
        # El paso de las 00:00 lleva las 24 h del dia ANTERIOR: el reinicio de
        # la acumulacion ocurre DESPUES de esa marca, no antes. Modelarlo como
        # "hora 0 -> 1 hora" seria un doble que no se parece a ERA5-Land.
        tp[i] = tp_por_hora_m * (24 if h.hour == 0 else h.hour)
    uu = np.full(fh, u, dtype="float64")
    vv = np.full(fh, v, dtype="float64")
    if hora_de_maximo is not None:
        uu[hora_de_maximo] = 30.0
        vv[hora_de_maximo] = 0.0
    _guardar(_horario(horas, t2m=np.full(fh, t2m_mean_K), d2m=np.full(fh, d2m_K),
                      u10=uu, v10=vv, tp=tp),
             raiz / "horario_mes" / "data_0.nc")

    # El paso de cierre: 00:00 del dia siguiente al ultimo, con la acumulacion
    # COMPLETA de 24 h de ese ultimo dia.
    cierre_h = pd.DatetimeIndex([dias[-1] + pd.Timedelta(days=1)])
    fc = (1, len(LAT), len(LON))
    _guardar(_horario(cierre_h, t2m=np.full(fc, t2m_mean_K), d2m=np.full(fc, d2m_K),
                      u10=np.full(fc, u), v10=np.full(fc, v),
                      tp=np.full(fc, tp_por_hora_m * 24)),
             raiz / "horario_cierre" / "data_0.nc")
    return raiz


@pytest.fixture
def estaticas():
    """Rejilla de destino minuscula, con la convencion de BORDE del proyecto."""
    return xr.Dataset(coords={
        "y": np.array([2_492_195.9911, 2_491_195.9911]),
        "x": np.array([2_674_734.3466, 2_675_734.3466, 2_676_734.3466])})


def test_proveer_mes_produce_exactamente_las_11_de_era5(tmp_path, estaticas):
    """El contrato con `ensamblar_mes`, fijado en el origen.

    `ensamblar_mes` exige las 18 dinamicas y falla nombrando la que falta: una
    clave de menos aparece alli, lejos de la causa; una de mas (una
    intermedia de calculo colada) se mete en el cubo y el contrato de
    variables la marca como sobrante. La lista sale de VARIABLES_DINAMICAS, no
    de una enumeracion a mano -- el plan la enumeraba y se equivocaba en tres.
    """
    from src.ingesta.cubo import VARIABLES_DINAMICAS
    from src.ingesta.era5 import VARIABLES_QUE_PRODUCE, proveer_mes

    dias = pd.date_range("2024-02-01", periods=3, freq="D")
    raiz = _extraido_de_pega(tmp_path, dias)

    salida = proveer_mes(2024, 2, estaticas, _extraido=raiz, _dias=dias)

    assert set(salida) == set(VARIABLES_QUE_PRODUCE)
    assert set(VARIABLES_QUE_PRODUCE) <= set(VARIABLES_DINAMICAS), (
        "produce algo que el cubo no guarda")
    for nombre, da in salida.items():
        assert da.dims == ("time", "y", "x"), nombre
        assert da.shape == (3, 2, 3), f"{nombre}: {da.shape}"


def test_la_precipitacion_es_la_MEDIA_del_acumulado_no_el_total_del_dia(tmp_path, estaticas):
    """Lo que el cubo guarda NO es la lluvia del dia. Medido, no razonado.

    `total_precipitation_mean` es el estadistico `_mean`, como `t2m_mean`: la
    MEDIA diaria del campo acumulado horario. Es fisicamente raro -- la media
    de una rampa no es una cantidad de agua -- pero reproducir el cubo es el
    requisito, no mejorarlo.

    Contrastado contra febrero de 2024 del cubo publicado, celda a celda
    dentro de Espanya, con las tres lecturas posibles:

        total del dia (acumulado de cierre)   r=0,938  sesgo=+1,18  ratio=1,84
        MEDIA diaria del acumulado            r=0,997  sesgo=-0,002 ratio=1,002
        suma de los pasos horarios            r=0,995  sesgo=+27,8  ratio=23,99

    La primera lectura es la que decia un ruling de la rama anterior, y el
    razonamiento sobre que ES el total diario era correcto; lo que estaba mal
    era suponer que el cubo guarda eso. La tercera es el error clasico, y su
    ratio de 24 muestra por que importa: multiplicaria la lluvia por el numero
    de pasos.

    En un modelo de incendios la lluvia es la senyal mas fuerte hacia "no hay
    fuego", asi que cualquiera de las dos equivocaciones desplaza el riesgo de
    forma sistematica y plausible.

    En el fixture la acumulacion vale `hora * 1 mm` para las horas 1..23 y
    24 mm en la marca de las 00:00, asi que la media de las 24 horas del dia
    es (24 + 1 + 2 + ... + 23) / 24 = 23/2 + 1 = 12,5 mm.
    """
    from src.ingesta.era5 import proveer_mes

    dias = pd.date_range("2024-02-01", periods=2, freq="D")
    raiz = _extraido_de_pega(tmp_path, dias, tp_por_hora_m=0.001)  # 1 mm/h

    salida = proveer_mes(2024, 2, estaticas, _extraido=raiz, _dias=dias)
    primer_dia = float(salida["total_precipitation_mean"].isel(time=0, y=0, x=0))

    esperado = (24 + sum(range(1, 24))) / 24.0
    assert primer_dia == pytest.approx(esperado, abs=1e-6), (
        f"{primer_dia:.2f} mm en vez de {esperado:.2f}: no es la media diaria "
        "del campo acumulado")


def test_las_unidades_se_convierten_a_las_del_cubo(tmp_path, estaticas):
    """K -> grados Celsius, Pa -> hPa, m -> mm.

    Son las tres conversiones que ERA5-Land exige y que ni la spec ni el plan
    mencionaban. La puerta las caza por sesgo y por ratio de desviaciones,
    pero cazarlas alli significa haber reconstruido tres meses antes de
    enterarse: aqui cuestan un assert.
    """
    from src.ingesta.era5 import proveer_mes

    dias = pd.date_range("2024-02-01", periods=1, freq="D")
    raiz = _extraido_de_pega(tmp_path, dias, t2m_mean_K=288.15, sp_Pa=101_300.0,
                             tp_por_hora_m=0.001)

    salida = proveer_mes(2024, 2, estaticas, _extraido=raiz, _dias=dias)

    assert float(salida["t2m_mean"].isel(time=0, y=0, x=0)) == pytest.approx(15.0, abs=1e-6)
    assert float(salida["surface_pressure_mean"].isel(time=0, y=0, x=0)) == \
        pytest.approx(1013.0, abs=1e-6)
    assert float(salida["total_precipitation_mean"].isel(time=0, y=0, x=0)) == \
        pytest.approx((24 + sum(range(1, 24))) / 24.0, abs=1e-6)


def test_t2m_range_se_escribe_desplazada_como_la_guarda_el_cubo(tmp_path, estaticas):
    """El cubo guarda la amplitud diaria desplazada -273,15, artefacto del
    codigo de su autor. Medido sobre el cubo publicado: los valores crudos van
    de -272,540 a -252,998, que sumando 273,15 dan amplitudes de 0,61 a 20,15
    grados. Escribir la amplitud fisica "correcta" rompe el canal en silencio,
    porque `Transform.OFFSET_K` le vuelve a sumar 273,15 aguas abajo.
    """
    from src.ingesta.era5 import proveer_mes

    dias = pd.date_range("2024-02-01", periods=1, freq="D")
    raiz = _extraido_de_pega(tmp_path, dias, t2m_max_K=295.0, t2m_min_K=280.0)

    salida = proveer_mes(2024, 2, estaticas, _extraido=raiz, _dias=dias)
    crudo = float(salida["t2m_range"].isel(time=0, y=0, x=0))

    assert crudo == pytest.approx(15.0 - 273.15, abs=1e-6)
    assert crudo < 0, "si sale positiva, se escribio la amplitud fisica y no la del cubo"


def test_la_humedad_se_calcula_por_HORAS_y_luego_se_reduce(tmp_path, estaticas):
    """`RH_min` y `RH_max` no salen de las temperaturas diarias extremas.

    La humedad relativa depende de t2m Y de d2m EN LA MISMA HORA. Calcularla
    desde `t2m_max` y `t2m_min` diarios -- que es el atajo evidente, porque
    esos dos ya estan descargados -- usaria un rocio que no es el de esa hora
    y daria un numero que no es la humedad minima de nada.

    Aqui el mes tiene t2m constante por horas, asi que si RH se calculara
    desde los extremos DIARIOS (295 K y 280 K con el mismo d2m) saldrian dos
    valores muy distintos; calculandola por horas, minima y maxima coinciden.
    """
    from src.ingesta.era5 import proveer_mes
    from src.ingesta.era5_derivadas import humedad_relativa

    dias = pd.date_range("2024-02-01", periods=1, freq="D")
    raiz = _extraido_de_pega(tmp_path, dias, t2m_mean_K=288.0, d2m_K=283.0,
                             t2m_max_K=295.0, t2m_min_K=280.0)

    salida = proveer_mes(2024, 2, estaticas, _extraido=raiz, _dias=dias)
    rh_min = float(salida["RH_min"].isel(time=0, y=0, x=0))
    rh_max = float(salida["RH_max"].isel(time=0, y=0, x=0))
    esperada = float(humedad_relativa(np.array([288.0 - 273.15]),
                                      np.array([283.0 - 273.15]))[0])

    assert rh_min == pytest.approx(esperada, abs=1e-6)
    assert rh_max == pytest.approx(esperada, abs=1e-6), (
        "con t2m y d2m constantes por horas, la minima y la maxima del dia "
        "coinciden; si difieren, se calculo desde los extremos DIARIOS")


def test_la_direccion_al_maximo_se_toma_en_la_hora_del_maximo(tmp_path, estaticas):
    """`wind_direction_at_max_speed` no es un promedio: es la direccion en la
    hora en que la velocidad fue maxima. Promediar angulos ademas es
    incorrecto de por si -- la media de 350 y 10 grados da 180, que apunta al
    lado contrario.
    """
    from src.ingesta.era5 import proveer_mes
    from src.ingesta.era5_derivadas import velocidad_y_direccion

    dias = pd.date_range("2024-02-01", periods=1, freq="D")
    # a las 07:00 el viento pega fuerte del oeste (u=30, v=0)
    raiz = _extraido_de_pega(tmp_path, dias, u=3.0, v=4.0, hora_de_maximo=7)

    salida = proveer_mes(2024, 2, estaticas, _extraido=raiz, _dias=dias)

    _, direccion_del_maximo = velocidad_y_direccion(np.array([30.0]), np.array([0.0]))
    assert float(salida["wind_speed_max"].isel(time=0, y=0, x=0)) == pytest.approx(30.0)
    assert float(salida["wind_direction_at_max_speed"].isel(time=0, y=0, x=0)) == \
        pytest.approx(float(direccion_del_maximo[0]), abs=1e-6)


def test_los_ficheros_diarios_usan_el_estadistico_ABREVIADO(tmp_path):
    """La peticion dice `daily_maximum`; el fichero se llama `daily-max`.

    Copiado de una descarga real de febrero de 2024 (2026-09-28): el ZIP del
    CDS trae `2m_temperature_0_daily-mean.nc`, `..._daily-max.nc` y
    `..._daily-min.nc`. O sea que la transformacion NO es "guion bajo por
    guion": el estadistico ademas se abrevia, y solo en dos de los tres. Una
    implementacion que derive el nombre del fichero de la peticion acierta con
    la media y falla con los extremos.
    """
    from src.ingesta.era5 import ETIQUETA_DE_FICHERO, ESTADISTICOS_DIARIOS

    assert [ETIQUETA_DE_FICHERO[e] for e in ESTADISTICOS_DIARIOS] == \
        ["daily-mean", "daily-max", "daily-min"]


def test_si_falta_un_fichero_diario_se_dice_cual_hay(tmp_path):
    """Un `FileNotFoundError` con la ruta que se buscaba y nada mas deja al
    lector adivinando si el problema es la descarga o el nombre. Enumerar lo
    que SI esta convierte un misterio en una comparacion de dos lineas -- que
    es exactamente como se encontro lo de `daily-max`.
    """
    from src.ingesta.era5 import _diario

    raiz = tmp_path / "202402"
    raiz.mkdir(parents=True)
    (raiz / "2m_temperature_0_daily-mean.nc").write_bytes(b"x")

    with pytest.raises(FileNotFoundError) as excinfo:
        _diario(raiz, "2m_temperature", "daily-maximum", "t2m")

    mensaje = str(excinfo.value)
    assert "daily-maximum" in mensaje
    assert "2m_temperature_0_daily-mean.nc" in mensaje, (
        "tiene que enumerar lo que si hay, que es lo que delata un nombre mal "
        "derivado frente a una descarga incompleta")


# --- diarias calculadas del horario ----------------------------------------

def _zip_horario(ruta, horas, **variables):
    import zipfile
    nc = ruta.with_suffix(".data.nc")
    _guardar(_horario(horas, **variables), nc)
    with zipfile.ZipFile(ruta, "w") as z:
        z.write(nc, "data_0.nc")


class _CdsHorario:
    """Un CDS de pega que solo sabe servir la coleccion horaria."""

    def __init__(self):
        self.pedidas = []

    def retrieve(self, coleccion, peticion, destino):
        from pathlib import Path
        self.pedidas.append((coleccion, peticion))
        horas = pd.DatetimeIndex([
            f"{peticion['year']}-{peticion['month']}-{d} {h}"
            for d in peticion["day"] for h in peticion["time"]])
        forma = (len(horas), len(LAT), len(LON))
        hora = horas.hour.to_numpy()[:, None, None]
        valores = dict(
            t2m_=280.0 + hora + horas.day.to_numpy()[:, None, None],
            sp=100_000.0 + 10 * hora)
        _zip_horario(Path(destino), horas,
                     t2m=np.broadcast_to(valores["t2m_"], forma).copy(),
                     sp=np.broadcast_to(valores["sp"], forma).copy(),
                     d2m=np.full(forma, 278.0), u10=np.full(forma, 3.0),
                     v10=np.full(forma, 4.0), tp=np.zeros(forma))


def test_las_diarias_del_horario_no_tocan_la_coleccion_con_cola(tmp_path):
    import datetime

    from src.ingesta.era5 import COLECCION_HORARIA, descargar_mes
    cliente = _CdsHorario()
    raiz = descargar_mes(2025, 7, tmp_path / "era5", cliente,
                         datetime.date(2026, 1, 1), diarias="horario")

    assert [c for c, _ in cliente.pedidas] == [COLECCION_HORARIA] * 2
    assert all("surface_pressure" in p["variable"] for _, p in cliente.pedidas)
    # Dia 1: 281..304 K. Media 292,5; el paso de cierre no puede anyadir un dia.
    for estad, esperado in (("mean", 292.5), ("max", 304.0), ("min", 281.0)):
        with xr.open_dataset(raiz / f"2m_temperature_0_daily-{estad}.nc") as d:
            assert d.sizes["valid_time"] == 31
            np.testing.assert_allclose(d["t2m"].isel(valid_time=0).values, esperado)
    with xr.open_dataset(raiz / "surface_pressure_0_daily-mean.nc") as d:
        np.testing.assert_allclose(d["sp"].values, 100_115.0)


def test_proveer_mes_da_las_11_con_las_diarias_del_horario(tmp_path, estaticas):
    import datetime

    from src.ingesta.era5 import VARIABLES_QUE_PRODUCE, proveer_mes
    r = proveer_mes(2025, 7, estaticas, cliente=_CdsHorario(), destino=tmp_path / "era5",
                    ultimo_dia=datetime.date(2026, 1, 1), diarias="horario")
    assert set(r) == set(VARIABLES_QUE_PRODUCE)
    np.testing.assert_allclose(r["t2m_max"].values[0], 304.0 - 273.15, atol=1e-4)
    np.testing.assert_allclose(r["surface_pressure_mean"].values, 1001.15, atol=1e-3)


def test_una_via_diaria_desconocida_se_rechaza(tmp_path):
    import datetime

    from src.ingesta.era5 import descargar_mes
    with pytest.raises(ValueError, match="diarias"):
        descargar_mes(2025, 7, tmp_path, None, datetime.date(2026, 1, 1), diarias="otra")


def test_un_mes_a_medias_con_las_diarias_del_horario(tmp_path, estaticas):
    """Julio de 2025 acaba el 15, con el SWI V3: sin paso de cierre."""
    import datetime

    from src.ingesta.era5 import VARIABLES_QUE_PRODUCE, proveer_mes
    cliente = _CdsHorario()
    r = proveer_mes(2025, 7, estaticas, cliente=cliente, destino=tmp_path / "era5",
                    ultimo_dia=datetime.date(2025, 7, 15), diarias="horario")
    assert len(cliente.pedidas) == 1 and len(cliente.pedidas[0][1]["day"]) == 15
    assert set(r) == set(VARIABLES_QUE_PRODUCE)
    for nombre, d in r.items():
        assert d.sizes["time"] == 15 and np.isfinite(d.values).all(), nombre
