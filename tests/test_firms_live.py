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
