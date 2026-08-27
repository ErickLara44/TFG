import pytest

from scripts.validate_datacube import validate


def test_clean_datacube_reports_no_problems(synthetic_datacube):
    problems = validate(synthetic_datacube)
    assert problems == [], problems


def test_out_of_range_variable_is_reported(synthetic_datacube):
    ds = synthetic_datacube.copy(deep=True)
    ds["elevation_mean"][0, 0] = 99999.0
    problems = validate(ds)
    assert any("elevation_mean" in p for p in problems)


def test_missing_variable_is_reported(synthetic_datacube):
    ds = synthetic_datacube.drop_vars("FWI")
    problems = validate(ds)
    assert any("FWI" in p and "ausente" in p for p in problems)


def test_all_nan_variable_is_reported(synthetic_datacube):
    import numpy as np
    ds = synthetic_datacube.copy(deep=True)
    ds["NDVI"][:] = np.nan
    problems = validate(ds)
    assert any("NDVI" in p for p in problems)


def test_boundary_value_within_float_tolerance_is_not_reported(synthetic_datacube):
    """float32 guarda 1.0 como 1.0000001: no debe reportarse fuera de [0, 1]. [R14]"""
    import numpy as np
    ds = synthetic_datacube.copy(deep=True)
    ds["CLC_2018_forest_proportion"][:] = np.float32(1.0000001)
    assert validate(ds) == []


def test_clearly_out_of_range_is_still_reported(synthetic_datacube):
    """La tolerancia no debe tapar un error de verdad."""
    ds = synthetic_datacube.copy(deep=True)
    ds["CLC_2018_forest_proportion"][0, 0] = 2.0
    assert any("CLC_2018_forest_proportion" in p for p in validate(ds))


def test_lower_bound_within_float_tolerance_is_not_reported(synthetic_datacube):
    """Simetria con el borde superior: -1e-7 sobre un vmin de 0 es ruido float32. [R14]"""
    import numpy as np
    ds = synthetic_datacube.copy(deep=True)
    ds["CLC_2018_forest_proportion"][:] = np.float32(-1e-7)
    assert validate(ds) == []


def test_near_miss_beyond_tolerance_is_reported(synthetic_datacube):
    """1.001 esta fuera de [0,1] mas alla de RTOL=1e-5: debe reportarse.
    Fija la MAGNITUD de la tolerancia, no solo su existencia. [R14]"""
    ds = synthetic_datacube.copy(deep=True)
    ds["CLC_2018_forest_proportion"][:] = 1.001
    assert any("CLC_2018_forest_proportion" in p for p in validate(ds))


def test_sparse_outliers_are_tolerated_but_scale_errors_are_not(synthetic_datacube):
    """Un 0,05% de relleno de sensor no dispara; un error de escala global si. [R17]"""
    import numpy as np
    ds = synthetic_datacube.copy(deep=True)
    flat = ds["LST"].values
    n_out = max(1, int(0.0005 * flat.size))
    flat.reshape(-1)[:n_out] = 105.0          # relleno extremo, fraccion infima
    ds["LST"] = (ds["LST"].dims, flat)
    assert not any("LST" in p for p in validate(ds)), "0,05% de relleno no debe disparar"

    ds2 = synthetic_datacube.copy(deep=True)
    ds2["LST"] = ds2["LST"] * 1.4             # error de escala: afecta a todos
    assert any("LST" in p for p in validate(ds2)), "un error de escala debe dispararse"
