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
    ds["CLC_2018_forest_proportion"][0, 0] = 1.5
    assert any("CLC_2018_forest_proportion" in p for p in validate(ds))
