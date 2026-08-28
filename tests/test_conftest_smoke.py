def test_synthetic_datacube_has_expected_shape(synthetic_datacube):
    ds = synthetic_datacube
    assert ds.sizes["time"] == 40
    assert ds.sizes["y"] == 80 and ds.sizes["x"] == 80
    assert "is_fire_firms" in ds.data_vars
    assert "time" in ds["t2m_mean"].dims
    assert "time" not in ds["elevation_mean"].dims


def test_synthetic_datacube_writes_to_netcdf(synthetic_datacube_path):
    assert synthetic_datacube_path.exists()
    assert synthetic_datacube_path.stat().st_size > 0


def test_humidity_range_is_never_negative(synthetic_datacube):
    """RH_min <= RH_max por construccion, asi que RH_range >= 0 siempre."""
    ds = synthetic_datacube
    assert (ds["RH_min"] <= ds["RH_max"]).all()
    assert (ds["RH_range"] >= 0).all()
