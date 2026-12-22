"""Tests for the EDK merge (naaulu.merge)."""

import datetime
import logging

import numpy
import pyproj
import pytest
import xarray
import wradlib.georef

import naaulu.merge
import naaulu.precip


BOUNDS = (3.0, 51.0, 4.0, 52.0)
RESOLUTION = 2000
BIAS = 2.0

GAUGES = [
    (3.1 + 0.2 * i, 51.1 + 0.2 * j)
    for j in range(5)
    for i in range(4)
]


def truth_at(lon, lat):
    """Smooth accumulation field (mm) over the test window."""
    return 2.0 + 8.0 * numpy.exp(
        -(((lon - 3.5) / 0.15) ** 2 + ((lat - 51.5) / 0.15) ** 2)
    )


def grid_truth(dataset):
    """The truth field sampled on the raster grid."""
    lon = dataset.x.values / 3600.0
    lat = dataset.y.values / 3600.0
    lon2d, lat2d = numpy.meshgrid(lon, lat)

    return truth_at(lon2d, lat2d)


def make_precip(bias=BIAS, holes=False, bounds=BOUNDS):
    """Raster holding the truth field as seen by a biased radar."""
    grid = wradlib.georef.create_raster_geographic(
        bounds, RESOLUTION, resolution_in_meters=True
    )
    values = bias * grid_truth(grid)
    if holes:
        values = values.copy()
        values[:10, :10] = numpy.nan

    return xarray.Dataset(
        {"precipitation": (("y", "x"), values)},
        coords={"x": grid.x, "y": grid.y, "spatial_ref": grid.spatial_ref},
        attrs={
            "time": "20261217080000",
            "tile": "E003_E004.N051_N052",
            "duration": "pt5m",
            "resolution": "1km",
            "product": "eider",
        },
    )


def make_gauges(lonlat=GAUGES, values=None):
    if values is None:
        values = [truth_at(lon, lat) for lon, lat in lonlat]

    return xarray.Dataset(
        {"precipitation": ("station", numpy.asarray(values, dtype="float64"))},
        coords={
            "station": [f"g{i}" for i in range(len(values))],
            "longitude": ("station", [point[0] for point in lonlat]),
            "latitude": ("station", [point[1] for point in lonlat]),
        },
    )


def assert_raw_kept(precip, merged):
    """The merged product repeats the raw field and names its own product."""
    assert merged.attrs["merge"] == "none"
    assert merged.attrs["product"] == "eider-edk"
    assert "precip_merged" not in merged.data_vars
    numpy.testing.assert_array_equal(
        merged["precipitation"].values, precip["precipitation"].values
    )


def test_edk_corrects_the_radar_bias():
    precip = make_precip()
    truth = grid_truth(precip)
    raw = precip["precipitation"].values.copy()

    merged = naaulu.merge.edk(precip, make_gauges())

    assert merged.attrs["merge"] == "edk"
    assert merged.attrs["merge_gauges"] == len(GAUGES)
    assert merged.attrs["product"] == "eider-edk"

    values = merged["precipitation"].values
    assert numpy.isfinite(values).all()

    numpy.testing.assert_array_equal(precip["precipitation"].values, raw)
    assert precip.attrs["product"] == "eider"

    raw_error = numpy.mean(numpy.abs(raw - truth))
    merged_error = numpy.mean(numpy.abs(values - truth))
    assert merged_error < raw_error


def test_edk_without_gauges_keeps_the_radar(caplog):
    precip = make_precip()

    with caplog.at_level(logging.WARNING, logger="naaulu.merge"):
        merged = naaulu.merge.edk(precip, None)

    assert merged.attrs["merge_reason"] == "no gauge data"
    assert "no gauge data" in caplog.text
    assert_raw_kept(precip, merged)


def test_edk_with_too_few_rainy_gauges_keeps_the_radar():
    precip = make_precip()
    lonlat = GAUGES[:5]
    gauges = make_gauges(lonlat=lonlat, values=[1.0] * len(lonlat))

    merged = naaulu.merge.edk(precip, gauges)

    assert merged.attrs["merge_reason"] == "only 5 gauges with rain"
    assert_raw_kept(precip, merged)


def test_edk_with_gauges_outside_the_raster_keeps_the_radar():
    precip = make_precip()
    lonlat = [(0.0, 0.0), (10.0, 10.0)]

    merged = naaulu.merge.edk(precip, make_gauges(lonlat=lonlat))

    assert merged.attrs["merge_reason"] == "no gauge with radar coverage"
    assert_raw_kept(precip, merged)


def test_edk_rejects_when_few_pairs_are_wet():
    precip = make_precip()
    gauges = make_gauges(values=[0.1] * len(GAUGES))
    radar_at_gauge = numpy.full(len(GAUGES), 0.05)
    radar_at_gauge[:3] = 0.5

    merged = naaulu.merge.edk(precip, gauges, radar_at_gauge=radar_at_gauge)

    assert merged.attrs["merge_reason"] == "only 3 wet gauge-radar pairs"
    assert_raw_kept(precip, merged)


def test_radar_at_gauges_samples_each_gauge_on_its_own_tile():
    left = make_precip(bias=2.0)
    right = make_precip(bias=4.0, bounds=(4.0, 51.0, 5.0, 52.0))
    lonlat = [(3.5, 51.5), (4.5, 51.5), (9.0, 9.0)]
    gauges = make_gauges(lonlat=lonlat)

    samples = naaulu.merge.radar_at_gauges([left, right], gauges)

    assert samples[0] == pytest.approx(2.0 * truth_at(*lonlat[0]), rel=0.2)
    assert samples[1] == pytest.approx(4.0 * truth_at(*lonlat[1]), rel=0.2)
    assert numpy.isnan(samples[2])


def test_edk_takes_the_gauges_of_the_neighbouring_tile():
    tile = make_precip(bounds=(4.0, 51.0, 5.0, 52.0))
    source = make_precip(bounds=BOUNDS)
    lonlat = [
        (3.1 + 0.2 * i, 51.1 + 0.2 * j)
        for j in range(5)
        for i in range(4)
    ]
    gauges = make_gauges(lonlat=lonlat)

    alone = naaulu.merge.edk(tile, gauges)
    assert alone.attrs["merge"] == "none"
    assert alone.attrs["merge_reason"] == "no gauge with radar coverage"

    radar_at_gauge = naaulu.merge.radar_at_gauges([tile, source], gauges)
    merged = naaulu.merge.edk(tile, gauges, radar_at_gauge=radar_at_gauge)

    assert merged.attrs["merge"] == "edk"
    assert merged.attrs["merge_gauges"] == len(lonlat)

    mean_raw = float(tile["precipitation"].values.mean())
    mean_merged = float(merged["precipitation"].values.mean())
    mean_gauges = float(gauges["precipitation"].values.mean())
    assert abs(mean_merged - mean_gauges) < abs(mean_raw - mean_gauges)


def test_kriging_coordinates_are_metric():
    precip = make_precip()
    xy = naaulu.merge._target_xy(precip)
    crs = naaulu.merge._grid_crs(precip)
    metric = wradlib.georef.reproject(
        xy, src_crs=crs, trg_crs=naaulu.merge._aeqd(xy, crs)
    )
    lonlat = xy / 3600.0
    geod = pyproj.Geod(ellps="WGS84")

    for i in (0, -1):
        _, _, expected = geod.inv(*lonlat[0], *lonlat[i])
        assert numpy.linalg.norm(metric[i] - metric[0]) == pytest.approx(
            expected, rel=0.01
        )


def test_edk_merges_gauges_at_the_same_site():
    precip = make_precip()
    truth = grid_truth(precip)
    lonlat = list(GAUGES) + [GAUGES[10]]
    gauges = make_gauges(lonlat=lonlat)

    merged = naaulu.merge.edk(precip, gauges)

    assert merged.attrs["merge"] == "edk"
    assert merged.attrs["merge_gauges"] == len(GAUGES)

    values = merged["precipitation"].values
    assert numpy.isfinite(values).all()
    assert numpy.mean(numpy.abs(values - truth)) < numpy.mean(
        numpy.abs(precip["precipitation"].values - truth)
    )


def test_edk_bounds_a_degenerate_kriging_system(monkeypatch):
    precip = make_precip()
    lonlat = list(GAUGES) + [GAUGES[10]]
    gauges = make_gauges(lonlat=lonlat)
    monkeypatch.setattr(naaulu.merge, "DEDUP_DISTANCE", 0.0)

    merged = naaulu.merge.edk(precip, gauges)

    peak = max(
        float(precip["precipitation"].values.max()),
        float(gauges["precipitation"].values.max()),
    )
    values = merged["precipitation"].values
    assert numpy.isfinite(values).all()
    assert values.max() <= naaulu.merge.MAX_FACTOR * peak
    assert merged.attrs["merge"] != "edk"


def test_merged_product_is_written_next_to_its_source(tmp_path):
    precip = make_precip(holes=True)
    merged = naaulu.merge.edk(precip, make_gauges())

    source = naaulu.precip.path(precip.attrs)
    target = naaulu.precip.path(merged.attrs)
    assert target != source
    assert target.endswith(".eider-edk.nc")

    filename = str(tmp_path / "merged.nc")
    naaulu.precip.write_netcdf(merged, filename)
    back = naaulu.precip.read(filename)

    assert list(back.data_vars) == ["precipitation"]
    assert back.attrs["product"] == "eider-edk"
    numpy.testing.assert_allclose(
        back["precipitation"].values, merged["precipitation"].values, atol=0.01
    )
    assert numpy.isnan(back["precipitation"].values[:10, :10]).all()


def test_merged_product_combines_like_its_source():
    hourly = datetime.timedelta(hours=1)

    assert naaulu.precip.get_base(hourly, 2000, "eider-edk") == (
        naaulu.precip.get_base(hourly, 2000, "eider")
    )


def test_merged_product_is_never_fetched():
    with pytest.raises(ValueError, match="naaulu merge"):
        naaulu.precip.get_product(None, None, None, "eider-edk")
