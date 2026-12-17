"""Offline tests for volume validation and archiving."""

import datetime

import numpy
import pytest
import xarray

from naaulu import radar
from test_radar_aus import make_volume

TIME = datetime.datetime(2026, 10, 5, 8, 6)
DURATION = datetime.timedelta(minutes=10)
WSI = "0-21010-0-606"


def mixed_resolution_volume():
    """A volume whose sweeps disagree: 360 rays and a partial 359-ray scan."""

    def sweep(n, fixed, number):
        times = numpy.datetime64("2026-10-05T08:00:00") + numpy.arange(n) * numpy.timedelta64(1, "s")
        return xarray.DataTree(dataset=xarray.Dataset(
            {
                "DBZH": (("azimuth", "range"), numpy.full((n, 4), 10.0)),
                "sweep_fixed_angle": fixed,
                "sweep_mode": "azimuth_surveillance",
                "sweep_number": number,
            },
            coords={
                "azimuth": numpy.arange(n, dtype=float),
                "range": numpy.arange(4, dtype=float) * 1000.0,
                "elevation": ("azimuth", numpy.full(n, fixed)),
                "time": ("azimuth", times),
            },
        ))

    root = xarray.DataTree(dataset=xarray.Dataset(
        coords={
            "latitude": -33.7008,
            "longitude": 151.2090,
            "altitude": 195.0,
            # create_volume() rebuilds these coords itself
        }
    ))
    return xarray.DataTree.from_dict({
        "": root,
        "sweep_0": sweep(360, 0.5, 0),
        "sweep_1": sweep(359, 1.5, 1),
    })


def test_get_volume_drops_the_partial_sweep_and_keeps_the_volume(monkeypatch):
    volume = mixed_resolution_volume()
    monkeypatch.setattr(radar, "get", lambda **kwargs: [volume])

    merged = radar.get_volume(
        time=TIME, duration=DURATION, wsi="0-21010-0-606", min_angle=0, max_angle=90
    )

    assert list(merged.dataset.sweep_group_name.values) == ["sweep_0"]
    numpy.testing.assert_allclose(merged.dataset.sweep_fixed_angle.values, [0.5])
    # gone from the source volume too
    assert "sweep_1" not in list(volume.children)


def test_write_converts_boolean_attributes(tmp_path):
    """NEXRAD VCP flags are Python bools; NetCDF has no boolean attributes."""
    import h5py

    times = ["2026-10-05T08:00:00", "2026-10-05T08:01:00"]
    volume = make_volume(times)
    volume.attrs["mpda_vcp"] = True
    volume.attrs["number_elevation_cuts"] = 14
    volume["sweep_0"].attrs["sails_cut"] = False

    target = tmp_path / "volume.nc"
    radar.write(volume, str(target))

    assert target.exists()
    with h5py.File(str(target), "r") as handle:
        # h5py hands back size-1 arrays for scalar attributes
        assert numpy.asarray(handle.attrs["mpda_vcp"]).item() == 1
        assert numpy.asarray(handle.attrs["number_elevation_cuts"]).item() == 14
        assert numpy.asarray(handle["sweep_0"].attrs["sails_cut"]).item() == 0
        assert str(handle["sweep_0/DBZH"].dtype).startswith("float")


def sweep_volume(*sweeps):
    """Volume on the given azimuth grids, one distinct DBZH value per ray."""
    specs = [spec if isinstance(spec, tuple) else (spec, 0.5) for spec in sweeps]
    root = xarray.DataTree(dataset=xarray.Dataset(
        {
            "sweep_group_name": ("sweep", [f"sweep_{i}" for i in range(len(specs))]),
            "sweep_fixed_angle": ("sweep", [float(fixed) for _, fixed in specs]),
        },
        coords={"latitude": -33.7008, "longitude": 151.2090, "altitude": 195.0},
    ))
    children = {}
    for number, (azimuth, fixed) in enumerate(specs):
        azimuth = numpy.asarray(azimuth, dtype=float)
        n = azimuth.size
        times = numpy.datetime64("2026-10-05T08:00:00") + numpy.arange(n) * numpy.timedelta64(1, "s")
        children[f"sweep_{number}"] = xarray.DataTree(dataset=xarray.Dataset(
            {
                "DBZH": (("azimuth", "range"),
                         numpy.arange(n, dtype=float)[:, None] + numpy.zeros((n, 4))),
                "sweep_fixed_angle": fixed,
                "sweep_mode": "azimuth_surveillance",
                "sweep_number": number,
            },
            coords={
                "azimuth": azimuth,
                "range": numpy.arange(4, dtype=float) * 1000.0,
                "elevation": ("azimuth", numpy.full(n, fixed)),
                "time": ("azimuth", times),
            },
        ))
    return xarray.DataTree.from_dict({"": root, **children})


def test_nominalize_restores_the_full_circle():
    # DEU/NLD-style measured angles: jittered, span < 359 deg
    volume = sweep_volume(numpy.linspace(0.5164, 359.5139, 360))
    dbzh_before = volume["sweep_0"].dataset.DBZH.values.copy()

    nominal = radar.nominalize(volume["sweep_0"].dataset)

    numpy.testing.assert_allclose(nominal.azimuth.values, 0.5 + numpy.arange(360))
    numpy.testing.assert_array_equal(nominal.DBZH.values, dbzh_before)
    # an integer grid (FRA) is left alone
    integer = radar.nominalize(sweep_volume(numpy.arange(360))["sweep_0"].dataset)
    numpy.testing.assert_array_equal(integer.azimuth.values, numpy.arange(360))


def test_get_volume_nominalizes_azimuth(monkeypatch):
    volume = sweep_volume(numpy.linspace(0.5164, 359.5139, 360))
    monkeypatch.setattr(radar, "get", lambda **kwargs: [volume])

    merged = radar.get_volume(
        time=TIME, duration=DURATION, wsi=WSI, min_angle=0, max_angle=90
    )

    numpy.testing.assert_allclose(
        merged["sweep_0"].dataset.azimuth.values, 0.5 + numpy.arange(360)
    )


def test_complete_circle():
    assert radar.complete_circle(sweep_volume(numpy.arange(360))["sweep_0"].dataset)
    # a truncated sweep
    assert not radar.complete_circle(sweep_volume(numpy.arange(359))["sweep_0"].dataset)
    # a duplicated ray breaks uniformity
    duplicated = 0.5 + numpy.arange(360)
    duplicated[10] = duplicated[9]
    assert not radar.complete_circle(sweep_volume(duplicated)["sweep_0"].dataset)


def test_combine_volume_refuses_to_archive_an_incomplete_circle(tmp_path, monkeypatch):
    import naaulu.config
    monkeypatch.setattr(naaulu.config, "get_cache_dir", lambda *parts: str(tmp_path))
    monkeypatch.setattr(radar, "get_volume",
                        lambda **kwargs: sweep_volume(numpy.arange(359)))

    with pytest.raises(RuntimeError, match="complete circle"):
        radar.combine_volume(TIME, DURATION, WSI, 1, 1000, 3000,
                             0, 0.5, ["DBZH"], 8)

    assert not any(tmp_path.rglob("*.nc"))
