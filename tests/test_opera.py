"""Offline tests for OPERA PVOL volume selection."""

import datetime

import numpy
import pytest
import xarray

from naaulu import radar

WSI = "0-20000-0-11480"          # Brdy-Praha, node czbrd
STAMP_PREFIX = "20261007"


# ─── _opera end to end with a stubbed bucket ────────────────────────────────

@pytest.fixture
def stub_bucket(monkeypatch):
    """Stub the OPERA bucket for a CZ-like node (PVOL only, no SCAN dir)."""
    downloads = []
    config = {"stamps": set(), "skip_dirs": set()}

    def fake_list_pvol_times(datedir, country, node):
        return set(config["stamps"])

    def fake_s3_list(prefix):
        if "/PVOL/" not in prefix:
            return []                       # no SCAN directory here
        timestr = prefix.split("@")[-1]
        if timestr in config["skip_dirs"]:
            return []
        return [f"{prefix}@DBZH.h5", f"{prefix}@TH.h5"]

    def fake_download(url, filename=None):
        downloads.append(url)
        return "/tmp/fake.h5"

    monkeypatch.setattr(radar, "_list_pvol_times", fake_list_pvol_times)
    monkeypatch.setattr(radar, "_s3_list", fake_s3_list)
    monkeypatch.setattr(radar.naaulu.network, "download", fake_download)
    monkeypatch.setattr(radar, "_validate_hdf5", lambda path: True)
    monkeypatch.setattr(
        radar.xradar, "open_datatree",
        lambda path, engine=None: f"volume:{path}"
    )
    return downloads, config


def stamps_from(minutes):
    return [f"{STAMP_PREFIX}T{h:02d}{minute:02d}"
            for h in range(24) for minute in minutes]


def test_opera_takes_exactly_one_volume_for_an_offset_node(stub_bucket):
    downloads, config = stub_bucket
    config["stamps"] = stamps_from([4, 9, 14, 19, 24, 29])

    time = datetime.datetime(2026, 10, 7, 11, 5)
    volumes = radar._opera(time, datetime.timedelta(minutes=5), WSI)

    assert len(volumes) == 1
    assert len(downloads) == 1
    assert "T1104" in downloads[0]          # nearest volume inside [11:00, 11:05]


def test_opera_keeps_the_window_start_on_grid_nodes(stub_bucket):
    downloads, config = stub_bucket
    config["stamps"] = stamps_from([0, 5, 10, 15])

    time = datetime.datetime(2026, 10, 7, 11, 5)
    volumes = radar._opera(time, datetime.timedelta(minutes=5), WSI)

    assert len(volumes) == 1
    assert "T1100" in downloads[0]


def test_opera_fetches_only_files_with_reflectivity(monkeypatch):
    """TH-only files are skipped: without DBZH they poison the volume."""
    downloads = []

    def fake_list_pvol_times(datedir, country, node):
        return {"20261007T1104"}

    def fake_s3_list(prefix):
        if "/SCAN/" in prefix:
            return [f"{prefix}@0.5@DBZH.h5", f"{prefix}@4.5@TH.h5"]
        return [f"{prefix}@TH.h5"]          # PVOL without reflectivity

    def fake_download(url, filename=None):
        downloads.append(url)
        return "/tmp/fake.h5"

    monkeypatch.setattr(radar, "_list_pvol_times", fake_list_pvol_times)
    monkeypatch.setattr(radar, "_s3_list", fake_s3_list)
    monkeypatch.setattr(radar.naaulu.network, "download", fake_download)
    monkeypatch.setattr(radar, "_validate_hdf5", lambda path: True)
    monkeypatch.setattr(
        radar.xradar, "open_datatree",
        lambda path, engine=None: f"volume:{path}",
    )

    time = datetime.datetime(2026, 10, 7, 11, 5)
    volumes = radar._opera(time, datetime.timedelta(minutes=5), WSI)

    assert len(downloads) == 1
    assert downloads[0].endswith("@0.5@DBZH.h5")
    assert len(volumes) == 1


# ─── per-radar calibration offsets ───────────────────────────────────────────

def stub_volume(dbzh):
    """One-sweep volume holding the given DBZH values."""
    sweep = xarray.Dataset(
        {
            "DBZH": xarray.DataArray(
                numpy.asarray(dbzh, dtype=float), dims=("azimuth", "range")
            )
        },
        coords={"azimuth": [0.0, 1.0], "range": [1000.0, 2000.0]},
    )
    root = xarray.Dataset(
        coords={"sweep_group_name": ["sweep_0"], "sweep_fixed_angle": [0.5]}
    )
    return xarray.DataTree.from_dict(
        {"": xarray.DataTree(dataset=root), "sweep_0": xarray.DataTree(dataset=sweep)}
    )


def test_calibration_offsets_are_applied(monkeypatch):
    """FRA loses the upstream gauge correction (-2 dB), Jabbeke gains its
    +1 dB, radars without an entry pass through unchanged."""
    def fake_opera(time, duration, wsi):
        return [stub_volume([[24.0, numpy.nan], [48.0, 36.0]])]

    monkeypatch.setitem(radar._RADAR, "FRA", fake_opera)
    monkeypatch.setitem(radar._RADAR, "BEL", fake_opera)
    monkeypatch.setattr(radar, "get_database", lambda: {
        "0-20010-0-07083": {"country": "FRA"},   # Avesnes
        "0-20010-0-06410": {"country": "BEL"},   # Jabbeke
        "0-20010-0-06482": {"country": "BEL"},   # Wideumont, no entry
    })

    def dbzh(wsi):
        volumes = radar.get(
            time=datetime.datetime(2026, 10, 7, 11, 5),
            duration=datetime.timedelta(minutes=5),
            wsi=wsi,
        )
        assert len(volumes) == 1
        return volumes[0]["sweep_0"].dataset["DBZH"].values

    numpy.testing.assert_allclose(
        dbzh("0-20010-0-07083"),
        [[22.0, numpy.nan], [46.0, 34.0]],
        equal_nan=True,
    )
    numpy.testing.assert_allclose(
        dbzh("0-20010-0-06410"),
        [[25.0, numpy.nan], [49.0, 37.0]],
        equal_nan=True,
    )
    numpy.testing.assert_allclose(
        dbzh("0-20010-0-06482"),
        [[24.0, numpy.nan], [48.0, 36.0]],
        equal_nan=True,
    )


# ─── source selection: 24h cache first, history bucket after ───────────────

HISTORY = ("https://s3.waw3-1.cloudferro.com", "openradar-archive")


def test_sources_carry_the_history_bucket():
    assert HISTORY in radar.S3_SOURCES
    assert radar._sources("2026/03/15/FR/frnan/PVOL/x.h5") == list(radar.S3_SOURCES)


def test_sources_hoist_the_source_that_served_the_day(monkeypatch):
    monkeypatch.setitem(radar._day_source, "2026/03/15", HISTORY)

    assert radar._sources("2026/03/15/FR/frnan/PVOL/x.h5")[0] == HISTORY


def test_s3_list_falls_back_to_the_history_bucket(monkeypatch):
    """A day the 24h cache has dropped comes from the history bucket, which is
    then remembered for the rest of that day."""
    key = "2026/03/15/FR/frnan/PVOL/frnan@20260315T0755@0.5@DBZH.h5"
    body = f"<Contents><Key>{key}</Key></Contents>"
    full = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"{body}<IsTruncated>false</IsTruncated></ListBucketResult>"
    )
    blank = full.replace(body, "")
    urls = []

    class Response:
        def __init__(self, text):
            self.text = text

        def raise_for_status(self):
            pass

    class Session:
        def get(self, url, timeout=None):
            urls.append(url)
            return Response(full if "openradar-archive" in url else blank)

    monkeypatch.setattr(radar.naaulu.network, "runtime_session", lambda: Session())
    monkeypatch.setattr(radar, "_day_source", {})

    assert radar._s3_list("2026/03/15/FR/frnan/PVOL/") == [key]
    assert len(urls) == 3, urls
    assert "openradar-archive" in urls[-1]
    assert radar._day_source["2026/03/15"] == HISTORY

    urls.clear()
    radar._s3_list("2026/03/15/BE/bejab/PVOL/")
    assert len(urls) == 1, "the source that answered must be tried first"
    assert "openradar-archive" in urls[0]


def test_s3_list_stale_source_does_not_hide_the_fresh_one(monkeypatch):
    """A source that stopped publishing still lists its old keys; a merged
    directory listing must keep asking and pick up the fresher ones (the
    2026-12-21 primary-store outage: stale primary, fresh backup)."""
    now = datetime.datetime.now(datetime.timezone.utc)
    stale = (now - datetime.timedelta(hours=7)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    fresh = now.strftime("%Y-%m-%dT%H:%M:%S.000Z")
    old_key = "2026/12/21/BE/bejab/PVOL/bejab@20261221T0530@DBZH.h5"
    new_key = "2026/12/21/BE/bejab/PVOL/bejab@20261221T1310@DBZH.h5"

    def listing(key, modified):
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
            f"<Contents><Key>{key}</Key>"
            f"<LastModified>{modified}</LastModified></Contents>"
            "<IsTruncated>false</IsTruncated></ListBucketResult>"
        )

    urls = []

    class Response:
        def __init__(self, text):
            self.text = text

        def raise_for_status(self):
            pass

    class Session:
        def get(self, url, timeout=None):
            urls.append(url)
            if "openradar-24h-backup" in url:
                return Response(listing(new_key, fresh))
            return Response(listing(old_key, stale))

    monkeypatch.setattr(radar.naaulu.network, "runtime_session", lambda: Session())
    monkeypatch.setattr(radar, "_day_source", {})

    keys = radar._s3_list("2026/12/21/BE/bejab/PVOL/", merge=True)

    assert keys == [old_key, new_key], "stale and fresh keys are merged"
    assert len(urls) == 2, "the fresh source must end the search"
    assert radar._day_source["2026/12/21"] == (
        "https://object-store.os-api.cci1.ecmwf.int", "openradar-24h-backup"
    ), "the source that still publishes must be remembered for the day"
