"""Offline tests for the VMM (Flanders) hourly gauge feed."""

import datetime

import numpy
import pytest
import shapely.geometry

from naaulu import gauge


TARGET = datetime.datetime(2026, 10, 9, 8, 0)   # naive times are UTC
ONE_HOUR = datetime.timedelta(hours=1)
FIVE_MINUTES = datetime.timedelta(minutes=5)
# covers RMI's station, both of SPW's and VMM's
BELGIUM = shapely.geometry.box(2.0, 49.0, 7.0, 52.0)
STAMP = "2026-10-09T09:00:00.000+02:00"         # 07:00 UTC: opens the hour
FIVE_STAMP = "2026-10-09T10:05:00.000+02:00"    # 08:05 UTC: ends the window

SERIES = [
    {"ts_id": "1", "station_no": "01P03_005", "station_id": "1225",
     "station_name": "Vinderhoute_P"},
    {"ts_id": "2", "station_no": "01ALMC_30RT01007", "station_id": "12996",
     "station_name": "Retie_ALMC"},
]

# the 5-minute series (P.5) covers the first station only
FIVE_MINUTE = [
    {"ts_id": "11", "station_no": "01P03_005", "station_id": "1225",
     "station_name": "Vinderhoute_P"},
]

# getTimeseriesValueLayer: coordinates alongside the series list
LAYER = [
    {"ts_id": "1", "station_latitude": 51.0, "station_longitude": 3.65},
    {"ts_id": "2", "station_latitude": 51.28, "station_longitude": 5.10},
]


def block(ts_id, data):
    return {
        "ts_id": ts_id,
        "rows": str(len(data)),
        "columns": "Timestamp,Value",
        "data": data,
    }


@pytest.fixture
def kiwis(monkeypatch, tmp_path):
    """Stub the KiWIS transport, recording every call."""
    state = {"calls": [], "values": []}

    def fake(url, params, fmt, label):
        state["calls"].append((params["request"], dict(params), fmt, label, url))
        request = params["request"]
        if request == "getTimeseriesList":
            return FIVE_MINUTE if "ts_name" in params else SERIES
        if request == "getTimeseriesValueLayer":
            return LAYER
        if request == "getTimeseriesValues":
            return state["values"]
        raise AssertionError(f"unexpected request {request}")

    monkeypatch.setattr(gauge, "_kiwis_get", fake)

    def cache_dir(*parts):
        path = tmp_path.joinpath(*parts)
        path.mkdir(parents=True, exist_ok=True)
        return str(path)

    monkeypatch.setattr("naaulu.config.get_cache_dir", cache_dir)
    # an assignment: monkeypatch must be able to undo it
    monkeypatch.setattr(gauge, "_series_cache", {})
    return state


# ─── the request itself ─────────────────────────────────────────────────────

def test_values_go_to_the_vmm_endpoint_in_one_call(kiwis):
    kiwis["values"] = [block("1", [[STAMP, 2.4]])]

    gauge._bel_vmm(TARGET, datetime.timedelta(hours=1))

    _, params, fmt, label, url = kiwis["calls"][-1]
    assert fmt == "json"          # objson is rejected here
    assert label == "VMM"
    assert url == gauge.VMM_KIWIS_URL
    assert params["ts_id"] == "1,2"
    assert "timespan" not in params   # silently ignored


def test_off_hour_asks_the_5_minute_series(kiwis):
    kiwis["values"] = [block("11", [[FIVE_STAMP, 0.4]])]

    values, codes, _ = gauge._bel_vmm(
        TARGET + datetime.timedelta(minutes=5), FIVE_MINUTES
    )

    _, params, _, _, _ = kiwis["calls"][-1]
    assert values == [0.4]
    # the second station has no 5-minute series
    assert codes == ["VMM-01P03_005"]
    assert params["ts_id"] == "11"
    assert params["from"] == params["to"] == "2026-10-09T08:05:00Z"


def test_the_5_minute_row_ends_the_window(kiwis):
    kiwis["values"] = [block("11", [
        ["2026-10-09T10:00:00.000+02:00", 1.1],   # ends 08:00 UTC
        [FIVE_STAMP, 0.4],                        # ends 08:05 UTC
    ])]

    values, _, _ = gauge._bel_vmm(
        TARGET + datetime.timedelta(minutes=5), FIVE_MINUTES
    )

    assert values == [0.4]


# ─── how a station ends up in the dataset ───────────────────────────────────

def test_codes_come_from_the_series_and_positions_from_the_layer(kiwis):
    kiwis["values"] = [block("1", [[STAMP, 2.4]]), block("2", [[STAMP, 0.7]])]

    values, codes, coords = gauge._bel_vmm(TARGET, datetime.timedelta(hours=1))

    assert values == [2.4, 0.7]
    assert codes == ["VMM-01P03_005", "VMM-01ALMC_30RT01007"]
    # lon first: coords[:,0] is the longitude
    numpy.testing.assert_allclose(coords, [[3.65, 51.0], [5.10, 51.28]])


# ─── how the three keys sit together ────────────────────────────────────────

def _collect(monkeypatch, tmp_path, countries, hour=TARGET, duration=ONE_HOUR):
    """The public path: dispatch by key, cache write, station concat."""
    def fake_path(time, duration, country):
        return str(tmp_path / f"{country}.nc")

    monkeypatch.setattr(gauge, "path", fake_path)
    return gauge.collect([hour], BELGIUM, duration, countries)


def test_three_keys_merge_without_colliding(monkeypatch, tmp_path):
    """The three networks' station codes do not collide."""
    monkeypatch.setitem(gauge._GAUGE, "bel", lambda t, d: ([1.1], ["6464"],
                        numpy.array([[5.03, 51.22]])))
    monkeypatch.setitem(gauge._GAUGE, "bel_spw", lambda t, d: ([1.5], ["SPW-1043"],
                        numpy.array([[4.64, 50.73]])))
    monkeypatch.setitem(gauge._GAUGE, "bel_vmm", lambda t, d: ([2.0], ["VMM-01P03_005"],
                        numpy.array([[3.65, 51.0]])))

    ds = _collect(monkeypatch, tmp_path, ["bel", "bel_spw", "bel_vmm"])

    codes = list(map(str, ds.station.values))
    assert codes == ["6464", "SPW-1043", "VMM-01P03_005"]
    assert len(set(codes)) == len(codes)
