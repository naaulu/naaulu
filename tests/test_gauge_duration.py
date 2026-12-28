"""Offline tests for gauge durations the providers do not serve natively."""

import datetime
import logging

import numpy
import pytest

import naaulu.errors
import naaulu.util
from naaulu import gauge


TARGET = datetime.datetime(2026, 10, 17, 15, 0)   # naive times are UTC
ONE_HOUR = datetime.timedelta(hours=1)
TWO_HOURS = datetime.timedelta(hours=2)
TEN_MINUTES = datetime.timedelta(minutes=10)


def reading(**stations):
    """The provider-shaped (values, codes, coords) for code=value pairs."""
    codes = list(stations)
    values = [stations[code] for code in codes]
    coords = numpy.array([[3.0 + i, 50.0 + i] for i in range(len(codes))])
    return values, codes, coords


@pytest.fixture
def network(monkeypatch, tmp_path):
    """A stub provider serving only what the test staged."""
    state = {"calls": [], "values": {}}

    def provider(time, duration):
        state["calls"].append((time, duration))
        if (time, duration) not in state["values"]:
            raise naaulu.errors.NoDataError(f"no stub data at {time} for {duration}")
        return state["values"][(time, duration)]

    monkeypatch.setitem(gauge._GAUGE, "stub", provider)
    # the stub publishes an hourly and a 10-minute accumulation
    monkeypatch.setitem(
        gauge.NATIVE, "stub", [(ONE_HOUR, ONE_HOUR), (TEN_MINUTES, TEN_MINUTES)]
    )

    def path(time, duration, country):
        filename = (
            f"{naaulu.util.format_time(time)}."
            f"{naaulu.util.format_duration(duration)}.{country}.nc"
        )
        return str(tmp_path / filename)

    monkeypatch.setattr(gauge, "path", path)
    return state


def test_two_hours_sum_the_two_ending_hours(network):
    """2h ending 15:00 = hour ending 15:00 + hour ending 14:00."""
    network["values"] = {
        (TARGET, ONE_HOUR): reading(A=3.0),
        (TARGET - ONE_HOUR, ONE_HOUR): reading(A=1.5),
    }

    ds = gauge.get_network(time=TARGET, duration=TWO_HOURS, country="stub")

    assert network["calls"] == [
        (TARGET, ONE_HOUR),
        (TARGET - ONE_HOUR, ONE_HOUR),
    ]
    assert list(map(str, ds.station.values)) == ["A"]
    assert ds.precipitation.values == [4.5]
    # the units must survive the sum
    assert ds.precipitation.attrs["units"] == "mm"


def test_a_station_missing_one_hour_drops_out(network):
    """Only stations present in every part remain."""
    network["values"] = {
        (TARGET, ONE_HOUR): reading(A=3.0, B=9.9),
        (TARGET - ONE_HOUR, ONE_HOUR): reading(A=1.5),
    }

    ds = gauge.get_network(time=TARGET, duration=TWO_HOURS, country="stub")

    assert list(map(str, ds.station.values)) == ["A"]
    assert ds.precipitation.values == [4.5]


def test_twenty_minutes_sum_ten_minute_parts(network):
    """10 minutes is the largest native step that divides 20 minutes."""
    network["values"] = {
        (TARGET, TEN_MINUTES): reading(A=0.4),
        (TARGET - TEN_MINUTES, TEN_MINUTES): reading(A=0.2),
    }

    ds = gauge.get_network(
        time=TARGET, duration=datetime.timedelta(minutes=20), country="stub"
    )

    assert network["calls"] == [
        (TARGET, TEN_MINUTES),
        (TARGET - TEN_MINUTES, TEN_MINUTES),
    ]
    assert ds.precipitation.values == pytest.approx([0.6])


def test_the_sum_and_its_parts_are_cached(network, tmp_path):
    """A second request is served from disk: no provider is called again."""
    network["values"] = {
        (TARGET, ONE_HOUR): reading(A=3.0),
        (TARGET - ONE_HOUR, ONE_HOUR): reading(A=1.5),
    }

    first = gauge.get_network(time=TARGET, duration=TWO_HOURS, country="stub")
    network["calls"].clear()
    second = gauge.get_network(time=TARGET, duration=TWO_HOURS, country="stub")

    assert network["calls"] == []
    assert second.precipitation.values == first.precipitation.values == [4.5]
    # each part is cached under its own closing instant
    assert (tmp_path / "20261017150000.pt1h.stub.nc").exists()
    assert (tmp_path / "20261017140000.pt1h.stub.nc").exists()


def test_a_part_the_provider_cannot_serve_is_named(network, caplog):
    """A broken part fails the composition loud, naming the exact hour.

    The daily plot's "no gauge data" message is otherwise generic: without
    this, a missing hourly cache is only visible by counting log lines.
    """
    network["values"] = {
        (TARGET, ONE_HOUR): reading(A=3.0),
        # TARGET - ONE_HOUR left unset: the stub provider raises NoDataError
    }

    with caplog.at_level(logging.WARNING, logger="naaulu.gauge"):
        with pytest.raises(naaulu.errors.NoDataError):
            gauge.get_network(time=TARGET, duration=TWO_HOURS, country="stub")

    messages = [record.getMessage() for record in caplog.records]
    assert any(
        f"gauge part {TARGET - ONE_HOUR}" in message and "no stub data" in message
        for message in messages
    ), messages
    # the part that worked was still consumed first
    assert network["calls"] == [
        (TARGET, ONE_HOUR),
        (TARGET - ONE_HOUR, ONE_HOUR),
    ]


def test_duplicate_codes_are_deduped_first_wins(caplog):
    """A duplicated code keeps its first reading and warns — the station
    index has to stay unique for the daily alignment."""
    ds = gauge.create_dataset(
        codes=["0", "00", "0", "1"],
        coords=numpy.array(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]),
        values=[9.0, 8.0, 7.0, 6.0],
    )
    assert list(map(str, ds.station.values)) == ["0", "00", "1"]
    assert ds.precipitation.values.tolist() == [9.0, 8.0, 6.0]
    assert any("duplicate gauge station codes" in r.message
               for r in caplog.records)


def test_a_part_with_internal_duplicates_no_longer_breaks_the_sum(network):
    """The exact production failure: one cached part carries a duplicated
    code, and the composition's `total + part` alignment used to raise
    'cannot reindex or align ... duplicate values' — killing every daily
    gauge overlay."""
    poisoned = (
        [1.0, 2.0, 3.0],
        ["0", "00", "0"],                      # two rows share "0"
        numpy.array([[24.0, 59.0], [25.0, 59.5], [26.0, 58.5]]),
    )
    network["values"] = {
        (TARGET, ONE_HOUR): poisoned,
        (TARGET - ONE_HOUR, ONE_HOUR): ([4.0], ["0"],
                                        numpy.array([[24.0, 59.0]])),
    }

    ds = gauge.get_network(time=TARGET, duration=TWO_HOURS, country="stub")

    assert list(map(str, ds.station.values)) == ["0"]
    assert ds.precipitation.values == pytest.approx([5.0])


# ─── the native grid decides what can be asked for ──────────────────────────

def test_a_window_off_the_grid_is_refused(network):
    """15:05 falls between the hourly and the 10-minute stamps."""
    with pytest.raises(naaulu.errors.NoDataError) as excinfo:
        gauge.get_network(
            time=TARGET + datetime.timedelta(minutes=5),
            duration=ONE_HOUR,
            country="stub",
        )

    assert "native grids" in str(excinfo.value)
    assert network["calls"] == []


def test_a_native_duration_off_its_grid_is_summed_from_parts(network):
    """The hour layer has no 15:10 stamp: six 10-minute parts take over."""
    stamps = [TARGET + datetime.timedelta(minutes=10 - 10 * i) for i in range(6)]
    network["values"] = {
        (stamp, TEN_MINUTES): reading(A=0.6 if i == 0 else 0.1)
        for i, stamp in enumerate(stamps)
    }

    ds = gauge.get_network(
        time=TARGET + datetime.timedelta(minutes=10), duration=ONE_HOUR, country="stub"
    )

    assert network["calls"] == [(stamp, TEN_MINUTES) for stamp in stamps]
    assert ds.precipitation.values == pytest.approx([1.1])


def test_can_serve_follows_the_native_grids():
    assert gauge.can_serve(ONE_HOUR)
    # bel_spw and bel_vmm publish 5-minute stamps
    assert gauge.can_serve(datetime.timedelta(minutes=5))
    assert gauge.can_serve(datetime.timedelta(minutes=45))
    assert not gauge.can_serve(datetime.timedelta(minutes=7))
