"""_fetch_network: late-arriving data is polled, history fails fast.

SPW publishes hourly totals minutes after the hour, so a plot at HH:04 can
legitimately find nothing yet — the fetch layer polls a recent window on a
short interval until its data is expected to have landed (NO_DATA_CUT after
the window ends). Historical windows (daily refetches, the est() stale-gate)
must raise immediately: waiting cannot conjure data that was never there.
"""

import datetime

import pytest

import naaulu.errors
from naaulu import gauge


HOUR = datetime.timedelta(hours=1)
UTC = datetime.timezone.utc


def recent(minutes=1):
    """A window that closed a moment ago: its data may still land."""
    return datetime.datetime.now(tz=UTC) - datetime.timedelta(minutes=minutes)


def history(hours=3):
    return datetime.datetime.now(tz=UTC) - datetime.timedelta(hours=hours)


@pytest.fixture
def sleeps(monkeypatch):
    """Record sleep calls; zero out the poll interval so tests stay fast."""
    recorded = []
    monkeypatch.setattr(gauge.time, "sleep", recorded.append)
    monkeypatch.setattr(gauge, "NO_DATA_POLL", 0)
    return recorded


def test_recent_window_is_polled_until_data_arrives(sleeps):
    calls = {"n": 0}

    def late(when, duration):
        calls["n"] += 1
        if calls["n"] < 3:
            raise naaulu.errors.NoDataError("not published yet")
        return "data"

    out = gauge._fetch_network(late, recent(), HOUR)

    assert out == "data"
    assert calls["n"] == 3            # two empty polls, then success
    assert len(sleeps) == 2           # waited between them


def test_polling_stops_at_the_cut_time(sleeps, monkeypatch):
    """The give-up moment is a timestamp, not a retry count."""
    monkeypatch.setattr(gauge, "NO_DATA_CUT", datetime.timedelta(seconds=0.3))
    calls = {"n": 0}

    def empty(when, duration):
        calls["n"] += 1
        raise naaulu.errors.NoDataError("nothing here")

    with pytest.raises(naaulu.errors.NoDataError):
        gauge._fetch_network(empty, datetime.datetime.now(tz=UTC), HOUR)

    assert calls["n"] > 1            # polled until the cut, then gave up
    assert len(sleeps) == calls["n"] - 1


def test_a_window_past_the_cut_is_not_polled(sleeps):
    """Data that should have landed four minutes ago is not waited for."""
    calls = {"n": 0}

    def empty(when, duration):
        calls["n"] += 1
        raise naaulu.errors.NoDataError("never published")

    with pytest.raises(naaulu.errors.NoDataError):
        gauge._fetch_network(empty, recent(minutes=5), HOUR)

    assert calls["n"] == 1
    assert sleeps == []


def test_history_is_not_polled(sleeps):
    """An old window raises on the first call — no sleeps, no retries."""
    calls = {"n": 0}

    def empty(when, duration):
        calls["n"] += 1
        raise naaulu.errors.NoDataError("gap in the archive")

    with pytest.raises(naaulu.errors.NoDataError):
        gauge._fetch_network(empty, history(), HOUR)

    assert calls["n"] == 1
    assert sleeps == []


# ─── an answer that has not finished arriving ───────────────────────────────

def test_a_gap_within_the_tolerance_is_taken_at_once(sleeps, monkeypatch):
    """9 of 10 stations is under 20% missing: no waiting, speed first."""
    monkeypatch.setattr(gauge, "_roster", {"nearly": 10})

    def nearly(when, duration):
        return ([0.0] * 9, [f"s{i}" for i in range(9)], [])

    out = gauge._fetch_network(nearly, recent(), HOUR)

    assert len(out[1]) == 9
    assert sleeps == []


def test_a_half_empty_answer_is_waited_for_then_taken(sleeps, monkeypatch):
    """Below the tolerance the window is unfinished: poll until the cut, take
    what is there, and remember what the provider really delivers."""
    monkeypatch.setattr(gauge, "_roster", {"short": 10})
    monkeypatch.setattr(gauge, "NO_DATA_CUT", datetime.timedelta(seconds=1))
    calls = {"n": 0}

    def short(when, duration):
        calls["n"] += 1
        return ([0.0] * 4, [f"s{i}" for i in range(4)], [])

    out = gauge._fetch_network(short, datetime.datetime.now(tz=UTC), HOUR)

    assert calls["n"] > 1                    # polled instead of taking it
    assert len(out[1]) == 4
    assert gauge._roster["short"] == 4       # self-healed to what it delivers
    assert len(sleeps) == calls["n"] - 1
