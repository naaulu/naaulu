"""_fetch_network: late-arriving data is polled, history fails fast.

SPW publishes hourly totals minutes after the hour, so a plot at HH:04 can
legitimately find nothing yet — the fetch layer polls a recent window for
that long. Historical windows (daily refetches, the est() stale-gate) must
raise immediately: waiting cannot conjure data that was never there.
"""

import datetime

import pytest

import naaulu.errors
from naaulu import gauge


HOUR = datetime.timedelta(hours=1)
UTC = datetime.timezone.utc


def recent(minutes=5):
    return datetime.datetime.now(tz=UTC) - datetime.timedelta(minutes=minutes)


def history(hours=3):
    return datetime.datetime.now(tz=UTC) - datetime.timedelta(hours=hours)


@pytest.fixture
def sleeps(monkeypatch):
    """Record sleep calls; zero out the poll backoff so tests stay fast."""
    recorded = []
    monkeypatch.setattr(gauge.time, "sleep", recorded.append)
    monkeypatch.setattr(gauge, "NO_DATA_BACKOFF", 0)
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


def test_recent_window_gives_up_after_the_poll_budget(sleeps):
    calls = {"n": 0}

    def empty(when, duration):
        calls["n"] += 1
        raise naaulu.errors.NoDataError("nothing here")

    with pytest.raises(naaulu.errors.NoDataError):
        gauge._fetch_network(empty, recent(), HOUR)

    assert calls["n"] == gauge.NO_DATA_ATTEMPTS
    assert len(sleeps) == gauge.NO_DATA_ATTEMPTS - 1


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
