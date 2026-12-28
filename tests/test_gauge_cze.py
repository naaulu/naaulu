"""Offline tests for the CHMI (Czech) 10-minute gauge feed."""

import datetime

import pytest

from naaulu import gauge


TARGET = datetime.datetime(2026, 12, 18, 12, 0)   # naive times are UTC
TEN_MINUTES = datetime.timedelta(minutes=10)
STATION = "0-20000-0-11774"

ROWS = [
    [STATION, "SRA10M", "2026-12-18T11:50:00Z", 0.1, "", 0.0],
    [STATION, "SRA10M", "2026-12-18T12:00:00Z", 0.7, "", 0.0],
    [STATION, "SRA10M", "2026-12-18T12:10:00Z", 0.2, "", 0.0],
    [STATION, "T", "2026-12-18T12:00:00Z", 3.0, "", 0.0],
]
PAYLOAD = {"data": {"data": {"values": ROWS}}}


@pytest.fixture
def chmi(monkeypatch):
    """One station and a day file holding three 10-minute rows."""
    state = {"urls": []}

    class Response:
        status_code = 200

        def json(self):
            return PAYLOAD

    class Session:
        def get(self, url, timeout=None):
            state["urls"].append(url)
            return Response()

    monkeypatch.setattr(gauge.naaulu.network, "runtime_session", lambda: Session())
    monkeypatch.setattr(
        gauge, "_cze_load_stations", lambda: {STATION: (14.4, 50.1)}
    )
    monkeypatch.setattr(gauge, "_cze_days", {})
    return state


def test_the_row_ending_the_time_is_the_one_read(chmi):
    values, codes, coords = gauge.cze(TARGET, TEN_MINUTES)

    # the temperature row shares the 12:00 stamp
    assert values == [0.7]
    assert codes == [STATION]
    assert coords.shape == (1, 2)


def test_the_day_file_is_fetched_once(chmi):
    gauge.cze(TARGET, TEN_MINUTES)
    gauge.cze(TARGET + TEN_MINUTES, TEN_MINUTES)

    assert len(chmi["urls"]) == 1
