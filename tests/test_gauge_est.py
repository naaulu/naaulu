"""The Estonian national feed serves the current window only.

est() must not answer a stale request with current values: the daily
composition refetches parts when their hourly cache is missing, and a
silent current-for-history substitution would fabricate the daily sum.
"""

import datetime

import pytest

import naaulu.errors
from naaulu import gauge


HOUR = datetime.timedelta(hours=1)
NOW = datetime.datetime.now(tz=datetime.timezone.utc)


def test_current_hour_reaches_the_feed(monkeypatch):
    monkeypatch.setattr(
        gauge, "_est_fetch_xml", lambda: ([0.1], ["1"], [[24.0, 59.0]]))
    values, codes, coords = gauge.est(NOW, HOUR)
    assert values == [0.1]
    assert codes == ["1"]


def test_just_inside_the_window_is_served(monkeypatch):
    monkeypatch.setattr(
        gauge, "_est_fetch_xml", lambda: ([0.0], ["1"], [[24.0, 59.0]]))
    edge = NOW - (HOUR + gauge._EST_FEED_SLACK - datetime.timedelta(minutes=1))
    assert gauge.est(edge, HOUR)[0] == [0.0]


def test_a_stale_hour_is_refused_not_fabricated(monkeypatch):
    """Past hours raise NoDataError; the current feed is never consulted."""
    def explode():
        raise AssertionError("the current feed must not answer a past hour")
    monkeypatch.setattr(gauge, "_est_fetch_xml", explode)
    stale = NOW - datetime.timedelta(hours=3)
    with pytest.raises(naaulu.errors.NoDataError):
        gauge.est(stale, HOUR)


def test_beyond_the_recent_window_uses_ghcn(monkeypatch):
    """History older than the threshold keeps its GHCN path."""
    monkeypatch.setattr(gauge, "ghcn", lambda time, duration, country: country)
    old = NOW - datetime.timedelta(days=5)
    assert gauge.est(old, HOUR) == "EE"


# ─── the feed itself ────────────────────────────────────────────────────────

OBSERVATIONS = """<?xml version="1.0" encoding="UTF-8"?>
<observations timestamp="1796298123">
  <station><name>Real</name><wmocode>26038</wmocode><longitude>24.6</longitude>
    <latitude>59.4</latitude><precipitations>1.5</precipitations></station>
  <station><name>Tooma instrument</name><wmocode>00</wmocode>
    <longitude>26.27</longitude><latitude>58.87</latitude>
    <precipitations>0.001</precipitations></station>
  <station><name>Laimjala</name><wmocode>0</wmocode>
    <longitude>22.99</longitude><latitude>58.42</latitude>
    <precipitations>0</precipitations></station>
  <station><name>NoCode</name><wmocode></wmocode>
    <longitude>24.0</longitude><latitude>59.0</latitude>
    <precipitations>0.2</precipitations></station>
  <station><name>Dry</name><wmocode>26039</wmocode>
    <longitude>24.7</longitude><latitude>59.1</latitude>
    <precipitations></precipitations></station>
  <station><name>Odd</name><wmocode>26040</wmocode>
    <longitude>24.8</longitude><latitude>59.2</latitude>
    <precipitations>abc</precipitations></station>
</observations>
"""


def test_parse_keeps_real_stations_and_drops_placeholders():
    """Placeholder codes ("0"/"00"/empty) and unusable rows never reach
    the station index — they used to poison the daily alignment."""
    values, codes, coords = gauge._est_parse_xml(OBSERVATIONS)
    assert codes == ["26038"]
    assert values == [1.5]
    assert coords.shape == (1, 2)


def test_parse_raises_when_nothing_valid():
    junk = """<observations>
      <station><wmocode>00</wmocode><longitude>1</longitude><latitude>2</latitude>
        <precipitations>0</precipitations></station>
    </observations>"""
    with pytest.raises(naaulu.errors.NoDataError):
        gauge._est_parse_xml(junk)
