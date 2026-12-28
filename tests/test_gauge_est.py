"""Estonia: the live feed serves the current window, the validated climate
series everything older.

est() must not answer a stale request with current values: the daily
composition refetches parts when their hourly cache is missing, and a
silent current-for-history substitution would fabricate the daily sum.
"""

import datetime

import pytest

import naaulu.errors
from naaulu import gauge


HOUR = datetime.timedelta(hours=1)
TEN_MINUTES = datetime.timedelta(minutes=10)
NOW = datetime.datetime.now(tz=datetime.timezone.utc)
TARGET = datetime.datetime(2026, 12, 22, 13, 0)   # naive times are UTC
COORDS = [
    {"jaam_kood": "AJTURI01", "pikkuskraad": 26.0, "laiuskraad": 58.5},
    {"jaam_kood": "AJHARK01", "pikkuskraad": 24.6, "laiuskraad": 59.4},
]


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


def test_a_past_hour_never_reaches_the_feed(monkeypatch):
    """History goes to the climate series; the live feed is never consulted,
    which is what keeps a past hour from being served as the current one."""
    def explode():
        raise AssertionError("the current feed must not answer a past hour")
    monkeypatch.setattr(gauge, "_est_fetch_xml", explode)
    monkeypatch.setattr(gauge, "est_clim", lambda time, duration: "CLIM")
    stale = NOW - datetime.timedelta(hours=3)
    assert gauge.est(stale, HOUR) == "CLIM"


def test_history_prefers_the_climate_series(monkeypatch):
    """The stamped series answers before GHCN is even asked."""
    monkeypatch.setattr(gauge, "est_clim", lambda time, duration: "CLIM")
    monkeypatch.setattr(gauge, "ghcn", lambda time, duration, country: "GHCN")
    old = NOW - datetime.timedelta(days=5)
    assert gauge.est(old, HOUR) == "CLIM"


def test_ghcn_is_the_last_resort(monkeypatch):
    """Years the climate series does not cover keep their GHCN path."""
    answer = ([1.0], ["ENMU0026045"], [])

    def silent(time, duration):
        raise naaulu.errors.NoDataError("no rows")
    monkeypatch.setattr(gauge, "est_clim", silent)
    monkeypatch.setattr(gauge, "ghcn", lambda time, duration, country: answer)
    old = NOW - datetime.timedelta(days=5)
    assert gauge.est(old, HOUR) == answer


def test_history_with_no_source_at_all_fails_honestly(monkeypatch):
    """An empty GHCN answer is NoDataError, not a dataset of zero stations."""
    def silent(time, duration):
        raise naaulu.errors.NoDataError("no rows")
    monkeypatch.setattr(gauge, "est_clim", silent)
    monkeypatch.setattr(gauge, "ghcn", lambda time, duration, country: ([], [], []))
    old = NOW - datetime.timedelta(days=5)
    with pytest.raises(naaulu.errors.NoDataError):
        gauge.est(old, HOUR)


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


# ─── the validated climate series ───────────────────────────────────────────
# Day-batched and stamped in UTC at the END of the accumulation: the hourly
# row for H covers [H-1:00, H:00) and the 10-minute row for m covers
# [m, m+10), so both queries are built from that (a 00:00 slot rolls back).


@pytest.fixture
def clim(monkeypatch):
    """Record every query and serve one usable row per series."""
    state = {"queries": []}

    def query(endpoint, **params):
        state["queries"].append((endpoint, params))
        if endpoint == "f_kliima_jaam_vaatlus":
            return COORDS
        if endpoint == "f_kliima_tund":
            return [
                {"jaam_kood": "AJTURI01", "vaartus": 1.2},
                {"jaam_kood": "AJHARK01", "vaartus": None},   # missing reading
            ]
        return [
            {"jaam_kood": "AJTURI01", "vaartus": 0.3},
            {"jaam_kood": "AJZNOSI01", "vaartus": 0.4},       # no coordinates
        ]

    monkeypatch.setattr(gauge, "_est_clim_query", query)
    monkeypatch.setattr(gauge, "_est_clim_coords_cache", None)
    return state


def _params(clim, endpoint):
    hits = [params for name, params in clim["queries"] if name == endpoint]
    assert hits, f"{endpoint} was never queried"
    return hits[0]


def test_the_hourly_query_is_built_from_the_ending_hour(clim):
    values, codes, coords = gauge.est_clim(TARGET, HOUR)

    assert _params(clim, "f_kliima_tund") == {
        "element_kood": "eq.PR1H",
        "aasta": "eq.2026",
        "kuu": "eq.12",
        "paev": "eq.22",
        "tund": "eq.13",
    }
    assert values == [1.2]
    assert codes == ["AJTURI01"]
    assert coords.shape == (1, 2)


def test_a_midnight_hour_stays_on_its_day(clim):
    """The hour ending 00:00 is the row stamped tund=0 of that same day."""
    gauge.est_clim(datetime.datetime(2026, 12, 22, 0, 0), HOUR)

    assert _params(clim, "f_kliima_tund")["paev"] == "eq.22"
    assert _params(clim, "f_kliima_tund")["tund"] == "eq.0"


def test_the_ten_minute_query_is_built_from_the_slot_start(clim):
    values, codes, coords = gauge.est_clim(TARGET + TEN_MINUTES, TEN_MINUTES)

    # the slot ending 13:10 starts at 13:00
    assert _params(clim, "f_kliima_minut") == {
        "element_kood": "eq.PR10M",
        "aasta": "eq.2026",
        "kuu": "eq.12",
        "paev": "eq.22",
        "tund": "eq.13",
        "minut": "eq.0",
    }
    assert values == [0.3]
    assert codes == ["AJTURI01"]


def test_a_midnight_slot_reads_the_previous_day(clim):
    """The slot ending 00:00 starts at 23:50 the day before."""
    gauge.est_clim(datetime.datetime(2026, 12, 22, 0, 0), TEN_MINUTES)

    params = _params(clim, "f_kliima_minut")
    assert (params["paev"], params["tund"], params["minut"]) == (
        "eq.21", "eq.23", "eq.50",
    )


def test_a_row_without_coordinates_is_dropped(clim):
    """AJZNOSI01 reports a value but is not in the station metadata."""
    values, codes, coords = gauge.est_clim(TARGET, TEN_MINUTES)

    assert codes == ["AJTURI01"]
    assert values == [0.3]
    assert coords.shape == (1, 2)


def test_no_usable_row_is_an_error_not_an_empty_dataset(monkeypatch):
    monkeypatch.setattr(gauge, "_est_clim_query", lambda endpoint, **p: [])
    monkeypatch.setattr(gauge, "_est_clim_coords_cache", {})

    with pytest.raises(naaulu.errors.NoDataError):
        gauge.est_clim(TARGET, HOUR)


def test_an_unsupported_duration_is_refused(clim):
    with pytest.raises(ValueError):
        gauge.est_clim(TARGET, datetime.timedelta(minutes=5))


def test_the_hour_and_the_ten_minute_are_native():
    assert gauge._plan(TARGET, HOUR, "est_clim") == (HOUR, HOUR)
    assert gauge._plan(TARGET, TEN_MINUTES, "est_clim") == (
        TEN_MINUTES, TEN_MINUTES,
    )


def test_multiples_of_ten_minutes_are_summed_from_parts():
    assert gauge._plan(
        TARGET, datetime.timedelta(minutes=20), "est_clim"
    ) == (TEN_MINUTES, TEN_MINUTES)
    # off the hourly grid, a longer window still tiles from 10-minute parts
    assert gauge._plan(TARGET + TEN_MINUTES, 2 * HOUR, "est_clim") == (
        TEN_MINUTES, TEN_MINUTES,
    )


def test_five_minutes_is_not_on_this_grid():
    assert gauge._plan(TARGET, datetime.timedelta(minutes=5), "est_clim") is None
