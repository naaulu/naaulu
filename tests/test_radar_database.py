"""Retirement ends merged from OPERA's archive into radars.json."""

from naaulu import radar


def archive_entry(wmo, lon, lat, finish=None):
    entry = {"wmocode": wmo, "longitude": lon, "latitude": lat}
    if finish is not None:
        entry["finishyear"] = finish
    return entry


def test_exact_wmocode_match_sets_end():
    radars = {"0-20010-0-10147": {"lon": 9.99, "lat": 53.62}}
    radar.apply_retirement_ends(
        radars, [archive_entry("10147", 9.99, 53.62, "2011")])

    assert radars["0-20010-0-10147"]["end"] == "2011-12-31"


def test_coordinate_match_when_the_archive_files_a_different_wmo_number():
    radars = {"0-20010-0-10338": {"lon": 9.6983, "lat": 52.4631}}
    radar.apply_retirement_ends(
        radars, [archive_entry("10340", 9.70, 52.46, "2013")])

    assert radars["0-20010-0-10338"]["end"] == "2013-12-31"


def test_active_radars_are_never_retired():
    """A live successor shares its predecessor's site (Hannover, Flechtdorf):
    the coordinate match must not retire it."""
    radars = {"0-20010-0-10339": {"lon": 9.70, "lat": 52.46}}
    active = {"0-20010-0-10339": {"startyear": "2014"}}

    radar.apply_retirement_ends(
        radars, [archive_entry("10340", 9.70, 52.46, "2013")], active=active)

    assert "end" not in radars["0-20010-0-10339"]


def test_hardcoded_end_wins():
    radars = {"0-20010-0-10204": {"lon": 7.02, "lat": 53.33}}

    radar.apply_retirement_ends(radars, [], hardcoded=radar.HARDCODED_ENDS)

    assert radars["0-20010-0-10204"]["end"] == "2018-01-31"


def test_yearless_archive_site_falls_back_to_the_notes_successor():
    radars = {"0-20010-0-10434": {"lon": 8.85, "lat": 51.33}}
    notes = {
        "0-20010-0-10434": (
            "Radar Flechtdorf FLD - 10434 is not existing any more. "
            "The new radar site is the radar Flechtdorf FLD-10440."
        )
    }
    active = {"0-20010-0-10440": {"startyear": "2014"}}

    radar.apply_retirement_ends(
        radars, [archive_entry("10440", 8.85, 51.33, None)],
        notes=notes, active=active)

    assert radars["0-20010-0-10434"]["end"] == "2014-12-31"
