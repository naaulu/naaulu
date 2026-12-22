"""Secret lookup and the parse_area window source, plus the directory layout.

Secrets: environment variable, then keyring, then the secrets file.
Windows: --adm 1 clips and draws with the same Natural Earth geometry
(what you see is the mask edge); every other detail, and every CLI whose
args carry no --adm at all (estimate, combine, ...), keeps the OSM window.
Layout: fetched bytes are cache, stored data is user data; NAAULU_CACHE /
NAAULU_DATA move either root.
"""

import argparse
import datetime
import os

import pytest
import shapely.geometry

import naaulu.config
from naaulu import geography


# ─── secret lookup ──────────────────────────────────────────────────────────

KEY = "KNMI_API_KEY"


@pytest.fixture
def secrets(tmp_path, monkeypatch):
    """An empty secrets file and a clean environment and keyring."""
    monkeypatch.delenv(KEY, raising=False)
    monkeypatch.setattr(naaulu.config, "_secret_cache", {})
    path = tmp_path / ".naaulu_secrets"
    monkeypatch.setattr(naaulu.config, "SECRETS_FILE", path)
    return path


def test_environment_variable_wins(secrets, monkeypatch):
    """The env var is enough: neither keyring nor the file is consulted."""
    monkeypatch.setenv(KEY, "from-the-environment")

    def explode(*args, **kwargs):
        raise AssertionError("the keyring should not be reached")

    monkeypatch.setattr(naaulu.config.keyring, "get_password", explode)

    assert naaulu.config.get_secret(KEY) == "from-the-environment"


def test_keyring_is_used_when_the_environment_is_empty(secrets, monkeypatch):
    monkeypatch.setattr(naaulu.config.keyring, "get_password",
                        lambda service, name: "from-the-keyring")

    assert naaulu.config.get_secret(KEY) == "from-the-keyring"


def test_the_file_is_used_when_the_keyring_has_nothing(secrets, monkeypatch):
    secrets.write_text(f"{KEY}=from-the-file\n")
    monkeypatch.setattr(naaulu.config.keyring, "get_password",
                        lambda service, name: None)

    assert naaulu.config.get_secret(KEY) == "from-the-file"


def test_no_secret_anywhere_is_none(secrets, monkeypatch):
    monkeypatch.setattr(naaulu.config.keyring, "get_password",
                        lambda service, name: None)

    assert naaulu.config.get_secret("NOT_A_SECRET_AT_ALL") is None


# ─── window source per --adm detail ─────────────────────────────────────────

def _args(**kw):
    base = dict(name=None, window=None, country=None, geofile=None,
                buffer=None, chunk=2, no_mainland=False, adm=1)
    base.update(kw)
    return argparse.Namespace(**base)


def test_adm1_country_window_is_natural_earth(monkeypatch):
    """--adm 1 clips with the very geometry it draws; the OSM path must
    not run at all."""
    def boom(*args, **kwargs):
        raise AssertionError("adm 1 windows must not go through OSM")
    monkeypatch.setattr(geography, "import_country", boom)

    area, _, geometry = naaulu.config.parse_area(
        _args(country="bel", adm=1))

    assert area == "bel"
    assert geometry.equals(geography.import_country_ne10m("BEL")), \
        "the clip geometry is the NE10m outline"


def test_other_details_keep_the_osm_window(monkeypatch):
    """--adm 2 and 3 use the OSM country outline — Natural Earth must not
    be consulted."""
    called = {}

    def fake_osm(iso_code, mainland_only=True, **kw):
        called["osm"] = iso_code
        return shapely.geometry.box(2, 50, 6, 52)

    def boom_ne(*args, **kwargs):
        raise AssertionError("adm 2/3 windows must not use Natural Earth")
    monkeypatch.setattr(geography, "import_country", fake_osm)
    monkeypatch.setattr(geography, "import_country_ne10m", boom_ne)

    for adm in (2, 3):
        called.clear()
        _, _, geometry = naaulu.config.parse_area(_args(country="bel", adm=adm))
        assert called == {"osm": "BEL"}
        assert geometry.bounds == (2, 50, 6, 52)


def test_clis_without_adm_take_the_natural_earth_window(monkeypatch):
    """estimate/combine carry no --adm, so they take the detail-1 default:
    the bundled Natural Earth outline, with OSM never consulted."""
    def boom_osm(*args, **kwargs):
        raise AssertionError("the default window must not use OSM")
    monkeypatch.setattr(geography, "import_country", boom_osm)

    args = argparse.Namespace(
        name=None, window=None, country="bel", geofile=None,
        buffer=None, chunk=2, no_mainland=False)
    area, _, geometry = naaulu.config.parse_area(args)

    assert area == "bel"
    assert geometry.equals(geography.import_country_ne10m("BEL"))


def test_buffer_wraps_the_swapped_window(monkeypatch):
    """--buffer applies after the source swap: the buffered NE window is
    what gets clipped and drawn at --adm 1."""
    monkeypatch.setattr(geography, "import_country",
                        lambda *a, **k: (_ for _ in ()).throw(
                            AssertionError("adm 1 must not use OSM")))

    _, _, geometry = naaulu.config.parse_area(
        _args(country="bel", adm=1, buffer="10km"))

    plain = geography.import_country_ne10m("BEL")
    assert geometry.bounds[0] < plain.bounds[0], \
        "the buffer must widen the NE window, not be lost in the swap"


# ─── directory layout: fetched bytes are cache, stored data is user data ────


def _dirs(tmp_path, monkeypatch):
    """A cache and a data root of their own, without touching $HOME."""
    monkeypatch.setattr(naaulu.config, "CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(naaulu.config, "DATA_DIR", str(tmp_path / "share"))
    return tmp_path / "cache", tmp_path / "share"


def test_fetched_bytes_are_cached_and_stored_data_is_archived(tmp_path, monkeypatch):
    """Downloads come from the cache dir; everything stored goes to the data dir."""
    cache, share = _dirs(tmp_path, monkeypatch)

    assert naaulu.config.get_download_dir() == str(cache / "download")
    assert naaulu.config.get_cache_dir("ghcnh") == str(cache / "ghcnh")
    # created on demand
    assert (cache / "ghcnh").is_dir()

    assert naaulu.config.get_data_dir() == str(share)
    assert naaulu.config.get_data_dir("precip") == str(share / "precip")
    assert naaulu.config.get_data_dir("figure") == str(share / "figure")
    assert naaulu.config.get_data_dir("verification") == str(share / "verification")
    # the derived datasets live in the data dir, not the cache
    assert naaulu.config.get_data_dir("radar") == str(share / "radar")
    assert naaulu.config.get_data_dir("gauge") == str(share / "gauge")


def test_the_env_vars_pick_the_roots(tmp_path, monkeypatch):
    """NAAULU_DATA/NAAULU_CACHE are read at import; the roots follow them."""
    monkeypatch.setenv("NAAULU_DATA", str(tmp_path / "env-products"))
    monkeypatch.setenv("NAAULU_CACHE", str(tmp_path / "env-cache"))

    assert naaulu.config._default_data_dir() == str(tmp_path / "env-products")
    assert naaulu.config._default_cache_dir() == str(tmp_path / "env-cache")

    cache, share = _dirs(tmp_path, monkeypatch)

    assert naaulu.config.get_data_dir() == str(share)
    assert naaulu.config.get_cache_dir() == str(cache)


def test_system_args_offer_no_removed_flags():
    parser = argparse.ArgumentParser()
    naaulu.config.add_system_args(parser)

    assert not hasattr(parser.parse_args([]), "flat")
    assert not hasattr(parser.parse_args([]), "clean")
    assert not hasattr(parser.parse_args([]), "no_archive")


def test_product_paths_stay_in_the_data_tree(tmp_path, monkeypatch):
    """Product paths resolve under the data root, never into the cwd."""
    import naaulu.precip
    import naaulu.visual

    _dirs(tmp_path, monkeypatch)

    metadata = {"time": "20261216145000", "tile": "E003_E004_N050_N051",
                "duration": "PT5M", "resolution": "1km", "product": "eider"}
    assert os.path.isabs(naaulu.precip.path(metadata))

    figure = naaulu.visual.path(
        datetime.datetime(2026, 12, 16, 14, 50), "bel",
        datetime.timedelta(minutes=10), 2000, "eider", "png")
    assert os.path.isabs(figure), figure
    assert figure.endswith(".bel.pt10m.2km.eider.png"), figure
