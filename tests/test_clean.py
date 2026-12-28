"""naaulu clean removes the selected directories and nothing else.

Both roots hold a payload in every known directory, plus a stray the clean
must leave alone.
"""

import logging
import sys

import pytest

import naaulu.config
from naaulu.cli import clean


CACHE_DIRS = ("main", "download", "ghcnh", "boundaries")
DATA_DIRS = ("precip", "figure", "verification", "radar", "gauge", "stray")


@pytest.fixture
def store(tmp_path, monkeypatch):
    """Both roots holding a payload in every known directory, plus a stray."""
    cache = tmp_path / "cache"
    share = tmp_path / "share"
    monkeypatch.setattr(naaulu.config, "CACHE_DIR", str(cache))
    monkeypatch.setattr(naaulu.config, "DATA_DIR", str(share))

    for root, names in ((cache, CACHE_DIRS), (share, DATA_DIRS)):
        for name in names:
            (root / name).mkdir(parents=True)
            (root / name / "payload").write_text("x")

    return cache, share


def run(monkeypatch, *argv):
    """Invoke the clean CLI with the given selectors."""
    monkeypatch.setattr(sys, "argv", ["clean", *argv])
    clean.main()


def test_a_target_takes_only_its_own_directory(store, monkeypatch):
    """--precip removes the product tree and leaves every sibling alone."""
    cache, share = store

    run(monkeypatch, "--precip")

    assert not (share / "precip").exists()
    assert (share / "figure" / "payload").exists()
    assert (share / "radar" / "payload").exists()
    assert (cache / "main" / "payload").exists()


def test_radar_and_gauge_are_cleaned_from_the_data_dir(store, monkeypatch):
    """The derived datasets live under the data root, not the cache."""
    cache, share = store

    run(monkeypatch, "--radar", "--gauge")

    assert not (share / "radar").exists()
    assert not (share / "gauge").exists()
    assert (share / "precip" / "payload").exists()
    assert (cache / "ghcnh" / "payload").exists()


def test_ghcnh_is_a_cache_target(store, monkeypatch):
    """GHCNh parquet is fetched data, so --ghcnh must reclaim it."""
    cache, share = store

    run(monkeypatch, "--ghcnh")

    assert not (cache / "ghcnh").exists()
    assert (cache / "download" / "payload").exists()
    assert (share / "precip" / "payload").exists()


def test_all_takes_every_target_but_not_a_stray(store, monkeypatch):
    """--all empties both roots of known directories; a stray survives."""
    cache, share = store

    run(monkeypatch, "--all")

    for name in DATA_DIRS:
        if name != "stray":
            assert not (share / name).exists(), name
    for name in CACHE_DIRS:
        assert not (cache / name).exists(), name

    assert (share / "stray" / "payload").exists()


def test_a_selector_is_required(store, monkeypatch):
    """Choosing nothing is a usage error, not a silent no-op."""
    with pytest.raises(SystemExit):
        run(monkeypatch)


def test_cleaning_a_missing_directory_is_reported_not_raised(
        tmp_path, caplog):
    """A target that was never created is logged, not raised."""
    missing = tmp_path / "never"

    with caplog.at_level(logging.INFO, logger="naaulu.cli.clean"):
        clean._clean(str(missing), "never directory")

    assert "does not exist" in caplog.text
    assert not missing.exists()
