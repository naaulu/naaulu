import appdirs
import keyring
import keyring.errors
import logging
import os
import pathlib
from importlib.resources import files

import numpy

import naaulu.geography
import naaulu.util

logger = logging.getLogger(__name__)

# Fetched bytes live in ~/.cache/naaulu, stored data in ~/.local/share/naaulu;
# both roots move with NAAULU_CACHE / NAAULU_DATA.
DATA_SUBDIRS = ("precip", "figure", "verification", "radar", "gauge")


def _default_data_dir():
    """Data root: NAAULU_DATA, else the XDG data directory."""
    return os.path.abspath(os.path.expanduser(
        os.environ.get("NAAULU_DATA") or appdirs.user_data_dir("naaulu")))


def _default_cache_dir():
    """Cache root: NAAULU_CACHE, else the XDG cache directory."""
    return os.path.abspath(os.path.expanduser(
        os.environ.get("NAAULU_CACHE") or appdirs.user_cache_dir("naaulu")))


DATA_DIR = _default_data_dir()
CACHE_DIR = _default_cache_dir()


def get_bundled_data_path(filename):
    """Get path to a bundled data file in naaulu/data/."""
    return files("naaulu").joinpath("data", filename)

SECRETS_FILE = pathlib.Path.home() / ".naaulu_secrets"
_secret_cache = {}


def _load_secrets():
    """Load secrets from file into the cache."""
    if not _secret_cache and SECRETS_FILE.exists():
        with open(SECRETS_FILE) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    _secret_cache[key.strip()] = value.strip()


def get_secret(key):
    """Secret from the environment, the keyring, or the secrets file, in that order."""
    value = os.environ.get(key)
    if value:
        return value

    try:
        value = keyring.get_password("naaulu", key)
    except keyring.errors.KeyringError:
        logger.debug(f"no usable keyring backend for {key}, trying the secrets file")
        value = None

    if value is not None:
        return value

    _load_secrets()
    return _secret_cache.get(key)


def set_secret(key, value):
    """Store a secret in the system keyring."""
    keyring.set_password("naaulu", key, value)


def get_data_dir(subdir=None):
    """Data directory under the data root for subdir, or the root itself."""
    if subdir:
        return os.path.join(DATA_DIR, subdir)

    return DATA_DIR


_NO_NETWORK = False


def set_no_network(*, value=True):
    """Enable or disable no-network mode."""
    global _NO_NETWORK
    _NO_NETWORK = value


def no_network():
    """True when only the local cache may be used; a cache miss raises OfflineError."""
    if _NO_NETWORK:
        return True
    return os.environ.get("NAAULU_NO_NETWORK", "").lower() not in ("", "0", "false", "no")


def get_cache_dir(*parts):
    """Cache directory under the cache root (e.g. get_cache_dir("ghcnh")
    for ~/.cache/naaulu/ghcnh), created if missing."""
    dir = os.path.join(CACHE_DIR, *parts)
    os.makedirs(dir, exist_ok=True)
    return dir


def get_download_dir(subdir=None):
    """Download cache for files fetched from HTTP/S3 (e.g. ~/.cache/naaulu/download)."""
    if subdir is None:
        return get_cache_dir("download")

    return get_cache_dir("download", subdir)


def add_time_args(parser):
    """Add --first, --last and --step (ISO 8601) to the parser."""
    parser.add_argument(
        "--first",
        help="first rainfall accumulation event in ISO 8601 format",
        type=str,
    )
    parser.add_argument(
        "--last",
        help="last rainfall accumulation event in ISO 8601 format",
        type=str,
    )
    parser.add_argument(
        "--step",
        help="time step between rainfall accumulation events in ISO 8601 format",
        type=str,
        default="PT5M"
    )


def add_spatial_args(parser):
    """Add the --window, --country, --geofile, --name and --chunk options."""
    parser.add_argument(
        "--window",
        help="geographic window in WGS84",
        type=float,
        nargs=4,
        metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"),
    )
    parser.add_argument(
        "--country",
        help="country name",
        type=str,
    )
    parser.add_argument(
        "--no-mainland",
        help="include all islands (default: mainland only)",
        action="store_true",
    )
    parser.add_argument(
        "--geofile",
        help="geojson file containing one feature)",
        type=str,
    )
    parser.add_argument(
        "--name",
        help="name of the area of interest",
        type=str,
    )
    parser.add_argument(
        "--chunk",
        help="size of geographic chunk in degrees",
        default=1,
        type=int,
    )
    parser.add_argument(
        "--buffer",
        help="buffer around the area of interest (e.g. 10km, 10E3)",
        type=str,
        default="0km",
    )


def add_product_args(parser):
    """Add --duration, --resolution and --product to the parser."""
    parser.add_argument(
        "--duration",
        help="rainfall accumulation duration [P10D, PT3H, PT5M, ...]",
        type=str,
        default="PT5M",
    )
    parser.add_argument(
        "--resolution",
        help="raster pixel resolution [1km, 500m, ...]",
        default="1km"
    )
    parser.add_argument(
        "--product",
        help="rainfall estimation product",
        default="dove"
    )


def add_network_args(parser):
    """Add the repeatable --network gauge network option."""
    parser.add_argument(
        "--network",
        help=(
            "gauge network key, repeatable "
            "[BEL, BEL_SPW, BEL_VMM, FIN, CZE, EST, EST_CLIM, NLD, "
            "LUX_ASTA, LUX_AGE] "
            "plus the IEM ASOS twins BEL_ASOS, CZE_ASOS, DEU_ASOS, EST_ASOS, "
            "FIN_ASOS, FRA_ASOS, LUX_ASOS, NLD_ASOS; the three "
            "Belgian keys and the two Luxembourgish ones are disjoint and can "
            "be combined. EST is the live Estonian feed, valid for the current "
            "window only; EST_CLIM is its validated climate series (hourly "
            "from 2004, 10-minute from 2011, published the next morning)"
        ),
        type=str,
        action="append",
        required=True,
    )


def add_system_args(parser):
    """Add --log, --jobs and --no-network to the parser."""
    parser.add_argument(
        "--log",
        help="log level [critical, error, warning, info, debug]",
        type=str,
        default="warning",
    )
    parser.add_argument(
        "--jobs",
        help="number of parallel workers",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--no-network",
        help="serve only from the local cache; a cache miss fails instead of fetching",
        action="store_true",
    )


def setup_logging(log):
    """Configure the root logger at the named level."""
    level = getattr(logging, log.upper(), logging.WARNING)
    logging.basicConfig(level=level)


def parse_times(args):
    """Event times from --first/--last spaced by --step; (times, step)."""
    if args.first is None:
        raise ValueError("provide --first and (optionally) --last event")
    first = naaulu.util.parse_time(args.first)

    if args.last is None:
        last = first
    else:
        last = naaulu.util.parse_time(args.last)

    step = naaulu.util.parse_duration(args.step)  # returns datetime.timedelta
    if args.step is None:
        raise ValueError("provide --step between event")

    times = naaulu.util.time_arange(
        start=first,
        end=last,
        step=step,
        )

    return times, step


def parse_area(args):
    """Area name, chunk size and geometry from the spatial options."""
    area = args.name
    geometry = None

    if args.window:
        window = [numpy.round(coord, 1) for coord in args.window]
        geometry = naaulu.geography.import_window(window)

    if args.country:
        area = args.country
        iso_code = naaulu.geography.country_code(area)
        # --adm 1 clips the window with the same Natural Earth geometry it draws
        if getattr(args, "adm", 1) == 1:
            geometry = naaulu.geography.import_country_ne10m(
                iso_code, mainland_only=not args.no_mainland)
        else:
            geometry = naaulu.geography.import_country(
                iso_code, mainland_only=not args.no_mainland)

    if args.geofile:
        geometry = naaulu.geography.import_geometry(args.geofile)

    if args.buffer is not None and geometry is not None:
        buffer_m = naaulu.util.parse_distance(args.buffer)
        geometry = naaulu.geography.buffer_geometry(geometry, distance=buffer_m)

    if geometry is None:
        raise ValueError("provide --country, --geofile or --window to define area")

    if area is None:
        raise ValueError("provide --name to reference your area")

    chunk = args.chunk

    return area, chunk, geometry


def parse_product(args):
    """(duration, resolution, product) from the product options."""
    product = args.product
    product = product.lower()

    duration = args.duration
    duration = naaulu.util.parse_duration(duration)

    resolution = args.resolution
    resolution = naaulu.util.parse_distance(resolution)

    return duration, resolution, product


