import csv
import datetime
import json
import logging
import os
import math
import re
import tempfile
import threading
import time
import time as _time   # _opera(time, ...) shadows the module: sleep via alias
import xml.etree.ElementTree
import zipfile

import numpy
import requests
import wradlib
import xradar
import xarray

import naaulu.config
import naaulu.geography
import naaulu.network
import naaulu.util

logger = logging.getLogger(__name__)


# ─── OPERA constants ─────────────────────────────────────────────────────────

# OPERA ORD object stores, tried in order. Listings return the first source
# that has keys; downloads try each source in turn.
S3_SOURCES = (
    ("https://s3.r1.cloud.eumetsat.int", "openradar-24h"),
    ("https://object-store.os-api.cci1.ecmwf.int", "openradar-24h-backup"),
    # history back to 2012; EUMETSAT's own archive refuses anonymous GET
    ("https://s3.waw3-1.cloudferro.com", "openradar-archive"),
)

# A source publishes a volume within minutes of the scan, so a listing whose
# newest object is older than this has stopped publishing rather than being
# between publications. Directory listings then keep asking the other sources
# instead of trusting it: on 2026-12-21 the primary store served keys that
# were hours old while the backup store had fresh ones, and without this
# check the stale-but-nonempty answer hid them, dropping every frame after
# 05:40 UTC.
SOURCE_FRESH_SECONDS = 15 * 60

_day_source = {}   # YYYY/MM/DD -> (endpoint, bucket) that served it


def _sources(path):
    """Sources for a YYYY/MM/DD/... path, best first."""
    sources = list(S3_SOURCES)
    known = _day_source.get("/".join(path.split("/")[:3]))
    if known in sources:
        sources.remove(known)
        sources.insert(0, known)
    return sources

ODIM_FALLBACK = {
    "0-20010-0-06356": ("nlhrw", "Netherlands"),
}

_opera_database = None
_opera_database_lock = threading.Lock()


# ─── OPERA helpers ───────────────────────────────────────────────────────────

def _list_source(endpoint, bucket, prefix):
    """(key, last_modified) pairs under prefix from one source; raises.

    last_modified is None when the listing carries no timestamp (some
    test doubles do not).
    """
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    pairs = []
    continuation_token = None
    while True:
        url = f"{endpoint}/{bucket}/?prefix={prefix}&list-type=2&max-keys=1000"
        if continuation_token:
            url += f"&continuation-token={continuation_token}"
        response = naaulu.network.runtime_session().get(url, timeout=30)
        response.raise_for_status()
        root = xml.etree.ElementTree.fromstring(response.text)
        for content in root.findall("s3:Contents", ns):
            key = content.find("s3:Key", ns).text
            modified = content.find("s3:LastModified", ns)
            pairs.append((key, modified.text if modified is not None else None))
        is_truncated = root.find("s3:IsTruncated", ns)
        if is_truncated is None or is_truncated.text != "true":
            break
        token_elem = root.find("s3:NextContinuationToken", ns)
        if token_elem is None:
            break
        continuation_token = token_elem.text
    return pairs


def _fresh(last_modified):
    """True when a listing's newest object is recent enough to answer alone.

    No timestamp means not fresh: trusting an untimestamped listing is what
    made the 2026-12-21 stale-store outage invisible.
    """
    if not last_modified:
        return False
    stamp = datetime.datetime.fromisoformat(last_modified.replace("Z", "+00:00"))
    return _time.time() - stamp.timestamp() <= SOURCE_FRESH_SECONDS


def _s3_list(prefix, *, merge=False):
    """Keys under prefix, from the first OPERA source that has any.

    A source that errors or comes back empty falls through to the next one;
    an all-sources failure raises. With merge=True every source is asked
    until one answers with a fresh listing, and the keys gathered along the
    way come back together: a directory listing must not be settled by a
    source that is stale rather than empty — it still lists its old keys,
    which would otherwise hide the fresher keys on the next source (the
    2026-12-21 primary-store outage did exactly that). Exact prefixes
    (`node@timestr`) keep the first-hit behaviour: a source cannot list keys
    it never received, so emptiness there already means "try the next one".
    """
    day = "/".join(prefix.split("/")[:3])
    last_error = None
    keys = []
    seen = set()
    first_nonempty = None
    freshest = None     # (endpoint, bucket, newest last_modified) so far
    for endpoint, bucket in _sources(prefix):
        try:
            pairs = _list_source(endpoint, bucket, prefix)
        except Exception as e:
            last_error = e
            continue
        if not pairs:
            continue
        newest = max((m for _, m in pairs if m), default=None)
        if first_nonempty is None:
            first_nonempty = (endpoint, bucket)
        if freshest is None or (newest or "") > (freshest[2] or ""):
            freshest = (endpoint, bucket, newest)
        for key, _ in pairs:
            if key not in seen:
                seen.add(key)
                keys.append(key)
        if not merge:
            break                      # first source with keys wins
        if _fresh(newest):
            break                      # a current source: stop asking around
    if not keys:
        if last_error is not None:
            raise last_error
        return []
    # Remember the freshest source of the day so its volumes are fetched
    # there first; without a timestamp, the first source that answered.
    _day_source[day] = freshest[:2] if freshest and freshest[2] else first_nonempty
    return keys


def _s3_download(key):
    """Fetch key from the first OPERA source that serves it."""
    last_error = None
    for endpoint, bucket in _sources(key):
        try:
            return naaulu.network.download(f"{endpoint}/{bucket}/{key}")
        except Exception as e:
            last_error = e
    raise last_error


def _list_pvol_times(datedir, country, node):
    """Volume stamps listed under datedir for one country/node, sorted.

    Merged across sources: a directory listing answered by a stale source
    must not hide the stamps only a fresher source still has.
    """
    times = set()
    for subdir in ("PVOL", "SCAN"):
        prefix = f"{datedir}/{country}/{node}/{subdir}/"
        try:
            keys = _s3_list(prefix, merge=True)
        except Exception:
            continue
        for k in keys:
            fname = k.split("/")[-1]
            try:
                timestr = fname.split("@")[1]
                times.add(timestr)
            except IndexError:
                continue
    return sorted(times)


def get_opera_database():
    """Bundled OPERA radar database, keyed by WIGOS id, loaded once."""
    global _opera_database
    if _opera_database is not None:
        return _opera_database

    with _opera_database_lock:
        if _opera_database is not None:
            return _opera_database

        filename = naaulu.config.get_bundled_data_path("radars_opera.json")
        if os.path.exists(filename):
            with open(filename, "r", encoding="utf-8") as f:
                _opera_database = json.load(f)
        else:
            raise ValueError(f"file {os.path.basename(filename)} missing, check installation")

    return _opera_database


def extract_odim_georef(filehandle) -> dict:
    """CRS, bounds and resolution of the ODIM grid in an open file."""
    where = filehandle["dataset1/data1/where"]
    what = filehandle["dataset1/data1/what"]

    xsize = int(where.attrs["xsize"])
    ysize = int(where.attrs["ysize"])
    xscale = float(where.attrs["xscale"])
    yscale = float(where.attrs["yscale"])
    xstart = float(where.attrs["xstart"])
    ystart = float(where.attrs["ystart"])

    minx = int(xstart)
    maxx = int(xstart + xsize * xscale)
    maxy = int(ystart)
    miny = int(ystart - ysize * yscale)

    bounds = (minx, miny, maxx, maxy)
    resolution = (int(xscale), int(yscale))

    projdef = what.attrs.get("projdef", None)
    if projdef is not None:
        import pyproj
        crs = pyproj.CRS.from_proj4(projdef)
    else:
        raise ValueError("Missing 'projdef' attribute in ODIM file.")

    return crs, bounds, resolution


def _validate_hdf5(filepath):
    """True when filepath opens as HDF5."""
    try:
        import h5py
        with h5py.File(filepath, "r") as f:
            _ = f.keys()
        return True
    except Exception:
        return False


def _pvol_candidates(timestrs, start_str, end_str):
    """PVOL volumes whose stamp lies inside the window, oldest first.

    Only these can pass the downstream sweep filter, which keeps sweeps
    strictly inside [time - duration, time]. Off-grid nodes are fine.
    """
    return sorted(t for t in timestrs if start_str <= t <= end_str)


def _opera(time, duration, wsi):
    """OPERA volumes covering [time - duration, time] for one radar."""
    db = get_opera_database()
    if wsi not in db:
        parts = wsi.split("-")
        if len(parts) >= 4:
            local = parts[3]
            for org in ("20000", "20010", "21010"):
                alt = f"0-{org}-0-{local}"
                if alt in db:
                    wsi = alt
                    break
    entry = db.get(wsi)
    if entry is not None:
        node = entry.get("odimcode")
        country_name = entry["country"]
        country = naaulu.geography.country_code(country_name, alpha=2)
    elif wsi in ODIM_FALLBACK:
        node, country_name = ODIM_FALLBACK[wsi]
        country = naaulu.geography.country_code(country_name, alpha=2)
    else:
        raise ValueError(f"WIGOS ID {wsi} not found in OPERA database")

    time_start = time - duration
    start_str = time_start.strftime("%Y%m%dT%H%M")
    end_str = time.strftime("%Y%m%dT%H%M")

    volumes = []
    last_fetch_error = None
    datedir = time.strftime("%Y/%m/%d")
    timestrs = _list_pvol_times(datedir, country, node)

    for subdir in ("PVOL", "SCAN"):
        if subdir == "PVOL":
            matching = _pvol_candidates(timestrs, start_str, end_str)
        else:
            matching = [t for t in timestrs if start_str <= t < end_str]
        for timestr in matching:
            prefix = f"{datedir}/{country}/{node}/{subdir}/{node}@{timestr}"
            try:
                keys = _s3_list(prefix)
            except Exception as e:
                logger.warning(f"listing failed for {prefix}: {e}")
                continue
            if not keys:
                continue

            if subdir == "PVOL":
                # the param segment after the last "@" must carry DBZH;
                # a volume without reflectivity breaks estimation later
                dbzh_key = next(
                    (k for k in keys if "DBZH" in k.split("@")[-1]), None
                )
                if dbzh_key is None:
                    continue

                # the in-window file is the only one the sweep filter
                # accepts, so retry a transient download failure
                for attempt in range(1, 4):
                    try:
                        filepath = _s3_download(dbzh_key)
                        if not _validate_hdf5(filepath):
                            logger.warning(f"corrupted radar file, removing cache: {filepath}")
                            os.remove(filepath)
                            raise ValueError("corrupted radar file")
                        volume = xradar.open_datatree(filepath, engine="odim")
                        volumes.append(volume)
                        break
                    except Exception as e:
                        last_fetch_error = e
                        logger.warning(
                            f"failed to download/open {dbzh_key} "
                            f"(attempt {attempt}/3): {e}"
                        )
                        if attempt < 3:
                            _time.sleep(2 * attempt)
                if volumes:
                    # one PVOL volume per window is enough
                    break
            else:
                elev_files = {}
                for k in keys:
                    fname = k.split("/")[-1]
                    parts = fname.split("@")
                    # param segment after the last "@" must carry DBZH;
                    # a TH-only elevation would poison the volume later
                    if len(parts) >= 3 and "DBZH" in parts[-1]:
                        elev_files[parts[2]] = k

                for elev, key in sorted(elev_files.items()):
                    try:
                        filepath = _s3_download(key)
                        if not _validate_hdf5(filepath):
                            logger.warning(f"corrupted radar file, removing cache: {filepath}")
                            os.remove(filepath)
                            continue
                        volume = xradar.open_datatree(filepath, engine='odim')
                        volumes.append(volume)
                    except Exception:
                        logger.debug(f"failed to download/open {key}", exc_info=True)

    if not volumes:
        hint = (
            f" (in-window file existed but fetch failed: {last_fetch_error})"
            if last_fetch_error else ""
        )
        raise RuntimeError(
            f"No OPERA radar data for WIGOS {wsi} between "
            f"{start_str} and {end_str}{hint}"
        )

    return volumes


# ─── Finland (opera for recent, FMI S3 for historical) ──────────────────────

def fin(time, duration, wsi):
    """Finnish volumes: OPERA for the last day, FMI S3 archive before."""
    now = datetime.datetime.now(tz=datetime.timezone.utc)
    if time.tzinfo is None:
        time = time.replace(tzinfo=datetime.timezone.utc)
    if (now - time).total_seconds() < 86400:
        return _opera(time, duration, wsi)

    db = get_opera_database()
    if wsi not in db:
        raise ValueError(f"WIGOS ID {wsi} not found")
    node = db[wsi].get("odimcode")
    t = time - duration
    t = t.replace(minute=(t.minute // 5) * 5, second=0, microsecond=0)
    timestamp = t.strftime("%Y%m%d%H%M")
    datedir = t.strftime("%Y/%m/%d")
    filename = f"{timestamp}_{node}_PVOL.h5"
    link = f"http://s3-eu-west-1.amazonaws.com/fmi-opendata-radar-volume-hdf5/{datedir}/{node}/{filename}"
    try:
        local_path = naaulu.network.download(link)
        volume = xradar.open_datatree(local_path)
    except Exception:
        raise RuntimeError(f"No radar file available for {node} at {timestamp}")
    return volume


# ─── Estonia (opera for recent, portal API for historical) ───────────────────

_EST_RADAR_NAME = {
    "0-21010-0-42": "SUR",
    "0-21010-0-41": "HAR",
}

_EST_BASE_URL = "https://avaandmed.keskkonnaportaal.ee/api/lists/active"


def est(time, duration, wsi):
    """Estonian volumes: OPERA for the last day, the environment portal before."""
    now = datetime.datetime.now(tz=datetime.timezone.utc)
    if time.tzinfo is None:
        time = time.replace(tzinfo=datetime.timezone.utc)
    if (now - time).total_seconds() < 86400:
        return _opera(time, duration, wsi)

    name = _EST_RADAR_NAME[wsi]
    t = time - duration
    timestamp = t.strftime("%Y%m%d%H%M")
    query = {
        "filter": {
            "and": {
                "children": [
                    {"isEqual": {"field": "RadarStation", "value": name}},
                    {"isEqual": {"field": "RadarDataType", "value": "VOL"}},
                    {"contains": {"field": "RMTitle", "value": timestamp}},
                ]
            }
        },
        "limit": 1,
    }

    response = naaulu.network.runtime_session().post(
        f"{_EST_BASE_URL}/items/query",
        json=query,
        headers={"Accept": "application/json"},
    )
    response.raise_for_status()
    data = response.json()

    if not data.get("documents"):
        raise RuntimeError(f"No radar file available for {name} at {timestamp}")

    doc = data["documents"][0]
    doc_id = doc["id"]
    filename = f"{name}.{timestamp}.VOL.h5"
    download_url = f"{_EST_BASE_URL}/items/{doc_id}/files/0"

    max_retries = 3
    for attempt in range(max_retries):
        filepath = naaulu.network.download(download_url, filename)
        if _validate_hdf5(filepath):
            volume = xradar.open_datatree(filepath)
            return volume
        logger.warning(f"EST radar file corrupted (attempt {attempt + 1}/{max_retries}): {filepath}")
        os.remove(filepath)

    raise RuntimeError(f"EST radar file {filename} is corrupted after {max_retries} attempts")


# ─── USA (NEXRAD S3) ────────────────────────────────────────────────────────

def _usa_clean_sweep(sweep):
    """Sweep reindexed onto a regular 360/720-ray grid; None otherwise."""
    nrays = len(sweep["azimuth"].values)
    if nrays not in [360, 720]:
        return None
    angle_res = 360.0 / nrays
    return xradar.util.reindex_angle(
        ds=sweep,
        start_angle=0.0,
        stop_angle=360.0,
        angle_res=angle_res,
        direction=1,
    )


def _nexrad(time, duration, code):
    """NEXRAD level-2 volumes covering [time - duration, time] for one ICAO."""
    # filenames carry naive UTC timestamps: normalize tz-aware input
    time = naaulu.util.naive_utc(time)
    time_start = time - duration
    time_end = time

    icao = code.upper()
    bucket = "unidata-nexrad-level2"
    files = []
    for shift in [-1, 0, 1]:
        day = time_start + datetime.timedelta(days=shift)
        date = day.strftime("%Y/%m/%d")
        prefix = f"{date}/{icao}/"
        try:
            keys = naaulu.network.list_s3_objects(bucket, prefix=prefix)
        except Exception as exc:
            logger.debug(f"cannot list {bucket}/{prefix}: {exc}")
            continue
        files.extend(
            key for key in keys
            if re.fullmatch(rf"{icao}.*_V0.", os.path.basename(key))
        )

    if not files:
        raise FileNotFoundError(f"No radar volumes found for {icao} near {date}")

    def extract_timestamp(key):
        """Naive UTC timestamp parsed from a NEXRAD filename."""
        fname = key.split("/")[-1]
        ts = fname[len(icao):len(icao)+15]
        return datetime.datetime.strptime(ts, "%Y%m%d_%H%M%S")

    keys = []
    for f in files:
        ts = extract_timestamp(f)
        if ts < time_start:
            keys = [f]
        if time_start <= ts <= time_end:
            keys.append(f)
        if ts > time_end:
            break

    dtrees = []
    for key in keys:
        # S3 keys are bucket-less: prepend the bucket
        local_path = naaulu.network.download_s3_file(s3_url=f"{bucket}/{key}")
        try:
            dtree = xradar.open_datatree(local_path)
        except Exception as e:
            logger.warning(f"skipping unreadable radar volume {key}: {type(e).__name__}: {e}")
            continue
        for s in xradar.util.get_sweep_keys(dtree):
            sweep = _usa_clean_sweep(dtree[s].dataset)
            if sweep is None:
                del dtree[s]
                continue
            dtree[s].dataset = sweep
        dtrees.append(dtree)

    return dtrees


_bundled_mappings = {}


def _bundled_mapping(name):
    """The bundled wsi-to-provider mapping file `name`, or {} when absent."""
    mapping = _bundled_mappings.get(name)
    if mapping is None:
        filename = naaulu.config.get_bundled_data_path(name)
        if os.path.exists(filename):
            with open(filename, "r", encoding="utf-8") as f:
                mapping = json.load(f)
        else:
            mapping = {}
        _bundled_mappings[name] = mapping
    return mapping


def usa(time, duration, wsi):
    """US volumes from the NEXRAD archive for a WIGOS id or ICAO code."""
    mapping = _bundled_mapping("radars_usa.json")
    if wsi in mapping:
        icao = mapping[wsi][0]
    elif isinstance(wsi, str) and len(wsi) == 4:
        icao = wsi
    else:
        raise ValueError(f"No ICAO code found for WSI {wsi!r}")
    return _nexrad(time=time, duration=duration, code=icao)


# ─── Australia (AURA / NCI THREDDS) ─────────────────────────────────────────

_AUS_BASE = "https://dapds00.nci.org.au/thredds/fileServer/rq0"
_AUS_SITE_LIST = f"{_AUS_BASE}/radar_site_list.csv"
# tolerance, in degrees, for matching radars by coordinates alone
_AUS_TOLERANCE = 0.1
# how far before the window a fallback volume may still be used
_AUS_MAX_LAG = datetime.timedelta(minutes=15)

_aus_sites = None
_aus_members_cache = {}
_aus_warned = set()
_aus_lock = threading.Lock()
# bound on the in-process listing cache
_AUS_MEMBER_CACHE_MAX = 256


def _aus_warn_once(key, message):
    """Log message at WARNING on first sight, at DEBUG afterwards."""
    with _aus_lock:
        first = key not in _aus_warned
        _aus_warned.add(key)
    logger.log(logging.WARNING if first else logging.DEBUG, message)


# ─── NCI daily zip archive ─────────────────────────────────────────────────

_MEMBER_RE = re.compile(r"_(\d{8})_(\d{6})\.pvol\.h5$")


def _aus_parse_members(url):
    """Sorted [(name, naive datetime)] for the daily volume zip at url.

    Timestamps are UTC.
    """
    with naaulu.network.open_remote(url) as source:
        with zipfile.ZipFile(source) as archive:
            names = archive.namelist()

    members = []
    for name in names:
        match = _MEMBER_RE.search(name)
        if match is None:
            continue
        stamp = datetime.datetime.strptime(
            match.group(1) + match.group(2), "%Y%m%d%H%M%S"
        )
        members.append((name, stamp))

    members.sort(key=lambda member: member[1])
    return members


_AUS_ARCHIVE_RE = re.compile(r"/rq0/(\d+)/(\d{4})/vol/\1_(\d{8})\.pvol\.zip$")


def _aus_listing_path(url):
    """On-disk listing cache for a daily zip, or None when not cacheable."""
    match = _AUS_ARCHIVE_RE.search(url)
    if match is None:
        return None
    site, year, day = match.group(1), match.group(2), match.group(3)
    return os.path.join(
        naaulu.config.get_cache_dir("main", "aus"), f"aus_{site}_{year}_{day}.json"
    )


def _aus_read_listing(url):
    """Members from the on-disk listing cache, if it still matches the archive."""
    path = _aus_listing_path(url)
    if path is None or not os.path.exists(path):
        return None

    try:
        with open(path, encoding="utf-8") as handle:
            stored = json.load(handle)
        # revalidate by size
        if stored.get("url") != url:
            logger.debug(f"listing cache {path} is for another archive, ignoring")
            return None
        if stored.get("size") != naaulu.network.content_length(url):
            logger.debug(f"stale listing cache {path}, relisting {url}")
            return None
        members = [
            (name, datetime.datetime.fromisoformat(stamp))
            for name, stamp in stored["members"]
        ]
    except FileNotFoundError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.debug(f"ignoring listing cache {path}: {exc}")
        return None

    return members


def _aus_write_listing(url, members):
    """Write the member listing of the daily zip at url to the disk cache."""
    path = _aus_listing_path(url)
    if path is None:
        return
    try:
        size = naaulu.network.content_length(url)
    except (FileNotFoundError, RuntimeError, requests.RequestException):
        return

    dirname = os.path.dirname(path)
    os.makedirs(dirname, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=dirname, suffix=".part")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(
                {
                    "url": url,
                    "size": size,
                    "members": [
                        [name, stamp.isoformat()] for name, stamp in members
                    ],
                },
                stream,
            )
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def _aus_list_members(url):
    """Members of the daily zip at url, listed once and then cached."""
    with _aus_lock:
        cached = _aus_members_cache.get(url)
    if cached is not None:
        return cached

    members = _aus_read_listing(url)
    if members is None:
        members = _aus_parse_members(url)
        _aus_write_listing(url, members)

    with _aus_lock:
        while len(_aus_members_cache) >= _AUS_MEMBER_CACHE_MAX:
            _aus_members_cache.pop(next(iter(_aus_members_cache)))
        _aus_members_cache[url] = members
    return members


def _aus_extract(url, name, destination):
    """Extract a single volume from the daily zip into destination (atomic)."""
    if os.path.exists(destination):
        return destination

    with naaulu.network.open_remote(url) as source:
        with zipfile.ZipFile(source) as archive:
            data = archive.read(name)

    dirname = os.path.dirname(destination)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=dirname, suffix=".part")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)

        if not _validate_hdf5(temporary):
            raise ValueError(f"corrupted radar volume {name} in {url}")

        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)

    logger.debug(f"extracted {name} from {url} ({len(data)} bytes)")
    return destination


def _aus_zip_url(site, day):
    """Daily pvol zip archive URL for one site and day."""
    return f"{_AUS_BASE}/{site}/{day.year}/vol/{site}_{day:%Y%m%d}.pvol.zip"


def _aus_select(members, time_start, time_end, max_lag=_AUS_MAX_LAG):
    """Volume stamps in [time_start, time_end) (end exclusive), plus the closest before it."""
    inside = [stamp for _, stamp in members if time_start <= stamp < time_end]
    before = [
        stamp for _, stamp in members
        if time_start - max_lag <= stamp < time_start
    ]
    selected = set(inside)
    if before:
        selected.add(max(before))
    return sorted(selected)


def _aus_clamp(volume, time_start, time_end):
    """Clamp sweep ray times to the window bounds; rays are clipped, not dropped."""
    start = numpy.datetime64(naaulu.util.naive_utc(time_start), "ns")
    end = numpy.datetime64(naaulu.util.naive_utc(time_end), "ns")

    for key in xradar.util.get_sweep_keys(volume):
        dataset = volume[key].dataset
        if "time" not in dataset.coords:
            continue
        times = dataset["time"].values.astype("datetime64[ns]")
        clamped = numpy.clip(times, start, end)
        if numpy.array_equal(times, clamped):
            continue
        dataset = dataset.assign_coords(
            time=xarray.Variable(dataset["time"].dims, clamped)
        )
        volume[key].dataset = dataset
        logger.debug(
            f"{key}: clamped {int((times != clamped).sum())} ray times into the window"
        )

    return volume


def _aus_wigos_key(wigos):
    """WIGOS id without its organisation segment."""
    parts = str(wigos).split("-")
    if len(parts) != 4:
        return None
    return "-".join((parts[0], parts[2], parts[3]))


def _aus_parse_date(value):
    """Parse the site list's d/m/yyyy dates; '-' or empty means unbounded."""
    text = (value or "").strip()
    if not text or text == "-":
        return None
    try:
        return datetime.datetime.strptime(text, "%d/%m/%Y").date()
    except ValueError:
        return None


def _aus_site_list():
    """Rows of the NCI site list: id, coordinates, WIGOS, validity, location."""
    global _aus_sites
    if _aus_sites is not None:
        return _aus_sites

    path = naaulu.network.download(_AUS_SITE_LIST, "radar_site_list.csv")
    sites = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                lat = float(row["site_lat"])
                lon = float(row["site_lon"])
            except (KeyError, TypeError, ValueError):
                continue
            sites.append(
                {
                    "id": row["id"],
                    "lat": lat,
                    "lon": lon,
                    "wigos": _aus_wigos_key(row.get("WIGOS")),
                    "start": _aus_parse_date(row.get("postchange_start")),
                    "end": _aus_parse_date(row.get("prechange_end")),
                    "location": (
                        (row.get("location") or row.get("short_name") or "").strip()
                    ),
                }
            )

    if not sites:
        raise ValueError(f"no sites parsed from {path}")

    _aus_sites = sites
    return sites


def _degree_distance(lat, lon, other_lat, other_lon):
    """Approximate distance in degrees between two points."""
    return math.hypot(
        other_lat - lat, (other_lon - lon) * math.cos(math.radians(lat))
    )


def _aus_distance(lat, lon, row):
    """Approximate distance in degrees between a point and a site row."""
    return _degree_distance(lat, lon, row["lat"], row["lon"])


def _aus_nearest_site(lat, lon, sites=None):
    """(site_id, distance in degrees) of the closest NCI site, or None."""
    if sites is None:
        sites = _aus_site_list()

    best = None
    for row in sites:
        distance = _aus_distance(lat, lon, row)
        if best is None or distance < best[1]:
            best = (row["id"], distance)

    return best


def _aus_site_id(wsi):
    """NCI site id for a WIGOS id, or None when there is no plausible match."""
    mapping = _bundled_mapping("radars_aus.json")
    if wsi in mapping:
        return mapping[wsi]

    radar = get_database().get(wsi) or {}
    try:
        lat, lon = float(radar["lat"]), float(radar["lon"])
    except (KeyError, TypeError, ValueError):
        _aus_warn_once(
            ("unmapped", wsi), f"cannot map {wsi} to an NCI site: no coordinates known"
        )
        return None

    match = _aus_nearest_site(lat, lon)
    if match is None:
        _aus_warn_once(
            ("unmapped", wsi),
            f"cannot map {wsi} to an NCI site: no site list available",
        )
        return None

    site_id, distance = match
    if distance > _AUS_TOLERANCE:
        _aus_warn_once(
            ("unmapped", wsi),
            f"no NCI archive site for {wsi} ({radar.get('name', '?')} at "
            f"{lat:.4f}, {lon:.4f}): nearest is {site_id} "
            f"{distance:.3f} degrees away, skipping",
        )
        return None

    logger.info(f"mapped {wsi} to NCI site {site_id} by coordinates ({distance:.4f} degrees)")
    return site_id


def _aus_use_clean_reflectivity(volume):
    """Expose DBZH_CLEAN as DBZH in every sweep; keep raw DBZH when absent."""
    renamed = 0
    for key in xradar.util.get_sweep_keys(volume):
        # .dataset is a read-only view; a shallow copy shares the arrays
        dataset = volume[key].dataset.copy(deep=False)
        if "DBZH_CLEAN" not in dataset:
            continue
        dataset["DBZH"] = dataset["DBZH_CLEAN"].rename("DBZH")
        volume[key].dataset = dataset.drop_vars("DBZH_CLEAN")
        renamed += 1

    if renamed:
        logger.debug(f"using DBZH_CLEAN as DBZH in {renamed} sweeps")
    else:
        logger.debug("volume has no DBZH_CLEAN, keeping raw DBZH")

    return volume


def _aus_check_site(volume, wsi, max_distance=0.5):
    """True when the volume was recorded near wsi's radar."""
    radar = get_database().get(wsi) or {}
    try:
        lat, lon = float(radar["lat"]), float(radar["lon"])
    except (KeyError, TypeError, ValueError):
        return True

    try:
        site_lat = float(volume.dataset["latitude"].values)
        site_lon = float(volume.dataset["longitude"].values)
    except (KeyError, IndexError, TypeError, ValueError):
        return True

    distance = _degree_distance(lat, lon, site_lat, site_lon)
    if distance > max_distance:
        _aus_warn_once(
            ("site", wsi),
            f"{wsi}: volume was recorded at {site_lat:.4f}, {site_lon:.4f}, "
            f"{distance:.3f} degrees from the expected radar, skipping",
        )
        return False

    return True


def _aus_valid_on(row, day):
    """Whether a site row covers the given date."""
    if row["start"] is not None and day < row["start"]:
        return False
    if row["end"] is not None and day > row["end"]:
        return False
    return True


def _aus_era_conflict(site, wsi, day):
    """Reason not to fetch this archive site for this date, or None."""
    rows = [row for row in _aus_site_list() if row["id"] == site]
    active = [row for row in rows if _aus_valid_on(row, day)]
    if not active:
        # no site active there: let the archive answer
        return None

    radar = get_database().get(wsi) or {}
    try:
        lat, lon = float(radar["lat"]), float(radar["lon"])
    except (KeyError, TypeError, ValueError):
        return None

    if any(_aus_distance(lat, lon, row) <= _AUS_TOLERANCE for row in active):
        return None

    occupants = ", ".join(
        f"{row['location'] or row['id']} (since {row['start'] or 'unknown'})"
        for row in active
    )
    ended = [row["end"] for row in rows if row["end"] is not None and row not in active]
    detail = f"; {radar.get('name', wsi)} data there ended {max(ended)}" if ended else ""
    return (
        f"archive site {site} holds {occupants} on {day.isoformat()} "
        f"instead of {radar.get('name', wsi)}{detail}, skipping"
    )


def aus(time, duration, wsi):
    """Volumes from the NCI AURA archive covering [time - duration, time].

    ODIM datatrees with DBZH_CLEAN as DBZH and ray times clamped to the window.
    """
    time = naaulu.util.naive_utc(time)
    time_start = time - duration
    time_end = time

    site = _aus_site_id(wsi)
    if site is None:
        raise RuntimeError(f"no NCI archive site for WIGOS {wsi}")

    conflict = _aus_era_conflict(site, wsi, time_start.date())
    if conflict is not None:
        _aus_warn_once(("era", wsi), conflict)
        raise RuntimeError(conflict)

    days = {time_start.date(), time_end.date()}
    days.add((time_start - _AUS_MAX_LAG).date())

    members = []
    for day in sorted(days):
        url = _aus_zip_url(site, day)
        try:
            members.extend(_aus_list_members(url))
        except FileNotFoundError:
            logger.debug(f"no AURA volume archive for site {site} on {day}")
        except (
            zipfile.BadZipFile,
            RuntimeError,
            ValueError,
            requests.RequestException,
        ) as exc:
            logger.warning(f"cannot list {url}: {exc}")

    if not members:
        raise RuntimeError(
            f"No AURA radar data for {wsi} around {time:%Y%m%d%H%M%S}"
        )
    members.sort(key=lambda member: member[1])

    stamps = _aus_select(members, time_start, time_end)
    if not stamps:
        raise RuntimeError(
            f"No AURA radar volume for {wsi} between "
            f"{time_start:%Y%m%d%H%M%S} and {time_end:%Y%m%d%H%M%S}"
        )

    by_stamp = {stamp: name for name, stamp in members}
    volumes = []
    for stamp in stamps:
        name = by_stamp[stamp]
        url = _aus_zip_url(site, stamp.date())
        destination = os.path.join(naaulu.config.get_download_dir(), name)
        try:
            _aus_extract(url, name, destination)
        except (
            FileNotFoundError,
            zipfile.BadZipFile,
            RuntimeError,
            ValueError,
            requests.RequestException,
        ) as exc:
            logger.warning(f"cannot extract {name}: {exc}")
            continue
        try:
            volume = xradar.open_datatree(destination)
        except Exception as exc:
            logger.warning(f"cannot open {destination}: {exc}")
            continue
        _aus_use_clean_reflectivity(volume)
        if not _aus_check_site(volume, wsi):
            continue
        volumes.append(_aus_clamp(volume, time_start, time_end))

    if not volumes:
        raise RuntimeError(
            f"No usable AURA radar volume for {wsi} around {time:%Y%m%d%H%M%S}"
        )

    return volumes


# ─── WMO database ────────────────────────────────────────────────────────────

_database = None
_database_lock = threading.Lock()


def get_database():
    """Bundled WMO radar database, keyed by WIGOS id, loaded once."""
    global _database
    if _database is not None:
        return _database

    with _database_lock:
        if _database is not None:
            return _database

        filename = naaulu.config.get_bundled_data_path("radars.json")
        if os.path.exists(filename):
            with open(filename, "r", encoding="utf-8") as f:
                _database = json.load(f)
        else:
            raise ValueError(f"file {os.path.basename(filename)} missing, check installation")

    return _database


# ─── Build functions ──────────────────────────────────────────────────────────

# OPERA's archive of radars that left the network; carries `finishyear`,
# the year a radar stopped operating.
OPERA_ARCHIVE_DB_URL = (
    "https://www.eumetnet.eu/wp-content/themes/aeron-child/"
    "observations-programme/current-activities/opera/database/"
    "OPERA_Database/OPERA_RADARS_ARH_DB.json"
)

# Decommission dates no source carries: the DWD open-data announcement of
# January 2018 — "the deactivation of the radar Emden is planned for end of
# January" (Emden, WMO 10204, replaced by the Borkum backup radar 10103).
# Radars retired in OPERA (status 0) with no finish date in any source.
HARDCODED_ENDS = {
    "10204": "2018-01-31",
    "06260": "2021-01-01",   # De Bilt
    "06451": "2021-01-01",   # Zaventem
}


def apply_retirement_ends(radars, archive, notes=None, hardcoded=None, active=None):
    """Add `end` (ISO date) to radars.json entries from OPERA's archive.

    Matching tries the WMO number first, then the nearest archived site
    within 0.15 degrees (the archive sometimes files a site under a
    different WMO number than the WRD does). `finishyear` is
    year-granular -- the radar operated into that year -- so end is its
    last day. A site archived without a finish year falls back to the
    successor named in its WRD NOTES (dated by the successor's start
    year); `hardcoded` covers sites no source knows about. Radars still
    active in OPERA are never retired: live successors can share their
    predecessor's coordinates (Hannover, Flechtdorf) and a coordinate
    match would otherwise retire them.
    """
    notes = notes or {}
    hardcoded = hardcoded or {}
    active = active or {}

    active_wmis = {key.rsplit("-", 1)[-1] for key in active}
    by_wmo = {}
    archived = []                      # (wmo, finish year or None, position or None)
    for entry in archive:
        wmo = str(entry.get("wmocode") or "")
        if not wmo:
            continue
        try:
            year = int(entry["finishyear"])
        except (KeyError, TypeError, ValueError):
            year = None
        try:
            position = (float(entry["longitude"]), float(entry["latitude"]))
        except (KeyError, TypeError, ValueError):
            position = None
        archived.append((wmo, year, position))
        if year:
            by_wmo.setdefault(wmo, year)

    def successor_end(wsi):
        """The successor named in the WRD NOTES, dated by its start year."""
        codes = re.findall(r"\d{5}", notes.get(wsi) or "")
        for code in reversed(codes):
            for key, entry in active.items():
                if key.rsplit("-", 1)[-1] == code and entry.get("startyear"):
                    return f"{int(entry['startyear'])}-12-31"
        return None

    for wsi, radar in radars.items():
        wmi = wsi.rsplit("-", 1)[-1]
        if wmi in hardcoded:
            radar["end"] = hardcoded[wmi]
            continue
        if wmi in active_wmis:
            continue
        if wmi in by_wmo:
            radar["end"] = f"{by_wmo[wmi]}-12-31"
            continue
        lon, lat = radar.get("lon"), radar.get("lat")
        if lon is None or lat is None:
            continue
        nearby = [
            (year, position) for wmo, year, position in archived
            if position
            and abs(position[0] - lon) <= 0.15
            and abs(position[1] - lat) <= 0.15
        ]
        with_year = [year for year, _ in nearby if year]
        if with_year:
            radar["end"] = f"{with_year[0]}-12-31"
        elif nearby:
            end = successor_end(wsi)
            if end:
                radar["end"] = end


def build_radar_database(data_dir=None):
    """Build radars.json from WMO WRD."""
    if data_dir is None:
        data_dir = naaulu.config.get_cache_dir()
    os.makedirs(data_dir, exist_ok=True)

    logger.info("fetching WMO radar database from WRD")
    search_url = "https://wrd.mgm.gov.tr/Radar/Search"
    payload = {
        "draw": 1,
        "start": 0,
        "length": 10000,
        "INSTALL_YEAR_MIN": 1900,
        "INSTALL_YEAR_MAX": 2026,
    }
    # tokenless POSTs get 403
    resp = naaulu.network.runtime_session().get(search_url, params=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()

    radars = {}
    notes = {}
    for item in data.get("data", []):
        name = item.get("RADAR_NAME", "")
        wsi = item.get("WSI") or name.replace(" ", "_")
        if not wsi:
            continue
        notes[wsi] = item.get("NOTES") or ""
        start = item.get("INSTALL_DATE")
        if start:
            try:
                start = start[:10]
            except Exception:
                start = None
        try:
            lon = float(item.get("RADAR_LON")) if item.get("RADAR_LON") else None
            lat = float(item.get("RADAR_LAT")) if item.get("RADAR_LAT") else None
        except (TypeError, ValueError):
            lon = lat = None
        country = item.get("COUNTRY_NAME") or ""
        if country:
            try:
                country = naaulu.geography.country_code(country)
            except ValueError:
                stripped = re.sub(r"\s*\(.*\)\s*$", "", country)
                try:
                    country = naaulu.geography.country_code(stripped)
                except ValueError:
                    country = ""
        radars[wsi] = {"lon": lon, "lat": lat, "start": start, "country": country, "name": name}

    # retirement dates from OPERA's archive of retired radars
    archive_path = naaulu.network.download(OPERA_ARCHIVE_DB_URL)
    with open(archive_path, encoding="utf-8") as f:
        archive = json.load(f)
    try:
        active = get_opera_database()
    except ValueError:
        active = {}
    apply_retirement_ends(radars, archive, notes=notes,
                         hardcoded=HARDCODED_ENDS, active=active)
    retired = sum(1 for r in radars.values() if r.get("end"))
    logger.info(f"retirement ends set on {retired} radars")

    RADAR_COUNTRIES = {"EST", "BEL", "FIN", "DEU", "CZE", "FRA", "NLD", "AUT", "USA", "AUS"}
    filtered = {wsi: r for wsi, r in radars.items() if r["country"] in RADAR_COUNTRIES}

    raw_out = os.path.join(data_dir, "radars_wmo.json")
    with open(raw_out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    logger.info(f"wrote {raw_out}")

    out = os.path.join(data_dir, "radars.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(filtered, f, indent=2)
    logger.info(f"wrote {out} ({len(filtered)} entries)")
    return filtered


def build_opera_database(data_dir=None):
    """Fetch and build the OPERA radar database."""
    if data_dir is None:
        data_dir = naaulu.config.get_cache_dir()
    os.makedirs(data_dir, exist_ok=True)

    logger.info("fetching OPERA radar database")
    url = (
        "https://www.eumetnet.eu/wp-content/themes/aeron-child/"
        "observations-programme/current-activities/opera/database/"
        "OPERA_Database/OPERA_RADARS_DB.json"
    )
    downloaded_path = naaulu.network.download(url)
    with open(downloaded_path, "r", encoding="utf-8") as f:
        radars = json.load(f)
    db = {}
    for radar in radars:
        if radar.get("wigosid", "") != "":
            db[radar["wigosid"]] = radar

    out = os.path.join(data_dir, "radars_opera.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2)
    logger.info(f"wrote {out} ({len(db)} entries)")
    return db


def build_aus_database(data_dir=None):
    """Build radars_aus.json: WIGOS ID to NCI/AURA site id mapping."""
    if data_dir is None:
        data_dir = naaulu.config.get_cache_dir()
    os.makedirs(data_dir, exist_ok=True)

    sites = _aus_site_list()
    logger.info(f"parsed {len(sites)} NCI/AURA radar site rows")

    by_wigos = {}
    for row in sites:
        if row["wigos"]:
            by_wigos.setdefault(row["wigos"], []).append(row)

    radars_path = os.path.join(data_dir, "radars.json")
    with open(radars_path) as f:
        wmo = json.load(f)
    australian = {k: v for k, v in wmo.items() if v.get("country") == "AUS"}

    mapping = {}
    for wigos_id, meta in australian.items():
        try:
            lat, lon = float(meta["lat"]), float(meta["lon"])
        except (KeyError, TypeError, ValueError):
            continue

        site_id = None
        candidates = by_wigos.get(_aus_wigos_key(wigos_id), [])
        if len(candidates) == 1:
            site_id = candidates[0]["id"]
        elif len(candidates) > 1:
            # same WIGOS id for several archive ids: let coordinates decide
            best = min(candidates, key=lambda row: _aus_distance(lat, lon, row))
            if _aus_distance(lat, lon, best) <= _AUS_TOLERANCE:
                site_id = best["id"]

        if site_id is None:
            match = _aus_nearest_site(lat, lon, sites)
            if match is not None and match[1] <= _AUS_TOLERANCE:
                site_id = match[0]

        if site_id is None:
            nearest = _aus_nearest_site(lat, lon, sites)
            logger.info(
                f"{wigos_id} ({meta.get('name')}): no NCI site within "
                f"{_AUS_TOLERANCE} degrees (nearest {nearest}), leaving unmapped"
            )
            continue

        mapping[wigos_id] = site_id

    out = os.path.join(data_dir, "radars_aus.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2, sort_keys=True)
    logger.info(f"wrote {out} ({len(mapping)}/{len(australian)} mapped)")
    return mapping


def build_usa_database(data_dir=None):
    """Build radars_usa.json: WIGOS ID to NEXRAD ICAO code mapping."""
    if data_dir is None:
        data_dir = naaulu.config.get_cache_dir()
    os.makedirs(data_dir, exist_ok=True)

    logger.info("fetching NEXRAD station list")
    url = "https://www.ncei.noaa.gov/access/homr/file/nexrad-stations.txt"
    txt_path = naaulu.network.download(url, "nexrad-stations.txt")

    stations = {}
    with open(txt_path, encoding="utf-8") as f:
        for line in f:
            try:
                icao = line[9:13].strip()
                lat = float(line[106:115].strip())
                lon = float(line[116:126].strip())
                stations[icao] = {"lat": lat, "lon": lon}
            except Exception:
                continue

    logger.info(f"parsed {len(stations)} NEXRAD stations")

    radars_path = os.path.join(data_dir, "radars.json")
    with open(radars_path) as f:
        wmo = json.load(f)
    usa = {k: v for k, v in wmo.items() if v.get("country") == "USA"}

    mapping = {}
    tolerance = 0.01
    for wigos_id, meta in usa.items():
        try:
            lat_w = float(meta["lat"])
            lon_w = float(meta["lon"])
        except (KeyError, ValueError):
            continue
        for icao, site in stations.items():
            if abs(lat_w - site["lat"]) < tolerance and abs(lon_w - site["lon"]) < tolerance:
                mapping[wigos_id] = [icao, meta.get("name", "")]
                break

    out = os.path.join(data_dir, "radars_usa.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)
    logger.info(f"wrote {out} ({len(mapping)}/{len(usa)} mapped)")
    return mapping


def select(*, start, end, geom, distance, key=None):
    """Radars whose coverage meets geom and that are active in the window.

    Returns (selection, keys of the active subset).
    """
    radars = get_database()

    selection = []
    for wsi, radar in radars.items():
        location = (radar["lon"], radar["lat"])
        coverage = naaulu.geography.radar_coverage(
            location=location,
            distance=distance,
            )
        if not coverage.intersects(geom):
            continue
        selection.append(wsi)

    radars = {wsi: radars[wsi] for wsi in selection}
    radars = {
        k: v
        for k, v in radars.items()
        if v["start"] is None or datetime.date.fromisoformat(v["start"]) <= end.date()
    }
    radars = {
        k: v
        for k, v in radars.items()
        if v.get("end") is None or datetime.date.fromisoformat(v["end"]) >= start.date()
    }

    return selection, radars.keys()


def select_batch(*, start, end, tiles, distance):
    """Radars per tile whose coverage meets the tile and active in the window.

    Returns {tile: (selection, keys of the active subset)}.
    """
    radars = get_database()

    coverages = {}
    for wsi, info in radars.items():
        location = (info["lon"], info["lat"])
        coverages[wsi] = naaulu.geography.radar_coverage(
            location=location,
            distance=distance,
        )

    from shapely.strtree import STRtree
    coverage_list = list(coverages.values())
    wsi_list = list(coverages.keys())
    tree = STRtree(coverage_list)

    results = {}
    for tile in tiles:
        # intersects, not the default bbox query
        indices = tree.query(tile, predicate="intersects")
        selection = [wsi_list[i] for i in indices]

        filtered = {
            wsi: radars[wsi] for wsi in selection
            if radars[wsi]["start"] is None or datetime.date.fromisoformat(radars[wsi]["start"]) <= end.date()
        }
        filtered = {
            wsi: v for wsi, v in filtered.items()
            if v.get("end") is None or datetime.date.fromisoformat(v["end"]) >= start.date()
        }

        results[tile] = (selection, filtered.keys())

    return results


def write_select_cache(*, distance, key, selection):
    """Store one tile's radar selection in the per-distance cache file."""
    cache_dir = naaulu.config.get_cache_dir("main")
    filename = f"radar_select_{distance}.json"
    filename = os.path.join(cache_dir, filename)
    selections = {}
    if os.path.exists(filename):
        try:
            with open(filename, "r", encoding="utf-8") as f:
                selections = json.load(f)
        except (json.JSONDecodeError, ValueError):
            os.remove(filename)
    selections[key] = selection
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(selections, f)


# ─── Dispatch ────────────────────────────────────────────────────────────────

_RADAR = {
    "EST": est,
    "BEL": _opera,
    "FIN": fin,
    "DEU": _opera,
    "CZE": _opera,
    "FRA": _opera,
    "NLD": _opera,
    "USA": usa,
    "AUS": aus,
}

# ─── Calibration ─────────────────────────────────────────────────────────────
# Flat DBZH offsets in dB, added to every fetched volume before estimation.
# Per-radar entries win over the country default; radars without an entry
# pass through unchanged.

RADAR_CALIBRATION_COUNTRY = {
    # Météo-France reflectivity carries an upstream gauge correction;
    # its flat bias is removed here
    "FRA": -2.0,
}

RADAR_CALIBRATION = {
    # Jabbeke runs about 1 dB low
    "0-20010-0-06410": 1.0,
}


def calibration_offset(wsi, country):
    """DBZH offset in dB for one radar (0.0 when it carries no correction)."""
    if wsi in RADAR_CALIBRATION:
        return RADAR_CALIBRATION[wsi]
    return RADAR_CALIBRATION_COUNTRY.get(country, 0.0)


def apply_calibration(volumes, wsi, country):
    """Add the radar's flat calibration offset to the DBZH of every sweep."""
    offset = calibration_offset(wsi, country)
    if offset == 0.0:
        return volumes
    if not isinstance(volumes, list):
        volumes = [volumes]

    for volume in volumes:
        for key in xradar.util.get_sweep_keys(volume):
            sweep = volume[key].dataset
            if sweep is None or "DBZH" not in sweep:
                continue
            # .dataset is a read-only view; a shallow copy shares the arrays
            sweep = sweep.copy(deep=False)
            sweep["DBZH"] = sweep["DBZH"] + offset
            volume[key].dataset = sweep

    return volumes


def get(time: datetime.datetime, duration: datetime.timedelta, wsi: str):
    """Volumes for wsi from its country's provider, calibration applied."""
    radars = get_database()
    if wsi not in radars:
        raise ValueError(f"No radar provider for WSI {wsi}")

    entry = radars[wsi]
    country = entry.get("country")
    if not country or country not in _RADAR:
        raise ValueError(f"No radar provider for country {country}")

    func = _RADAR[country]
    volumes = func(time=time, duration=duration, wsi=wsi)
    return apply_calibration(volumes, wsi, country)


# ─── Path / I/O ──────────────────────────────────────────────────────────────

def path(*,
    time,
    duration,
    country,
    wsi,
    min_angle=0,
    max_angle=90,
    ):
    """Data filename for one radar volume."""
    time_str = naaulu.util.format_time(time)
    wsi_str = wsi.replace("-","_")
    duration_str = naaulu.util.format_duration(duration)
    angle_str = f"{min_angle:.1f}_{max_angle:.1f}".replace(".", "")
    filename = ".".join(
        [
            time_str,
            duration_str,
            country.lower(),
            wsi_str,
            angle_str,
            "nc"
        ]
    )
    root = naaulu.config.get_data_dir("radar")
    filename = naaulu.util.get_path(root, filename)

    return filename


def _sanitize_attrs(node):
    """Store boolean attributes as 0/1 before writing."""
    for key, value in list(node.attrs.items()):
        if isinstance(value, (bool, numpy.bool_)):
            node.attrs[key] = int(value)
    for name in node.children:
        _sanitize_attrs(node[name])


def write(volume, filename):
    """Write a volume to filename as compressed NetCDF, atomically."""
    dirname = os.path.dirname(filename)
    if dirname:
        os.makedirs(os.path.dirname(filename), exist_ok=True)

    for sweep_name in volume.children:
        sweep = volume[sweep_name]
        if sweep.dataset is not None:
            for var in xradar.util.get_sweep_dataset_vars(sweep.dataset):
                sweep.dataset[var].encoding["zlib"] = True
                sweep.dataset[var].encoding["complevel"] = 4

    _sanitize_attrs(volume)
    # write beside the target and rename: a partial .nc is never a valid cache
    handle, tmp = tempfile.mkstemp(
        dir=dirname or ".", prefix=os.path.basename(filename), suffix=".tmp"
    )
    os.close(handle)
    try:
        volume.to_netcdf(tmp, engine="h5netcdf")
        os.replace(tmp, filename)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def nominalize(sweep):
    """Sweep reindexed onto its nominal azimuth grid.

    Measured ray angles jitter around the grid (DWD, KNMI), which makes
    resample_coord drop the last ray; snapping the phase to the nearest half
    step restores exactly 360 rays, DBZH mapped to the nearest ray unchanged.
    Nominal-by-default ODIM reading is proposed in openradar/xradar#383.
    """
    step = 360.0 / sweep.azimuth.size
    lo = float(sweep.azimuth.values.min())
    phase = round(lo / (step / 2)) * (step / 2)
    return xradar.util.reindex_angle(
        ds=sweep,
        start_angle=phase - step / 2,
        stop_angle=phase + 360.0 - step / 2,
        angle_res=step,
        direction=1,
    )


def complete_circle(sweep):
    """True when the azimuth grid is uniform and covers all 360 degrees."""
    azimuth = numpy.asarray(sweep["azimuth"].values, dtype=float)
    step = azimuth[1] - azimuth[0]
    uniform = numpy.allclose(numpy.diff(azimuth), step, atol=1e-3)
    return uniform and abs(azimuth.size * step - 360.0) <= 0.5 * step


def get_volume(*, time, duration, wsi, min_angle, max_angle):
    """Combined volume for wsi with unusable sweeps dropped and azimuths nominal."""
    sweeps = get(time=time, duration=duration, wsi=wsi)
    if not isinstance(sweeps, list):
        sweeps = [sweeps]

    valid = []
    for vol in sweeps:
        # drop only the unusable sweep, not the whole volume
        for name in list(xradar.util.get_sweep_keys(vol)):
            ds = vol[name].dataset
            if ds is None or "azimuth" not in ds.sizes:
                continue
            az_count = ds.sizes["azimuth"]
            if az_count not in (360, 720):
                logger.warning(f"{wsi} {name}: azimuth count is {az_count}, expected 360 or 720, discarding sweep")
                del vol[name]
            else:
                vol[name].dataset = nominalize(ds)
        if xradar.util.get_sweep_keys(vol):
            valid.append(vol)
        else:
            logger.warning(f"{wsi}: no usable sweep left in volume")

    if not valid:
        raise RuntimeError(f"No valid sweeps for {wsi}")

    return xradar.util.create_volume(
        sweeps=valid,
        time_coverage_start=naaulu.util.naive_utc(time - duration),
        time_coverage_end=naaulu.util.naive_utc(time),
        min_angle=min_angle,
        max_angle=max_angle,
    )


def combine_volume(
    time,
    duration,
    wsi,
    azimuth_scale,
    range_scale,
    max_range,
    min_angle,
    max_angle,
    variables,
    precision,
    *,
    update=True,
    ):
    """Volume for wsi cut, rescaled, recoded and cached; update reads the cache first."""

    if update:
        try:
            volume = combine_volume(
                time,
                duration,
                wsi,
                azimuth_scale,
                range_scale,
                max_range,
                min_angle,
                max_angle,
                variables,
                precision,
                update=False,
            )
            return volume
        except FileNotFoundError:
            pass

    radars = get_database()
    radar = radars[wsi]
    country = radar.get("country")

    filename = path(
        time=time,
        country=country,
        wsi=wsi,
        duration=duration,
        min_angle=min_angle,
        max_angle=max_angle,
        )

    if not update:
        try:
            volume = xarray.open_datatree(filename, engine="h5netcdf")
            volume = volume.load()
            volume.close()
            volume = xradar.util.create_volume(
                sweeps=[volume],
                min_angle=min_angle,
                max_angle=max_angle,
            )
        except FileNotFoundError:
            raise
        except Exception as e:
            # broken leftover cache: treat as a miss so it gets rebuilt
            logger.warning(f"discarding unusable radar cache {filename}: {e}")
            os.remove(filename)
            raise FileNotFoundError(filename) from e
    else:
        volume = get_volume(
            time=time,
            duration=duration,
            wsi=wsi,
            min_angle=min_angle,
            max_angle=max_angle,
        )

    volume = xradar.util.apply_to_volume(
        volume,
        cut,
        max_range
        )
    sweeps = volume.dataset.sweep_group_name.values

    volume = select_sweeps(volume, sweeps)
    volume = xradar.util.create_volume([volume])

    volume = xradar.util.apply_to_volume(
        volume, xradar.util.select_sweep_dataset_vars, variables
    )

    volume = xradar.util.apply_to_volume(
        volume,
        xradar.util.resample_coord,
        azimuth_scale,
        range_scale
        )

    # never let an incomplete azimuth circle into the data directory
    bad = [
        key for key in xradar.util.get_sweep_keys(volume)
        if not complete_circle(volume[key].dataset)
    ]
    if bad:
        if update:
            raise RuntimeError(f"{wsi}: azimuth is not a complete circle after resampling: {', '.join(bad)}")
        os.remove(filename)
        raise FileNotFoundError(filename)

    volume = xradar.util.apply_to_volume(
        volume,
        recode_dbzh,
        precision)

    if update:
        logger.info(f"saving radar volume: {time} {country} {wsi}")
        write(volume, filename)

    volume = xradar.util.apply_to_volume(
        volume,
        retype,
        numpy.float32
        )

    sweep_keys = xradar.util.get_sweep_keys(volume)
    for key in sweep_keys:
        dbzh = volume[key].dataset["DBZH"].values
        total = dbzh.size
        nan_count = numpy.isnan(dbzh).sum()
        below_noise = (dbzh < 5).sum()
        logger.debug(f"volume {time} {country} {wsi} {key}: DBZH NaN={nan_count}/{total} ({100*nan_count/total:.1f}%), below5dBZ={below_noise}/{total} ({100*below_noise/total:.1f}%)")

    return volume


# ─── Sweep utilities ─────────────────────────────────────────────────────────

def retype(sweep, type):
    """Cast every sweep variable to type."""
    for var in xradar.util.get_sweep_dataset_vars(sweep):
        sweep[var] = sweep[var].astype(type)

    return sweep


def cut(sweep, max_range):
    """Cut the sweep range to max_range, padding with NaN when it falls short."""
    if sweep.range.values[-1] >= max_range:
        sweep = sweep.sel(range=slice(0, max_range))
    else:
        dr = float(sweep.range.values[1] - sweep.range.values[0])
        n = int(max_range / dr)
        m = sweep.range.size
        if n > m:
            new_range = numpy.arange(0, n * dr, dr)
            vars = {}
            for var in xradar.util.get_sweep_dataset_vars(sweep):
                old = sweep[var].values
                new = numpy.full((sweep.azimuth.size, n), numpy.nan, dtype=old.dtype)
                new[:, :m] = old
                vars[var] = xarray.DataArray(
                    new, dims=["azimuth", "range"],
                    coords={"azimuth": sweep.azimuth, "range": new_range},
                )
            ds = xarray.Dataset(vars, coords={"azimuth": sweep.azimuth, "range": new_range})
            for coord in sweep.coords:
                if coord not in ("azimuth", "range"):
                    ds[coord] = sweep[coord]
            for var in xradar.util.get_sweep_metadata_vars(sweep):
                if var not in ds:
                    ds[var] = sweep[var]
            sweep = ds

    return sweep


def recode_dbzh(sweep, precision):
    """Clip DBZH to [-32, 95.5], floor noise at -32 and set the packed encoding."""
    sweep["DBZH"] = sweep["DBZH"].clip(min=-32, max=95.5)
    sweep["DBZH"] = xarray.where(sweep["DBZH"] < 5, -32, sweep["DBZH"])

    enc = {}
    if precision == 8:
        enc["scale_factor"] = 0.5
        enc["add_offset"] = -32
        enc["_FillValue"] = 255
        enc["dtype"] = numpy.uint8

    if precision == 16:
        enc["scale_factor"] = 0.01
        enc["add_offset"] = -32
        enc["_FillValue"] = 65535
        enc["dtype"] = numpy.uint16

    sweep["DBZH"].encoding.update(enc)

    return sweep


def spatial_reference(sweep):
    """(elevation, rays, bins, gate size) identifying the sweep's geometry."""
    elangle = float(sweep["sweep_fixed_angle"].values)
    nrays = sweep.azimuth.size
    nbins = sweep.range.size
    rscale = sweep.range.values[1] - sweep.range.values[0]
    reference = (elangle, nrays, nbins, rscale)

    return reference


def timestamp(sweep, mode="min"):
    """First or last ray time of a sweep."""
    time = sweep.time.values
    if mode == "min":
        time = numpy.min(time)
    if mode == "max":
        time = numpy.max(time)

    return time


def select_sweeps(dt: xarray.DataTree, sweep_names: list[str]) -> xarray.DataTree:
    """Datatree holding only the named sweeps, each with sweep_fixed_angle set."""
    selected = {}
    for name in sweep_names:
        if name in dt:
            selected[name] = dt[name]
            selected[name].dataset = selected[name].dataset.assign_coords(
                sweep_fixed_angle=selected[name].dataset.sweep_fixed_angle
                )
    dt = xarray.DataTree(name=dt.name, dataset=dt.dataset, children=selected)
    return dt


def add_quality(volume, *, name, func, long_name, units="1", func_kwargs=None):
    """Add a quality variable computed by func to every sweep of the volume."""
    def _apply(sweep):
        """Set one quality variable on the sweep."""
        sweep[name] = func(sweep, **(func_kwargs or {}))
        sweep[name].attrs = {"long_name": long_name, "units": units}
        return sweep
    return xradar.util.apply_to_sweeps(volume, _apply)


def quality_filter_window_distance(sweep, fsize=1500, tr1=6.0):
    """Clutter quality in [0, 1] from wradlib's filter_window_distance."""
    result = sweep.wrl.classify.filter_window_distance(fsize=fsize, tr1=tr1).DBZH
    result = xarray.where(result <= 0.2, 0.0, result)
    result = xarray.where(result >= 0.4, 1.0, result)
    mid = (result > 0.2) & (result < 0.4)
    result = xarray.where(mid, (result - 0.2) / 0.2, result)
    return result


def quality_distance(sweep):
    """Range quality in [0, 1], falling linearly to 0 at 300 km."""
    return numpy.clip(1.0 - sweep.range / 300_000, 0, 1)


def quality_height(sweep, max_alt=3000.0):
    """Height quality in [0, 1]: 1 below 70 % of ``max_alt``, 0 at ``max_alt``.

    ``sweep.z`` and ``max_alt`` are both above sea level.
    """
    h = sweep.z / max_alt
    return numpy.clip((1.0 - h) / 0.3, 0, 1)


def _polar_window(dbzh, wsize, func):
    """wradlib's metric window filter on the (azimuth, range) dims.

    Slices are filtered one by one, as the core assumes a plain 2-D sweep.
    """
    rscale = float(dbzh["range"].values[1] - dbzh["range"].values[0])
    shape = dbzh.shape
    img = numpy.asarray(dbzh.values, dtype=float).reshape(-1, shape[-2], shape[-1])
    out = numpy.stack(
        [wradlib.util.filter_window_polar(s, wsize, func, rscale) for s in img]
    ).reshape(shape)
    return xarray.DataArray(out, coords=dbzh.coords, dims=dbzh.dims)


def _steiner_background(dbzh, bkg_radius):
    """Background reflectivity (mean of valid gates within ``bkg_radius``).

    ``dbzh`` is a (azimuth, range) sweep in dBZ with nodata as NaN.
    Returns the background in dBZ and the valid-data fraction per circle.
    """
    valid = dbzh.notnull().astype(float)
    linear = dbzh.wrl.trafo.idecibel().fillna(0.0)
    num = _polar_window(linear, bkg_radius, "uniform")
    den = _polar_window(valid, bkg_radius, "uniform")
    mean = num / den.where(den > 0)
    background = 10 * numpy.log10(mean.where(mean > 0))
    return background, den


def convective(dbzh, *, intense=40.0, bkg_radius=10_000.0,
               min_reflectivity=10.0, peakedness_min=35.0,
               expand=True, coverage=0.75):
    """Steiner et al. (1995) convective/stratiform classification of a polar sweep.

    ``dbzh`` is a (..., azimuth, range) sweep in dBZ, polar and regular in
    range; gates without data are never convective.
    """
    nodata = dbzh.isnull() | (dbzh <= -32.0)
    data = dbzh.where(~nodata)

    background, valid_fraction = _steiner_background(data, bkg_radius)
    covered = valid_fraction >= coverage

    conv = data >= intense

    # Steiner's peakedness threshold above the background
    difference = 10.0 - background**2 / 180.0
    conv = conv | (
        (data > peakedness_min)
        & (background > 0)
        & (background < 42)
        & (data - difference > background)
        & covered
    )

    if expand:
        # convective core radius by background bin
        steps = (
            (None, 25.0, 1000.0),
            (25.0, 30.0, 2000.0),
            (30.0, 35.0, 3000.0),
            (35.0, 40.0, 4000.0),
            (40.0, None, 5000.0),
        )
        cores = conv
        for lower, upper, radius in steps:
            in_step = background.notnull()
            if lower is not None:
                in_step = in_step & (background >= lower)
            if upper is not None:
                in_step = in_step & (background < upper)
            temp = (cores & in_step).astype(float)
            dilated = _polar_window(temp, radius, "maximum") > 0
            conv = conv | dilated

    result = (conv & ~nodata & (dbzh >= min_reflectivity)).fillna(False)
    result.name = "convective"
    result.attrs = {
        "long_name": "convective echo classification (Steiner et al. 1995)",
    }
    return result


def z2r(dbzh):
    """Reflectivity to rain rate: Marshall-Palmer, or convective where Steiner says so.

    ``dbzh`` is a (..., azimuth, range) sweep in dBZ, capped at 54 dBZ.
    """
    dbzh = dbzh.clip(max=54.0)
    z = dbzh.wrl.trafo.idecibel()
    zr_strat = z.wrl.zr.z_to_r(a=200.0, b=1.6)     # Marshall-Palmer
    zr_conv = z.wrl.zr.z_to_r(a=300.0, b=1.4)      # WSR-88D convective
    conv = convective(dbzh)
    return xarray.where(conv, zr_conv, zr_strat)


def echotop(volume, level=7):
    """Height of the highest gate holding at least ``level`` dBZ.

    Reported above sea level, the datum ``sweep.z`` holds, so it compares
    directly against :func:`naaulu.radar.quality_height`.
    """
    sweep_keys = list(volume.dataset.sweep_group_name.values)
    fixed_angles = volume.dataset.sweep_fixed_angle.values
    sorted_indices = numpy.argsort(fixed_angles)
    sorted_keys = [sweep_keys[i] for i in sorted_indices]

    if not sorted_keys:
        return None

    ref = volume[sorted_keys[0]].dataset.copy()
    et = numpy.full(ref.DBZH.shape, numpy.nan)

    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(f"echotop: {len(sorted_keys)} sweeps, DBZH shape {ref.DBZH.shape}")

    for key in sorted_keys:
        sweep = volume[key].dataset
        dbzh = sweep.DBZH.values
        z = sweep.z.values
        nrng = min(ref.sizes["range"], sweep.sizes["range"])
        mask = (dbzh[:, :nrng] >= level) & ~numpy.isnan(dbzh[:, :nrng])
        et[:, :nrng] = numpy.where(
            mask, numpy.fmax(et[:, :nrng], z[:, :nrng]), et[:, :nrng],
        )
        if logger.isEnabledFor(logging.DEBUG):
            above = mask.sum()
            logger.debug(
                f"  sweep {key}: DBZH {dbzh.shape}, range {nrng}, "
                f"dbzh [{numpy.nanmin(dbzh):.1f}, {numpy.nanmax(dbzh):.1f}], "
                f"gates >= {level}dBZ: {above}/{mask.size}"
            )

    ref["echotop"] = (("azimuth", "range"), et)
    ref["echotop"].attrs = {
        "long_name": f"echo top height ({level} dBZ)",
        "units": "m",
        "vertical_datum": "sea level",
    }
    return ref


def _ensure_georeferenced(ds):
    """Sweep with x/y coordinates, georeferencing it when missing."""
    if "x" in ds.coords and "y" in ds.coords:
        return ds
    return ds.xradar.georeference()


def fill_gap_nearest_elevation(volume, *, base_key, quality="quality", threshold=0.2):
    """Rewrite gates of the lowest sweep from higher elevations on quality gain.

    Gates are interpolated at the same ground distance; ``quality`` must hold
    no NaN (missing gates at 0). Returns the rewritten sweep, or None when
    ``base_key`` is absent.
    """
    if base_key not in volume:
        return None

    sweep_keys = list(volume.dataset.sweep_group_name.values)
    fixed_angles = volume.dataset.sweep_fixed_angle.values
    base_idx = sweep_keys.index(base_key)
    base_angle = float(fixed_angles[base_idx])

    higher = [
        (float(fixed_angles[i]), sweep_keys[i])
        for i in range(len(sweep_keys))
        if float(fixed_angles[i]) >= base_angle and sweep_keys[i] != base_key
    ]
    higher.sort(key=lambda p: p[0])
    higher_keys = [k for _, k in higher]

    base = _ensure_georeferenced(volume[base_key].dataset.copy(deep=True))
    if quality not in base:
        raise ValueError(
            f"fill_gap_nearest_elevation: sweep {base_key} has no {quality!r} field"
        )
    base_ground = numpy.sqrt(
        numpy.asarray(base["x"].values) ** 2
        + numpy.asarray(base["y"].values) ** 2
    )
    base_gr = base_ground[0]
    base_az = numpy.asarray(base["azimuth"].values)
    n_az_base = base.sizes["azimuth"]

    dbzh = numpy.asarray(base["DBZH"].values, dtype=numpy.float64).copy()
    qual = numpy.asarray(base[quality].values, dtype=numpy.float64).copy()

    log = logger.isEnabledFor(logging.DEBUG)
    if log:
        nan_before = int(numpy.isnan(dbzh).sum())
        logger.debug(
            f"fill {base_key} @{base_angle:g}deg from {len(higher_keys)} higher sweeps "
            f"(threshold {threshold}): DBZH NaN {nan_before}, quality==0 {int((qual == 0).sum())}"
        )

    filled_total = 0
    for higher_key in higher_keys:
        src = _ensure_georeferenced(volume[higher_key].dataset)
        src_ground = numpy.sqrt(
            numpy.asarray(src["x"].values) ** 2
            + numpy.asarray(src["y"].values) ** 2
        )
        src_gr = src_ground[0]
        src_vals = numpy.asarray(src["DBZH"].values, dtype=numpy.float64)
        src_qual = numpy.asarray(src[quality].values, dtype=numpy.float64)

        if src_gr.size < 2 or not numpy.all(numpy.diff(src_gr) > 0):
            order = numpy.argsort(src_gr)
            src_gr = src_gr[order]
            src_vals = src_vals[:, order]
            src_qual = src_qual[:, order]

        idx = numpy.searchsorted(src_gr, base_gr)
        # idx == 0 clips w to 0: the gate takes the source's first gate
        valid_range = idx < src_gr.size
        idx_safe = numpy.clip(idx, 1, src_gr.size - 1)
        left = idx_safe - 1
        right = idx_safe
        gl = src_gr[left]
        gr = src_gr[right]
        denom = gr - gl
        w = numpy.clip(numpy.where(denom > 0, (base_gr - gl) / denom, 0.0), 0.0, 1.0)

        n_az_src = src.sizes["azimuth"]
        if n_az_src == n_az_base:
            az_map = numpy.arange(n_az_base)
        else:
            src_az = numpy.asarray(src["azimuth"].values)
            diff = numpy.abs(((base_az[:, None] - src_az[None, :] + 180) % 360) - 180)
            az_map = numpy.argmin(diff, axis=1)

        def interpolate(values):
            """Linear interpolation of values onto the base sweep's gates."""
            vals_left = values[az_map][:, left]
            vals_right = values[az_map][:, right]
            out = vals_left * (1.0 - w[None, :]) + vals_right * w[None, :]
            return numpy.where(valid_range[None, :], out, numpy.nan)

        interp = interpolate(src_vals)
        interp_qual = interpolate(src_qual)

        fill = (interp_qual - qual) > threshold
        fill &= ~numpy.isnan(interp)
        if not fill.any():
            if log:
                logger.debug(f"  {higher_key}: no gate gains {threshold} of quality, nothing filled")
            continue

        if log:
            from_nan = int((fill & numpy.isnan(dbzh)).sum())
            logger.debug(
                f"  {higher_key} @{float(fixed_angles[sweep_keys.index(higher_key)]):g}deg: "
                f"filled {int(fill.sum())} ({from_nan} from NaN, {int(fill.sum()) - from_nan} overwriting valid)"
            )
        filled_total += int(fill.sum())
        dbzh = numpy.where(fill, interp, dbzh)
        qual = numpy.where(fill, interp_qual, qual)

    base["DBZH"].values[:] = dbzh
    base[quality].values[:] = qual
    if log:
        logger.debug(
            f"  fill result {base_key}: filled {filled_total}, "
            f"DBZH NaN {nan_before} -> {int(numpy.isnan(dbzh).sum())}, "
            f"quality==0 {int((qual == 0).sum())}"
        )
    return base


def plot(sweep, variable="DBZH"):
    """Pcolormesh plot of one sweep variable."""
    sweep = sweep.xradar.georeference()
    sweep[variable].plot.pcolormesh(shading="auto")
