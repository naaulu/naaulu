import datetime
import json
import logging
import os
import sqlite3
import subprocess
import tempfile
import threading
import time
import xml.etree.ElementTree
import zoneinfo
from concurrent.futures import ThreadPoolExecutor, as_completed


import numpy
import xarray

import naaulu.config
import naaulu.errors
import naaulu.geography
import naaulu.network
import naaulu.util

logger = logging.getLogger(__name__)


# ─── Core gauge infrastructure ───────────────────────────────────────────────

MINUTE = datetime.timedelta(minutes=1)
HOUR = datetime.timedelta(hours=1)

# (window, step) per network: what one stamp covers, and its spacing.
NATIVE = {
    "bel": [(HOUR, HOUR), (10 * MINUTE, 10 * MINUTE)],
    "bel_spw": [(HOUR, HOUR), (5 * MINUTE, 5 * MINUTE)],
    "bel_vmm": [(HOUR, HOUR), (5 * MINUTE, 5 * MINUTE)],
    "fin": [(HOUR, HOUR), (10 * MINUTE, 10 * MINUTE)],
    "cze": [(10 * MINUTE, 10 * MINUTE)],
    "nld": [(HOUR, 10 * MINUTE)],    # an hour published every 10 minutes
    "est": [(HOUR, HOUR)],
    "est_clim": [(HOUR, HOUR), (10 * MINUTE, 10 * MINUTE)],  # hourly + 10-min
    "lux_asta": [(HOUR, HOUR)],
    "lux_age": [(HOUR, HOUR)],
    "ghcn": [(HOUR, HOUR)],
}
DEFAULT_NATIVE = [(HOUR, HOUR)]


def _native(country):
    """The native accumulation grids of one network."""
    return NATIVE.get(country.lower(), DEFAULT_NATIVE)


def _on_grid(time, step):
    """True when `time` falls on the stamp grid of `step`, in UTC."""
    epoch = datetime.datetime(1970, 1, 1)
    stamp = naaulu.util.naive_utc(time)

    return int((stamp - epoch).total_seconds()) % int(step.total_seconds()) == 0


def _tile(window, step):
    """The accumulation one composition part covers."""
    return max(window, step)


def _plan(time, duration, country):
    """(step, window) of the grid serving the request, or None off-grid."""
    for window, step in sorted(_native(country), reverse=True):
        if not _on_grid(time, step):
            continue
        if duration == window or duration % _tile(window, step) == datetime.timedelta(0):
            return step, window

    return None


def can_serve(duration):
    """True when some network can produce `duration` on its native grid."""
    grids = list(NATIVE.values()) + [DEFAULT_NATIVE]
    tiles = {_tile(window, step) for grid in grids for window, step in grid}

    return any(duration % tile == datetime.timedelta(0) for tile in tiles)


def path(time, duration, country):
    """Data filename for one gauge accumulation."""
    time_str = naaulu.util.format_time(time)
    duration_str = naaulu.util.format_duration(duration)
    filename = f"{time_str}.{duration_str}.{country.lower()}.nc"
    root = naaulu.config.get_data_dir("gauge")
    filename = naaulu.util.get_path(root, filename)

    return filename


def create_dataset(*, codes, coords, values):
    """Station dataset of precipitation (mm) from codes, (lon, lat) coords and values."""
    # The station index must be unique: the daily composition aligns
    # datasets on it and pandas refuses duplicate values (EMHI lists one
    # real code on three stations, for instance). Keep the first reading
    # of each code and say so.
    keep = []
    seen = set()
    dupes = set()
    for i, code in enumerate(codes):
        if code in seen:
            dupes.add(code)
            continue
        seen.add(code)
        keep.append(i)
    if dupes:
        logger.warning(f"dropped duplicate gauge station codes: {sorted(dupes)}")
        codes = [codes[i] for i in keep]
        values = [values[i] for i in keep]
        coords = coords[keep]

    longitudes = coords[:, 0]
    latitudes = coords[:, 1]

    dataset = xarray.Dataset(
        {
            "precipitation": xarray.DataArray(
                values,
                dims=["station"],
                coords={"station": codes},
                attrs={"units": "mm", "description": "Accumulated precipitation"}
            )
        },
        coords={
            "longitude": ("station", longitudes),
            "latitude": ("station", latitudes)
        }
    )

    return dataset


def get_dataset_coordinates(ds):
    """(N, 2) array of the dataset's station longitudes and latitudes."""
    longitudes = ds.longitude.values
    latitudes = ds.latitude.values
    coords = numpy.column_stack((longitudes, latitudes))

    return coords


def _get_network_single(func, time, duration):
    """One provider call at a native duration, as a station dataset."""
    values, codes, coords = _fetch_network(func, time, duration)

    return create_dataset(
        coords=coords,
        codes=codes,
        values=values,
        )


def _compose_window(time, duration, country, step, window):
    """`duration` ending at `time`, summed from the native parts; a station
    missing from a part drops out of the sum."""
    tile = _tile(window, step)
    parts = duration // tile
    logger.info(
        f"composing gauge duration {duration} for {country} from "
        f"{parts} {tile} accumulations ending {time}"
    )
    total = None
    attrs = {}
    for i in range(parts):
        part_time = time - i * tile
        if logger.isEnabledFor(logging.DEBUG):
            part_path = path(part_time, tile, country)
            logger.debug(
                f"gauge part {part_time}: {part_path} "
                f"exists={os.path.exists(part_path)}"
            )
        try:
            part = get_network(time=part_time, duration=tile, country=country)
        except Exception as exc:
            logger.warning(f"gauge part {part_time} failed for {country}: {exc}")
            raise
        attrs = part["precipitation"].attrs
        total = part if total is None else total + part

    # arithmetic strips the attributes
    total["precipitation"].attrs = attrs
    return total


def get_network(*, time, duration, country):
    """The `duration` accumulation ending at `time`: one provider call on the
    grid, the native parts' sum otherwise, else NoDataError."""
    filename = path(time, duration, country)
    if os.path.exists(filename):
        logger.info(f"Using cached gauge data at {time} for duration {duration} from {country}")
        ds = xarray.open_dataset(filename, engine="h5netcdf")
        return ds

    func = _GAUGE.get(country.lower())
    if func is None:
        raise ValueError(f"Gauge network {country} not available")

    plan = _plan(time, duration, country)
    if plan is None:
        grids = ", ".join(
            naaulu.util.format_duration(step, show=True)
            if window == step
            else (
                f"{naaulu.util.format_duration(window, show=True)} windows "
                f"every {naaulu.util.format_duration(step, show=True)}"
            )
            for window, step in _native(country)
        )
        raise naaulu.errors.NoDataError(
            f"{country} has no {naaulu.util.format_duration(duration, show=True)} "
            f"window ending {naaulu.util.format_time(time, show=True)}: "
            f"native grids {grids}"
        )

    step, window = plan
    if duration == window:
        ds = _get_network_single(func, time, duration)
    else:
        ds = _compose_window(time, duration, country, step, window)

    dirname = os.path.dirname(filename)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
        ds.to_netcdf(filename, engine="h5netcdf")

    return ds


def concat_datasets(*, datasets, times):
    """Datasets concatenated along a new time dimension holding times."""
    dataset = xarray.concat(
        datasets,
        xarray.DataArray(times, dims=["time"]),
        coords="minimal",
        compat="no_conflicts",
    )
    return dataset


# A provider's data lands a few minutes after the window it covers closes —
# KNMI at +3.7 min, SPW shortly after the hour — so an empty result is polled
# on a short interval until then. A historical window has no such moment left:
# waiting cannot conjure data that was never there, and the est() stale-gate
# must not be retried.
NO_DATA_POLL = 10                     # seconds between polls
NO_DATA_CUT = datetime.timedelta(minutes=4)

# Nothing flags an answer as partial: KNMI ships a window with 33 of its 36
# gauges and rewrites it 20 s later. The station count is the only signal, so
# it is measured against the largest roster this provider has produced —
# within the tolerance the answer is taken at once, below it the window is
# unfinished and polling goes on.
PARTIAL_TOLERANCE = 0.8
_roster = {}


def _no_data_deadline(when):
    """When polling for `when` stops: its data is expected by then. A window
    that has not closed yet is capped at the same wait."""
    if when.tzinfo is None:
        when = when.replace(tzinfo=datetime.timezone.utc)
    now = datetime.datetime.now(tz=datetime.timezone.utc)
    return min(when, now) + NO_DATA_CUT


def _cut_passed(when):
    """True once the window's data is no longer expected to arrive."""
    return datetime.datetime.now(tz=datetime.timezone.utc) >= _no_data_deadline(when)


def _is_partial(func, result):
    """(unfinished, kept, roster) of a provider answer; only a
    (values, codes, coords) tuple can come up short."""
    if not (isinstance(result, tuple) and len(result) == 3):
        return False, 0, 0
    kept = len(result[1])
    name = func.__name__
    roster = max(_roster.get(name, 0), kept)
    _roster[name] = roster
    return kept < PARTIAL_TOLERANCE * roster, kept, roster


def _fetch_network(func, when, duration, attempts=2):
    """One provider call.

    Transport failures keep their single retry. An empty or unfinished answer
    is polled every NO_DATA_POLL seconds until the window's data is expected
    to have landed; whatever is there is taken once that moment passes.
    """
    transport_tries = 0
    while True:
        try:
            result = func(when, duration)
        except naaulu.errors.NoDataError:
            if _cut_passed(when):
                raise
            logger.info(f"{when} {duration}: no data yet, waiting")
            time.sleep(NO_DATA_POLL)
            continue
        except ValueError:
            raise
        except Exception as exc:
            transport_tries += 1
            if transport_tries >= attempts:
                raise
            logger.info(f"{when} {duration}: {exc}, retrying once")
            time.sleep(1.0)
            continue

        unfinished, kept, roster = _is_partial(func, result)
        if not unfinished:
            return result
        if _cut_passed(when):
            _roster[func.__name__] = kept      # this is what it really delivers
            logger.warning(f"{when} {duration}: taking {kept} of {roster} stations")
            return result
        logger.info(f"{when} {duration}: only {kept} of {roster} stations, waiting")
        time.sleep(NO_DATA_POLL)


def collect(times, geometry, duration, countries):
    """Per-time gauge datasets over countries, cut to geometry.

    ValueError for unknown networks; NoDataError when a time has no data.
    """
    # ghcn and asos are helpers needing a country argument, not keys of their own
    helpers = ("ghcn", "asos")
    unknown = [name for name in countries if name.lower() not in _GAUGE]
    if unknown:
        raise ValueError(
            f"Unknown gauge network(s): {', '.join(unknown)}; available: "
            + ", ".join(sorted(key for key in _GAUGE if key not in helpers))
        )

    gauges = []
    for time in times:
        datasets = []
        for country in countries:
            try:
                dataset = get_network(
                    time=time,
                    duration=duration,
                    country=country,
                    )
                datasets.append(dataset)
            except naaulu.errors.NoDataError:
                logger.debug(f"no gauge data available: {time} {duration} {country}")
            except ValueError:
                logger.debug(f"{country}: duration {duration} not served at {time}")
            except Exception as exc:
                logger.warning(f"gauge network {country} failed at {time}: {exc}")

        if not datasets:
            raise naaulu.errors.NoDataError(
                f"No gauge data at {naaulu.util.format_time(time, show=True)} "
                f"for {', '.join(countries)}"
            )

        ds = xarray.concat(datasets, dim="station")
        ds = naaulu.geography.cut(ds, geometry)
        gauges.append(ds)

    gauges = concat_datasets(
        datasets=gauges,
        times=times
    )

    return gauges


# ─── GHCN (hourly, global) ──────────────────────────────────────────────────

_ghcnh_monthly_cache = {}
_ghcnh_station_cache = None


def _ghcn_get_inventory_path():
    """Path of the local GHCNh inventory file."""
    return os.path.join(naaulu.config.get_cache_dir("ghcnh"), "ghcnh-inventory.txt")


def _ghcn_get_station_list_path():
    """Path of the local GHCNh station list file."""
    return os.path.join(naaulu.config.get_cache_dir("ghcnh"), "ghcnh-station-list.txt")


def _ghcn_load_station_list():
    """GHCNh stations as dicts of id, lat, lon, elevation, name and country;
    the file is fetched when absent and the parse cached in-process.
    """
    global _ghcnh_station_cache
    if _ghcnh_station_cache is not None:
        return _ghcnh_station_cache

    stn_path = _ghcn_get_station_list_path()
    if not os.path.exists(stn_path):
        url = "https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/doc/ghcnh-station-list.txt"
        os.makedirs(os.path.dirname(stn_path), exist_ok=True)
        subprocess.run(["curl", "-sf", "--max-time", "60", "-o", stn_path, url], check=True, timeout=65)

    stations = []
    with open(stn_path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip()
            if not line:
                continue
            stations.append({
                "id": line[0:11].strip(),
                "lat": float(line[12:20].strip()),
                "lon": float(line[21:30].strip()),
                "elevation": float(line[31:37].strip() or "0"),
                "name": line[38:71].strip(),
                "country": line[86:88].strip(),
            })
    _ghcnh_station_cache = stations
    return stations


def _ghcn_get_active_station_ids(year, month):
    """Station ids with a positive count in the (year, month) inventory,
    checked over that month and the 5 before it; empty set when none.
    """
    for y, m in _ghcn_iter_months_back(year, month, max_months=6):
        key = (y, m)
        if key in _ghcnh_monthly_cache:
            active = _ghcnh_monthly_cache[key]
            if active:
                if (y, m) != (year, month):
                    logger.info(f"ghcn: using {y}-{m:02d} inventory (no data for {year}-{month:02d})")
                return active
            continue

        inv_path = _ghcn_get_inventory_path()
        if not os.path.exists(inv_path):
            url = "https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/doc/ghcnh-inventory.txt"
            os.makedirs(os.path.dirname(inv_path), exist_ok=True)
            subprocess.run(["curl", "-sf", "--max-time", "120", "-o", inv_path, url], check=True, timeout=125)

        col = m

        active = set()
        with open(inv_path, encoding="utf-8") as f:
            next(f)
            for line in f:
                parts = line.split()
                if len(parts) < 3:
                    continue
                try:
                    yr = int(parts[1])
                except ValueError:
                    continue
                if yr == y:
                    count = int(parts[col + 1])
                    if count > 0:
                        active.add(parts[0])

        _ghcnh_monthly_cache[key] = active
        if active:
            if (y, m) != (year, month):
                logger.info(f"ghcn: using {y}-{m:02d} inventory ({len(active)} stations, no data for {year}-{month:02d})")
            else:
                logger.info(f"ghcn: {len(active)} stations with data for {year}-{month:02d}")
            return active

    logger.warning(f"ghcn: no stations found in inventory for {year}-{month:02d} or prior months")
    return set()


def _ghcn_iter_months_back(year, month, max_months=6):
    """Yield up to max_months (year, month) pairs stepping back from (year, month)."""
    y, m = year, month
    for _ in range(max_months):
        yield y, m
        m -= 1
        if m < 1:
            m = 12
            y -= 1


def _ghcn_fetch_s3_station(args):
    """(sid, year, month, day, hour) -> that hour's GHCNh row as {"val",
    "code", "coords"}, or None when it is missing or a step fails.
    """
    import pyarrow.parquet as pq

    sid, year, target_month, target_day, target_hour = args
    s3_key = f"s3://noaa-ghcnh-pds/hourly/access/by-year/{year}/parquet/GHCNh_{sid}_{year}.parquet"

    data_dir = naaulu.config.get_cache_dir("ghcnh")
    filename = f"GHCNh_{sid}_{year}.parquet"
    local_path = os.path.join(data_dir, filename)

    try:
        if not os.path.exists(local_path):
            if naaulu.config.no_network():
                raise naaulu.errors.OfflineError(
                    f"--no-network: not cached: {s3_key}")
            import boto3
            from botocore import UNSIGNED
            from botocore.config import Config
            bucket, key = s3_key.replace("s3://", "").split("/", 1)
            s3_client = boto3.client('s3', config=Config(signature_version=UNSIGNED))
            os.makedirs(os.path.dirname(local_path), exist_ok=True)
            s3_client.download_file(bucket, key, local_path)

        columns = ["STATION", "precipitation", "LATITUDE", "LONGITUDE", "Month", "Day", "Hour"]
        target_m = f"{target_month:02d}"
        target_d = f"{target_day:02d}"
        target_h = f"{target_hour:02d}"

        table = pq.read_table(
            local_path,
            columns=columns,
            filters=[
                ("Month", "==", target_m),
                ("Day", "==", target_d),
                ("Hour", "==", target_h),
            ],
        )
        if table.num_rows == 0:
            return None

        precip = table.column("precipitation")[0].as_py()
        return {
            "val": float(precip) if precip is not None else None,
            "code": sid,
            "coords": [float(table.column("LONGITUDE")[0].as_py()),
                        float(table.column("LATITUDE")[0].as_py())],
        }
    except Exception:
        return None


def _ghcn_s3(time, duration, station_ids):
    """(values, codes, coords) for station_ids at time's hour, read from S3
    in parallel; negative or missing readings are dropped.
    """
    year = time.year
    m, d, h = time.month, time.day, time.hour

    args_list = [(sid, year, m, d, h) for sid in station_ids]

    vals, codes, coords_list = [], [], []

    max_workers = 20
    logger.info(f"ghcn_s3: querying {len(station_ids)} stations on S3 for {time.isoformat()}")

    from tqdm import tqdm
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_ghcn_fetch_s3_station, a): a[0] for a in args_list}
        disable = not logging.getLogger().isEnabledFor(logging.INFO)
        with tqdm(total=len(futures), desc="ghcn_s3", unit="stn", disable=disable) as pbar:
            for future in as_completed(futures):
                res = future.result()
                if res and res["val"] is not None and res["val"] >= 0:
                    vals.append(res["val"])
                    codes.append(res["code"])
                    coords_list.append(res["coords"])
                pbar.update(1)

    return vals, codes, coords_list


def ghcn(time: datetime.datetime, duration, country: str):
    """Global GHCN hourly gauges; country is a mandatory ISO 2-letter code."""
    country = country.upper()
    station_list = _ghcn_load_station_list()
    station_list = [s for s in station_list if s["country"] == country]

    active_ids = _ghcn_get_active_station_ids(time.year, time.month)
    if active_ids is not None:
        station_list = [s for s in station_list if s["id"] in active_ids]

    if not station_list:
        logger.info("ghcn: no stations found")
        return [], [], numpy.array([]).reshape((0, 2))

    station_ids = [s["id"] for s in station_list]

    res = _ghcn_s3(time, duration, station_ids)
    if res:
        vals, codes, coords_list = res
        if vals:
            coords = numpy.array(coords_list)
            logger.info(f"ghcn: returning {len(vals)} stations via S3 Parquet")
            return vals, codes, coords

    return [], [], numpy.array([]).reshape((0, 2))


# ─── ASOS (hourly, global via IEM) ──────────────────────────────────────────

INCH_TO_MM = 25.4
_station_coords_cache = {}


def _asos_station_coords(network):
    """{sid: (lon, lat)} of an IEM network, fetched once and cached."""
    if network in _station_coords_cache:
        return _station_coords_cache[network]

    url = f"https://mesonet.agron.iastate.edu/geojson/network/{network}.geojson"
    raw = naaulu.network.fetch(url)
    geo = json.loads(raw.decode("utf-8"))
    coords = {}
    for feat in geo.get("features", []):
        sid = feat["properties"].get("sid")
        lon, lat = feat["geometry"]["coordinates"]
        if sid:
            coords[sid] = (lon, lat)
    _station_coords_cache[network] = coords
    return coords


def asos(time: datetime.datetime, duration: datetime.timedelta, country: str):
    """Global ASOS hourly gauges via IEM; country is a mandatory ISO 2-letter code."""
    if duration != datetime.timedelta(hours=1):
        raise ValueError("Only 1-hour duration supported")

    country = country.upper()
    # international IEM networks are named XX__ASOS
    network = f"{country}__ASOS"

    station_meta = _asos_station_coords(network)
    if not station_meta:
        logger.info(f"asos: no stations found for network {network}")
        return [], [], numpy.empty((0, 2))

    window_start = time - datetime.timedelta(minutes=30)
    window_end = time + datetime.timedelta(minutes=30)

    url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
    params = {
        "data": "p01i",
        "tz": "UTC",
        "format": "comma",
        "network": network,
        "station": ",".join(sorted(station_meta.keys())),
        "latlon": "yes",
        "year1": window_start.year, "month1": window_start.month,
        "day1": window_start.day, "hour1": window_start.hour, "minute1": window_start.minute,
        "year2": window_end.year, "month2": window_end.month,
        "day2": window_end.day, "hour2": window_end.hour, "minute2": window_end.minute,
    }

    response = naaulu.network.fetch(url + "?" + "&".join(f"{k}={v}" for k, v in params.items()))
    raw = response.decode("utf-8")

    header = None
    best = {}
    for line in raw.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        fields = line.split(",")
        if header is None:
            header = fields
            continue
        if len(fields) != len(header):
            continue
        row = dict(zip(header, fields))
        try:
            value_in = float(row["p01i"])
        except (ValueError, KeyError):
            continue
        try:
            obs_time = datetime.datetime.strptime(row["valid"], "%Y-%m-%d %H:%M")
        except ValueError:
            continue
        dt = abs((obs_time - time).total_seconds())
        station = row["station"]
        if station not in best or dt < best[station][0]:
            best[station] = (dt, value_in * INCH_TO_MM)

    codes, values, longitudes, latitudes = [], [], [], []
    for station, (_, value_mm) in best.items():
        lon, lat = station_meta.get(station, (None, None))
        if lon is None:
            continue
        codes.append(station)
        values.append(value_mm)
        longitudes.append(lon)
        latitudes.append(lat)

    coords = numpy.column_stack((longitudes, latitudes)) if codes else numpy.empty((0, 2))
    return (values, codes, coords)


# One key per country covered by the IEM ASOS feed.

def bel_asos(time, duration):
    """Belgian ASOS hourly gauges via IEM."""
    return asos(time, duration, "BE")


def cze_asos(time, duration):
    """Czech ASOS hourly gauges via IEM."""
    return asos(time, duration, "CZ")


def deu_asos(time, duration):
    """German ASOS hourly gauges via IEM."""
    return asos(time, duration, "DE")


def est_asos(time, duration):
    """Estonian ASOS hourly gauges via IEM."""
    return asos(time, duration, "EE")


def fin_asos(time, duration):
    """Finnish ASOS hourly gauges via IEM."""
    return asos(time, duration, "FI")


def fra_asos(time, duration):
    """French ASOS hourly gauges via IEM."""
    return asos(time, duration, "FR")


def lux_asos(time, duration):
    """Luxembourgish ASOS hourly gauges via IEM (Findel only)."""
    return asos(time, duration, "LU")


def nld_asos(time, duration):
    """Dutch ASOS hourly gauges via IEM."""
    return asos(time, duration, "NL")


# ─── Belgium ─────────────────────────────────────────────────────────────────

BEL_WFS_URL = "https://opendata.meteo.be/geoserver/ows"


def _bel_rmib(time, duration):
    """RMI AWS observations from the opendata.meteo.be WFS.

    Stamps mark the end of the period; timestamps are sent as UTC.
    """
    # normalise to UTC
    timestamp = naaulu.util.naive_utc(time).strftime("%Y-%m-%dT%H:%M:%SZ")

    if duration == datetime.timedelta(minutes=10):
        layer = "aws:aws_10min"
    elif duration == datetime.timedelta(hours=1):
        layer = "aws:aws_1hour"
    else:
        raise ValueError(f"Unsupported duration for RMI AWS: {duration}")

    params = {
        "service": "wfs",
        "version": "2.0.0",
        "request": "GetFeature",
        "typeName": layer,
        "CQL_FILTER": f"timestamp='{timestamp}'",
        "outputFormat": "application/json",
    }

    response = naaulu.network.runtime_session().get(BEL_WFS_URL, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()

    features = data.get("features", [])

    values = []
    codes = []
    longitudes = []
    latitudes = []

    for f in features:
        props = f["properties"]
        precip = props.get("precip_quantity")
        if precip is None:
            continue

        code = str(props["code"])
        lon, lat = f["geometry"]["coordinates"]

        values.append(float(precip))
        codes.append(code)
        longitudes.append(lon)
        latitudes.append(lat)

    if not values:
        raise naaulu.errors.NoDataError(f"No AWS data from RMI at {timestamp}")

    coords = numpy.column_stack((longitudes, latitudes))
    return values, codes, coords


# ─── Belgium: the two KiWIS deployments (SPW Wallonia, VMM Flanders) ────────

KIWIS_BASE = {"service": "kisters", "type": "queryServices", "datasource": 0}
KIWIS_TZ = zoneinfo.ZoneInfo("Europe/Brussels")
KIWIS_MAX_AGE = 7 * 24 * 3600.0    # station metadata, re-read weekly

_series_cache = {}
_series_lock = threading.Lock()


def _kiwis_get(url, params, fmt, label):
    """One anonymous KiWIS call; provider errors are raised here as exceptions."""
    query = dict(KIWIS_BASE)
    query.update(params)
    query["format"] = fmt

    response = naaulu.network.runtime_session().get(url, params=query, timeout=30)
    response.raise_for_status()

    try:
        payload = response.json()
    except ValueError:
        raise RuntimeError(f"{label} KiWIS returned no JSON: {response.text[:200]}")

    if isinstance(payload, dict) and payload.get("type") == "error":
        raise RuntimeError(f"{label} KiWIS error: {payload.get('message')}")

    return payload


def _load_series(name, fetch, required=()):
    """Station metadata for one deployment, cached in-process and on disk; a
    disk cache missing a `required` key is fetched again."""
    entries = _series_cache.get(name)
    if entries is not None:
        return entries

    with _series_lock:
        entries = _series_cache.get(name)
        if entries is not None:
            return entries

        filename = os.path.join(naaulu.config.get_cache_dir("main", name), "series.json")
        entries = None
        if os.path.exists(filename):
            try:
                with open(filename, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                if time.time() - cached["generated"] < KIWIS_MAX_AGE:
                    entries = cached["series"]
                    if any(
                        key not in entry
                        for entry in entries
                        for key in required
                    ):
                        entries = None
            except (OSError, ValueError, KeyError, TypeError):
                logger.debug(f"ignoring unreadable {name} series cache {filename}", exc_info=True)

        if entries is None:
            entries = fetch()
            try:
                with open(filename, "w", encoding="utf-8") as f:
                    json.dump({"generated": time.time(), "series": entries}, f)
            except OSError:
                logger.debug(f"cannot write {name} series cache {filename}", exc_info=True)

        _series_cache[name] = entries

    return entries


def _kiwis_parse_stamp(value):
    """KiWIS timestamp converted to naive UTC; offset-less stamps read as Brussels time."""
    stamp = datetime.datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=KIWIS_TZ)
    return stamp.astimezone(datetime.timezone.utc).replace(tzinfo=None)


def _kiwis_at(url, label, series, time, *, start, match, ts_key="ts_id"):
    """(values, codes, coords) of the rows stamped `match`, read from
    `ts_key` of every series over [start, time]."""
    end = naaulu.util.naive_utc(time)
    start = naaulu.util.naive_utc(start)
    match = naaulu.util.naive_utc(match)
    wanted = [entry for entry in series if entry.get(ts_key)]

    payload = _kiwis_get(url, {
        "request": "getTimeseriesValues",
        "ts_id": ",".join(str(entry[ts_key]) for entry in wanted),
        "from": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "to": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "returnfields": "Timestamp,Value",
    }, "json", label)

    by_ts_id = {str(entry[ts_key]): entry for entry in wanted}

    values = []
    codes = []
    longitudes = []
    latitudes = []

    for series_block in payload:
        entry = by_ts_id.get(str(series_block.get("ts_id")))
        if entry is None:
            continue
        for stamp, value in series_block.get("data") or []:
            if value is None:
                continue
            if _kiwis_parse_stamp(stamp) != match:
                continue
            values.append(float(value))
            codes.append(entry["code"])
            longitudes.append(entry["lon"])
            latitudes.append(entry["lat"])
            break

    if not values:
        raise naaulu.errors.NoDataError(
            f"No {label} data at {naaulu.util.format_time(time, show=True)}"
        )

    coords = numpy.column_stack((longitudes, latitudes))
    return values, codes, coords


def _kiwis_hourly(url, label, series, time, duration):
    """The hour opening at `time - duration`, read at that stamp."""
    opening = naaulu.util.naive_utc(time) - duration

    return _kiwis_at(url, label, series, time, start=opening, match=opening)


SPW_KIWIS_URL = "https://hydrometrie.wallonie.be/services/KiWIS/KiWIS"
_SPW_STATION_PREFIX = "SPW-"


def _spw_get(params, fmt):
    """SPW-specific anonymous KiWIS call."""
    return _kiwis_get(SPW_KIWIS_URL, params, fmt, "SPW")


def _spw_fetch_series():
    """Metadata for every SPW rain gauge with an hourly or 5-minute series."""
    series = _spw_get(
        {
            "request": "getTimeseriesList",
            "stationparameter_no": "Precip",
            "ts_shortname": "h.Total",
        },
        "objson",
    )

    fine = _spw_get(
        {
            "request": "getTimeseriesList",
            "stationparameter_no": "Precip",
            "ts_name": "*5min.Production*",
        },
        "objson",
    )

    stations = _spw_get(
        {"request": "getStationList", "stationparameter_no": "Precip"},
        "objson",
    )

    # one station appears once per parameter type: keep the first
    coords = {}
    for station in stations:
        lon = station.get("station_longitude")
        lat = station.get("station_latitude")
        if lon and lat and station["station_id"] not in coords:
            coords[station["station_id"]] = (float(lon), float(lat))

    five = {ts["station_id"]: ts["ts_id"] for ts in fine}

    entries = []
    for ts in series:
        position = coords.get(ts["station_id"])
        if position is None:
            continue
        entries.append(
            {
                "ts_id": ts["ts_id"],
                "five_ts_id": five.get(ts["station_id"]),
                # prefix: plain numbers would collide with the RMI codes
                "code": _SPW_STATION_PREFIX + ts["station_no"],
                "lon": position[0],
                "lat": position[1],
            }
        )

    if not entries:
        raise RuntimeError("no SPW hourly precipitation series found")

    return entries


def _spw_load_series():
    """SPW station metadata, cached in-process and on disk."""
    return _load_series("spw", _spw_fetch_series, required=("five_ts_id",))


def _bel_spw(time, duration):
    """SPW rain gauges (Wallonia); the hourly series or the 5-minute one."""
    if duration not in (HOUR, 5 * MINUTE):
        raise ValueError(f"Unsupported duration for SPW AWS: {duration}")

    series = _spw_load_series()
    if duration == HOUR:
        return _kiwis_hourly(SPW_KIWIS_URL, "SPW", series, time, duration)

    # five-minute rows open their window
    return _kiwis_at(
        SPW_KIWIS_URL, "SPW", series, time,
        start=time, match=time, ts_key="five_ts_id",
    )


# ─── Belgium, Flanders (VMM via waterinfo.be) ───────────────────────────────

VMM_KIWIS_URL = "https://download.waterinfo.be/tsmdownload/KiWIS/KiWIS"
VMM_HOURLY_GROUP = "01192897"    # WEBLayer_Download_Neerslag_uur, ts P.60
VMM_RAIN_TYPE = "01523"          # Neerslag: P.5, P.10, P.15, P.60
_VMM_STATION_PREFIX = "VMM-"


def _vmm_get(params, fmt):
    """VMM-specific anonymous KiWIS call."""
    return _kiwis_get(VMM_KIWIS_URL, params, fmt, "VMM")


def _vmm_fetch_series():
    """Metadata for every Flemish rain gauge with an hourly or 5-minute series."""
    series = _vmm_get(
        {"request": "getTimeseriesList", "timeseriesgroup_id": VMM_HOURLY_GROUP},
        "objson",
    )

    fine = _vmm_get(
        {
            "request": "getTimeseriesList",
            "parametertype_id": VMM_RAIN_TYPE,
            "ts_name": "P.5",
        },
        "objson",
    )

    layer = _vmm_get(
        {"request": "getTimeseriesValueLayer", "timeseriesgroup_id": VMM_HOURLY_GROUP},
        "objson",
    )

    coords = {
        row["ts_id"]: (float(row["station_longitude"]), float(row["station_latitude"]))
        for row in layer
        if row.get("station_longitude") and row.get("station_latitude")
    }

    five = {ts["station_id"]: ts["ts_id"] for ts in fine}

    entries = []
    for ts in series:
        position = coords.get(ts["ts_id"])
        if position is None:
            continue
        entries.append(
            {
                "ts_id": ts["ts_id"],
                "five_ts_id": five.get(ts["station_id"]),
                "code": _VMM_STATION_PREFIX + ts["station_no"],
                "lon": position[0],
                "lat": position[1],
            }
        )

    if not entries:
        raise RuntimeError("no VMM hourly precipitation series found")

    return entries


def _vmm_load_series():
    """VMM station metadata, cached in-process and on disk."""
    return _load_series("vmm", _vmm_fetch_series, required=("five_ts_id",))


def _bel_vmm(time, duration):
    """VMM rain gauges (Flanders); the hourly series, or the 5-minute one."""
    if duration not in (HOUR, 5 * MINUTE):
        raise ValueError(f"Unsupported duration for VMM AWS: {duration}")

    series = _vmm_load_series()
    if duration == HOUR:
        return _kiwis_hourly(VMM_KIWIS_URL, "VMM", series, time, duration)

    return _kiwis_at(
        VMM_KIWIS_URL, "VMM", series, time,
        start=time, match=time, ts_key="five_ts_id",
    )


# ─── Finland ─────────────────────────────────────────────────────────────────

def fin(time, duration):
    """Finnish AWS gauge observations."""
    if duration == datetime.timedelta(hours=1):
        param = "r_1h"
        result_key = "Precipitation amount"
        to_mm = 1.0
    elif duration == datetime.timedelta(minutes=10):
        param = "ri_10min"
        result_key = "Precipitation intensity"
        to_mm = 10.0 / 60.0
    else:
        raise ValueError(f"Unsupported duration for FMI AWS: {duration}")

    import fmiopendata.wfs

    start_time = time.isoformat(timespec="seconds") + "Z"
    end_time = time.isoformat(timespec="seconds") + "Z"
    args = [
        "bbox=18,55,35,75",
        "starttime=" + start_time,
        "endtime=" + end_time,
        f"parameters={param}",
    ]

    obs = fmiopendata.wfs.download_stored_query(
        "fmi::observations::weather::multipointcoverage",
        args=args,
    )

    meta = obs.location_metadata

    values = []
    codes = []
    longitudes = []
    latitudes = []

    for station, data in obs.data[time].items():
        codes.append(meta[station]["fmisid"])
        lon = meta[station]["longitude"]
        lat = meta[station]["latitude"]
        longitudes.append(lon)
        latitudes.append(lat)
        values.append(data[result_key]["value"] * to_mm)

    coords = numpy.column_stack((longitudes, latitudes))

    return (values, codes, coords)


# ─── Czech Republic ─────────────────────────────────────────────────────────

CZE_GEOPACKAGE_URL = "https://geoportal.gov.cz/atom/CHMU/stanice_CHMU_2024_epsg4258.gpkg"
CZE_PRECIP_ELEMENT = "SRA10M"
CZE_DATA_URL = "https://opendata.chmi.cz/meteorology/climate/now/data"

_cze_days = {}
_cze_lock = threading.Lock()


def cze_stations():
    """Download CHMI GeoPackage and extract AWS station coordinates."""
    logger.info("fetching CHMI station GeoPackage")
    resp = naaulu.network.runtime_session().get(CZE_GEOPACKAGE_URL, timeout=120)
    resp.raise_for_status()

    with tempfile.NamedTemporaryFile(suffix=".gpkg", delete=False) as f:
        f.write(resp.content)
        gpkg_path = f.name

    try:
        conn = sqlite3.connect(gpkg_path)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT Wsi, Geogr1, Geogr2 "
            "FROM stanice_CHMU_2024_EPSG_4258 "
            "WHERE Wsi LIKE '0-20000-0-%'"
        )
        stations = {row[0]: (row[1], row[2]) for row in cursor.fetchall()}
        conn.close()
    finally:
        os.unlink(gpkg_path)

    logger.info(f"found {len(stations)} CHMI AWS stations")
    return stations


def build_chmi_aws(data_dir=None):
    """Build chmi_aws_stations.json from CHMI GeoPackage."""
    if data_dir is None:
        data_dir = naaulu.config.get_cache_dir()
    os.makedirs(data_dir, exist_ok=True)

    stations = cze_stations()
    out = os.path.join(data_dir, "chmi_aws_stations.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(stations, f, indent=2)
    logger.info(f"wrote {out} ({len(stations)} entries)")
    return stations


def _cze_load_stations():
    """Bundled chmi_aws_stations.json as {wsi: (lon, lat)} tuples."""
    filename = naaulu.config.get_bundled_data_path("chmi_aws_stations.json")
    with open(filename, "r", encoding="utf-8") as f:
        return {k: tuple(v) for k, v in json.load(f).items()}


def _cze_day(wsi, day):
    """SRA10M rows of one station and UTC day as {stamp: mm}; a failed fetch
    is not cached."""
    key = (wsi, day)
    with _cze_lock:
        if key in _cze_days:
            return _cze_days[key]

    rows = {}
    fetched = False
    url = f"{CZE_DATA_URL}/10m-{wsi}-{day:%Y%m%d}.json"
    try:
        response = naaulu.network.runtime_session().get(url, timeout=30)
        if response.status_code == 200:
            payload = response.json().get("data", {}).get("data", {}).get("values", [])
            for row in payload:
                if len(row) < 4 or row[1] != CZE_PRECIP_ELEMENT:
                    continue
                try:
                    stamp = datetime.datetime.fromisoformat(str(row[2]).rstrip("Z"))
                    rows[stamp] = float(row[3])
                except (ValueError, TypeError):
                    continue
            fetched = True
    except Exception:
        logger.debug(f"failed to fetch CHMI data for {wsi}", exc_info=True)

    if not fetched:
        return {}

    with _cze_lock:
        _cze_days[key] = rows

    return rows


def cze(time, duration):
    """Czech CHMI AWS: the 10-minute accumulation ending at `time`."""
    if duration != 10 * MINUTE:
        raise ValueError(f"Unsupported duration for CHMI AWS: {duration}")

    stamp = naaulu.util.naive_utc(time)
    stations = _cze_load_stations()

    values = []
    codes = []
    longitudes = []
    latitudes = []

    for wsi, (lon, lat) in stations.items():
        value = _cze_day(wsi, stamp.date()).get(stamp)
        if value is None:
            continue
        values.append(value)
        codes.append(wsi)
        longitudes.append(lon)
        latitudes.append(lat)

    if not values:
        raise naaulu.errors.NoDataError(f"No CHMI AWS data at {time}")

    coords = numpy.column_stack((longitudes, latitudes))
    return values, codes, coords


# ─── Estonia ─────────────────────────────────────────────────────────────────

_EST_BASE_URL = "https://avaandmed.keskkonnaportaal.ee/api/lists/active"
# The XML only holds the current window; anything older goes to the climate
# series below rather than being answered with current values.
_EST_FEED_SLACK = datetime.timedelta(minutes=30)


# EMHI's wmocode is not a reliable station id: instrument rows (wells,
# water-level sensors, multi-parameter met sites) carry placeholder codes,
# and one real code is shared by several stations. A placeholder passes the
# precip filter whenever it reports a value — two of them in one snapshot
# yield duplicate codes, and the daily composition's alignment on the
# station index dies on duplicates (single-hour plots never align, so they
# only show the junk as extra dots).
_EST_PLACEHOLDER_CODES = {"", "0", "00"}


def _est_parse_xml(text):
    """(values, codes, coords) of Estonian AWS precipitation from the
    observations XML; NoDataError when no station is valid.
    """
    root = xml.etree.ElementTree.fromstring(text)

    values = []
    codes = []
    longitudes = []
    latitudes = []

    for station in root.findall("station"):
        wmo = (station.findtext("wmocode") or "").strip()
        precip = (station.findtext("precipitations") or "").strip()
        lon = (station.findtext("longitude") or "").strip()
        lat = (station.findtext("latitude") or "").strip()

        if wmo in _EST_PLACEHOLDER_CODES or not precip or not lon or not lat:
            continue

        try:
            precip_val = float(precip)
        except ValueError:
            continue

        try:
            lon_val = float(lon)
            lat_val = float(lat)
        except ValueError:
            continue

        codes.append(wmo)
        longitudes.append(lon_val)
        latitudes.append(lat_val)
        values.append(precip_val)

    if not codes:
        raise naaulu.errors.NoDataError(
            "No valid precipitation data from Estonian AWS stations"
        )

    coords = numpy.column_stack((longitudes, latitudes))
    return (values, codes, coords)


def _est_fetch_xml():
    """The current observations feed, parsed by _est_parse_xml."""
    url = "https://www.ilmateenistus.ee/ilma_andmed/xml/observations.php"
    response = naaulu.network.runtime_session().get(url, timeout=30)
    response.raise_for_status()
    return _est_parse_xml(response.text)


def _est_gauge(time, duration):
    """Estonian AWS data at the 1-hour duration; ValueError for any other."""
    if duration != datetime.timedelta(hours=1):
        raise ValueError("Only 1-hour duration supported for Estonian AWS")
    return _est_fetch_xml()


def est(time, duration):
    """Estonian gauges: the live feed for the current window, the validated
    climate series for history, GHCN as a last resort. A stale request is
    never answered with the feed's current values.
    """
    now = datetime.datetime.now(tz=datetime.timezone.utc)
    if time.tzinfo is None:
        time_utc = time.replace(tzinfo=datetime.timezone.utc)
    else:
        time_utc = time

    age = now - time_utc
    if age > duration + _EST_FEED_SLACK:
        try:
            return est_clim(time, duration)
        except naaulu.errors.NoDataError:
            values, codes, coords = ghcn(time, duration, "EE")
            if not codes:
                raise naaulu.errors.NoDataError(
                    f"no Estonian gauges at {time} (no climate rows, no GHCN)"
                ) from None
            return values, codes, coords

    return _est_gauge(time, duration)


# ─── Estonia: validated climate time series ─────────────────────────────────

# Day-batched (~03:03 UTC for the whole previous day), stamped UTC at the END
# of the accumulation: PR1H (hourly, 2004 on) [D, H] = [H-1:00, H:00), PR10M
# (10-minute, 2011 on) [D, h, m] = [h:m, h:m+10) — hence the slot start below.
# Verified against each other on 2026-12-22: 490/600 station-hours vs 31/5.

_EST_CLIM_URL = "https://keskkonnaandmed.envir.ee"
_EST_CLIM_HOUR = "PR1H"
_EST_CLIM_TEN_MIN = "PR10M"
_est_clim_coords_cache = None


def _est_clim_query(endpoint, **params):
    """Rows of one climate-series query, as a list of dicts."""
    query = "&".join(f"{key}={value}" for key, value in params.items())
    raw = naaulu.network.fetch(f"{_EST_CLIM_URL}/{endpoint}?{query}")
    return json.loads(raw.decode("utf-8"))


def _est_clim_station_coords():
    """{jaam_kood: (lon, lat)} of the climate network, fetched once."""
    global _est_clim_coords_cache
    if _est_clim_coords_cache is None:
        rows = _est_clim_query(
            "f_kliima_jaam_vaatlus",
            select="jaam_kood,pikkuskraad,laiuskraad",
            limit=100000,
        )
        coords = {}
        for row in rows:
            lon = row.get("pikkuskraad")
            lat = row.get("laiuskraad")
            if row.get("jaam_kood") and lon is not None and lat is not None:
                coords.setdefault(row["jaam_kood"], (lon, lat))
        _est_clim_coords_cache = coords

    return _est_clim_coords_cache


def est_clim(time, duration):
    """The accumulation ending at `time`, from the day-batched validated
    series: an hour from PR1H, 10 minutes from PR10M. The query is keyed on
    the stamp, so a window with no rows yet fails instead of guessing."""
    stamp = naaulu.util.naive_utc(time)

    if duration == HOUR:
        endpoint = "f_kliima_tund"
        params = dict(
            element_kood=f"eq.{_EST_CLIM_HOUR}",
            aasta=f"eq.{stamp.year}",
            kuu=f"eq.{stamp.month}",
            paev=f"eq.{stamp.day}",
            tund=f"eq.{stamp.hour}",
        )
    elif duration == 10 * MINUTE:
        start = stamp - 10 * MINUTE      # the slot is labelled by its start
        endpoint = "f_kliima_minut"
        params = dict(
            element_kood=f"eq.{_EST_CLIM_TEN_MIN}",
            aasta=f"eq.{start.year}",
            kuu=f"eq.{start.month}",
            paev=f"eq.{start.day}",
            tund=f"eq.{start.hour}",
            minut=f"eq.{start.minute}",
        )
    else:
        raise ValueError(
            f"Unsupported duration for the Estonian climate series: {duration}"
        )

    rows = _est_clim_query(endpoint, **params)
    stations = _est_clim_station_coords()

    values = []
    codes = []
    longitudes = []
    latitudes = []

    for row in rows:
        code = row.get("jaam_kood")
        value = row.get("vaartus")
        point = stations.get(code)
        # a null reading or a station without coordinates is unusable
        if value is None or point is None:
            continue
        values.append(value)
        codes.append(code)
        longitudes.append(point[0])
        latitudes.append(point[1])

    if not codes:
        raise naaulu.errors.NoDataError(
            f"No Estonian climate-series data ending {time}"
        )

    coords = numpy.column_stack((longitudes, latitudes))
    return values, codes, coords


# ─── Netherlands (KNMI Data Platform) ───────────────────────────────────────

KNMI_OPEN_DATA = "https://api.dataplatform.knmi.nl/open-data/v1"
KNMI_10MIN_DATASET = "10-minute-in-situ-meteorological-observations"
KNMI_10MIN_VERSION = "1.0"

# Shared anonymous key; a KNMI_API_KEY secret is used instead when set.
KNMI_ANONYMOUS_KEY = (
    "eyJvcmciOiI1ZTU1NGUxOTI3NGE5NjAwMDEyYTNlYjEiLCJpZCI6IjUzYTg1ZDBhMmQ5"
    "YzRkYzJiYWNlNzQ4NTQ2Zjk4ODExIiwiaCI6Im11cm11cjEyOCJ9"
)


def _knmi_file(time):
    """The 10-minute file whose interval ends at `time`."""
    stamp = naaulu.util.naive_utc(time).strftime("%Y%m%d%H%M")
    return f"KMDS__OPER_P___10M_OBS_L2_{stamp}.nc"


def _knmi_read(filepath, expected):
    """(values, codes, coords) of the hourly rainfall sum in one KNMI file,
    refused when the file is stamped for another window.
    """
    name = os.path.basename(filepath)
    with xarray.open_dataset(filepath, engine="h5netcdf") as dataset:
        stamp = dataset["time"].values[0]
        if stamp != numpy.datetime64(expected):
            raise naaulu.errors.NoDataError(
                f"{name} is stamped {stamp}, not {expected}"
            )

        rainfall = dataset["R1H"].values[:, 0]
        stations = dataset["station"].values
        longitudes = dataset["lon"].values
        latitudes = dataset["lat"].values

    # only the precipitation sites report R1H; the wind poles stay NaN
    valid = ~numpy.isnan(rainfall)
    if not valid.any():
        raise naaulu.errors.NoDataError(f"no rain gauge reports R1H in {name}")

    values = [float(v) for v in rainfall[valid]]
    codes = [str(code) for code in stations[valid]]
    coords = numpy.column_stack((longitudes[valid], latitudes[valid]))

    return values, codes, coords


def nld(time, duration):
    """KNMI gauges from the near real-time 10-minute observations.

    1 hour comes natively from R1H, longer durations are summed from
    consecutive hours by get_network; stations without a rain gauge are dropped.
    """
    if duration != datetime.timedelta(hours=1):
        raise ValueError(f"Only 1-hour duration supported for KNMI, got {duration}")

    api_key = naaulu.config.get_secret("KNMI_API_KEY") or KNMI_ANONYMOUS_KEY
    filename = _knmi_file(time)
    url = f"{KNMI_OPEN_DATA}/datasets/{KNMI_10MIN_DATASET}/versions/{KNMI_10MIN_VERSION}/files/{filename}/url"

    try:
        filepath = naaulu.network.get_temp(url, api_key, filename, "temporaryDownloadUrl")
    except FileNotFoundError:
        raise naaulu.errors.NoDataError(
            f"KNMI has no {filename}: not published or too old"
        )

    return _knmi_read(filepath, naaulu.util.naive_utc(time))


# ─── Luxembourg (geoportail INSPIRE WFS) ────────────────────────────────────

# Luxembourg networks: ASTA (agriculture) and AGE (water agency).

LU_WFS_URL = "https://wms.inspire.geoportail.lu/geoserver/mf/wfs"
LU_WFS_LIVE_URL = "https://wms.inspire.geoportail.lu/geoserver/ml/wfs"
LU_VALUE_FIELD = "sum_nn050"    # precipitation incl. snow and hail, mm

# Hour-ending stamps are labelled in fixed GMT+1 (no DST) and printed as
# UTC, so the hour ending at UTC `time` is stamped `time + 1h`.
LU_STAMP_OFFSET = datetime.timedelta(hours=1)

# archive first, then the near-real-time layer, which holds only the
# freshest hour and covers ASTA alone: AGE has no live layer
LU_ASTA_LAYERS = [
    (LU_WFS_URL, "MF.PointTimeSeriesObservation_Hourly_ASTA_sum_nn050"),
    (LU_WFS_LIVE_URL, "MF.PointTimeSeriesObservation_Live_ASTA_sum_nn050"),
]
LU_AGE_LAYERS = [
    (LU_WFS_URL, "MF.PointTimeSeriesObservation_Hourly_AGE_sum_nn050"),
]


def _lu_stamp(time):
    """The provider label of the hour ending at naive-UTC `time`."""
    stamp = naaulu.util.naive_utc(time) + LU_STAMP_OFFSET
    return stamp.strftime("%Y-%m-%dT%H:%M:%SZ")


def _lu_features(url, typename, stamp):
    """One WFS GetFeature call for a single hour-ending stamp."""
    params = {
        "service": "wfs",
        "version": "2.0.0",
        "request": "GetFeature",
        "typeName": typename,
        "srsName": "EPSG:4326",
        "outputFormat": "application/json",
        "CQL_FILTER": f"datetime = {stamp}",
    }

    response = naaulu.network.runtime_session().get(url, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()

    return data.get("features") or []


def _lux_gauge(layers, prefix, time, duration):
    """The hour ending at `time` for one Luxembourg network, as station data.

    Stations missing the hour or holding null readings are dropped, not
    zero-filled; the first layer holding the stamp wins (archive first).
    """
    if duration != datetime.timedelta(hours=1):
        raise ValueError(
            f"Only 1-hour duration supported for Luxembourg gauges, got {duration}"
        )

    stamp = _lu_stamp(time)

    features = []
    for url, typename in layers:
        features = _lu_features(url, typename, stamp)
        if features:
            break

    values = []
    codes = []
    longitudes = []
    latitudes = []

    for feature in features:
        properties = feature.get("properties") or {}
        value = properties.get(LU_VALUE_FIELD)
        if value is None:
            continue

        # AGM_043 / AGE_054: unique per station, unlike the place name
        href = properties.get("featureofinterest_xlink_href") or ""
        station = href.rsplit("/", 1)[-1] or properties.get("name_descr")
        if not station:
            continue

        geometry = feature.get("geometry") or {}
        coordinates = geometry.get("coordinates")
        if not coordinates or len(coordinates) < 2:
            continue

        values.append(float(value))
        # prefix: plain numbers would collide with the other networks
        codes.append(f"{prefix}-{station}")
        longitudes.append(float(coordinates[0]))
        latitudes.append(float(coordinates[1]))

    if not values:
        raise naaulu.errors.NoDataError(
            "No Luxembourg "
            f"{prefix} data at {naaulu.util.format_time(naaulu.util.naive_utc(time), show=True)}"
        )

    coords = numpy.column_stack((longitudes, latitudes))
    return values, codes, coords


def lux_asta(time, duration):
    """ASTA rain gauges (agriculture) from the geoportail INSPIRE WFS.

    1 hour is served natively; longer durations are summed from consecutive
    hours by get_network.
    """
    return _lux_gauge(LU_ASTA_LAYERS, "ASTA", time, duration)


def lux_age(time, duration):
    """AGE rain gauges (water agency) from the geoportail INSPIRE WFS.

    Hourly series only; AGE has no near-real-time layer, so recent hours
    raise NoDataError.
    """
    return _lux_gauge(LU_AGE_LAYERS, "AGE", time, duration)


# ─── Dispatch ────────────────────────────────────────────────────────────────

# Belgium: RMI nationwide, SPW Wallonia, VMM Flanders; Luxembourg: ASTA
# and AGE. Each country also has an IEM ASOS key under `<iso>_asos`.
_GAUGE = {
    "bel": _bel_rmib,
    "bel_spw": _bel_spw,
    "bel_vmm": _bel_vmm,
    "bel_asos": bel_asos,
    "deu_asos": deu_asos,
    "fin": fin,
    "fin_asos": fin_asos,
    "cze": cze,
    "cze_asos": cze_asos,
    "est": est,
    "est_clim": est_clim,
    "est_asos": est_asos,
    "ghcn": ghcn,
    "asos": asos,
    "fra_asos": fra_asos,
    "nld": nld,
    "nld_asos": nld_asos,
    "lux_asta": lux_asta,
    "lux_age": lux_age,
    "lux_asos": lux_asos,
}
