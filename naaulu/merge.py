"""Merge radar rainfall estimates with rain gauge measurements (EDK)."""

import logging

import numpy
import wradlib.adjust
import wradlib.georef
import wradlib.ipol

import naaulu.gauge
import naaulu.precip

logger = logging.getLogger(__name__)

COVARIANCE = "1.0 Sph(15000.) + Nug(0.1)"
NNEAREST = 11
RADAR_NEIGHBOURS = 1
MINVAL = 0.2
MIN_PAIRS = 5
MIN_CORRELATION = 0.5
DEDUP_DISTANCE = 10.0
MAX_FACTOR = 5


def _grid_crs(dataset):
    """CRS of the raster as WKT."""
    if "spatial_ref" in dataset.coords:
        return dataset.spatial_ref.attrs["crs_wkt"]

    return wradlib.georef.get_earth_projection(arcsecond=True).to_wkt()


def _target_xy(dataset):
    """Cell centres of the raster as an (n, 2) array."""
    return wradlib.georef.get_raster_coordinates(
        dataset, mode="center"
    ).values.reshape(-1, 2)


def _aeqd(target_xy, crs):
    """AEQD projection in metres centred on the raster."""
    centre = wradlib.georef.reproject(
        target_xy.mean(axis=0).reshape(1, 2), src_crs=crs, trg_crs=4326
    )[0]

    return (
        f"+proj=aeqd +lat_0={centre[1]:.6f} +lon_0={centre[0]:.6f} "
        "+datum=WGS84 +units=m +no_defs"
    )


def _sample_radar(radar, gauge_xy, target_xy):
    """Radar accumulation at the given points, NaN where the radar has no data."""
    sampler = wradlib.adjust.RawAtObs(gauge_xy, target_xy, nnear=RADAR_NEIGHBOURS)
    return sampler(radar.ravel())


def radar_at_gauges(rasters, gauges):
    """Radar accumulation at every gauge, sampled on the raster holding it."""
    samples = numpy.full(gauges.sizes.get("station", 0), numpy.nan)
    coords = naaulu.gauge.get_dataset_coordinates(gauges)

    for raster in rasters:
        target_xy = _target_xy(raster)
        gauge_xy = wradlib.georef.reproject(
            coords, src_crs=4326, trg_crs=_grid_crs(raster)
        )
        inside = (
            (gauge_xy[:, 0] >= target_xy[:, 0].min())
            & (gauge_xy[:, 0] <= target_xy[:, 0].max())
            & (gauge_xy[:, 1] >= target_xy[:, 1].min())
            & (gauge_xy[:, 1] <= target_xy[:, 1].max())
        )
        if inside.any():
            samples[inside] = _sample_radar(
                raster["precipitation"].values, gauge_xy[inside], target_xy
            )

    return samples


def _dedup(xy, values, drift):
    """One site per group of nearby gauges, averaging their measurements."""
    groups = []
    for i, point in enumerate(xy):
        for group in groups:
            if numpy.linalg.norm(point - xy[group[0]]) < DEDUP_DISTANCE:
                group.append(i)
                break
        else:
            groups.append([i])

    if len(groups) == len(xy):
        return xy, values, drift

    keep = numpy.array([group[0] for group in groups])

    return (
        xy[keep],
        numpy.array([values[group].mean() for group in groups]),
        numpy.array([drift[group].mean() for group in groups]),
    )


def _correlation(gauges, radar):
    """Correlation where either side holds rain, and why it cannot be trusted."""
    wet = (gauges > MINVAL) | (radar > MINVAL)
    if wet.sum() < MIN_PAIRS:
        return None, f"only {int(wet.sum())} wet gauge-radar pairs"

    with numpy.errstate(divide="ignore", invalid="ignore"):
        value = numpy.corrcoef(gauges[wet], radar[wet])[0, 1]

    if not numpy.isfinite(value):
        return None, "the radar-gauge correlation is undefined"

    return float(value), None


def _krige(raw, target_xy, crs, gauges, radar_at_gauge):
    """Merged field, or (None, reason, info) when the merge cannot run."""
    if gauges is None or gauges.sizes.get("station", 0) == 0:
        return None, "no gauge data", {}

    if not numpy.isfinite(raw).any():
        return None, "the radar has no data", {}

    gauge_values = gauges["precipitation"].values.astype("float64")

    usable = numpy.isfinite(gauge_values) & numpy.isfinite(radar_at_gauge)
    gauge_values = gauge_values[usable]
    radar_at_gauge = radar_at_gauge[usable]
    if gauge_values.size == 0:
        return None, "no gauge with radar coverage", {}

    aeqd = _aeqd(target_xy, crs)
    gauge_xy = wradlib.georef.reproject(
        naaulu.gauge.get_dataset_coordinates(gauges)[usable],
        src_crs=4326,
        trg_crs=aeqd,
    )
    gauge_xy, gauge_values, radar_at_gauge = _dedup(
        gauge_xy, gauge_values, radar_at_gauge
    )

    positive = int((gauge_values > 0).sum())
    if positive < NNEAREST:
        return None, f"only {positive} gauges with rain", {}

    correlation, reason = _correlation(gauge_values, radar_at_gauge)
    if reason is not None:
        return None, reason, {}
    if correlation < MIN_CORRELATION:
        return None, f"radar-gauge correlation {correlation:.2f} below {MIN_CORRELATION}", {}

    target_xy = wradlib.georef.reproject(target_xy, src_crs=crs, trg_crs=aeqd)

    radar = numpy.sqrt(numpy.maximum(raw, 0.0))
    interpolator = wradlib.ipol.ExternalDriftKriging(
        gauge_xy,
        target_xy,
        COVARIANCE,
        nnearest=NNEAREST,
        src_drift=numpy.sqrt(radar_at_gauge),
        trg_drift=radar.ravel(),
        remove_missing=True,
    )
    values = interpolator(numpy.sqrt(numpy.maximum(gauge_values, 0.0)))
    values = numpy.maximum(values.reshape(raw.shape), 0.0) ** 2

    weights = numpy.asarray(interpolator.weights)
    peak = max(float(numpy.nanmax(raw)), float(gauge_values.max()), 1.0)
    failed = (
        numpy.isnan(weights).any(axis=1).reshape(raw.shape)
        | ~numpy.isfinite(values)
        | (values > MAX_FACTOR * peak)
    )
    bad = failed | ~numpy.isfinite(raw)
    values[bad] = raw[bad]

    return values, None, {
        "gauges": int(gauge_values.size),
        "correlation": correlation,
        "fallback": int((failed & numpy.isfinite(raw)).sum()),
        "pixels": int(numpy.isfinite(raw).sum()),
    }


def _merged_name(product):
    """Merged product name (eider -> eider-edk)."""
    if product is None:
        raise ValueError("the dataset carries no product metadata")
    if product.endswith(naaulu.precip.MERGED_SUFFIX):
        return product

    return f"{product}{naaulu.precip.MERGED_SUFFIX}"


def edk(precip, gauges, radar_at_gauge=None):
    """Return the merged product of the ``precip`` raster.

    ``radar_at_gauge`` comes from :func:`radar_at_gauges`; omitted, it is
    sampled on ``precip`` itself.
    """
    raw = precip["precipitation"].values
    target_xy = _target_xy(precip)

    if gauges is not None and radar_at_gauge is None:
        radar_at_gauge = radar_at_gauges([precip], gauges)

    values, reason, info = _krige(raw, target_xy, _grid_crs(precip), gauges, radar_at_gauge)

    if reason is None and info["fallback"] >= info["pixels"]:
        reason = "the kriging failed on every pixel"

    if reason is not None:
        logger.warning(f"merge not possible: {reason}; keeping the raw radar field")
        values, status = raw, "none"
    else:
        status = "edk" if info["fallback"] == 0 else "partial"
        logger.info(
            f"merged {info['gauges']} gauges, "
            f"radar-gauge correlation {info['correlation']:.2f}"
        )
        if info["fallback"]:
            logger.warning(
                f"{info['fallback']} of {info['pixels']} pixels kept the raw radar field"
            )

    merged = precip.copy()
    merged["precipitation"] = (("y", "x"), values)
    merged["precipitation"].attrs = dict(precip["precipitation"].attrs)
    merged.attrs["product"] = _merged_name(precip.attrs.get("product"))
    merged.attrs["merge"] = status
    if status == "none":
        merged.attrs["merge_reason"] = reason
    else:
        merged.attrs["merge_gauges"] = info["gauges"]
        merged.attrs["merge_correlation"] = round(info["correlation"], 3)
        if info["fallback"]:
            merged.attrs["merge_fallback"] = info["fallback"]

    return merged
