#!/usr/bin/env python

"""Verify rainfall estimates against gauge measurements"""

import argparse
import logging
import os
import sys

logger = logging.getLogger(__name__)

import naaulu.config
import naaulu.gauge
import naaulu.geography
import naaulu.precip
import naaulu.util
import naaulu.verification

import matplotlib.pyplot


def add_network_args(parser):
    """--network is repeatable."""
    parser.add_argument(
        "--network",
        help=(
            "gauge network key, repeatable "
            "[BEL, BEL_SPW, BEL_VMM, FIN, CZE, EST, NLD, LUX_ASTA, LUX_AGE] "
            "plus the IEM ASOS twins BEL_ASOS, CZE_ASOS, DEU_ASOS, EST_ASOS, "
            "FIN_ASOS, FRA_ASOS, LUX_ASOS, NLD_ASOS; the three "
            "Belgian keys and the two Luxembourgish ones are disjoint and can "
            "be combined"
        ),
        type=str,
        action="append",
        required=True,
    )


def main():
    """Verify estimates against gauges and save the figure."""
    parser = argparse.ArgumentParser()
    naaulu.config.add_time_args(parser)
    naaulu.config.add_spatial_args(parser)
    naaulu.config.add_product_args(parser)
    naaulu.config.add_system_args(parser)

    parser.add_argument(
        "--verification",
        help="name of the verification method",
        type=str,
        default="beaver"
    )
    add_network_args(parser)
    parser.add_argument(
        "--availability",
        help="minimal sampling availability (0.0 - 1.0)",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--show", help="show figure interactively",
        action="store_true",
    )

    args = parser.parse_args()

    naaulu.config.setup_logging(args.log)
    naaulu.config.set_flat(value=args.flat)
    naaulu.config.set_no_network(value=args.no_network)

    times, step = naaulu.config.parse_times(args)
    area, chunk, geometry = naaulu.config.parse_area(args)
    duration, resolution, product = naaulu.config.parse_product(args)

    countries = [name.lower() for name in args.network]

    gauges = naaulu.gauge.collect(
        times,
        geometry,
        duration,
        countries,
    )

    coords = naaulu.gauge.get_dataset_coordinates(gauges)
    estimates = naaulu.precip.extract(
        times=times,
        codes=gauges.station.values,
        coords=coords,
        chunk=chunk,
        duration=duration,
        resolution=resolution,
        product=product,
    )

    verification = args.verification

    func = getattr(naaulu.verification, verification)
    results, fig = func(gauges, estimates)

    time_str = "_".join(naaulu.util.format_time(t) for t in times)
    try:
        area_part = naaulu.geography.country_code(area).lower()
    except Exception:
        area_part = area.lower()

    filename = ".".join([
        time_str,
        area_part,
        verification,
        naaulu.util.format_duration(duration),
        naaulu.util.format_distance(resolution),
        product,
        "png",
    ])

    root = naaulu.config.get_archive_dir("verification")
    if naaulu.config.flat():
        filepath = filename
    elif root is not None:
        filepath = naaulu.util.get_path(root, filename)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
    else:
        filepath = None

    if filepath:
        fig.savefig(filepath)
        logger.info(f"saved {filepath}")

    if args.show:
        matplotlib.pyplot.show()
    else:
        matplotlib.pyplot.close(fig)

if __name__ == "__main__":
    main()
