#!/usr/bin/env python

"""Merge rainfall estimates with rain gauge measurements"""

import argparse
import logging
import traceback

import naaulu.config
import naaulu.errors
import naaulu.gauge
import naaulu.geography
import naaulu.merge
import naaulu.precip

logger = logging.getLogger(__name__)


def main():
    """Merge gauges into the rainfall estimates of each tile and save them."""
    parser = argparse.ArgumentParser(description="Gauge merging")

    naaulu.config.add_time_args(parser)
    naaulu.config.add_spatial_args(parser)
    naaulu.config.add_product_args(parser)
    naaulu.config.add_system_args(parser)
    naaulu.config.add_network_args(parser)

    args = parser.parse_args()

    naaulu.config.setup_logging(args.log)
    naaulu.config.set_no_network(value=args.no_network)

    times, step = naaulu.config.parse_times(args)
    area, chunk, geometry = naaulu.config.parse_area(args)
    duration, resolution, product = naaulu.config.parse_product(args)

    countries = [name.lower() for name in args.network]

    tiles = naaulu.geography.chunk_geometry(
        geometry=geometry,
        chunk_width=chunk,
        chunk_height=chunk,
        )

    for time in times:
        try:
            gauges = naaulu.gauge.collect([time], geometry, duration, countries)
            gauges = gauges.isel(time=0)
        except naaulu.errors.NoDataError as error:
            logger.warning(
                f"no gauge data at {time} for duration {duration}: {error}"
            )
            gauges = None
        except ValueError:
            raise
        except Exception:
            logger.debug(traceback.format_exc())
            logger.warning(f"cannot collect gauges at {time}, merging is skipped")
            gauges = None

        rasters = {}
        for tile in tiles:
            try:
                rasters[tile] = naaulu.precip.combine(
                    time=time,
                    tile=tile,
                    duration=duration,
                    resolution=resolution,
                    product=product
                )
            except naaulu.errors.NoDataError as error:
                logger.warning(str(error))
            except Exception as error:
                logger.debug(traceback.format_exc())
                logger.warning(
                    f"cannot read dataset at {time} on tile {tile.bounds}: {error}"
                )

        radar_at_gauge = None
        if gauges is not None and rasters:
            radar_at_gauge = naaulu.merge.radar_at_gauges(
                list(rasters.values()), gauges
            )

        for tile, dataset in rasters.items():
            try:
                dataset = naaulu.merge.edk(
                    dataset, gauges, radar_at_gauge=radar_at_gauge
                )
                naaulu.precip.save(dataset)
            except Exception as error:
                logger.debug(traceback.format_exc())
                logger.warning(
                    f"failed to merge dataset at {time} on tile {tile.bounds}: {error}"
                )


if __name__ == "__main__":
    main()
