#!/usr/bin/env python

"""Generate plots, animations and 3D renders of rainfall data"""

import argparse
import os
import logging
import traceback

import naaulu.config
import naaulu.errors
import naaulu.gauge
import naaulu.geography
import naaulu.precip
import naaulu.visual


def main():
    """Render figures, movies or 3D views of the rainfall product."""
    parser = argparse.ArgumentParser()

    naaulu.config.add_system_args(parser)
    naaulu.config.add_time_args(parser)
    naaulu.config.add_spatial_args(parser)
    naaulu.config.add_product_args(parser)

    parser.add_argument(
        "--clim", help="colorbar limits", type=float, nargs=2, default=[1, 64]
    )
    parser.add_argument("--movie", help="create an animation", action="store_true")
    parser.add_argument("--show", help="show 2d figure", action="store_true")
    parser.add_argument("--render", help="render in 3d", action="store_true")
    parser.add_argument(
        "--network",
        help=(
            "overlay gauge values for a network key, repeatable "
            "[BEL, BEL_SPW, BEL_VMM, FIN, CZE, EST, EST_CLIM, NLD, "
            "LUX_ASTA, LUX_AGE] "
            "plus the IEM ASOS twins BEL_ASOS, CZE_ASOS, DEU_ASOS, EST_ASOS, "
            "FIN_ASOS, FRA_ASOS, LUX_ASOS, NLD_ASOS; the three "
            "Belgian keys and the two Luxembourgish ones are disjoint and can "
            "be combined. EST is the live Estonian feed, valid for the current "
            "window only; EST_CLIM is its validated climate series (hourly "
            "from 2004, 10-minute from 2011, published the next morning)"
        ),
        action="append", default=[],
    )
    parser.add_argument(
        "--adm",
        help=(
            "map detail: 1 = countries — Natural Earth for both the "
            "borders and the data clip (offline); "
            "2 = countries + the provinces-like tier "
            "(OpenStreetMap end to end, per the country mapping), "
            "3 = adm2 + major cities "
            "[default: 1]"
        ),
        type=int,
        choices=(1, 2, 3),
        default=1,
    )

    args = parser.parse_args()

    naaulu.config.setup_logging(args.log)
    naaulu.config.set_no_network(value=args.no_network)

    logger = logging.getLogger(__name__)
    times, step = naaulu.config.parse_times(args)
    area, chunk, geometry = naaulu.config.parse_area(args)
    duration, resolution, product = naaulu.config.parse_product(args)

    plot_crs = naaulu.visual.get_plot_crs(geometry.bounds)
    tiles = naaulu.geography.chunk_geometry(
        geometry=geometry,
        chunk_width=chunk,
        chunk_height=chunk,
    )

    if args.movie:
        filename = naaulu.visual.path(
            time=times,
            area=area,
            duration=duration,
            resolution=resolution,
            product=product,
            format="mp4"
        )

        container, stream = naaulu.visual.create_movie(filename)

    for time in times:

        datasets = []
        for tile in tiles:
            try:
                dataset = naaulu.precip.get(
                    time=time,
                    tile=tile,
                    duration=duration,
                    resolution=resolution,
                    product=product,
                )
                datasets.append(dataset)
            except naaulu.errors.NoDataError:
                logger.info(f"no data at time {time} for tile {tile}")
            except Exception:
                logger.debug(traceback.format_exc())
                logger.warning(f"cannot get product at time {time} for tile {tile}")

        if args.render:
            naaulu.visual.render(datasets)
            continue

        fig, ax = naaulu.visual.figure()
        cmap, norm = naaulu.visual.get_cmap(*args.clim)

        if not datasets:
            logger.warning("no precipitation data available — showing empty map with gauges only")
        else:
            for dataset in datasets:
                naaulu.visual.plot(ax, plot_crs, dataset, cmap, norm)

        naaulu.visual.add_borders(ax=ax, crs=plot_crs, geom=geometry, chunk_width=chunk, adm=args.adm)
        if args.adm >= 3:
            naaulu.visual.add_cities(ax=ax, crs=plot_crs, geom=geometry, chunk_width=chunk)
        naaulu.visual.add_axis(ax, geometry.bounds, plot_crs)

        naaulu.visual.add_title(fig, time, area, duration, resolution, product)
        naaulu.visual.add_colorbar(fig, ax, cmap, norm)

        if args.network:
            if not naaulu.gauge.can_serve(duration):
                logger.warning(f"gauge overlay not available for duration {duration}")
            else:
                gauge_datasets = {}
                for country in args.network:
                    try:
                        ds = naaulu.gauge.get_network(
                            time=time,
                            duration=duration,
                            country=country,
                        )
                        ds = naaulu.geography.cut(ds, geometry)
                    except ValueError as e:
                        # the network does not serve that duration
                        logger.debug(traceback.format_exc())
                        logger.info(
                            f"no gauge data for {country} at {time} "
                            f"(duration {duration} not available): {e}"
                        )
                        continue
                    except naaulu.errors.NoDataError as e:
                        logger.debug(traceback.format_exc())
                        logger.info(
                            f"no gauge reading for {country} at {time} "
                            f"(duration {duration}): {e}"
                        )
                        continue
                    except Exception as e:
                        logger.debug(traceback.format_exc())
                        logger.warning(f"no gauge data for {country} at {time} (duration {duration} not available): {e}")
                        continue
                    if ds.sizes.get("station", 0) == 0:
                        logger.info(f"{country} returned no stations inside the plot area at {time}")
                        continue
                    gauge_datasets[country] = ds

                if gauge_datasets:
                    naaulu.visual.plot_gauges(ax, plot_crs, gauge_datasets, cmap=cmap, norm=norm)
                else:
                    logger.warning("no gauge stations found in area (no data for requested duration)")

        if args.movie:
            naaulu.visual.add_frame(container, fig)
        else:
            if args.show:
                naaulu.visual.show()
            else:
                filename = naaulu.visual.path(
                    time,
                    area,
                    duration,
                    resolution,
                    product,
                    "png"
                )
                fig.savefig(filename)
                logger.info(f"saved {filename}")

    if args.movie:
        naaulu.visual.close_movie(container)
        logger.info(f"saved {filename}")


if __name__ == "__main__":
    main()
