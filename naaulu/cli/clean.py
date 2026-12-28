#!/usr/bin/env python

"""Remove cached inputs and stored data"""

import argparse
import logging
import os
import shutil

import naaulu.config

logger = logging.getLogger(__name__)

# selector -> (root, directory under it). The first five mirror DATA_SUBDIRS;
# main, download, boundaries and ghcnh are cache scaffolding.
TARGETS = {
    **{name: ("data", name) for name in naaulu.config.DATA_SUBDIRS},
    "main": ("cache", "main"),
    "download": ("cache", "download"),
    "ghcnh": ("cache", "ghcnh"),
    # baked into the image and re-seeded by entrypoint.sh on every start, so it
    # is opt-in like the rest: it never grows and never needs reclaiming
    "boundaries": ("cache", "boundaries"),
}

DESCRIPTION = """Remove naaulu's stored data; a selector is required.

  <cache>    NAAULU_CACHE    default ~/.cache/naaulu
  <data>     NAAULU_DATA     default ~/.local/share/naaulu"""


def _clean(path, label):
    """Remove path when it exists, saying which directory went."""
    if os.path.exists(path):
        shutil.rmtree(path)
        logger.info(f"cleaned {label}: {path}")
    else:
        logger.info(f"{label} does not exist: {path}")


def main():
    """Remove the selected cache and data directories."""
    parser = argparse.ArgumentParser(
        description=DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--log",
        help="log level [critical, error, warning, info, debug]",
        type=str,
        default="warning",
    )
    parser.add_argument("--all", action="store_true", help="every directory below")
    for name, (root, subdir) in TARGETS.items():
        help_text = f"<{root}>/{subdir}"
        if name == "boundaries":
            help_text += " (baked into the image, re-seeded on start)"
        parser.add_argument(f"--{name}", action="store_true", help=help_text)

    args = parser.parse_args()

    naaulu.config.setup_logging(args.log)

    selected = [name for name in TARGETS if getattr(args, name)]
    if args.all:
        selected = list(TARGETS)
    if not selected:
        parser.error("choose what to clean: --all, or one or more of "
                     + " ".join(f"--{name}" for name in TARGETS))

    # join onto the roots rather than the per-directory accessors: those create
    # what they return, and a clean must not invent a directory to remove
    cache_root = naaulu.config.get_cache_dir()
    data_root = naaulu.config.get_data_dir()

    for name in selected:
        root, subdir = TARGETS[name]
        base = cache_root if root == "cache" else data_root
        _clean(os.path.join(base, subdir), f"{name} directory")


if __name__ == "__main__":
    main()
