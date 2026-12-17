#!/usr/bin/env python

"""Remove cached inputs and archived products"""

import argparse
import logging
import os
import shutil

import naaulu.config

logger = logging.getLogger(__name__)

# selector -> (root, directory under it). The first six mirror the config
# constants, so a new input or product directory picks up a flag here without
# being edited twice; main and download are the scaffolding caches.
TARGETS = {
    **{name: ("cache", name) for name in naaulu.config.CACHE_SUBDIRS},
    **{name: ("archive", name) for name in naaulu.config.ARCHIVE_SUBDIRS},
    "main": ("cache", "main"),
    "download": ("cache", "download"),
    # baked into the image and re-seeded by entrypoint.sh on every start, so it
    # is opt-in like the rest: it never grows and never needs reclaiming
    "boundaries": ("cache", "boundaries"),
}

DESCRIPTION = """Remove naaulu's stored data; a selector is required.

  <cache>    NAAULU_CACHE    default ~/.cache/naaulu
  <archive>  NAAULU_ARCHIVE  default ~/.local/share/naaulu"""


def _clean(path, label):
    """Remove path when it exists, saying which directory went."""
    if os.path.exists(path):
        shutil.rmtree(path)
        logger.info(f"cleaned {label}: {path}")
    else:
        logger.info(f"{label} does not exist: {path}")


def main():
    """Remove the selected cache and archive directories."""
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
    archive_root = naaulu.config.get_archive_dir()
    if archive_root is None:
        logger.info("archive is disabled, skipping the output products")

    for name in selected:
        root, subdir = TARGETS[name]
        base = cache_root if root == "cache" else archive_root
        if base is None:
            continue
        _clean(os.path.join(base, subdir), f"{name} directory")


if __name__ == "__main__":
    main()
