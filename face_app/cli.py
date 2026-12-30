import argparse
import sys
from pathlib import Path
from typing import Sequence

from .plugins import PLUGIN_TYPES, create_plugins
from .runner import discover_videos, process_videos


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Select a video thumbnail frame using one or more face-detection plugins."
    )
    for plugin_type in PLUGIN_TYPES:
        parser.add_argument(
            f"--{plugin_type.name}",
            action="store_true",
            help=f"run the {plugin_type.name} plugin",
        )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        metavar="VIDEO_OR_FOLDER",
        help="video files or folders to scan recursively",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    selected_names = [
        plugin_type.name for plugin_type in PLUGIN_TYPES if getattr(args, plugin_type.name)
    ]

    try:
        videos = discover_videos(args.inputs)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    if not videos:
        print("No supported video files found.", file=sys.stderr)
        return 1

    plugins = create_plugins(selected_names or None)
    return process_videos(videos, plugins, stdout=sys.stdout, stderr=sys.stderr)
