"""EdgeForge unified command-line interface.

Usage:
    edgeforge recommend [--profile NAME] [--json]

Launchers:
    ./edgeforge ...                  (Git Bash, Linux, macOS - repo root)
    edgeforge.cmd ...                (Windows CMD / PowerShell - repo root)
    python -m cli.edgeforge ...      (any platform)

`edgeforge` with no arguments prints help.
"""

import argparse
import json
import sys
from typing import List, Optional

from catalog.recommend import format_recommendation, recommend
from cli.hardware_detect import detect_hardware, list_profiles


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="edgeforge",
        description="EdgeForge command line: recommend the best catalog "
                    "model for this machine.",
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    rec = sub.add_parser(
        "recommend",
        help="pick the best catalog model and quantization for this machine",
        description="Pick the best catalog model and quantization that fits "
                    "this machine (detected or simulated) and print why.",
    )
    rec.add_argument(
        "--profile", metavar="NAME",
        help="simulate hardware from profiles/<NAME>.json instead of "
             "detecting the live machine (see --list-profiles on "
             "cli/hardware_detect.py)",
    )
    rec.add_argument(
        "--json", action="store_true",
        help="print the full recommendation as JSON instead of text",
    )
    return parser


def _load_hardware(profile: Optional[str]):
    try:
        return detect_hardware(profile=profile).to_dict(), None
    except FileNotFoundError:
        available = ", ".join(list_profiles()) or "(none)"
        return None, (
            f"error: unknown profile {profile!r}. Available profiles: "
            f"{available}"
        )
    except (ValueError, OSError) as exc:
        return None, f"error: could not load hardware: {exc}"


def _cmd_recommend(args: argparse.Namespace) -> int:
    hardware, error = _load_hardware(args.profile)
    if error:
        print(error, file=sys.stderr)
        return 2
    result = recommend(hardware)
    result["profile"] = args.profile or "live"
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_recommendation(result, profile=args.profile))
    return 0 if result.get("recommended") is not None else 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "recommend":
        return _cmd_recommend(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
