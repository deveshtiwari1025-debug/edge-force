"""EdgeForge unified command-line interface.

Usage:
    edgeforge recommend [--profile NAME] [--json]
    edgeforge bench <model> [--ctx N] [--ngl N] [--tokens N] [--json]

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
from runner.bench import (
    DEFAULT_CTX,
    DEFAULT_MAX_TOKENS,
    DEFAULT_PROMPT,
    BenchError,
    format_bench,
    run_benchmark,
)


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

    bench = sub.add_parser(
        "bench",
        help="measure load time, time to first token, tokens/sec, peak RAM "
             "and VRAM for a model",
        description="Run a real benchmark on the live machine (never a "
                    "simulated profile), save a JSON record in benchmarks/, "
                    "and print the measured numbers next to the B1 estimate. "
                    "Missing llama.cpp binary or model file -> clear message "
                    "and error exit; nothing is downloaded or faked.",
    )
    bench.add_argument(
        "model",
        help="catalog model id, catalog filename, or path to a local .gguf "
             "file",
    )
    bench.add_argument(
        "--ctx", type=int, default=DEFAULT_CTX,
        help=f"context size to start llama-server with (default: "
             f"{DEFAULT_CTX})",
    )
    bench.add_argument(
        "--ngl", type=int, default=None,
        help="GPU layers to offload (default: estimator's gpu_layers for the "
             "live machine; 0 for non-catalog files)",
    )
    bench.add_argument(
        "--tokens", type=int, default=DEFAULT_MAX_TOKENS,
        help=f"maximum tokens to generate (default: {DEFAULT_MAX_TOKENS})",
    )
    bench.add_argument(
        "--prompt", default=DEFAULT_PROMPT,
        help="prompt sent to the model",
    )
    bench.add_argument(
        "--threads", type=int, default=None,
        help="CPU threads (default: detected logical cores)",
    )
    bench.add_argument(
        "--llama-bin", metavar="PATH", default=None,
        help="path to llama-server binary (default: bin/llama-server.exe or "
             "bin/llama-server)",
    )
    bench.add_argument(
        "--out-dir", metavar="DIR", default=None,
        help="directory for benchmark JSON files (default: benchmarks/)",
    )
    bench.add_argument(
        "--json", action="store_true",
        help="print the benchmark record as JSON instead of text",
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


def _cmd_bench(args: argparse.Namespace) -> int:
    try:
        record = run_benchmark(
            args.model,
            ctx=args.ctx,
            ngl=args.ngl,
            max_tokens=args.tokens,
            prompt=args.prompt,
            threads=args.threads,
            llama_bin=args.llama_bin,
            out_dir=args.out_dir,
        )
    except BenchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(record, indent=2))
    else:
        print(format_bench(record))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "recommend":
        return _cmd_recommend(args)
    if args.command == "bench":
        return _cmd_bench(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
