#!/usr/bin/env python3
"""Generate the README benchmark tables from benchmarks/*.json ONLY.

Every number in the README's benchmark tables is read from the JSON records
written by ``edgeforge bench`` (runner/bench.py). Nothing is typed by hand.

Usage:
    python benchmarks/generate_tables.py           # rewrite README tables
    python benchmarks/generate_tables.py --check   # exit 1 if README is stale
"""

import argparse
import glob
import json
import os
import sys
from typing import Any, Dict, List, Optional

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BENCH_DIR)
README_PATH = os.path.join(PROJECT_ROOT, "README.md")

START_MARKER = "<!-- BENCHMARKS_START -->"
END_MARKER = "<!-- BENCHMARKS_END -->"


def load_benchmarks(bench_dir: str = BENCH_DIR) -> List[Dict[str, Any]]:
    """Load every benchmark JSON record from ``bench_dir`` sorted by time."""
    records: List[Dict[str, Any]] = []
    for path in sorted(glob.glob(os.path.join(bench_dir, "*.json"))):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["_file"] = os.path.basename(path)
        records.append(data)
    records.sort(key=lambda r: (r.get("timestamp_utc") or "",
                                r.get("_file") or ""))
    return records


def _num(value: Optional[float], decimals: int) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{decimals}f}"


def render_tables(records: List[Dict[str, Any]]) -> str:
    """Render the measured-performance and estimate-vs-measured tables.

    Pure function of the JSON records: no other data source is consulted.
    """
    lines: List[str] = []
    lines.append(
        f"Generated from {len(records)} benchmark file(s) in `benchmarks/` "
        "by `benchmarks/generate_tables.py`. Do not edit these tables by hand."
    )
    lines.append("")
    if not records:
        lines.append(
            "No benchmark runs recorded yet. Run `edgeforge bench <model>` "
            "to add a real measurement."
        )
        return "\n".join(lines)

    lines.append("### Measured performance")
    lines.append("")
    lines.append(
        "| Model | Quant | Context | GPU layers | Threads | Load time (s) | "
        "Time to first token (s) | Tokens/sec | Tokens | Peak RAM (MB) | "
        "Peak VRAM (MB) | Run (UTC) | Record |"
    )
    lines.append(
        "|-------|-------|---------|------------|---------|---------------|"
        "-------------------------|------------|--------|---------------|"
        "----------------|-----------|--------|"
    )
    for r in records:
        m = r.get("measured") or {}
        row = [
            str(r.get("model_id") or ""),
            str(r.get("quantization") or ""),
            str(r.get("context_size") if r.get("context_size") is not None
                else "n/a"),
            str(r.get("ngl") if r.get("ngl") is not None else "n/a"),
            str(r.get("threads") if r.get("threads") is not None else "n/a"),
            _num(m.get("load_time_s"), 3),
            _num(m.get("time_to_first_token_s"), 3),
            _num(m.get("tokens_per_second"), 1),
            str(m.get("total_tokens") if m.get("total_tokens") is not None
                else "n/a"),
            _num(m.get("peak_ram_mb"), 1),
            _num(m.get("peak_vram_mb"), 1),
            str(r.get("timestamp_utc") or "n/a"),
            f"`{r.get('_file', '')}`",
        ]
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    lines.append("### Estimate vs measured (B1 accuracy)")
    lines.append("")
    lines.append(
        "| Model | Quant | Estimate verdict | Est. VRAM used (GB) | "
        "Measured VRAM above baseline (GB) | VRAM error (GB) | "
        "VRAM error (%) | Est. total memory (GB) | "
        "Measured peak RAM + VRAM (GB) | Total error (GB) | "
        "Total error (%) |"
    )
    lines.append(
        "|-------|-------|------------------|---------------------|"
        "-----------------------------------|-----------------|"
        "----------------|------------------------|"
        "-------------------------------|------------------|"
        "-----------------|"
    )
    for r in records:
        c = r.get("estimate_vs_measured") or {}
        e = r.get("estimate") or {}
        row = [
            str(r.get("model_id") or ""),
            str(r.get("quantization") or ""),
            str(e.get("verdict") or "n/a"),
            _num(c.get("estimated_vram_used_gb"), 2),
            _num(c.get("measured_vram_used_gb"), 2),
            _num(c.get("vram_error_gb"), 2),
            _num(c.get("vram_error_pct"), 1),
            _num(c.get("estimated_total_gb"), 2),
            _num(c.get("measured_total_gb"), 2),
            _num(c.get("total_error_gb"), 2),
            _num(c.get("total_error_pct"), 1),
        ]
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    lines.append(
        "Notes: measurements come from real runs on the live machine recorded "
        "in each JSON file (never simulated). Load time = llama-server start "
        "to HTTP ready; time to first token = request to first streamed "
        "token; peak RAM = llama-server process working set; peak VRAM = "
        "`nvidia-smi memory.used` sampled every 0.5 s (whole GPU, includes "
        "other apps). A GPU layers value of 0 means the run executed on CPU "
        "only (for example --ngl 0, or no GPU backend was available). "
        "Estimate comparisons subtract the idle VRAM baseline captured before "
        "each run. Positive error = measured above estimate."
    )
    return "\n".join(lines)


def build_block(records: List[Dict[str, Any]]) -> str:
    """Return the full marker-to-marker README block for ``records``."""
    return (
        START_MARKER + "\n" + render_tables(records) + "\n" + END_MARKER
    )


def _extract_block(text: str) -> Optional[str]:
    start = text.find(START_MARKER)
    end = text.find(END_MARKER)
    if start == -1 or end == -1 or end < start:
        return None
    return text[start:end + len(END_MARKER)]


def replace_block(text: str, block: str) -> str:
    """Replace the content between the benchmark markers (inclusive)."""
    start = text.find(START_MARKER)
    end = text.find(END_MARKER)
    if start == -1 or end == -1 or end < start:
        raise ValueError(
            f"README is missing {START_MARKER} / {END_MARKER} markers")
    end += len(END_MARKER)
    return text[:start] + block + text[end:]


def check_readme(
    readme_path: str = README_PATH, bench_dir: str = BENCH_DIR
) -> bool:
    """True if the README benchmark block matches the JSON records."""
    with open(readme_path, "r", encoding="utf-8") as f:
        text = f.read()
    expected = build_block(load_benchmarks(bench_dir))
    return _extract_block(text) == expected


def update_readme(
    readme_path: str = README_PATH, bench_dir: str = BENCH_DIR
) -> int:
    """Rewrite the README benchmark block from the JSON records."""
    records = load_benchmarks(bench_dir)
    with open(readme_path, "r", encoding="utf-8") as f:
        text = f.read()
    updated = replace_block(text, build_block(records))
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(updated)
    return len(records)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate README benchmark tables from benchmarks/*.json."
    )
    parser.add_argument(
        "--check", action="store_true",
        help="verify README tables match benchmarks/*.json; exit 1 if stale",
    )
    parser.add_argument("--readme", default=README_PATH,
                        help="path to README.md (default: repo README.md)")
    parser.add_argument("--bench-dir", default=BENCH_DIR,
                        help="directory holding benchmark JSON files")
    args = parser.parse_args(argv)

    if args.check:
        if check_readme(args.readme, args.bench_dir):
            print("README benchmark tables are up to date.")
            return 0
        print(
            "README benchmark tables are stale. Run: "
            "python benchmarks/generate_tables.py",
            file=sys.stderr,
        )
        return 1

    count = update_readme(args.readme, args.bench_dir)
    print(
        f"Updated benchmark tables in {args.readme} from {count} "
        "benchmark record(s)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
