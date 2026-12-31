"""EdgeForge - real benchmark runner (`edgeforge bench <model>`).

Starts the llama.cpp server on the LIVE machine, sends one fixed chat prompt,
measures real performance, compares it with the B1 fit estimator, and saves
a JSON record under ``benchmarks/``.

Measured values (never faked):
  * load time         - llama-server subprocess start until HTTP ready
  * time to first token - HTTP request start until first streamed token
  * tokens per second - generated tokens / generation time
  * total tokens, generation time, response text
  * peak RAM          - llama-server process working set
  * peak VRAM         - nvidia-smi memory.used (whole GPU, sampled every 0.5 s),
                        plus the idle baseline captured before the run

If the llama.cpp binary or the model file is missing, this module raises
``BenchError`` with a clear message; the CLI prints it and exits non-zero.
It never downloads anything and never invents numbers.

Usage:
    from runner.bench import run_benchmark, format_bench, BenchError
    record = run_benchmark("tinyllama-1.1b-chat", ctx=2048)
"""

import copy
import json
import os
import re
import socket
import subprocess
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional

from catalog.fit_estimator import estimate_model, load_catalog
from cli.hardware_detect import detect_hardware
from runner.llama_runner import LlamaRunner

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_CTX = 2048
DEFAULT_MAX_TOKENS = 48
DEFAULT_PROMPT = "Explain what a KV cache is in one sentence."
DEFAULT_LLAMA_BIN_NAMES = ("llama-server.exe", "llama-server")

_UNSET = object()


class BenchError(Exception):
    """A benchmark could not run (missing binary/model, startup or inference)."""


def find_llama_binary(
    *,
    project_root: str = PROJECT_ROOT,
    override: Optional[str] = None,
) -> str:
    """Return the path to an existing llama-server binary, or raise BenchError.

    Never downloads. Checks ``bin/llama-server.exe`` and ``bin/llama-server``
    under the project root, or an explicit override path.
    """
    if override:
        if os.path.isfile(override):
            return os.path.abspath(override)
        raise BenchError(
            f"llama.cpp server binary is missing: {override!r} does not exist. "
            "Download it first: python runner/download.py --llama"
        )
    for name in DEFAULT_LLAMA_BIN_NAMES:
        path = os.path.join(project_root, "bin", name)
        if os.path.isfile(path):
            return path
    expected = os.path.join(
        "bin", "llama-server.exe" if os.name == "nt" else "llama-server")
    raise BenchError(
        f"llama.cpp server binary is missing: expected {expected}. "
        "Download it first: python runner/download.py --llama"
    )


def resolve_model(
    model_arg: str,
    *,
    project_root: str = PROJECT_ROOT,
    catalog: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Resolve a catalog id, catalog filename, or local .gguf path.

    Returns ``{"model_id", "name", "path", "catalog_entry"}`` where
    ``catalog_entry`` is the catalog dict (or None for an unknown local file).
    Raises BenchError with a clear message if the file is missing.
    """
    if catalog is None:
        catalog = load_catalog()
    models = catalog.get("models", [])

    entry = next(
        (m for m in models
         if m.get("id") == model_arg or m.get("filename") == model_arg),
        None,
    )
    if entry is not None:
        rel_path = os.path.join("models", entry["filename"])
        path = os.path.join(project_root, rel_path)
        if not os.path.isfile(path):
            raise BenchError(
                f"Model {entry['id']!r} is not downloaded: expected "
                f"{rel_path}. Download it first: python runner/download.py "
                f"{entry['id']} (or pass a path to a local .gguf file)."
            )
        return {
            "model_id": entry["id"],
            "name": entry.get("name") or entry["id"],
            "path": path,
            "catalog_entry": entry,
        }

    if os.path.isfile(model_arg):
        path = os.path.abspath(model_arg)
        base = os.path.basename(path)
        matched = next(
            (m for m in models if m.get("filename") == base), None)
        if matched is not None:
            return {
                "model_id": matched["id"],
                "name": matched.get("name") or matched["id"],
                "path": path,
                "catalog_entry": matched,
            }
        stem = os.path.splitext(base)[0]
        return {
            "model_id": stem,
            "name": stem,
            "path": path,
            "catalog_entry": None,
        }

    if model_arg.lower().endswith(".gguf"):
        raise BenchError(f"Model file not found: {model_arg}")
    known = ", ".join(m.get("id", "?") for m in models)
    raise BenchError(
        f"Model not found: {model_arg!r}. Use a catalog model id "
        f"({known}), a catalog filename, or a path to a local .gguf file."
    )


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _llama_gpu_devices(binary: str) -> Optional[int]:
    """Return the number of GPU devices llama-server reports, or None.

    Runs ``llama-server --list-devices``. A CUDA build without its CUDA
    runtime DLLs prints ``Available devices: (none)`` and silently runs on
    CPU even when ``--ngl`` > 0; returning 0 lets the benchmark catch that
    instead of reporting a fake GPU-offloaded run.
    """
    try:
        out = subprocess.run(
            [binary, "--list-devices"],
            capture_output=True, text=True, timeout=15,
            cwd=os.path.dirname(os.path.abspath(binary)) or None,
        )
        if out.returncode != 0:
            return None
        devices = 0
        in_list = False
        for line in out.stdout.splitlines():
            if "Available devices:" in line:
                in_list = True
                continue
            if not in_list:
                continue
            stripped = line.strip()
            if not stripped:
                continue
            if stripped == "(none)":
                return 0
            devices += 1
        return devices
    except Exception:
        return None


def _estimate_for_ngl(
    entry: Dict[str, Any],
    hardware: Dict[str, Any],
    quantization: str,
    ctx: int,
    ngl: int,
) -> Dict[str, Any]:
    """B1 estimate adjusted to the actual --ngl used for the benchmark.

    For the default ngl (the estimator's gpu_layers) this is just
    estimate_model(). For an explicit override:
      * ngl <= 0  -> estimate as CPU-only (no GPU in the hardware copy)
      * partial   -> split weights + KV cache by ngl / total layers
    so the estimate-vs-measured table compares like with like.
    """
    est = estimate_model(
        entry, hardware, quantization=quantization, context_size=ctx)
    layers = est["total_layers"]
    gpu_layers = max(0, min(int(ngl), layers))
    if gpu_layers == est["gpu_layers"]:
        return est
    if gpu_layers == 0:
        hw_no_gpu = dict(hardware)
        hw_no_gpu["gpu"] = None
        return estimate_model(
            entry, hw_no_gpu, quantization=quantization, context_size=ctx)

    adjusted = copy.deepcopy(est)
    mem = adjusted["memory"]
    per_layer = (mem["weights_gb"] + mem["kv_cache_gb"]) / layers
    vram_used = round(gpu_layers * per_layer, 4)
    ram_used = round(
        (layers - gpu_layers) * per_layer + mem["runtime_overhead_gb"], 4)
    adjusted["gpu_layers"] = gpu_layers
    adjusted["ram_layers"] = layers - gpu_layers
    adjusted["vram_used_gb"] = vram_used
    adjusted["ram_used_gb"] = ram_used
    adjusted["estimated_ngl"] = gpu_layers
    adjusted["needed_vram_gb"] = vram_used
    if gpu_layers >= layers:
        adjusted["verdict"] = "Runs well"
        adjusted["mode"] = (
            "unified" if adjusted.get("unified_memory") else "full_gpu")
    else:
        adjusted["verdict"] = "Runs with offload, slower"
        adjusted["mode"] = "partial_gpu"
    adjusted["detail"] = (
        f"Adjusted for benchmark --ngl {ngl}: {gpu_layers} of {layers} layers "
        f"on GPU ({vram_used:.2f} GB VRAM), {layers - gpu_layers} in RAM "
        f"({ram_used:.2f} GB incl. {mem['runtime_overhead_gb']:.2f} GB "
        "overhead)."
    )
    return adjusted


def _nvidia_vram_used_mb() -> Optional[float]:
    """Return current total GPU VRAM used (MB) via nvidia-smi, or None."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if out.returncode == 0:
            lines = out.stdout.strip().splitlines()
            if lines:
                return float(lines[0])
    except Exception:
        pass
    return None


def _error_pct(measured: float, estimated: float) -> Optional[float]:
    if not estimated:
        return None
    return round((measured - estimated) / estimated * 100.0, 1)


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._")
    return cleaned or "model"


def _hardware_block(hw: Dict[str, Any]) -> Dict[str, Any]:
    gpu = hw.get("gpu") or None
    cpu = hw.get("cpu") or {}
    ram = hw.get("ram") or {}
    return {
        "os": (hw.get("os") or {}).get("name"),
        "cpu": (cpu.get("name") or "unknown").strip() or "unknown",
        "cpu_physical_cores": cpu.get("physical_cores"),
        "cpu_logical_cores": cpu.get("logical_cores"),
        "ram_total_gb": round(float(ram.get("total_gb") or 0.0), 2),
        "gpu": gpu.get("name") if gpu else None,
        "vram_total_mb": gpu.get("vram_total_mb") if gpu else None,
        "vram_usable_mb": gpu.get("vram_usable_mb") if gpu else None,
        "unified_memory": bool(gpu.get("unified_memory")) if gpu else False,
    }


def _estimate_block(estimate: Dict[str, Any]) -> Dict[str, Any]:
    mem = estimate["memory"]
    return {
        "verdict": estimate["verdict"],
        "mode": estimate["mode"],
        "gpu_layers": estimate["gpu_layers"],
        "ram_layers": estimate["ram_layers"],
        "weights_gb": mem["weights_gb"],
        "kv_cache_gb": mem["kv_cache_gb"],
        "runtime_overhead_gb": mem["runtime_overhead_gb"],
        "total_gb": mem["total_gb"],
        "vram_used_gb": estimate["vram_used_gb"],
        "ram_used_gb": estimate["ram_used_gb"],
        "moe": estimate["moe"],
        "total_parameters_b": estimate["total_parameters_b"],
        "active_parameters_b": estimate["active_parameters_b"],
        "estimate": True,
    }


def _comparison(
    estimate: Dict[str, Any],
    measured: Dict[str, Any],
) -> Dict[str, Any]:
    """Estimate vs measured comparison for the memory breakdown (B1 accuracy)."""
    est_vram = float(estimate["vram_used_gb"])
    est_total = float(estimate["memory"]["total_gb"])
    above_mb = measured.get("peak_vram_above_baseline_mb")
    if above_mb is None:
        above_mb = measured.get("peak_vram_mb") or 0.0
    measured_vram = round(float(above_mb) / 1024.0, 4)
    measured_total = round(
        (float(measured["peak_ram_mb"]) + float(above_mb)) / 1024.0, 4)
    vram_err = round(measured_vram - est_vram, 4)
    total_err = round(measured_total - est_total, 4)
    return {
        "estimated_vram_used_gb": round(est_vram, 4),
        "measured_vram_used_gb": measured_vram,
        "vram_error_gb": vram_err,
        "vram_error_pct": _error_pct(measured_vram, est_vram),
        "estimated_total_gb": round(est_total, 4),
        "measured_total_gb": measured_total,
        "total_error_gb": total_err,
        "total_error_pct": _error_pct(measured_total, est_total),
    }


def run_benchmark(
    model_arg: str,
    *,
    ctx: int = DEFAULT_CTX,
    ngl: Optional[int] = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    prompt: str = DEFAULT_PROMPT,
    threads: Optional[int] = None,
    llama_bin: Optional[str] = None,
    out_dir: Optional[str] = None,
    project_root: Optional[str] = None,
    hardware: Optional[Dict[str, Any]] = None,
    catalog: Optional[Dict[str, Any]] = None,
    runner_factory: Optional[Callable[[str], Any]] = None,
    device_probe: Optional[Callable[[str], Optional[int]]] = None,
    vram_baseline_mb: Any = _UNSET,
) -> Dict[str, Any]:
    """Run one real benchmark and save its JSON record; return the record.

    ``hardware``, ``catalog``, ``runner_factory`` and ``vram_baseline_mb``
    exist for tests; the CLI passes none of them (it always uses the live
    machine, the real binary and the real runner).
    """
    root = project_root or PROJECT_ROOT
    if ctx <= 0:
        raise BenchError("--ctx must be a positive number of tokens")
    if max_tokens <= 0:
        raise BenchError("--tokens must be a positive number of tokens")

    binary = find_llama_binary(project_root=root, override=llama_bin)
    resolved = resolve_model(model_arg, project_root=root, catalog=catalog)
    entry = resolved["catalog_entry"]

    if hardware is None:
        hardware = detect_hardware().to_dict()

    devices = (device_probe or _llama_gpu_devices)(binary)

    if entry is not None:
        quantization = (
            entry.get("default_quantization")
            or (entry.get("quantizations") or ["Q4_K_M"])[0]
        )
        base_estimate = estimate_model(
            entry, hardware, quantization=quantization, context_size=ctx)
        default_ngl = int(base_estimate["gpu_layers"])
    else:
        quantization = "unknown"
        base_estimate = None
        default_ngl = 0

    if ngl is None:
        ngl = default_ngl
    ngl = int(ngl)
    if ngl < 0:
        raise BenchError("--ngl must be 0 or a positive layer count")
    if ngl > 0 and devices == 0:
        raise BenchError(
            "llama.cpp has no GPU backend available: `llama-server "
            "--list-devices` reports '(none)'. The binary may be missing its "
            "CUDA runtime DLLs, so it would run on CPU even with --ngl "
            f"{ngl}. Re-download llama.cpp (python runner/download.py "
            "--llama) or run with --ngl 0 to benchmark CPU only."
        )
    estimate = (
        _estimate_for_ngl(entry, hardware, quantization, ctx, ngl)
        if entry is not None else None
    )
    if threads is None:
        cpu = hardware.get("cpu") or {}
        threads = int(cpu.get("logical_cores") or 0) or (os.cpu_count() or 4)

    port = _find_free_port()
    if vram_baseline_mb is _UNSET:
        vram_baseline_mb = _nvidia_vram_used_mb()

    if runner_factory is None:
        def runner_factory(bin_path: str) -> LlamaRunner:
            return LlamaRunner(bin_path=bin_path)

    runner = runner_factory(binary)
    start_result = runner.start(
        model_path=resolved["path"],
        ngl=int(ngl),
        ctx=int(ctx),
        threads=int(threads),
        port=port,
        timeout_s=120,
    )
    if not getattr(start_result, "success", False):
        error = getattr(start_result, "error", None) or "unknown error"
        raise BenchError(f"llama-server failed to start: {error}")

    text_parts = []
    metrics = None
    try:
        for piece, final_metrics in runner.chat_stream(
            prompt, port=port, n_predict=int(max_tokens), temperature=0.0,
        ):
            if final_metrics is None:
                if piece:
                    text_parts.append(piece)
            else:
                metrics = final_metrics
    except Exception as exc:
        raise BenchError(f"benchmark inference failed: {exc}") from exc
    finally:
        try:
            runner.stop()
        except Exception:
            pass

    text = "".join(text_parts)
    if metrics is None:
        raise BenchError("benchmark inference returned no metrics")
    if text.startswith("Error:") or int(metrics.total_tokens or 0) <= 0:
        detail = text or "no tokens were generated"
        raise BenchError(f"benchmark inference failed: {detail}")

    peak_vram_mb = round(float(metrics.peak_vram_mb or 0.0), 1)
    baseline = None if vram_baseline_mb is None else round(
        float(vram_baseline_mb), 1)
    if peak_vram_mb > 0 and baseline is not None:
        above_baseline_mb = round(max(0.0, peak_vram_mb - baseline), 1)
    elif peak_vram_mb > 0:
        above_baseline_mb = peak_vram_mb
    else:
        above_baseline_mb = 0.0

    measured = {
        "load_time_s": round(float(start_result.startup_time_s or 0.0), 3),
        "time_to_first_token_s": round(float(metrics.load_time_s or 0.0), 3),
        "generation_time_s": round(float(metrics.generation_time_s or 0.0), 3),
        "tokens_per_second": round(float(metrics.tokens_per_second or 0.0), 1),
        "total_tokens": int(metrics.total_tokens or 0),
        "peak_ram_mb": round(float(metrics.peak_ram_mb or 0.0), 1),
        "peak_vram_mb": peak_vram_mb,
        "gpu_vram_baseline_mb": baseline,
        "peak_vram_above_baseline_mb": above_baseline_mb,
    }

    now = datetime.now(timezone.utc)
    record: Dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_id": resolved["model_id"],
        "model_name": resolved["name"],
        "model_file": os.path.basename(resolved["path"]),
        "quantization": quantization,
        "context_size": int(ctx),
        "ngl": int(ngl),
        "threads": int(threads),
        "max_tokens": int(max_tokens),
        "prompt": prompt,
        "response_text": text,
        "hardware": _hardware_block(hardware),
        "llama_server": {
            "binary": os.path.basename(binary),
            "available_gpu_devices": devices,
        },
        "measured": measured,
        "estimate": (
            _estimate_block(estimate) if estimate is not None else None),
        "estimate_vs_measured": (
            _comparison(estimate, measured)
            if estimate is not None else None),
        "notes": (
            "Measured on the live machine that ran the benchmark (never "
            "simulated hardware). Load time = llama-server start to HTTP "
            "ready; time to first token = request start to first streamed "
            "token; peak RAM = llama-server process working set (psapi on "
            "Windows, RSS on Linux); peak VRAM = nvidia-smi memory.used "
            "sampled every 0.5 s (whole GPU, includes other apps). Estimate "
            "comparisons subtract the idle VRAM baseline captured before the "
            "run; positive error = measured above estimate. Before starting, "
            "`llama-server --list-devices` is checked: a CUDA build whose "
            "CUDA runtime DLLs are missing reports '(none)' and the benchmark "
            "refuses ngl > 0 instead of silently running on CPU."
        ),
    }

    target_dir = out_dir or os.path.join(root, "benchmarks")
    os.makedirs(target_dir, exist_ok=True)
    filename = f"{_slug(resolved['model_id'])}-{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    path = os.path.join(target_dir, filename)
    try:
        rel = os.path.relpath(path, root)
        saved_to = rel.replace("\\", "/")
        if saved_to.startswith(".."):
            saved_to = filename
    except ValueError:
        saved_to = filename
    record["saved_to"] = saved_to
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    return record


def format_bench(record: Dict[str, Any]) -> str:
    """Format a benchmark record as short human-readable text."""
    measured = record["measured"]
    lines = [
        f"Benchmark: {record['model_name']} ({record['model_id']}) - "
        f"{record['quantization']}, {record['context_size']} ctx, "
        f"{record['ngl']} GPU layers, {record['threads']} threads",
        f"Measured: load {measured['load_time_s']:.3f} s | time to first "
        f"token {measured['time_to_first_token_s']:.3f} s | "
        f"{measured['tokens_per_second']:.1f} tok/s "
        f"({measured['total_tokens']} tokens) | peak RAM "
        f"{measured['peak_ram_mb']:.1f} MB | peak VRAM "
        f"{measured['peak_vram_mb']:.1f} MB",
    ]
    est = record.get("estimate")
    if est:
        lines.append(
            f"Estimate: {est['verdict']} ({est['mode']}) - total "
            f"{est['total_gb']:.2f} GB (weights {est['weights_gb']:.2f} + "
            f"KV cache {est['kv_cache_gb']:.2f} + overhead "
            f"{est['runtime_overhead_gb']:.2f}); estimated VRAM used "
            f"{est['vram_used_gb']:.2f} GB"
        )
    else:
        lines.append("Estimate: n/a (model is not in the catalog)")
    cmp_ = record.get("estimate_vs_measured")
    if cmp_:
        vram_pct = cmp_.get("vram_error_pct")
        total_pct = cmp_.get("total_error_pct")
        lines.append(
            "Estimate vs measured: VRAM est "
            f"{cmp_['estimated_vram_used_gb']:.2f} GB vs measured "
            f"{cmp_['measured_vram_used_gb']:.2f} GB "
            f"({cmp_['vram_error_gb']:+.2f} GB"
            + (f", {vram_pct:+.1f}%" if vram_pct is not None else "")
            + "); total est "
            f"{cmp_['estimated_total_gb']:.2f} GB vs measured "
            f"{cmp_['measured_total_gb']:.2f} GB "
            f"({cmp_['total_error_gb']:+.2f} GB"
            + (f", {total_pct:+.1f}%" if total_pct is not None else "")
            + ")"
        )
    else:
        lines.append("Estimate vs measured: n/a")
    lines.append(f"Saved: {record.get('saved_to')}")
    return "\n".join(lines)
