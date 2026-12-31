"""EdgeForge - model fit estimator v2.

Estimates whether a model fits on the detected (or simulated) hardware.
Every result is an ESTIMATE and carries ``"estimate": True``.

Memory model (see docs/estimator.md for a plain-words explanation and a
worked example done by hand):

    weights       = parameters x bits_per_weight / 8
    KV cache      = 2 x layers x context x kv_heads x head_dim x bytes_per_element
    runtime       = RUNTIME_OVERHEAD_GB
    total memory  = weights + KV cache + runtime overhead

* MoE models: ALL experts (total parameters) must fit in memory, while speed
  depends on the active parameters per token. Both are reported.
* Partial GPU offload: layers are split between VRAM and system RAM.
* Apple Silicon unified memory: CPU and GPU share one memory pool.

Units: "GB" here means GiB (1024^3 bytes), matching how nvidia-smi and OS
memory tools report sizes.

Usage:
    from catalog.fit_estimator import estimate_model, estimate_all

    hardware = detect_hardware(profile="laptop-16gb-4gb-vram").to_dict()
    for r in estimate_all(hardware):
        print(r["model_id"], r["verdict"])

CLI:
    python -m catalog.fit_estimator --profile laptop-16gb-4gb-vram
    python -m catalog.fit_estimator --profile laptop-16gb-4gb-vram \
        --model phi-3-mini-4k-instruct --quant Q4_K_M --context 4096
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

# Path to the user-editable catalog (relative to project root).
_CATALOG_PATH = os.path.join(os.path.dirname(__file__), "catalog.json")

BYTES_PER_GB = 1024 ** 3
PARAMETERS_PER_B = 1_000_000_000  # 1B = 10^9 parameters

# Usable VRAM: hardware detection already reports vram_usable_mb as 90% of
# total VRAM (10% reserved for the display/system). Kept here for reference.
VRAM_RESERVE_FRACTION = 0.90

# System RAM reserve: plan with 90% of total RAM and leave 10% for the OS,
# the desktop, and other applications.
RAM_RESERVE_FRACTION = 0.90

# Runtime overhead: 0.5 GB (512 MiB) counted once against system RAM.
# Why: llama.cpp needs host compute buffers (logits and attention scratch),
# the llama-server process itself, and Python/OS working memory. GPU-side
# context and compute buffers are covered by the 10% VRAM reserve already
# applied by hardware detection (vram_usable_mb).
RUNTIME_OVERHEAD_GB = 0.5

# KV cache is stored in fp16 by default: 2 bytes per element for K and V.
KV_CACHE_BYTES_PER_ELEMENT = 2

# Effective bits per weight for common llama.cpp GGUF quantization types.
# These are typical averages, not nominal bit widths: block-scale metadata
# and embedding/output tensors kept at higher precision push the effective
# value slightly above the nominal bits (e.g. Q4_K_M is ~4.8, not exactly 4).
QUANT_BITS_PER_WEIGHT = {
    "Q2_K": 2.6,
    "Q3_K_M": 3.9,
    "Q4_K_M": 4.8,
    "Q5_K_M": 5.7,
    "Q6_K": 6.6,
    "Q8_0": 8.5,
    "F16": 16.0,
}

VERDICT_RUNS_WELL = "Runs well"
VERDICT_OFFLOAD = "Runs with offload, slower"
VERDICT_WONT_FIT = "Won't fit"

_MODE_LABELS = {
    "full_gpu": "full GPU offload",
    "partial_gpu": "partial GPU offload",
    "cpu_only": "CPU only",
    "unified": "unified memory GPU",
    "none": "does not fit",
}

# Smallest context length worth suggesting when a smaller context would fit.
MIN_SUGGESTED_CONTEXT = 64


def load_catalog(path: str = _CATALOG_PATH) -> Dict[str, Any]:
    """Load the model catalog from catalog.json.

    Returns the parsed JSON dict with a "models" list.
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def usable_vram_gb(gpu: Optional[Dict[str, Any]]) -> float:
    """Return usable dedicated VRAM in GB (GiB).

    Hardware detection stores ``vram_usable_mb`` already reduced to 90% of the
    card's total. Unified-memory GPUs (Apple Silicon) have no dedicated VRAM,
    so they return 0.0 and are handled as a shared pool by the estimator.
    """
    if not gpu or gpu.get("unified_memory"):
        return 0.0
    return (gpu.get("vram_usable_mb", 0) or 0) / 1024.0


def usable_ram_gb(hardware: Dict[str, Any]) -> float:
    """Return usable system RAM in GB: 90% of total, 10% reserved for the OS."""
    ram = hardware.get("ram") or {}
    return float(ram.get("total_gb") or 0.0) * RAM_RESERVE_FRACTION


def weights_gb(parameters_b: float, quantization: str) -> float:
    """Model weight memory: parameters x bits per weight / 8, in GiB."""
    if quantization not in QUANT_BITS_PER_WEIGHT:
        known = ", ".join(QUANT_BITS_PER_WEIGHT)
        raise ValueError(
            f"unknown quantization {quantization!r} (known: {known})")
    bits = QUANT_BITS_PER_WEIGHT[quantization]
    return float(parameters_b) * PARAMETERS_PER_B * bits / 8.0 / BYTES_PER_GB


def kv_cache_gb(
    layers: int,
    context_size: int,
    kv_heads: int,
    head_dim: int,
    bytes_per_element: int = KV_CACHE_BYTES_PER_ELEMENT,
) -> float:
    """KV cache size: 2 (K and V) x layers x context x kv_heads x head_dim x bytes."""
    total_bytes = (
        2 * layers * context_size * kv_heads * head_dim * bytes_per_element
    )
    return total_bytes / BYTES_PER_GB


def _round(x: float) -> float:
    return round(float(x), 4)


def _architecture(model: Dict[str, Any]) -> Dict[str, int]:
    """Validate and return the architecture fields needed by the estimator."""
    model_id = model.get("id") or "<unnamed>"
    arch = model.get("architecture")
    if not isinstance(arch, dict):
        raise ValueError(
            f"model {model_id!r}: missing 'architecture' with layers, "
            "kv_heads and head_dim")
    try:
        layers = int(arch.get("layers") or 0)
        kv_heads = int(arch.get("kv_heads") or 0)
        head_dim = int(arch.get("head_dim") or 0)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"model {model_id!r}: architecture layers, kv_heads and "
            "head_dim must be integers") from exc
    if layers <= 0 or kv_heads <= 0 or head_dim <= 0:
        raise ValueError(
            f"model {model_id!r}: architecture needs positive layers, "
            "kv_heads and head_dim")
    return {"layers": layers, "kv_heads": kv_heads, "head_dim": head_dim}


def _parameters(model: Dict[str, Any]) -> tuple[float, float, bool]:
    """Return (total_b, active_b, is_moe) from a catalog entry.

    Dense models only need ``parameters_b``. MoE models add
    ``parameters_total_b`` and ``parameters_active_b`` (or set
    ``parameters_b`` to the total and ``parameters_active_b`` to the active
    count). All experts must fit in memory, so weights use the total.
    """
    model_id = model.get("id") or "<unnamed>"
    total = model.get("parameters_total_b", model.get("parameters_b"))
    try:
        total = float(total)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"model {model_id!r}: missing positive parameters_b") from exc
    if total <= 0:
        raise ValueError(f"model {model_id!r}: missing positive parameters_b")
    active_raw = model.get("parameters_active_b", total)
    try:
        active = float(active_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"model {model_id!r}: parameters_active_b must be a number"
        ) from exc
    if active <= 0 or active > total:
        raise ValueError(
            f"model {model_id!r}: parameters_active_b must be in "
            "(0, total parameters]")
    is_moe = bool(model.get("is_moe", active < total))
    return total, active, is_moe


def _evaluate(
    model: Dict[str, Any],
    hardware: Dict[str, Any],
    quantization: str,
    context_size: int,
) -> Dict[str, Any]:
    """Core fit calculation (no suggestions, no default resolution)."""
    arch = _architecture(model)
    layers = arch["layers"]
    kv_heads = arch["kv_heads"]
    head_dim = arch["head_dim"]
    total_b, active_b, is_moe = _parameters(model)

    if int(context_size) <= 0:
        raise ValueError("context_size must be positive")
    context_size = int(context_size)

    w = weights_gb(total_b, quantization)
    active_w = weights_gb(active_b, quantization)
    kv = kv_cache_gb(layers, context_size, kv_heads, head_dim)
    overhead = RUNTIME_OVERHEAD_GB
    total = w + kv + overhead
    per_layer = (w + kv) / layers  # weights and KV are split per layer

    gpu = hardware.get("gpu")
    unified = bool(gpu and gpu.get("unified_memory"))
    vram = usable_vram_gb(gpu)
    ram = usable_ram_gb(hardware)
    ram_total = float((hardware.get("ram") or {}).get("total_gb") or 0.0)

    if unified:
        if total <= ram:
            verdict = VERDICT_RUNS_WELL
            mode = "unified"
            gpu_layers = layers
            ram_layers = 0
            vram_used = 0.0
            ram_used = total
            detail = (
                f"Unified memory: CPU and GPU share {ram:.2f} GB. Model needs "
                f"{total:.2f} GB (weights {w:.2f} + KV cache {kv:.2f} + "
                f"overhead {overhead:.2f}) -> all {layers} layers can run on "
                "the GPU from shared memory."
            )
        else:
            verdict = VERDICT_WONT_FIT
            mode = "none"
            gpu_layers = 0
            ram_layers = layers
            vram_used = 0.0
            ram_used = total
            detail = (
                f"Unified memory: needs {total:.2f} GB of shared memory "
                f"(weights {w:.2f} + KV cache {kv:.2f} + overhead "
                f"{overhead:.2f}); only {ram:.2f} GB is usable."
            )
    elif vram > 0:
        if w + kv <= vram and overhead <= ram:
            verdict = VERDICT_RUNS_WELL
            mode = "full_gpu"
            gpu_layers = layers
            ram_layers = 0
            vram_used = w + kv
            ram_used = overhead
            detail = (
                f"All {layers} layers fit in {vram:.2f} GB usable VRAM "
                f"(weights {w:.2f} GB + KV cache {kv:.2f} GB); "
                f"{overhead:.2f} GB runtime overhead in RAM."
            )
        else:
            gpu_layers = min(layers, int(vram / per_layer))
            ram_layers = layers - gpu_layers
            if gpu_layers > 0:
                vram_used = gpu_layers * per_layer
                ram_used = ram_layers * per_layer + overhead
                if ram_used <= ram:
                    verdict = VERDICT_OFFLOAD
                    mode = "partial_gpu"
                    ram_txt = (
                        f"{ram_layers} layer stays in RAM"
                        if ram_layers == 1
                        else f"{ram_layers} layers stay in RAM"
                    )
                    detail = (
                        f"{gpu_layers} of {layers} layers fit in {vram:.2f} GB "
                        f"usable VRAM ({vram_used:.2f} GB used); {ram_txt} "
                        f"({ram_used:.2f} GB incl. {overhead:.2f} GB overhead). "
                        "Slower: CPU layers bottleneck generation."
                    )
                else:
                    verdict = VERDICT_WONT_FIT
                    mode = "none"
                    needs = (
                        "the remaining 1 layer needs"
                        if ram_layers == 1
                        else f"the remaining {ram_layers} layers need"
                    )
                    detail = (
                        f"{gpu_layers} of {layers} layers would fit in "
                        f"{vram:.2f} GB usable VRAM, but {needs} "
                        f"{ram_used:.2f} GB RAM (incl. {overhead:.2f} GB "
                        f"overhead); only {ram:.2f} GB is usable."
                    )
            elif total <= ram:
                # GPU is too small for even one layer: fall back to CPU only.
                verdict = VERDICT_OFFLOAD
                mode = "cpu_only"
                gpu_layers = 0
                ram_layers = layers
                vram_used = 0.0
                ram_used = total
                detail = (
                    f"GPU too small for any layer ({vram:.2f} GB usable "
                    f"VRAM): all {layers} layers run on CPU using "
                    f"{total:.2f} GB RAM (weights {w:.2f} + KV cache {kv:.2f} "
                    f"+ overhead {overhead:.2f}); usable RAM {ram:.2f} GB. "
                    "Slower than GPU."
                )
            else:
                verdict = VERDICT_WONT_FIT
                mode = "none"
                gpu_layers = 0
                ram_layers = layers
                vram_used = 0.0
                ram_used = total
                detail = (
                    f"GPU too small for any layer ({vram:.2f} GB usable VRAM) "
                    f"and CPU path needs {total:.2f} GB RAM (weights "
                    f"{w:.2f} + KV cache {kv:.2f} + overhead {overhead:.2f}); "
                    f"only {ram:.2f} GB is usable."
                )
    else:
        if total <= ram:
            verdict = VERDICT_OFFLOAD
            mode = "cpu_only"
            gpu_layers = 0
            ram_layers = layers
            vram_used = 0.0
            ram_used = total
            detail = (
                f"No usable GPU VRAM: all {layers} layers run on CPU using "
                f"{total:.2f} GB RAM (weights {w:.2f} + KV cache {kv:.2f} + "
                f"overhead {overhead:.2f}); usable RAM {ram:.2f} GB. "
                "Slower than GPU."
            )
        else:
            verdict = VERDICT_WONT_FIT
            mode = "none"
            gpu_layers = 0
            ram_layers = layers
            vram_used = 0.0
            ram_used = total
            detail = (
                f"Needs {total:.2f} GB RAM (weights {w:.2f} + KV cache "
                f"{kv:.2f} + overhead {overhead:.2f}); only {ram:.2f} GB is "
                "usable."
            )

    if is_moe:
        detail += (
            f" MoE: all {total_b:g}B parameters must fit in memory "
            f"(weights {w:.2f} GB), but only {active_b:g}B are active per "
            f"token ({active_w:.2f} GB read per token), so speed is closer "
            f"to a dense {active_b:g}B model."
        )

    return {
        "model_id": model.get("id"),
        "name": model.get("name") or model.get("id"),
        "quantization": quantization,
        "quantizations": list(model.get("quantizations") or [quantization]),
        "size_gb": float(model.get("size_gb", 0.0) or 0.0),
        "context_size": context_size,
        "total_layers": layers,
        "gpu_layers": gpu_layers,
        "ram_layers": ram_layers,
        "memory": {
            "weights_gb": _round(w),
            "active_weights_gb": _round(active_w),
            "kv_cache_gb": _round(kv),
            "runtime_overhead_gb": _round(overhead),
            "total_gb": _round(total),
        },
        "moe": is_moe,
        "total_parameters_b": total_b,
        "active_parameters_b": active_b,
        "usable_vram_gb": _round(vram),
        "usable_ram_gb": _round(ram),
        "vram_used_gb": _round(vram_used),
        "ram_used_gb": _round(ram_used),
        "unified_memory": unified,
        "verdict": verdict,
        "mode": mode,
        "detail": detail,
        "suggestions": [],
        # Kept for the desktop UI / llama.cpp -ngl flag.
        "estimated_ngl": gpu_layers,
        "needed_vram_gb": _round(vram_used),
        "system_ram_gb": _round(ram_total),
        "confidence": "medium" if verdict == VERDICT_OFFLOAD else "high",
        "estimate": True,
    }


def _round_down_context(tokens: int) -> int:
    """Round a context length down to a tidy multiple (256, 128, or 64)."""
    if tokens >= 256:
        return (tokens // 256) * 256
    if tokens >= 64:
        return (tokens // 64) * 64
    return tokens


def _suggestions(
    model: Dict[str, Any],
    hardware: Dict[str, Any],
    current_quant: str,
    current_ctx: int,
) -> List[str]:
    """Suggest a lighter quantization or a smaller context for a model that
    does not fit. Returns a non-empty list only when the model won't fit."""
    suggestions: List[str] = []
    current = _evaluate(model, hardware, current_quant, current_ctx)
    arch = _architecture(model)
    layers = arch["layers"]
    kv_heads = arch["kv_heads"]
    head_dim = arch["head_dim"]

    # 1. Lighter quantization: try the highest-quality lighter quant that fits.
    current_bits = QUANT_BITS_PER_WEIGHT[current_quant]
    lighter = sorted(
        (q for q, bits in QUANT_BITS_PER_WEIGHT.items() if bits < current_bits),
        key=lambda q: QUANT_BITS_PER_WEIGHT[q],
        reverse=True,
    )
    for q in lighter:
        candidate = _evaluate(model, hardware, q, current_ctx)
        if candidate["verdict"] != VERDICT_WONT_FIT:
            saved = (current["memory"]["weights_gb"]
                     - candidate["memory"]["weights_gb"])
            suggestions.append(
                f"Use {q} instead of {current_quant}: weights drop from "
                f"{current['memory']['weights_gb']:.2f} GB to "
                f"{candidate['memory']['weights_gb']:.2f} GB (saves "
                f"{saved:.2f} GB) -> {candidate['verdict']} "
                f"({_MODE_LABELS[candidate['mode']]})."
            )
            break

    # 2. Smaller context: largest context that fits the GPU (preferred) or
    #    the RAM budget with weights and runtime overhead accounted for.
    w = current["memory"]["weights_gb"]
    gpu = hardware.get("gpu")
    unified = bool(gpu and gpu.get("unified_memory"))
    vram = usable_vram_gb(gpu)
    ram = usable_ram_gb(hardware)
    kv_per_token = (
        2 * layers * kv_heads * head_dim * KV_CACHE_BYTES_PER_ELEMENT
    ) / BYTES_PER_GB

    max_ctx = 0
    target = ""
    if not unified and vram > 0 and w < vram:
        max_ctx = int((vram - w) / kv_per_token)
        target = f"with all layers in {vram:.2f} GB usable VRAM"
    if max_ctx < MIN_SUGGESTED_CONTEXT:
        budget = ram - RUNTIME_OVERHEAD_GB - w
        if budget > 0:
            max_ctx = int(budget / kv_per_token)
            if unified:
                target = f"in {ram:.2f} GB shared unified memory"
            else:
                target = f"in {ram:.2f} GB usable RAM"
    if max_ctx >= MIN_SUGGESTED_CONTEXT and max_ctx < current_ctx:
        suggested = _round_down_context(min(max_ctx, current_ctx - 1))
        if MIN_SUGGESTED_CONTEXT <= suggested < current_ctx:
            kv_new = kv_cache_gb(layers, suggested, kv_heads, head_dim)
            suggestions.append(
                f"Reduce context from {current_ctx} to {suggested} tokens: "
                f"KV cache shrinks from "
                f"{current['memory']['kv_cache_gb']:.2f} GB to "
                f"{kv_new:.2f} GB and the model fits {target}."
            )

    if not suggestions:
        suggestions.append(
            "This model is too large for this machine at any common "
            "quantization or context length; choose a smaller model."
        )
    return suggestions


def estimate_model(
    model: Dict[str, Any],
    hardware: Dict[str, Any],
    *,
    quantization: Optional[str] = None,
    context_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Estimate whether one model fits on the given hardware.

    ``quantization`` defaults to the model's ``default_quantization`` or the
    first entry in ``quantizations``. ``context_size`` defaults to the model's
    ``context_size``.

    Verdicts:
        * "Runs well" - weights + KV cache fit in usable VRAM (or shared
          unified memory on Apple Silicon).
        * "Runs with offload, slower" - partial GPU offload, or CPU only.
        * "Won't fit" - too large for both VRAM and usable RAM at this
          quantization and context; ``suggestions`` lists lighter
          quantizations / smaller contexts that would fit.
    """
    quant = (
        quantization
        or model.get("default_quantization")
        or (model.get("quantizations") or ["Q4_K_M"])[0]
    )
    ctx = int(
        context_size if context_size is not None
        else (model.get("context_size") or 2048)
    )
    result = _evaluate(model, hardware, quant, ctx)
    if result["verdict"] == VERDICT_WONT_FIT:
        result["suggestions"] = _suggestions(model, hardware, quant, ctx)
    return result


def estimate_all(hardware: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Estimate fit for every model in the catalog."""
    catalog = load_catalog()
    return [estimate_model(m, hardware) for m in catalog.get("models", [])]


def summary(hardware: Dict[str, Any]) -> Dict[str, Any]:
    """Return a high-level summary of fit results (counts by verdict)."""
    results = estimate_all(hardware)
    counts: Dict[str, int] = {}
    for r in results:
        v = r["verdict"]
        counts[v] = counts.get(v, 0) + 1
    return {
        "usable_vram_gb": round(usable_vram_gb(hardware.get("gpu")), 2),
        "usable_ram_gb": round(usable_ram_gb(hardware), 2),
        "total_models": len(results),
        "counts_by_verdict": counts,
        "results": results,
    }


def format_result(result: Dict[str, Any]) -> str:
    """Format one estimate as short human-readable text."""
    mem = result["memory"]
    lines = [
        f"{result['name']} ({result['model_id']}) - "
        f"{result['quantization']}, {result['context_size']} tokens",
        f"  Verdict: {result['verdict']} "
        f"({_MODE_LABELS[result['mode']]})",
        f"  Memory: weights {mem['weights_gb']:.2f} GB + KV cache "
        f"{mem['kv_cache_gb']:.2f} GB + runtime overhead "
        f"{mem['runtime_overhead_gb']:.2f} GB = total {mem['total_gb']:.2f} GB",
    ]
    if result.get("moe"):
        lines.append(
            f"  MoE: {result['total_parameters_b']:g}B total parameters "
            f"(all must fit) | {result['active_parameters_b']:g}B active "
            f"per token ({mem['active_weights_gb']:.2f} GB read per token)"
        )
    lines.append(
        f"  Layers: {result['gpu_layers']} on GPU / "
        f"{result['ram_layers']} in RAM of {result['total_layers']} total"
    )
    lines.append(
        f"  GPU memory: {result['vram_used_gb']:.2f} GB used of "
        f"{result['usable_vram_gb']:.2f} GB usable VRAM"
    )
    if result.get("unified_memory"):
        lines.append(
            f"  Shared memory: {result['ram_used_gb']:.2f} GB used of "
            f"{result['usable_ram_gb']:.2f} GB usable unified memory"
        )
    else:
        lines.append(
            f"  RAM: {result['ram_used_gb']:.2f} GB used of "
            f"{result['usable_ram_gb']:.2f} GB usable"
        )
    lines.append(f"  Detail: {result['detail']}")
    for s in result.get("suggestions") or []:
        lines.append(f"  Suggestion: {s}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m catalog.fit_estimator",
        description="Estimate whether catalog models fit on this machine "
                    "(or on a simulated hardware profile).",
    )
    parser.add_argument("--profile", metavar="NAME",
                        help="simulate hardware from profiles/<NAME>.json "
                             "instead of the live machine")
    parser.add_argument("--model", metavar="ID",
                        help="evaluate one catalog model id instead of all")
    parser.add_argument("--quant", metavar="QUANT",
                        help="quantization to evaluate (default: the model's "
                             "first listed quantization)")
    parser.add_argument("--context", type=int, metavar="TOKENS",
                        help="context length to evaluate (default: the "
                             "model's context_size)")
    parser.add_argument("--json", action="store_true",
                        help="print JSON instead of text")
    args = parser.parse_args(argv)

    from cli.hardware_detect import detect_hardware

    hardware = detect_hardware(profile=args.profile).to_dict()
    models = load_catalog().get("models", [])
    if args.model:
        models = [m for m in models if m.get("id") == args.model]
        if not models:
            print(f"error: model {args.model!r} is not in the catalog",
                  file=sys.stderr)
            return 2

    results = [
        estimate_model(m, hardware, quantization=args.quant,
                       context_size=args.context)
        for m in models
    ]
    if args.json:
        print(json.dumps(results if args.model is None else results[0],
                         indent=2))
    else:
        for i, r in enumerate(results):
            if i:
                print()
            print(format_result(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
