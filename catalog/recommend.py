"""EdgeForge - model recommender (`edgeforge recommend`).

Picks the best model + quantization from the catalog that fits the machine
(detected or simulated) and explains why.

Ranking policy (in order):
  1. Prefer the best verdict: "Runs well" (full GPU offload or shared unified
     memory) beats "Runs with offload, slower" (partial GPU offload or CPU).
  2. Within "Runs well", prefer the largest model (more parameters generally
     means more capable), then the highest-quality quantization (most bits per
     weight).
  3. Within "Runs with offload, slower", prefer partial GPU offload over CPU
     only, then the largest model, then the highest-quality quantization.
  Models whose verdict is "Won't fit" are never recommended.
  Only quantizations listed in each catalog entry are considered - the
  recommender never invents a quantization that the catalog does not list.

Every memory figure comes from catalog.fit_estimator (estimates, marked
"estimate": true) and uses the same formulas documented in docs/estimator.md.
"""

from typing import Any, Dict, List, Optional

from catalog.fit_estimator import (
    QUANT_BITS_PER_WEIGHT,
    VERDICT_RUNS_WELL,
    VERDICT_WONT_FIT,
    estimate_model,
    load_catalog,
    usable_ram_gb,
    usable_vram_gb,
)

MODE_LABELS = {
    "full_gpu": "full GPU offload",
    "partial_gpu": "partial GPU offload",
    "cpu_only": "CPU only",
    "unified": "unified memory GPU",
    "none": "does not fit",
}


def _verdict_rank(candidate: Dict[str, Any]) -> int:
    return 2 if candidate["verdict"] == VERDICT_RUNS_WELL else 1


def _mode_rank(candidate: Dict[str, Any]) -> int:
    """Full GPU / unified = 1; partial = 0; CPU only = -1."""
    mode = candidate["mode"]
    if mode in ("full_gpu", "unified"):
        return 1
    if mode == "partial_gpu":
        return 0
    return -1


def _rank_key(candidate: Dict[str, Any]):
    return (
        _verdict_rank(candidate),
        _mode_rank(candidate),
        round(float(candidate["parameters_b"]), 6),
        float(candidate["bits_per_weight"]),
    )


def _make_candidate(
    model: Dict[str, Any], hardware: Dict[str, Any], quantization: str
) -> Optional[Dict[str, Any]]:
    """Evaluate one (model, quantization) pair; None if it won't fit."""
    est = estimate_model(model, hardware, quantization=quantization)
    if est["verdict"] == VERDICT_WONT_FIT:
        return None
    return {
        "model_id": est["model_id"],
        "name": est["name"],
        "quantization": quantization,
        "bits_per_weight": QUANT_BITS_PER_WEIGHT[quantization],
        "parameters_b": est["total_parameters_b"],
        "active_parameters_b": est["active_parameters_b"],
        "moe": est["moe"],
        "verdict": est["verdict"],
        "mode": est["mode"],
        "gpu_layers": est["gpu_layers"],
        "ram_layers": est["ram_layers"],
        "total_layers": est["total_layers"],
        "memory": est["memory"],
        "estimate": est,
    }


def rank_candidates(
    hardware: Dict[str, Any],
    catalog: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Return all fitting (model, quantization) candidates, best first."""
    if catalog is None:
        catalog = load_catalog()
    candidates: List[Dict[str, Any]] = []
    for model in catalog.get("models", []):
        for quant in model.get("quantizations") or []:
            if quant not in QUANT_BITS_PER_WEIGHT:
                raise ValueError(
                    f"model {model.get('id')!r}: unknown quantization {quant!r}")
            candidate = _make_candidate(model, hardware, quant)
            if candidate is not None:
                candidates.append(candidate)
    candidates.sort(key=_rank_key, reverse=True)
    return candidates


def _why_not(alt: Dict[str, Any], winner: Dict[str, Any]) -> str:
    """One short line explaining why an alternative lost to the winner."""
    if _verdict_rank(alt) < _verdict_rank(winner):
        return (
            "slower tier: the recommended model runs fully in VRAM or "
            "unified memory"
        )
    if _mode_rank(alt) < _mode_rank(winner):
        return (
            f"needs {MODE_LABELS[alt['mode']]} instead of "
            f"{MODE_LABELS[winner['mode']]}"
        )
    if float(alt["parameters_b"]) < float(winner["parameters_b"]):
        return (
            f"smaller model ({alt['parameters_b']:g}B vs "
            f"{winner['parameters_b']:g}B parameters) at the same verdict"
        )
    if float(alt["bits_per_weight"]) < float(winner["bits_per_weight"]):
        return (
            "lower-quality quantization "
            f"({alt['quantization']}, {alt['bits_per_weight']:g} bits/weight "
            f"vs {winner['bits_per_weight']:g} for {winner['quantization']})"
        )
    if alt["gpu_layers"] < winner["gpu_layers"]:
        return (
            f"fewer GPU layers ({alt['gpu_layers']}/{alt['total_layers']} vs "
            f"{winner['gpu_layers']}/{winner['total_layers']})"
        )
    return "ranked lower by the recommender"


def recommend(
    hardware: Dict[str, Any],
    catalog: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Pick the best model + quantization for the given hardware.

    Returns a dict with:
      * ``recommended``: the winning candidate (full estimate included) or None
      * ``why``: list of plain-words reasons, best first
      * ``alternatives``: other fitting candidates with ``why_not`` lines
      * ``considered`` / ``fit_candidates`` counts
      * ``usable_vram_gb`` / ``usable_ram_gb``
    """
    if catalog is None:
        catalog = load_catalog()
    hardware = hardware or {}
    usable_vram = round(usable_vram_gb(hardware.get("gpu")), 2)
    usable_ram = round(usable_ram_gb(hardware), 2)

    candidates = rank_candidates(hardware, catalog)
    considered = sum(
        len(m.get("quantizations") or []) for m in catalog.get("models", []))
    result: Dict[str, Any] = {
        "usable_vram_gb": usable_vram,
        "usable_ram_gb": usable_ram,
        "considered": considered,
        "fit_candidates": len(candidates),
        "recommended": None,
        "why": [],
        "alternatives": [],
    }

    if not candidates:
        result["why"] = [
            "No catalog model fits this machine at any listed quantization "
            "(every candidate would be \"Won't fit\")."
        ]
        return result

    winner = candidates[0]
    est = winner["estimate"]
    model = next(
        (m for m in catalog.get("models", [])
         if m.get("id") == winner["model_id"]),
        {},
    )
    listed = list(model.get("quantizations") or [winner["quantization"]])
    mode = winner["mode"]
    mem = winner["memory"]

    why: List[str] = []
    if mode == "full_gpu":
        why.append(
            f"Largest model that fits fully in VRAM: all "
            f"{winner['total_layers']} layers fit in {usable_vram:.2f} GB "
            f"usable VRAM (weights + KV cache = {est['vram_used_gb']:.2f} GB)."
        )
    elif mode == "unified":
        why.append(
            "Largest model that fits in shared unified memory: "
            f"{mem['total_gb']:.2f} GB of {usable_ram:.2f} GB usable, so all "
            f"{winner['total_layers']} layers run on the GPU from shared "
            "memory."
        )
    elif mode == "partial_gpu":
        why.append(
            "Largest model that still fits: no catalog model fits fully in "
            f"{usable_vram:.2f} GB usable VRAM, so this runs with partial GPU "
            f"offload ({winner['gpu_layers']} of {winner['total_layers']} "
            "layers in VRAM)."
        )
    else:  # cpu_only
        why.append(
            f"Largest model that fits in {usable_ram:.2f} GB usable RAM "
            "(CPU only: no GPU offload available)."
        )

    why.append(
        f"Memory: weights {mem['weights_gb']:.2f} GB + KV cache "
        f"{mem['kv_cache_gb']:.2f} GB + runtime overhead "
        f"{mem['runtime_overhead_gb']:.2f} GB = {mem['total_gb']:.2f} GB "
        f"(usable VRAM {usable_vram:.2f} GB, usable RAM {usable_ram:.2f} GB)."
    )
    why.append(
        f"Layers: {winner['gpu_layers']} on GPU / {winner['ram_layers']} in "
        f"RAM of {winner['total_layers']} total."
    )
    if winner["moe"]:
        why.append(
            f"MoE: all {est['total_parameters_b']:g}B parameters must fit in "
            f"memory, but only {est['active_parameters_b']:g}B are active per "
            f"token, so speed is closer to a dense "
            f"{est['active_parameters_b']:g}B model."
        )

    higher = [
        q for q in listed
        if q in QUANT_BITS_PER_WEIGHT
        and QUANT_BITS_PER_WEIGHT[q] > winner["bits_per_weight"]
    ]
    if len(listed) == 1:
        why.append(
            f"Quantization {winner['quantization']} "
            f"({winner['bits_per_weight']:g} bits/weight) is the only "
            "quantization listed in the catalog for this model."
        )
    elif higher:
        why.append(
            f"Quantization {winner['quantization']} "
            f"({winner['bits_per_weight']:g} bits/weight) is the "
            "highest-quality quantization that fits; "
            f"{', '.join(higher)} did not fit."
        )
    else:
        why.append(
            f"Quantization {winner['quantization']} "
            f"({winner['bits_per_weight']:g} bits/weight) is the "
            "highest-quality quantization listed in the catalog for this "
            "model."
        )

    why.append(
        f"Verdict: {winner['verdict']} ({MODE_LABELS[mode]}). {est['detail']}"
    )

    alternatives = []
    for c in candidates[1:]:
        alternatives.append({
            "model_id": c["model_id"],
            "name": c["name"],
            "quantization": c["quantization"],
            "parameters_b": c["parameters_b"],
            "verdict": c["verdict"],
            "mode": c["mode"],
            "gpu_layers": c["gpu_layers"],
            "total_layers": c["total_layers"],
            "memory_total_gb": c["memory"]["total_gb"],
            "why_not": _why_not(c, winner),
        })

    result["recommended"] = winner
    result["why"] = why
    result["alternatives"] = alternatives
    return result


def format_recommendation(
    result: Dict[str, Any], profile: Optional[str] = None
) -> str:
    """Format a recommendation as short human-readable text."""
    source = f"profile {profile}" if profile else "detected hardware"
    lines = [
        f"Hardware: {source} | usable VRAM "
        f"{result['usable_vram_gb']:.2f} GB, usable RAM "
        f"{result['usable_ram_gb']:.2f} GB"
    ]
    rec = result.get("recommended")
    if rec is None:
        lines.append("Recommended: none")
        for w in result.get("why", []):
            lines.append(f"  - {w}")
        return "\n".join(lines)

    est = rec["estimate"]
    mem = rec["memory"]
    lines.append(
        f"Recommended: {rec['name']} ({rec['model_id']}) - "
        f"{rec['quantization']}, {est['context_size']} tokens"
    )
    lines.append(
        f"  Verdict: {rec['verdict']} ({MODE_LABELS[rec['mode']]})")
    lines.append(
        f"  Memory: weights {mem['weights_gb']:.2f} GB + KV cache "
        f"{mem['kv_cache_gb']:.2f} GB + runtime overhead "
        f"{mem['runtime_overhead_gb']:.2f} GB = {mem['total_gb']:.2f} GB"
    )
    lines.append(
        f"  Layers: {rec['gpu_layers']} on GPU / {rec['ram_layers']} in RAM "
        f"of {rec['total_layers']} total"
    )
    lines.append("  Why:")
    for w in result.get("why", []):
        # The memory breakdown and layer split are already printed above.
        if w.startswith("Memory:") or w.startswith("Layers:"):
            continue
        lines.append(f"    - {w}")
    alts = result.get("alternatives") or []
    if alts:
        lines.append("  Alternatives considered:")
        for a in alts:
            lines.append(
                f"    - {a['name']} ({a['parameters_b']:g}B, "
                f"{a['quantization']}): {a['verdict']} "
                f"({MODE_LABELS[a['mode']]}) - {a['why_not']}"
            )
    lines.append(
        "  Note: all values are estimates (\"estimate\": true), not measured "
        "on hardware yet."
    )
    return "\n".join(lines)
