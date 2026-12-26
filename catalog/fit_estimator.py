"""EdgeForge M3 — Model fit estimator.

Loads the user-editable catalog.json and estimates whether each model
will run on the detected hardware. All memory maths are ESTIMATES —
they are labeled as such and will be verified with real measurements in M5.

Usage:
    from catalog.fit_estimator import load_catalog, estimate_all

    hardware = detect_hardware()   # from cli.hardware_detect
    results = estimate_all(hardware)
    for r in results:
        print(r["model_id"], r["verdict"])
"""

import json
import os
from typing import Any, Dict, List, Optional

# Path to the user-editable catalog (relative to project root).
_CATALOG_PATH = os.path.join(os.path.dirname(__file__), "catalog.json")

# Usable VRAM ceiling: reserve ~10% of total for Windows/system.
VRAM_RESERVE_FRACTION = 0.90

# KV cache overhead: rough upper-bound estimate (~10 KB per 1000 context tokens
# for small models). KV cache grows as tokens are generated, not pre-allocated.
# This varies by model architecture; labeled as an estimate.
KV_CACHE_GB_PER_TOKEN = 0.00001


def load_catalog(path: str = _CATALOG_PATH) -> Dict[str, Any]:
    """Load the model catalog from catalog.json.

    Returns the parsed JSON dict with a "models" list.
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def usable_vram_gb(gpu: Optional[Dict[str, Any]]) -> float:
    """Return usable VRAM in GB (90% of total, reserved for system).

    If no GPU is detected, returns 0.0.
    """
    if gpu is None:
        return 0.0
    return (gpu.get("vram_usable_mb", 0) or 0) / 1024.0


def estimate_model(
    model: Dict[str, Any], hardware: Dict[str, Any]
) -> Dict[str, Any]:
    """Estimate whether a single model will run on the hardware.

    Memory maths (ESTIMATES — verify in M5):

        needed_vram_gb = model_size_gb + kv_cache_gb
        kv_cache_gb = context_size * KV_CACHE_GB_PER_TOKEN

    Verdicts:
        * "Will run (full GPU offload)"  — model + KV cache fit in usable VRAM
        * "May run (partial GPU offload)" — model larger than VRAM but fits in
          system RAM; some layers on GPU, rest on CPU (slower)
        * "Will run (CPU only)"           — model fits in system RAM, no GPU
        * "Will not run"                  — model too large even for system RAM
    """
    gpu = hardware.get("gpu")
    ram_gb = hardware.get("ram", {}).get("total_gb", 0.0)

    vram_gb = usable_vram_gb(gpu)

    model_size_gb = float(model.get("size_gb", 0.0))
    context_size = int(model.get("context_size", 2048))

    kv_cache_gb = context_size * KV_CACHE_GB_PER_TOKEN
    needed_vram_full_gb = model_size_gb + kv_cache_gb

    # Recommended GPU layer count (-ngl). llama.cpp uses -ngl 99 for "all layers".
    if vram_gb > 0 and needed_vram_full_gb <= vram_gb:
        estimated_ngl = 99  # full offload
    elif vram_gb > 0 and model_size_gb > 0:
        # Partial offload: fraction of layers that fit in VRAM (capped at 99)
        fraction = min(1.0, vram_gb / model_size_gb)
        estimated_ngl = max(0, int(99 * fraction))
    else:
        estimated_ngl = 0  # CPU only

    if vram_gb > 0 and needed_vram_full_gb <= vram_gb:
        verdict = "Will run (full GPU offload)"
        confidence = "high"
    elif vram_gb > 0 and model_size_gb > vram_gb and model_size_gb <= ram_gb:
        verdict = "May run (partial GPU offload, slower)"
        confidence = "medium"
    elif model_size_gb <= ram_gb:
        verdict = "Will run (CPU only, likely slow)"
        confidence = "medium"
    else:
        verdict = "Will not run"
        confidence = "high"

    return {
        "model_id": model.get("id"),
        "name": model.get("name"),
        "size_gb": model_size_gb,
        "quantizations": model.get("quantizations", []),
        "context_size": context_size,
        "needed_vram_gb": round(needed_vram_full_gb, 2),
        "usable_vram_gb": round(vram_gb, 2),
        "system_ram_gb": round(ram_gb, 2),
        "estimated_ngl": estimated_ngl,
        "verdict": verdict,
        "confidence": confidence,
        # Labeled as estimate per honesty rules
        "estimate": True,
    }


def estimate_all(hardware: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Estimate fit for every model in the catalog.

    Returns a list of per-model result dicts (see estimate_model).
    """
    catalog = load_catalog()
    return [estimate_model(m, hardware) for m in catalog.get("models", [])]


def summary(hardware: Dict[str, Any]) -> Dict[str, Any]:
    """Return a high-level summary of fit results.

    Includes counts by verdict and the usable VRAM figure.
    """
    results = estimate_all(hardware)
    counts: Dict[str, int] = {}
    for r in results:
        v = r["verdict"]
        counts[v] = counts.get(v, 0) + 1
    return {
        "usable_vram_gb": round(usable_vram_gb(hardware.get("gpu")), 2),
        "total_models": len(results),
        "counts_by_verdict": counts,
        "results": results,
    }
