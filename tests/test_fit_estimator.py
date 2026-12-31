"""Unit tests for EdgeForge estimator v2 (catalog/fit_estimator.py).

Every verdict is an estimate and labeled ``"estimate": true``. The memory
model is:

    weights       = parameters x bits_per_weight / 8
    KV cache      = 2 x layers x context x kv_heads x head_dim x bytes_per_element
    runtime       = 0.5 GB
    total memory  = weights + KV cache + runtime

All expected values below are hand-calculated; the arithmetic is shown in
comments. Tests run against all 6 simulated hardware profiles in profiles/,
so they pass on any machine, not only the machine running the tests.

Run with:  .venv/Scripts/python.exe -m pytest tests/test_fit_estimator.py -v
"""

import io
import json
import unittest
from contextlib import redirect_stdout

import pytest

from catalog.fit_estimator import (
    QUANT_BITS_PER_WEIGHT,
    RUNTIME_OVERHEAD_GB,
    VERDICT_OFFLOAD,
    VERDICT_RUNS_WELL,
    VERDICT_WONT_FIT,
    estimate_all,
    estimate_model,
    format_result,
    kv_cache_gb,
    load_catalog,
    main as estimator_main,
    summary,
    usable_ram_gb,
    usable_vram_gb,
    weights_gb,
)
from cli.hardware_detect import detect_hardware

PROFILE_NAMES = [
    "cpu-only-8gb",
    "laptop-16gb-4gb-vram",
    "laptop-16gb-8gb-vram",
    "desktop-32gb-24gb-vram",
    "apple-m-16gb-unified",
    "workstation-64gb-48gb-vram",
]

# Usable VRAM (GB) = vram_usable_mb / 1024, hand-calculated:
#   3686/1024 = 3.599609375, 7372/1024 = 7.19921875,
#   22118/1024 = 21.599609375, 44236/1024 = 43.19921875
USABLE_VRAM_GB = {
    "cpu-only-8gb": 0.0,
    "laptop-16gb-4gb-vram": 3.599609375,
    "laptop-16gb-8gb-vram": 7.19921875,
    "desktop-32gb-24gb-vram": 21.599609375,
    "apple-m-16gb-unified": 0.0,  # unified memory: no dedicated VRAM
    "workstation-64gb-48gb-vram": 43.19921875,
}

# Usable RAM (GB) = total_gb x 0.90 (10% reserved for the OS):
#   8 -> 7.2, 16 -> 14.4, 32 -> 28.8, 64 -> 57.6
USABLE_RAM_GB = {
    "cpu-only-8gb": 7.2,
    "laptop-16gb-4gb-vram": 14.4,
    "laptop-16gb-8gb-vram": 14.4,
    "desktop-32gb-24gb-vram": 28.8,
    "apple-m-16gb-unified": 14.4,
    "workstation-64gb-48gb-vram": 57.6,
}

MODEL_IDS = [
    "tinyllama-1.1b-chat",
    "qwen2.5-0.5b-instruct",
    "llama-3.2-1b-instruct",
    "gemma-2-2b-it",
    "phi-3-mini-4k-instruct",
]

# Hand-calculated verdict matrix for the catalog models on every profile.
# (verdict, mode, gpu_layers). Layers per model: TinyLlama 22, Qwen 24,
# Llama 16, Gemma 26, Phi-3 32. Memory sums (weights + KV, GiB):
#   TinyLlama: 0.614673 + 0.042969 = 0.657642
#   Qwen:      0.273809 + 1.500000 = 1.773809
#   Llama:     0.692904 + 4.000000 = 4.692904
#   Gemma:     1.458451 + 0.812500 = 2.270951
#   Phi-3:     2.134591 + 1.500000 = 3.634591
# 4 GB laptop (usable VRAM 3.599609):
#   Llama: per-layer 4.692904/16 = 0.293307; floor(3.599609/0.293307) = 12
#          (12 x 0.293307 = 3.51968 in VRAM, 4 layers = 1.173226 + 0.5 RAM)
#   Phi-3: per-layer 3.634591/32 = 0.113581; floor(3.599609/0.113581) = 31
#          (31 x 0.113581 = 3.52101 in VRAM, 1 layer = 0.113581 + 0.5 RAM)
# 8 GB laptop (usable VRAM 7.199219): all five sums fit -> full GPU.
# Desktop 24 GB (21.599609) and workstation 48 GB (43.199219): all fit.
# CPU-only 8 GB (usable RAM 7.2): largest total is Llama 5.192904 < 7.2,
#   so all five run on CPU (0 GPU layers).
# Apple 16 GB unified (usable shared 14.4): largest total is Llama 5.1929
#   < 14.4, so all five run on the GPU from shared memory.
EXPECTED_MATRIX = {
    "cpu-only-8gb": {
        "tinyllama-1.1b-chat": (VERDICT_OFFLOAD, "cpu_only", 0),
        "qwen2.5-0.5b-instruct": (VERDICT_OFFLOAD, "cpu_only", 0),
        "llama-3.2-1b-instruct": (VERDICT_OFFLOAD, "cpu_only", 0),
        "gemma-2-2b-it": (VERDICT_OFFLOAD, "cpu_only", 0),
        "phi-3-mini-4k-instruct": (VERDICT_OFFLOAD, "cpu_only", 0),
    },
    "laptop-16gb-4gb-vram": {
        "tinyllama-1.1b-chat": (VERDICT_RUNS_WELL, "full_gpu", 22),
        "qwen2.5-0.5b-instruct": (VERDICT_RUNS_WELL, "full_gpu", 24),
        "llama-3.2-1b-instruct": (VERDICT_OFFLOAD, "partial_gpu", 12),
        "gemma-2-2b-it": (VERDICT_RUNS_WELL, "full_gpu", 26),
        "phi-3-mini-4k-instruct": (VERDICT_OFFLOAD, "partial_gpu", 31),
    },
    "laptop-16gb-8gb-vram": {
        "tinyllama-1.1b-chat": (VERDICT_RUNS_WELL, "full_gpu", 22),
        "qwen2.5-0.5b-instruct": (VERDICT_RUNS_WELL, "full_gpu", 24),
        "llama-3.2-1b-instruct": (VERDICT_RUNS_WELL, "full_gpu", 16),
        "gemma-2-2b-it": (VERDICT_RUNS_WELL, "full_gpu", 26),
        "phi-3-mini-4k-instruct": (VERDICT_RUNS_WELL, "full_gpu", 32),
    },
    "desktop-32gb-24gb-vram": {
        "tinyllama-1.1b-chat": (VERDICT_RUNS_WELL, "full_gpu", 22),
        "qwen2.5-0.5b-instruct": (VERDICT_RUNS_WELL, "full_gpu", 24),
        "llama-3.2-1b-instruct": (VERDICT_RUNS_WELL, "full_gpu", 16),
        "gemma-2-2b-it": (VERDICT_RUNS_WELL, "full_gpu", 26),
        "phi-3-mini-4k-instruct": (VERDICT_RUNS_WELL, "full_gpu", 32),
    },
    "apple-m-16gb-unified": {
        "tinyllama-1.1b-chat": (VERDICT_RUNS_WELL, "unified", 22),
        "qwen2.5-0.5b-instruct": (VERDICT_RUNS_WELL, "unified", 24),
        "llama-3.2-1b-instruct": (VERDICT_RUNS_WELL, "unified", 16),
        "gemma-2-2b-it": (VERDICT_RUNS_WELL, "unified", 26),
        "phi-3-mini-4k-instruct": (VERDICT_RUNS_WELL, "unified", 32),
    },
    "workstation-64gb-48gb-vram": {
        "tinyllama-1.1b-chat": (VERDICT_RUNS_WELL, "full_gpu", 22),
        "qwen2.5-0.5b-instruct": (VERDICT_RUNS_WELL, "full_gpu", 24),
        "llama-3.2-1b-instruct": (VERDICT_RUNS_WELL, "full_gpu", 16),
        "gemma-2-2b-it": (VERDICT_RUNS_WELL, "full_gpu", 26),
        "phi-3-mini-4k-instruct": (VERDICT_RUNS_WELL, "full_gpu", 32),
    },
}


def hardware(profile_name: str) -> dict:
    return detect_hardware(profile=profile_name).to_dict()


def catalog_model(model_id: str) -> dict:
    for m in load_catalog()["models"]:
        if m["id"] == model_id:
            return m
    raise KeyError(model_id)


# --------------------------------------------------------------------------- #
# Memory formulas, hand-calculated
# --------------------------------------------------------------------------- #

class TestMemoryFormulas(unittest.TestCase):
    def test_quant_table_has_expected_values(self):
        self.assertEqual(QUANT_BITS_PER_WEIGHT["Q4_K_M"], 4.8)
        self.assertEqual(QUANT_BITS_PER_WEIGHT["F16"], 16.0)
        # Ordering: lighter quantizations use fewer bits per weight.
        bits = [QUANT_BITS_PER_WEIGHT[q] for q in
                ["Q2_K", "Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "F16"]]
        self.assertEqual(bits, sorted(bits))

    def test_weights_tinyllama_hand_calculated(self):
        # 1.1B params x 4.8 bits = 5.28e9 bits; /8 = 660,000,000 bytes;
        # / 1024^3 = 0.6146729 GiB
        self.assertAlmostEqual(weights_gb(1.1, "Q4_K_M"), 0.6146729, places=6)

    def test_weights_phi3_hand_calculated(self):
        # 3.82B x 4.8 = 18.336e9 bits; /8 = 2.292e9 bytes;
        # / 1024^3 = 2.1345913 GiB
        self.assertAlmostEqual(weights_gb(3.82, "Q4_K_M"), 2.1345913, places=6)

    def test_weights_q8_and_f16_hand_calculated(self):
        # Q8_0: 1.0B x 8.5 / 8 = 1.0625e9 bytes / 2^30 = 0.989530 GiB
        self.assertAlmostEqual(weights_gb(1.0, "Q8_0"), 0.989530, places=5)
        # F16: 1.0B x 16 / 8 = 2e9 bytes / 2^30 = 1.862645 GiB
        self.assertAlmostEqual(weights_gb(1.0, "F16"), 1.862645, places=5)

    def test_weights_unknown_quant_raises(self):
        with self.assertRaises(ValueError):
            weights_gb(1.0, "Q9_9")

    def test_kv_cache_gemma_hand_calculated(self):
        # 2 x 26 layers x 8192 ctx x 4 kv_heads x 256 head_dim x 2 bytes
        # = 872,415,232 bytes / 2^30 = 0.8125 GiB exactly
        self.assertAlmostEqual(
            kv_cache_gb(26, 8192, 4, 256), 0.8125, places=9)

    def test_kv_cache_phi3_hand_calculated(self):
        # 2 x 32 x 4096 x 32 x 96 x 2 = 1,610,612,736 bytes = 1.5 GiB exactly
        self.assertAlmostEqual(
            kv_cache_gb(32, 4096, 32, 96), 1.5, places=9)

    def test_kv_cache_tinyllama_hand_calculated(self):
        # 2 x 22 x 2048 x 4 x 64 x 2 = 46,137,344 bytes / 2^30
        # = 0.04296875 GiB exactly
        self.assertAlmostEqual(
            kv_cache_gb(22, 2048, 4, 64), 0.04296875, places=9)

    def test_kv_cache_grows_linearly_with_context(self):
        # 2 x 16 x 131072 x 8 x 64 x 2 = 4,294,967,296 bytes = 4.0 GiB
        self.assertAlmostEqual(
            kv_cache_gb(16, 131072, 8, 64), 4.0, places=9)
        self.assertAlmostEqual(
            kv_cache_gb(16, 65536, 8, 64), 2.0, places=9)

    def test_runtime_overhead_constant(self):
        self.assertEqual(RUNTIME_OVERHEAD_GB, 0.5)


# --------------------------------------------------------------------------- #
# Usable memory helpers
# --------------------------------------------------------------------------- #

class TestUsableMemory(unittest.TestCase):
    def test_usable_vram_none_gpu(self):
        self.assertEqual(usable_vram_gb(None), 0.0)

    def test_usable_vram_missing_or_null(self):
        self.assertEqual(usable_vram_gb({}), 0.0)
        self.assertEqual(usable_vram_gb({"vram_usable_mb": None}), 0.0)
        self.assertEqual(usable_vram_gb({"vram_total_mb": 5120}), 0.0)

    def test_usable_vram_unified_memory_has_no_dedicated_vram(self):
        gpu = {"unified_memory": True, "vram_usable_mb": None}
        self.assertEqual(usable_vram_gb(gpu), 0.0)

    def test_usable_vram_from_profile(self):
        # 3686 MiB / 1024 = 3.599609375 GiB
        self.assertAlmostEqual(
            usable_vram_gb({"vram_usable_mb": 3686}), 3.599609375, places=9)

    def test_usable_ram_is_90_percent(self):
        self.assertAlmostEqual(usable_ram_gb({"ram": {"total_gb": 16.0}}),
                               14.4, places=9)
        self.assertAlmostEqual(usable_ram_gb({"ram": {"total_gb": 8.0}}),
                               7.2, places=9)
        self.assertEqual(usable_ram_gb({}), 0.0)


# --------------------------------------------------------------------------- #
# Catalog completeness
# --------------------------------------------------------------------------- #

class TestCatalog(unittest.TestCase):
    def test_catalog_has_models(self):
        catalog = load_catalog()
        self.assertIn("models", catalog)
        self.assertEqual(len(catalog["models"]), 5)

    def test_every_catalog_model_has_architecture(self):
        for m in load_catalog()["models"]:
            arch = m.get("architecture")
            self.assertIsInstance(arch, dict, m["id"])
            for key in ("layers", "hidden_size", "attention_heads",
                        "kv_heads", "head_dim"):
                self.assertIsInstance(arch.get(key), int, f"{m['id']}.{key}")
                self.assertGreater(arch[key], 0, f"{m['id']}.{key}")
            self.assertGreater(m.get("parameters_b", 0), 0, m["id"])
            self.assertGreater(m.get("context_size", 0), 0, m["id"])
            for q in m.get("quantizations", []):
                self.assertIn(q, QUANT_BITS_PER_WEIGHT, f"{m['id']} {q}")


# --------------------------------------------------------------------------- #
# Single-model estimates, hand-calculated
# --------------------------------------------------------------------------- #

class TestEstimateModelHandCalculated(unittest.TestCase):
    def test_full_gpu_gemma_on_4gb_laptop(self):
        # Weights: 2.61B x 4.8 / 8 = 1.566e9 bytes / 2^30 = 1.458451 GiB
        # KV:      2 x 26 x 8192 x 4 x 256 x 2 = 872,415,232 B = 0.8125 GiB
        # VRAM needed = 1.458451 + 0.8125 = 2.270951 <= 3.599609 usable VRAM
        # Total memory = 2.270951 + 0.5 overhead = 2.770951 GiB
        r = estimate_model(catalog_model("gemma-2-2b-it"),
                           hardware("laptop-16gb-4gb-vram"))
        self.assertEqual(r["verdict"], VERDICT_RUNS_WELL)
        self.assertEqual(r["mode"], "full_gpu")
        self.assertEqual(r["gpu_layers"], 26)
        self.assertEqual(r["ram_layers"], 0)
        self.assertAlmostEqual(r["memory"]["weights_gb"], 1.4585, places=4)
        self.assertAlmostEqual(r["memory"]["kv_cache_gb"], 0.8125, places=4)
        self.assertEqual(r["memory"]["runtime_overhead_gb"], 0.5)
        self.assertAlmostEqual(r["memory"]["total_gb"], 2.7710, places=3)
        self.assertAlmostEqual(r["vram_used_gb"], 2.2710, places=3)
        self.assertEqual(r["ram_used_gb"], 0.5)
        self.assertEqual(r["estimated_ngl"], 26)
        self.assertEqual(r["suggestions"], [])
        self.assertFalse(r["moe"])
        self.assertTrue(r["estimate"])

    def test_partial_offload_phi3_on_4gb_laptop(self):
        # Weights: 3.82B x 4.8 / 8 = 2.292e9 B / 2^30 = 2.134591 GiB
        # KV:      2 x 32 x 4096 x 32 x 96 x 2 = 1,610,612,736 B = 1.5 GiB
        # VRAM need = 3.634591 > 3.599609 usable VRAM -> partial offload.
        # Per layer = 3.634591 / 32 = 0.113581 GiB
        # GPU layers = floor(3.599609 / 0.113581) = floor(31.692) = 31
        # VRAM used = 31 x 0.113581 = 3.52101 GiB
        # RAM layers = 1 -> 0.113581 + 0.5 overhead = 0.613581 GiB <= 14.4
        r = estimate_model(catalog_model("phi-3-mini-4k-instruct"),
                           hardware("laptop-16gb-4gb-vram"))
        self.assertEqual(r["verdict"], VERDICT_OFFLOAD)
        self.assertEqual(r["mode"], "partial_gpu")
        self.assertEqual(r["gpu_layers"], 31)
        self.assertEqual(r["ram_layers"], 1)
        self.assertAlmostEqual(r["memory"]["weights_gb"], 2.1346, places=4)
        self.assertAlmostEqual(r["memory"]["kv_cache_gb"], 1.5, places=4)
        self.assertAlmostEqual(r["memory"]["total_gb"], 4.1346, places=4)
        self.assertAlmostEqual(r["vram_used_gb"], 3.5210, places=3)
        self.assertAlmostEqual(r["ram_used_gb"], 0.6136, places=3)
        self.assertEqual(r["estimated_ngl"], 31)
        self.assertIn("Slower", r["detail"])

    def test_partial_offload_llama_ctx131k_on_4gb_laptop(self):
        # Weights: 1.24B x 4.8 / 8 = 744,000,000 B / 2^30 = 0.692904 GiB
        # KV:      2 x 16 x 131072 x 8 x 64 x 2 = 4,294,967,296 B = 4.0 GiB
        # VRAM need = 4.692904 > 3.599609 -> partial.
        # Per layer = 4.692904 / 16 = 0.293307; floor(3.599609/0.293307)=12
        # VRAM used = 12 x 0.293307 = 3.51968 GiB
        # RAM: 4 layers = 1.173226 + 0.5 = 1.673226 GiB <= 14.4
        r = estimate_model(catalog_model("llama-3.2-1b-instruct"),
                           hardware("laptop-16gb-4gb-vram"))
        self.assertEqual(r["verdict"], VERDICT_OFFLOAD)
        self.assertEqual(r["mode"], "partial_gpu")
        self.assertEqual(r["gpu_layers"], 12)
        self.assertEqual(r["ram_layers"], 4)
        self.assertAlmostEqual(r["memory"]["kv_cache_gb"], 4.0, places=4)
        self.assertAlmostEqual(r["vram_used_gb"], 3.5197, places=3)
        self.assertAlmostEqual(r["ram_used_gb"], 1.6732, places=3)

    def test_cpu_only_tinyllama_on_8gb(self):
        # Weights: 1.1B x 4.8 / 8 = 660,000,000 B / 2^30 = 0.614673 GiB
        # KV:      2 x 22 x 2048 x 4 x 64 x 2 = 46,137,344 B = 0.042969 GiB
        # Total:   0.614673 + 0.042969 + 0.5 = 1.157642 <= 7.2 usable RAM
        r = estimate_model(catalog_model("tinyllama-1.1b-chat"),
                           hardware("cpu-only-8gb"))
        self.assertEqual(r["verdict"], VERDICT_OFFLOAD)
        self.assertEqual(r["mode"], "cpu_only")
        self.assertEqual(r["gpu_layers"], 0)
        self.assertEqual(r["ram_layers"], 22)
        self.assertEqual(r["vram_used_gb"], 0.0)
        self.assertAlmostEqual(r["memory"]["total_gb"], 1.1576, places=4)
        self.assertAlmostEqual(r["ram_used_gb"], 1.1576, places=4)
        self.assertAlmostEqual(r["usable_ram_gb"], 7.2, places=4)
        self.assertEqual(r["estimated_ngl"], 0)

    def test_unified_memory_gemma_on_apple_16gb(self):
        # Shared pool = 16 x 0.90 = 14.4 GB. Gemma total = 2.770951 <= 14.4
        # -> all 26 layers run on the GPU from shared memory.
        r = estimate_model(catalog_model("gemma-2-2b-it"),
                           hardware("apple-m-16gb-unified"))
        self.assertEqual(r["verdict"], VERDICT_RUNS_WELL)
        self.assertEqual(r["mode"], "unified")
        self.assertTrue(r["unified_memory"])
        self.assertEqual(r["gpu_layers"], 26)
        self.assertEqual(r["ram_layers"], 0)
        self.assertEqual(r["vram_used_gb"], 0.0)
        self.assertAlmostEqual(r["ram_used_gb"], 2.7710, places=3)
        self.assertAlmostEqual(r["usable_ram_gb"], 14.4, places=4)

    def test_unified_memory_mlx_moe_does_not_fit_16gb(self):
        # Mixtral-like MoE: weights 26.0957 + KV 4.0 + 0.5 = 30.5957 > 14.4
        r = estimate_model(mixtral_model(), hardware("apple-m-16gb-unified"))
        self.assertEqual(r["verdict"], VERDICT_WONT_FIT)
        self.assertEqual(r["mode"], "none")
        self.assertTrue(r["suggestions"])


# --------------------------------------------------------------------------- #
# MoE: all experts must fit; speed depends on active parameters
# --------------------------------------------------------------------------- #

def mixtral_model() -> dict:
    return {
        "id": "mixtral-8x7b-test",
        "name": "Mixtral 8x7B (test)",
        "size_gb": 26.0,
        "quantizations": ["Q4_K_M"],
        "context_size": 32768,
        "parameters_total_b": 46.7,
        "parameters_active_b": 12.9,
        "is_moe": True,
        "architecture": {
            "layers": 32,
            "hidden_size": 4096,
            "attention_heads": 32,
            "kv_heads": 8,
            "head_dim": 128,
        },
    }


class TestMoE(unittest.TestCase):
    def test_moe_numbers_hand_calculated(self):
        # Total weights: 46.7B x 4.8 / 8 = 28.02e9 B / 2^30 = 26.0957 GiB
        # Active weights: 12.9B x 4.8 / 8 = 7.74e9 B / 2^30 = 7.2084 GiB
        # KV: 2 x 32 x 32768 x 8 x 128 x 2 = 4,294,967,296 B = 4.0 GiB
        # Total memory = 26.0957 + 4.0 + 0.5 = 30.5957 GiB
        r = estimate_model(mixtral_model(),
                           hardware("workstation-64gb-48gb-vram"))
        self.assertTrue(r["moe"])
        self.assertEqual(r["total_parameters_b"], 46.7)
        self.assertEqual(r["active_parameters_b"], 12.9)
        self.assertAlmostEqual(r["memory"]["weights_gb"], 26.0957, places=3)
        self.assertAlmostEqual(r["memory"]["active_weights_gb"], 7.2084,
                               places=3)
        self.assertAlmostEqual(r["memory"]["kv_cache_gb"], 4.0, places=3)
        self.assertAlmostEqual(r["memory"]["total_gb"], 30.5957, places=3)

    def test_moe_runs_well_on_48gb_workstation(self):
        # 30.0957 (weights + KV) <= 43.1992 usable VRAM -> full GPU.
        r = estimate_model(mixtral_model(),
                           hardware("workstation-64gb-48gb-vram"))
        self.assertEqual(r["verdict"], VERDICT_RUNS_WELL)
        self.assertEqual(r["mode"], "full_gpu")
        self.assertEqual(r["gpu_layers"], 32)
        self.assertEqual(r["ram_layers"], 0)
        # "Show both": detail must mention total and active parameters.
        self.assertIn("46.7B", r["detail"])
        self.assertIn("12.9B", r["detail"])

    def test_moe_partial_offload_on_24gb_desktop(self):
        # Per layer = (26.0957 + 4.0) / 32 = 0.94049 GiB
        # GPU layers = floor(21.5996 / 0.94049) = floor(22.966) = 22
        # VRAM used = 22 x 0.94049 = 20.6908 GiB
        # RAM: 10 x 0.94049 + 0.5 = 9.9049 GiB <= 28.8 usable RAM
        r = estimate_model(mixtral_model(),
                           hardware("desktop-32gb-24gb-vram"))
        self.assertEqual(r["verdict"], VERDICT_OFFLOAD)
        self.assertEqual(r["mode"], "partial_gpu")
        self.assertEqual(r["gpu_layers"], 22)
        self.assertEqual(r["ram_layers"], 10)
        self.assertAlmostEqual(r["vram_used_gb"], 20.6908, places=3)
        self.assertAlmostEqual(r["ram_used_gb"], 9.9049, places=3)

    def test_moe_wont_fit_on_4gb_laptop(self):
        # 3 of 32 layers fit in 3.5996 GB VRAM; 29 layers + 0.5 overhead
        # need 27.7742 GB RAM > 14.4 usable -> Won't fit.
        r = estimate_model(mixtral_model(),
                           hardware("laptop-16gb-4gb-vram"))
        self.assertEqual(r["verdict"], VERDICT_WONT_FIT)
        self.assertEqual(r["gpu_layers"], 3)
        self.assertEqual(r["ram_layers"], 29)
        self.assertTrue(r["suggestions"])
        self.assertIn("smaller model", r["suggestions"][0])


# --------------------------------------------------------------------------- #
# Suggestions when a model won't fit
# --------------------------------------------------------------------------- #

class TestSuggestions(unittest.TestCase):
    def test_suggests_lighter_quant_and_smaller_context(self):
        # Phi-3 on 4 GB RAM, no GPU: usable RAM = 3.6 GB.
        # Current: 2.134591 + 1.5 + 0.5 = 4.134591 > 3.6 -> Won't fit.
        # Q3_K_M weights = 3.82B x 3.9 / 8 = 1.86225e9 B = 1.7343 GiB;
        #   1.7343 + 1.5 + 0.5 = 3.7343 > 3.6 -> still won't fit.
        # Q2_K weights = 3.82B x 2.6 / 8 = 1.2415e9 B = 1.1562 GiB;
        #   1.1562 + 1.5 + 0.5 = 3.1562 <= 3.6 -> fits CPU only.
        # Context that fits: kv per token = 2 x 32 x 32 x 96 x 2 = 393,216 B
        #   = 0.0003662109375 GiB; budget = 3.6 - 0.5 - 2.134591 = 0.965409;
        #   0.965409 / 0.0003662109375 = 2635.6 -> rounded down to 2560.
        hw = {"gpu": None, "ram": {"total_gb": 4.0}}
        r = estimate_model(catalog_model("phi-3-mini-4k-instruct"), hw)
        self.assertEqual(r["verdict"], VERDICT_WONT_FIT)
        self.assertEqual(len(r["suggestions"]), 2)
        self.assertIn("Q2_K", r["suggestions"][0])
        self.assertIn("CPU only", r["suggestions"][0])
        self.assertIn("Reduce context from 4096 to 2560", r["suggestions"][1])
        self.assertIn("0.94 GB", r["suggestions"][1])

    def test_suggests_only_smaller_context_when_quant_is_not_enough(self):
        # 1B params, 32 layers, 32 kv heads, head_dim 128, context 1,000,000.
        # KV per token = 2 x 32 x 32 x 128 x 2 = 524,288 B = 0.00048828125 GiB
        # KV at 1M tokens = 488.28125 GiB -> won't fit on 8 GB CPU machine.
        # Weights Q4_K_M = 1B x 4.8 / 8 = 600,000,000 B = 0.5588 GiB.
        # Largest context in 7.2 GB usable RAM:
        #   (7.2 - 0.5 - 0.5588) / 0.00048828125 = 12,577 tokens
        #   -> rounded down to 12,544 (multiple of 256).
        model = {
            "id": "bigctx", "name": "Big Context", "parameters_b": 1.0,
            "quantizations": ["Q4_K_M"], "context_size": 1_000_000,
            "architecture": {"layers": 32, "hidden_size": 4096,
                             "attention_heads": 32, "kv_heads": 32,
                             "head_dim": 128},
        }
        r = estimate_model(model, hardware("cpu-only-8gb"))
        self.assertEqual(r["verdict"], VERDICT_WONT_FIT)
        self.assertEqual(len(r["suggestions"]), 1)
        self.assertIn("Reduce context from 1000000 to 12544",
                      r["suggestions"][0])

    def test_no_suggestion_can_save_a_giant_model(self):
        # 500B params: Q4_K_M weights = 500B x 4.8/8 = 300e9 B = 279.4 GiB;
        # even Q2_K = 500B x 2.6/8 = 162.5e9 B = 151.3 GiB, which still
        # exceeds the workstation's 43.2 GB VRAM + 57.6 GB usable RAM
        # (~100.8 GB combined). Smaller context cannot shrink weights ->
        # only "smaller model" advice remains.
        model = {
            "id": "giant", "name": "Giant", "parameters_b": 500.0,
            "quantizations": ["Q4_K_M"], "context_size": 2048,
            "architecture": {"layers": 80, "hidden_size": 8192,
                             "attention_heads": 64, "kv_heads": 8,
                             "head_dim": 128},
        }
        r = estimate_model(model,
                           hardware("workstation-64gb-48gb-vram"))
        self.assertEqual(r["verdict"], VERDICT_WONT_FIT)
        self.assertEqual(len(r["suggestions"]), 1)
        self.assertIn("smaller model", r["suggestions"][0])

    def test_fitting_model_has_no_suggestions(self):
        r = estimate_model(catalog_model("tinyllama-1.1b-chat"),
                           hardware("laptop-16gb-4gb-vram"))
        self.assertEqual(r["verdict"], VERDICT_RUNS_WELL)
        self.assertEqual(r["suggestions"], [])


# --------------------------------------------------------------------------- #
# Explicit context / quantization overrides
# --------------------------------------------------------------------------- #

class TestOverrides(unittest.TestCase):
    def test_smaller_context_can_change_verdict(self):
        # Llama 1B on 4 GB laptop at 131072 tokens is partial offload.
        # At 4096 tokens: KV = 2 x 16 x 4096 x 8 x 64 x 2 = 134,217,728 B
        # = 0.125 GiB; weights 0.692904 + 0.125 = 0.817904 <= 3.599609 ->
        # full GPU offload, "Runs well".
        model = catalog_model("llama-3.2-1b-instruct")
        r = estimate_model(model, hardware("laptop-16gb-4gb-vram"),
                           context_size=4096)
        self.assertEqual(r["context_size"], 4096)
        self.assertAlmostEqual(r["memory"]["kv_cache_gb"], 0.125, places=4)
        self.assertEqual(r["verdict"], VERDICT_RUNS_WELL)
        self.assertEqual(r["mode"], "full_gpu")

    def test_lighter_quantization_override(self):
        # Phi-3 on 4 GB laptop with Q2_K:
        # weights = 3.82B x 2.6 / 8 = 1.2415e9 B = 1.1562 GiB
        # + KV 1.5 = 2.6562 <= 3.599609 -> full GPU offload.
        model = catalog_model("phi-3-mini-4k-instruct")
        r = estimate_model(model, hardware("laptop-16gb-4gb-vram"),
                           quantization="Q2_K")
        self.assertEqual(r["quantization"], "Q2_K")
        self.assertAlmostEqual(r["memory"]["weights_gb"], 1.1562, places=4)
        self.assertEqual(r["verdict"], VERDICT_RUNS_WELL)
        self.assertEqual(r["mode"], "full_gpu")


# --------------------------------------------------------------------------- #
# All 6 profiles x all catalog models
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("profile_name", PROFILE_NAMES)
def test_estimate_all_returns_one_result_per_catalog_model(profile_name):
    results = estimate_all(hardware(profile_name))
    catalog = load_catalog()
    assert len(results) == len(catalog["models"])
    for r in results:
        assert r["estimate"] is True
        assert r["verdict"] in (
            VERDICT_RUNS_WELL, VERDICT_OFFLOAD, VERDICT_WONT_FIT)
        assert r["gpu_layers"] + r["ram_layers"] == r["total_layers"]
        assert 0 <= r["gpu_layers"] <= r["total_layers"]
        mem = r["memory"]
        # total = weights + KV cache + runtime overhead (within rounding)
        assert abs(mem["total_gb"] - (
            mem["weights_gb"] + mem["kv_cache_gb"]
            + mem["runtime_overhead_gb"])) < 0.001
        assert r["estimated_ngl"] == r["gpu_layers"]


MATRIX_PARAMS = [
    (profile_name, model_id, *expected)
    for profile_name, models in EXPECTED_MATRIX.items()
    for model_id, expected in models.items()
]


@pytest.mark.parametrize(
    "profile_name,model_id,expected_verdict,expected_mode,expected_gpu_layers",
    MATRIX_PARAMS,
)
def test_verdict_matrix(profile_name, model_id, expected_verdict,
                        expected_mode, expected_gpu_layers):
    results = {r["model_id"]: r
               for r in estimate_all(hardware(profile_name))}
    r = results[model_id]
    assert (r["verdict"], r["mode"], r["gpu_layers"]) == (
        expected_verdict, expected_mode, expected_gpu_layers), (
        f"{profile_name}/{model_id}: got {(r['verdict'], r['mode'], r['gpu_layers'])}")


@pytest.mark.parametrize("profile_name", PROFILE_NAMES)
def test_usable_memory_matches_profile(profile_name):
    hw = hardware(profile_name)
    results = estimate_all(hw)
    for r in results:
        assert r["usable_vram_gb"] == pytest.approx(
            USABLE_VRAM_GB[profile_name], abs=1e-4)
        assert r["usable_ram_gb"] == pytest.approx(
            USABLE_RAM_GB[profile_name], abs=1e-4)


@pytest.mark.parametrize("profile_name", PROFILE_NAMES)
def test_summary_against_profile(profile_name):
    s = summary(hardware(profile_name))
    assert s["total_models"] == 5
    assert sum(s["counts_by_verdict"].values()) == 5
    assert isinstance(s["usable_vram_gb"], float)
    assert s["usable_ram_gb"] == pytest.approx(
        USABLE_RAM_GB[profile_name], abs=1e-2)


def test_cpu_only_profile_never_offloads_to_gpu():
    for r in estimate_all(hardware("cpu-only-8gb")):
        assert r["gpu_layers"] == 0
        assert r["mode"] == "cpu_only"
        assert r["vram_used_gb"] == 0.0
        assert r["verdict"] == VERDICT_OFFLOAD


# --------------------------------------------------------------------------- #
# Validation: bad catalog entries fail loudly, never guess silently
# --------------------------------------------------------------------------- #

class TestValidation(unittest.TestCase):
    def setUp(self):
        self.hw = hardware("laptop-16gb-4gb-vram")
        self.base = {
            "id": "m", "name": "M", "parameters_b": 1.0,
            "quantizations": ["Q4_K_M"], "context_size": 2048,
            "architecture": {"layers": 12, "hidden_size": 1024,
                             "attention_heads": 16, "kv_heads": 4,
                             "head_dim": 64},
        }

    def mutated(self, **changes):
        m = json.loads(json.dumps(self.base))
        m.update(changes)
        return m

    def test_missing_architecture_raises(self):
        m = dict(self.base)
        del m["architecture"]
        with self.assertRaises(ValueError):
            estimate_model(m, self.hw)

    def test_zero_layers_raises(self):
        m = self.mutated(architecture={"layers": 0, "kv_heads": 4,
                                       "head_dim": 64})
        with self.assertRaises(ValueError):
            estimate_model(m, self.hw)

    def test_missing_parameters_raises(self):
        m = dict(self.base)
        del m["parameters_b"]
        with self.assertRaises(ValueError):
            estimate_model(m, self.hw)

    def test_active_parameters_above_total_raises(self):
        m = self.mutated(parameters_total_b=10.0, parameters_active_b=11.0)
        with self.assertRaises(ValueError):
            estimate_model(m, self.hw)

    def test_unknown_quantization_raises(self):
        with self.assertRaises(ValueError):
            estimate_model(self.base, self.hw, quantization="Q9_9")

    def test_zero_context_raises(self):
        with self.assertRaises(ValueError):
            estimate_model(self.base, self.hw, context_size=0)


# --------------------------------------------------------------------------- #
# Text formatting and CLI
# --------------------------------------------------------------------------- #

class TestFormatAndCli(unittest.TestCase):
    def test_format_result_contains_breakdown(self):
        r = estimate_model(catalog_model("phi-3-mini-4k-instruct"),
                           hardware("laptop-16gb-4gb-vram"))
        text = format_result(r)
        self.assertIn("Phi-3 Mini 4K Instruct", text)
        self.assertIn("Verdict: Runs with offload, slower", text)
        self.assertIn("weights 2.13 GB", text)
        self.assertIn("KV cache 1.50 GB", text)
        self.assertIn("runtime overhead 0.50 GB", text)
        self.assertIn("total 4.13 GB", text)
        self.assertIn("31 on GPU / 1 in RAM of 32 total", text)

    def test_cli_text_output(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = estimator_main([
                "--profile", "laptop-16gb-4gb-vram",
                "--model", "phi-3-mini-4k-instruct",
            ])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("Verdict: Runs with offload, slower", out)
        self.assertIn("31 on GPU / 1 in RAM", out)

    def test_cli_json_output(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = estimator_main([
                "--profile", "laptop-16gb-4gb-vram", "--json",
            ])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(len(data), 5)
        for item in data:
            self.assertIn(item["verdict"], (
                VERDICT_RUNS_WELL, VERDICT_OFFLOAD, VERDICT_WONT_FIT))

    def test_cli_unknown_model_returns_2(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = estimator_main(["--profile", "laptop-16gb-4gb-vram",
                                 "--model", "does-not-exist"])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
