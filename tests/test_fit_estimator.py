"""Unit tests for EdgeForge M3 fit estimator.

Every verdict is an estimate and labeled ``"estimate": true``. The estimator
maths are deliberately simple (model size + KV cache overhead vs usable VRAM
and system RAM) and will be replaced by estimator v2 with real measured
numbers.

Tests run against all 6 simulated hardware profiles in profiles/, so they
pass on any machine, not only the machine that runs the tests. Expected
values are hand-calculated; the arithmetic is shown in the comments.

Run with:  .venv/Scripts/python.exe -m pytest tests/test_fit_estimator.py -v
           (or: python -m unittest tests/test_fit_estimator)
"""

import unittest

import pytest

from catalog.fit_estimator import (
    KV_CACHE_GB_PER_TOKEN,
    estimate_all,
    estimate_model,
    load_catalog,
    summary,
    usable_vram_gb,
)
from cli.hardware_detect import hardware_from_profile, load_profile

PROFILE_NAMES = [
    "cpu-only-8gb",
    "laptop-16gb-4gb-vram",
    "laptop-16gb-8gb-vram",
    "desktop-32gb-24gb-vram",
    "apple-m-16gb-unified",
    "workstation-64gb-48gb-vram",
]

# Usable VRAM per profile (GB), hand-calculated as 90% of total:
#   4096 MiB -> 3.6 GB, 8192 MiB -> 7.2 GB, 24576 MiB -> 21.6 GB,
#   49152 MiB -> 44.2 GB (rounded from 44.236)
USABLE_VRAM_GB = {
    "cpu-only-8gb": 0.0,
    "laptop-16gb-4gb-vram": 3.6,
    "laptop-16gb-8gb-vram": 7.2,
    "desktop-32gb-24gb-vram": 21.6,
    "apple-m-16gb-unified": 0.0,  # unified memory: no dedicated VRAM in v1
    "workstation-64gb-48gb-vram": 44.2,
}

TOTAL_RAM_GB = {
    "cpu-only-8gb": 8.0,
    "laptop-16gb-4gb-vram": 16.0,
    "laptop-16gb-8gb-vram": 16.0,
    "desktop-32gb-24gb-vram": 32.0,
    "apple-m-16gb-unified": 16.0,
    "workstation-64gb-48gb-vram": 64.0,
}

# expected verdict fragment for TinyLlama 1.1B (0.63 GB, ctx 2048) per profile:
# needed_vram = 0.63 + 2048 * 0.00001 = 0.65 GB
TINYLLAMA_VERDICT = {
    "cpu-only-8gb": "Will run (CPU only, likely slow)",
    "laptop-16gb-4gb-vram": "Will run (full GPU offload)",   # 0.65 <= 3.6
    "laptop-16gb-8gb-vram": "Will run (full GPU offload)",   # 0.65 <= 7.2
    "desktop-32gb-24gb-vram": "Will run (full GPU offload)", # 0.65 <= 21.6
    "apple-m-16gb-unified": "Will run (CPU only, likely slow)",  # no dedicated VRAM yet
    "workstation-64gb-48gb-vram": "Will run (full GPU offload)", # 0.65 <= 44.2
}


def hardware(profile_name: str) -> dict:
    return hardware_from_profile(load_profile(profile_name)).to_dict()


# --------------------------------------------------------------------------- #
# Usable VRAM
# --------------------------------------------------------------------------- #

class TestUsableVram(unittest.TestCase):
    def test_usable_vram_none_gpu(self):
        self.assertEqual(usable_vram_gb(None), 0.0)

    def test_usable_vram_missing_field(self):
        self.assertEqual(usable_vram_gb({}), 0.0)
        self.assertEqual(usable_vram_gb({"vram_total_mb": 5120}), 0.0)

    def test_usable_vram_handles_null_vram(self):
        # Apple Silicon / unknown GPU entries carry null VRAM
        self.assertEqual(usable_vram_gb({"vram_usable_mb": None}), 0.0)

    def test_usable_vram_is_90_percent(self):
        gpu = {"vram_usable_mb": 4608}
        self.assertAlmostEqual(usable_vram_gb(gpu), 4.5, places=1)


# --------------------------------------------------------------------------- #
# Catalog loading
# --------------------------------------------------------------------------- #

class TestLoadCatalog(unittest.TestCase):
    def test_catalog_has_models(self):
        catalog = load_catalog()
        self.assertIn("models", catalog)
        self.assertGreater(len(catalog["models"]), 0)
        for m in catalog["models"]:
            self.assertIn("id", m)
            self.assertIn("size_gb", m)
            self.assertIn("quantizations", m)


# --------------------------------------------------------------------------- #
# Single-model estimates, hand-calculated
# --------------------------------------------------------------------------- #

class TestEstimateModel(unittest.TestCase):
    def setUp(self):
        self.small_model = {
            "id": "test-small",
            "name": "Test Small",
            "size_gb": 0.63,
            "quantizations": ["Q4_K_M"],
            "context_size": 2048,
        }
        self.huge_model = {
            "id": "test-huge",
            "name": "Test Huge",
            "size_gb": 100.0,
            "quantizations": ["Q4_K_M"],
            "context_size": 2048,
        }

    def test_small_model_needed_vram_hand_calculated(self):
        # needed_vram = 0.63 + 2048 * 0.00001 = 0.63 + 0.02048 = 0.65048 -> 0.65
        hardware_no_gpu = {"gpu": None, "ram": {"total_gb": 16.0}}
        result = estimate_model(self.small_model, hardware_no_gpu)
        expected_kv = 2048 * KV_CACHE_GB_PER_TOKEN
        expected_needed = round(0.63 + expected_kv, 2)
        self.assertAlmostEqual(result["needed_vram_gb"], expected_needed, places=1)
        self.assertEqual(result["needed_vram_gb"], 0.65)

    def test_small_model_full_gpu_offload(self):
        hardware_full_vram = {
            "gpu": {"vram_usable_mb": 4608, "vram_total_mb": 5120},
            "ram": {"total_gb": 8.0},
        }
        result = estimate_model(self.small_model, hardware_full_vram)
        self.assertEqual(result["verdict"], "Will run (full GPU offload)")
        self.assertEqual(result["estimated_ngl"], 99)
        self.assertTrue(result["estimate"])

    def test_medium_model_full_gpu_offload(self):
        # 2.2 GB < 4.5 GB usable VRAM -> full offload
        medium_model = {
            "id": "test-medium", "name": "Test Medium", "size_gb": 2.2,
            "quantizations": ["Q4_K_M"], "context_size": 4096,
        }
        hardware_full_vram = {
            "gpu": {"vram_usable_mb": 4608, "vram_total_mb": 5120},
            "ram": {"total_gb": 8.0},
        }
        result = estimate_model(medium_model, hardware_full_vram)
        self.assertIn("full GPU offload", result["verdict"])

    def test_model_larger_than_vram_partial(self):
        # 5 GB > 4.5 GB usable VRAM, but fits in 8 GB RAM -> partial offload
        large_model = {
            "id": "test-large", "name": "Test Large", "size_gb": 5.0,
            "quantizations": ["Q4_K_M"], "context_size": 2048,
        }
        hardware_full_vram = {
            "gpu": {"vram_usable_mb": 4608, "vram_total_mb": 5120},
            "ram": {"total_gb": 8.0},
        }
        result = estimate_model(large_model, hardware_full_vram)
        self.assertEqual(result["verdict"], "May run (partial GPU offload, slower)")
        self.assertGreater(result["estimated_ngl"], 0)
        self.assertLess(result["estimated_ngl"], 99)

    def test_no_gpu_cpu_only(self):
        hardware_no_gpu = {"gpu": None, "ram": {"total_gb": 16.0}}
        result = estimate_model(self.small_model, hardware_no_gpu)
        self.assertEqual(result["verdict"], "Will run (CPU only, likely slow)")
        self.assertEqual(result["estimated_ngl"], 0)
        self.assertEqual(result["usable_vram_gb"], 0.0)

    def test_null_vram_gpu_cpu_only(self):
        # Apple Silicon style entry: GPU present but no dedicated VRAM yet
        hardware = {"gpu": {"vram_usable_mb": None, "vram_total_mb": None},
                    "ram": {"total_gb": 16.0}}
        result = estimate_model(self.small_model, hardware)
        self.assertEqual(result["verdict"], "Will run (CPU only, likely slow)")
        self.assertEqual(result["estimated_ngl"], 0)

    def test_huge_model_will_not_run(self):
        hardware_full_vram = {
            "gpu": {"vram_usable_mb": 4608, "vram_total_mb": 5120},
            "ram": {"total_gb": 8.0},
        }
        result = estimate_model(self.huge_model, hardware_full_vram)
        self.assertEqual(result["verdict"], "Will not run")
        self.assertEqual(result["confidence"], "high")


# --------------------------------------------------------------------------- #
# All 6 profiles: estimator runs against every profile, on any machine
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
# All 6 profiles: estimator runs against every profile, on any machine
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("profile_name", PROFILE_NAMES)
def test_estimate_all_returns_one_result_per_catalog_model(profile_name):
    results = estimate_all(hardware(profile_name))
    catalog = load_catalog()
    assert len(results) == len(catalog["models"])
    for r in results:
        assert "model_id" in r
        assert "verdict" in r
        assert r["estimate"] is True


@pytest.mark.parametrize("profile_name", PROFILE_NAMES)
def test_tinyllama_verdict_matches_profile(profile_name):
    # Hand-calculated: needed_vram = 0.63 GB + 0.02 GB KV = 0.65 GB.
    results = {r["model_id"]: r for r in estimate_all(hardware(profile_name))}
    result = results["tinyllama-1.1b-chat"]
    expected = TINYLLAMA_VERDICT[profile_name]
    assert result["verdict"] == expected, (
        f"{profile_name}: expected {expected!r}, got {result['verdict']!r}")


@pytest.mark.parametrize("profile_name", PROFILE_NAMES)
def test_cpu_only_profile_never_offloads(profile_name):
    if profile_name == "cpu-only-8gb":
        results = estimate_all(hardware(profile_name))
        for r in results:
            assert "CPU only" in r["verdict"]
            assert r["estimated_ngl"] == 0


@pytest.mark.parametrize("profile_name", PROFILE_NAMES)
def test_huge_model_will_not_run_on_any_profile(profile_name):
    # 100 GB model exceeds every profile's RAM (max 64 GB on workstation).
    huge = dict(self_huge_model())
    result = estimate_model(huge, hardware(profile_name))
    assert result["verdict"] == "Will not run"


# --------------------------------------------------------------------------- #
# Edge-case model sizes across all 6 profiles (hand-calculated matrix)
# --------------------------------------------------------------------------- #

def self_huge_model():
    return {
        "id": "test-huge", "name": "Test Huge", "size_gb": 100.0,
        "quantizations": ["Q4_K_M"], "context_size": 2048,
    }


# (model_size_gb, context_size, {profile: expected verdict fragment})
EDGE_CASES = [
    (
        10.0, 2048,
        {
            "cpu-only-8gb": "Will not run",              # 10 GB > 8 GB RAM
            "laptop-16gb-4gb-vram": "partial GPU offload", # 10 > 3.6 VRAM, <= 16 RAM
            "laptop-16gb-8gb-vram": "partial GPU offload", # 10 > 7.2 VRAM, <= 16 RAM
            "desktop-32gb-24gb-vram": "full GPU offload",   # 10 <= 21.6 VRAM
            "apple-m-16gb-unified": "CPU only",            # no dedicated VRAM, <= 16 RAM
            "workstation-64gb-48gb-vram": "full GPU offload", # 10 <= 44.2 VRAM
        },
    ),
    (
        50.0, 2048,
        {
            "cpu-only-8gb": "Will not run",              # 50 > 8 RAM
            "laptop-16gb-4gb-vram": "Will not run",      # 50 > 16 RAM
            "laptop-16gb-8gb-vram": "Will not run",      # 50 > 16 RAM
            "desktop-32gb-24gb-vram": "Will not run",    # 50 > 32 RAM
            "apple-m-16gb-unified": "Will not run",      # 50 > 16 RAM
            "workstation-64gb-48gb-vram": "partial GPU offload", # 50 > 44.2 VRAM, <= 64 RAM
        },
    ),
]

EDGE_PARAMS = [
    (profile_name, size, ctx, fragment)
    for size, ctx, matrix in EDGE_CASES
    for profile_name, fragment in matrix.items()
]


@pytest.mark.parametrize("profile_name,size_gb,context_size,fragment", EDGE_PARAMS)
def test_verdict_fragment(profile_name, size_gb, context_size, fragment):
    model = {
        "id": "test-edge", "name": "Test Edge", "size_gb": size_gb,
        "quantizations": ["Q4_K_M"], "context_size": context_size,
    }
    result = estimate_model(model, hardware(profile_name))
    assert fragment in result["verdict"], (
        f"{profile_name} {size_gb}GB: got {result['verdict']!r}")
    if "partial GPU offload" in fragment:
        assert result["estimated_ngl"] > 0
        assert result["estimated_ngl"] < 99


class TestSummary(unittest.TestCase):
    def test_summary_structure(self):
        hardware_full_vram = {
            "gpu": {"vram_usable_mb": 4608, "vram_total_mb": 5120},
            "ram": {"total_gb": 8.0},
        }
        s = summary(hardware_full_vram)
        self.assertIn("usable_vram_gb", s)
        self.assertIn("total_models", s)
        self.assertIn("counts_by_verdict", s)
        self.assertIn("results", s)
        self.assertAlmostEqual(s["usable_vram_gb"], 4.5, places=1)
        self.assertEqual(s["total_models"], 5)


@pytest.mark.parametrize("profile_name", PROFILE_NAMES)
def test_summary_against_profile(profile_name):
    s = summary(hardware(profile_name))
    assert s["total_models"] == 5
    assert sum(s["counts_by_verdict"].values()) == 5
    assert isinstance(s["usable_vram_gb"], float)


if __name__ == "__main__":
    unittest.main()
