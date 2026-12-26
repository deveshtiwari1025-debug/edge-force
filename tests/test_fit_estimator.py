"""Unit tests for EdgeForge M3 fit estimator.

Run with:  python -m unittest tests.test_fit_estimator -v
"""

import unittest
from catalog.fit_estimator import (
    KV_CACHE_GB_PER_TOKEN,
    estimate_all,
    estimate_model,
    load_catalog,
    summary,
    usable_vram_gb,
)


class TestUsableVram(unittest.TestCase):
    def test_usable_vram_is_90_percent(self):
        gpu = {"vram_usable_mb": 3686}
        self.assertAlmostEqual(usable_vram_gb(gpu), 3.6, places=1)

    def test_usable_vram_none_gpu(self):
        self.assertEqual(usable_vram_gb(None), 0.0)

    def test_usable_vram_missing_field(self):
        self.assertEqual(usable_vram_gb({}), 0.0)


class TestLoadCatalog(unittest.TestCase):
    def test_catalog_has_models(self):
        catalog = load_catalog()
        self.assertIn("models", catalog)
        self.assertGreater(len(catalog["models"]), 0)
        for m in catalog["models"]:
            self.assertIn("id", m)
            self.assertIn("size_gb", m)
            self.assertIn("quantizations", m)


class TestEstimateModel(unittest.TestCase):
    def setUp(self):
        self.hardware_full_vram = {
            "gpu": {"vram_usable_mb": 3686, "vram_total_mb": 4096},
            "ram": {"total_gb": 16.0},
        }
        self.hardware_no_gpu = {
            "gpu": None,
            "ram": {"total_gb": 16.0},
        }
        self.small_model = {
            "id": "test-small",
            "name": "Test Small",
            "size_gb": 0.63,
            "quantizations": ["Q4_K_M"],
            "context_size": 2048,
        }
        self.medium_model = {
            "id": "test-medium",
            "name": "Test Medium",
            "size_gb": 2.2,
            "quantizations": ["Q4_K_M"],
            "context_size": 4096,
        }
        self.huge_model = {
            "id": "test-huge",
            "name": "Test Huge",
            "size_gb": 50.0,
            "quantizations": ["Q4_K_M"],
            "context_size": 2048,
        }

    def test_small_model_full_gpu_offload(self):
        result = estimate_model(self.small_model, self.hardware_full_vram)
        self.assertEqual(result["verdict"], "Will run (full GPU offload)")
        self.assertEqual(result["estimated_ngl"], 99)
        self.assertTrue(result["estimate"])
        self.assertGreater(result["usable_vram_gb"], 0)

    def test_small_model_needed_vram(self):
        result = estimate_model(self.small_model, self.hardware_full_vram)
        expected_kv = 2048 * KV_CACHE_GB_PER_TOKEN
        expected_needed = 0.63 + expected_kv
        self.assertAlmostEqual(result["needed_vram_gb"], round(expected_needed, 2), places=1)

    def test_medium_model_full_gpu_offload(self):
        # 2.2 GB < 3.686 GB usable VRAM, so full offload
        result = estimate_model(self.medium_model, self.hardware_full_vram)
        self.assertIn("full GPU offload", result["verdict"])

    def test_model_larger_than_vram_partial(self):
        # 5 GB > 3.686 GB usable VRAM, but fits in 16 GB RAM
        large_model = {
            "id": "test-large",
            "name": "Test Large",
            "size_gb": 5.0,
            "quantizations": ["Q4_K_M"],
            "context_size": 2048,
        }
        result = estimate_model(large_model, self.hardware_full_vram)
        self.assertEqual(result["verdict"], "May run (partial GPU offload, slower)")
        self.assertGreater(result["estimated_ngl"], 0)
        self.assertLess(result["estimated_ngl"], 99)

    def test_no_gpu_cpu_only(self):
        result = estimate_model(self.small_model, self.hardware_no_gpu)
        self.assertEqual(result["verdict"], "Will run (CPU only, likely slow)")
        self.assertEqual(result["estimated_ngl"], 0)
        self.assertEqual(result["usable_vram_gb"], 0.0)

    def test_huge_model_will_not_run(self):
        result = estimate_model(self.huge_model, self.hardware_full_vram)
        self.assertEqual(result["verdict"], "Will not run")
        self.assertEqual(result["confidence"], "high")


class TestEstimateAll(unittest.TestCase):
    def test_estimate_all_returns_results(self):
        hardware = {
            "gpu": {"vram_usable_mb": 3686, "vram_total_mb": 4096},
            "ram": {"total_gb": 16.0},
        }
        results = estimate_all(hardware)
        self.assertEqual(len(results), 5)  # 5 models in catalog
        for r in results:
            self.assertIn("model_id", r)
            self.assertIn("verdict", r)
            self.assertTrue(r["estimate"])

    def test_estimate_all_has_full_offload_verdicts(self):
        hardware = {
            "gpu": {"vram_usable_mb": 3686, "vram_total_mb": 4096},
            "ram": {"total_gb": 16.0},
        }
        results = estimate_all(hardware)
        verdicts = {r["verdict"] for r in results}
        self.assertTrue(any("full GPU offload" in v for v in verdicts))


class TestSummary(unittest.TestCase):
    def test_summary_structure(self):
        hardware = {
            "gpu": {"vram_usable_mb": 3686, "vram_total_mb": 4096},
            "ram": {"total_gb": 16.0},
        }
        s = summary(hardware)
        self.assertIn("usable_vram_gb", s)
        self.assertIn("total_models", s)
        self.assertIn("counts_by_verdict", s)
        self.assertIn("results", s)
        self.assertAlmostEqual(s["usable_vram_gb"], 3.6, places=1)
        self.assertEqual(s["total_models"], 5)


if __name__ == "__main__":
    unittest.main()
