"""Unit tests for EdgeForge M4 desktop API.

Run with:  python -m unittest tests.test_desktop_api -v
"""

import os
import sys
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from desktop.app import Api  # noqa: E402


class TestApi(unittest.TestCase):
    def setUp(self):
        self.api = Api()

    def test_detect_hardware_returns_dict(self):
        result = self.api.detect_hardware()
        self.assertIn("os", result)
        self.assertIn("cpu", result)
        self.assertIn("ram", result)
        self.assertIn("gpu", result)
        self.assertIsInstance(result["os"]["name"], str)
        self.assertIsInstance(result["cpu"]["logical_cores"], int)
        self.assertIsInstance(result["ram"]["total_gb"], float)

    def test_estimate_fit_returns_list(self):
        hardware = {
            "os": {"name": "Windows", "version": "11", "architecture": "x64"},
            "cpu": {"name": "Test CPU", "physical_cores": 8, "logical_cores": 16},
            "ram": {"total_gb": 16.0, "available_gb": 8.0},
            "gpu": {
                "name": "NVIDIA RTX 2050",
                "vram_total_mb": 4096,
                "vram_usable_mb": 3686,
            },
        }
        results = self.api.estimate_fit(hardware)
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)
        for r in results:
            self.assertIn("model_id", r)
            self.assertIn("verdict", r)
            self.assertIn("estimated_ngl", r)
            self.assertTrue(r["estimate"])

    def test_estimate_fit_no_gpu(self):
        hardware = {
            "os": {"name": "Windows", "version": "11", "architecture": "x64"},
            "cpu": {"name": "Test CPU", "physical_cores": 4, "logical_cores": 8},
            "ram": {"total_gb": 8.0, "available_gb": 4.0},
            "gpu": None,
        }
        results = self.api.estimate_fit(hardware)
        self.assertIsInstance(results, list)
        # All should be CPU only or will not run (no GPU)
        for r in results:
            self.assertIn("CPU only", r["verdict"])

    def test_chat_returns_placeholder(self):
        reply = self.api.chat("Hello, how are you?")
        self.assertIsInstance(reply, str)
        self.assertIn("Hello, how are you?", reply)
        self.assertIn("M5", reply)


if __name__ == "__main__":
    unittest.main()
