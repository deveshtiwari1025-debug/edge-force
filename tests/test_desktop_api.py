"""Unit tests for EdgeForge M4/M5 desktop API.

Run with:  python -m unittest tests.test_desktop_api -v
"""

import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from desktop.app import Api  # noqa: E402


class TestApi(unittest.TestCase):
    def setUp(self):
        self.api = Api()
        # Never hit the network (GitHub release lookup / zip download) from
        # unit tests that start a runner with no local llama-server binary.
        bin_patcher = patch(
            "desktop.app.ensure_llama_binary",
            return_value="bin/llama-server.exe",
        )
        bin_patcher.start()
        self.addCleanup(bin_patcher.stop)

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
                "name": "NVIDIA GPU",
                "vram_total_mb": 5120,
                "vram_usable_mb": 4608,
            },
        }
        results = self.api.estimate_fit(hardware)
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)
        for r in results:
            self.assertIn("model_id", r)
            self.assertIn("verdict", r)
            self.assertIn("estimated_ngl", r)
            self.assertIn("memory", r)
            self.assertIn("weights_gb", r["memory"])
            self.assertIn("kv_cache_gb", r["memory"])
            self.assertIn("runtime_overhead_gb", r["memory"])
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
        # No GPU: nothing is offloaded to VRAM; fitting models run CPU only.
        for r in results:
            self.assertEqual(r["gpu_layers"], 0)
            self.assertEqual(r["mode"], "cpu_only")
            self.assertNotEqual(r["verdict"], "Runs well")
            self.assertEqual(r["verdict"], "Runs with offload, slower")

    def test_chat_no_model_returns_placeholder(self):
        result = self.api.chat("Hello, how are you?")
        self.assertIsInstance(result, dict)
        self.assertIn("response", result)
        self.assertIn("metrics", result)
        self.assertIsNone(result["metrics"])
        self.assertIn("not started", result["response"])

    def test_get_status_no_runner(self):
        status = self.api.get_status()
        self.assertFalse(status["running"])
        self.assertIsNone(status["model"])
        self.assertIsNone(status["metrics"])

    @patch("desktop.app.LlamaRunner")
    def test_start_model_success(self, mock_runner_class):
        bin_fd, bin_path = tempfile.mkstemp(suffix=".exe")
        os.close(bin_fd)
        model_fd, model_path = tempfile.mkstemp(suffix=".gguf")
        os.close(model_fd)
        try:
            mock_runner = MagicMock()
            mock_runner.is_running = True
            mock_runner.info.port = 8080
            mock_runner.start.return_value = MagicMock(
                success=True, pid=1234, port=8080, startup_time_s=2.5
            )
            mock_runner_class.return_value = mock_runner

            result = self.api.start_model(
                model_path=model_path, ngl=20, port=8080
            )
            self.assertTrue(result["success"])
            self.assertEqual(result["pid"], 1234)
            self.assertEqual(result["port"], 8080)
            self.assertEqual(result["startup_time_s"], 2.5)
            self.assertEqual(self.api._current_model, model_path)
        finally:
            os.unlink(bin_path)
            os.unlink(model_path)

    @patch("desktop.app.LlamaRunner")
    def test_start_model_already_running(self, mock_runner_class):
        model_fd, model_path = tempfile.mkstemp(suffix=".gguf")
        os.close(model_fd)
        try:
            mock_runner = MagicMock()
            mock_runner.is_running = True
            mock_runner_class.return_value = mock_runner

            # First start
            mock_runner.start.return_value = MagicMock(
                success=True, pid=1, port=8080, startup_time_s=1.0
            )
            self.api.start_model(model_path=model_path, ngl=0)

            # Second start should fail
            result = self.api.start_model(model_path=model_path, ngl=0)
            self.assertFalse(result["success"])
            self.assertIn("already running", result["error"])
        finally:
            os.unlink(model_path)

    @patch("desktop.app.LlamaRunner")
    def test_stop_model(self, mock_runner_class):
        model_fd, model_path = tempfile.mkstemp(suffix=".gguf")
        os.close(model_fd)
        try:
            mock_runner = MagicMock()
            mock_runner.is_running = True
            mock_runner.stop.return_value = True
            mock_runner_class.return_value = mock_runner

            mock_runner.start.return_value = MagicMock(
                success=True, pid=1, port=8080, startup_time_s=1.0
            )
            self.api.start_model(model_path=model_path, ngl=0)

            result = self.api.stop_model()
            self.assertTrue(result["success"])
            self.assertIsNone(self.api._current_model)
        finally:
            os.unlink(model_path)

    @patch("desktop.app.LlamaRunner")
    def test_chat_returns_metrics(self, mock_runner_class):
        model_fd, model_path = tempfile.mkstemp(suffix=".gguf")
        os.close(model_fd)
        try:
            mock_runner = MagicMock()
            mock_runner.is_running = True
            mock_runner.info.port = 8080

            # Mock chat_stream to yield tokens then metrics
            def fake_chat_stream(message, port, n_predict=128, temperature=0.7):
                yield "Hello", None
                yield " world", None
                from runner.llama_runner import PerformanceMetrics

                yield "", PerformanceMetrics(
                    load_time_s=0.5,
                    total_tokens=2,
                    generation_time_s=0.1,
                    tokens_per_second=20.0,
                    peak_ram_mb=512.0,
                    peak_vram_mb=1024.0,
                )

            mock_runner.chat_stream.side_effect = fake_chat_stream
            mock_runner_class.return_value = mock_runner

            mock_runner.start.return_value = MagicMock(
                success=True, pid=1, port=8080, startup_time_s=1.0
            )
            self.api.start_model(model_path=model_path, ngl=0)

            result = self.api.chat("Hi")
            self.assertEqual(result["response"], "Hello world")
            self.assertIsNotNone(result["metrics"])
            self.assertEqual(result["metrics"]["tokens_per_second"], 20.0)
            self.assertEqual(result["metrics"]["total_tokens"], 2)
            self.assertEqual(result["metrics"]["peak_vram_mb"], 1024.0)
        finally:
            os.unlink(model_path)

    @patch("desktop.app.LlamaRunner")
    def test_get_status_with_runner(self, mock_runner_class):
        model_fd, model_path = tempfile.mkstemp(suffix=".gguf")
        os.close(model_fd)
        try:
            mock_runner = MagicMock()
            mock_runner.is_running = True
            mock_runner.crash_detected.return_value = False
            mock_runner_class.return_value = mock_runner

            mock_runner.start.return_value = MagicMock(
                success=True, pid=1, port=8080, startup_time_s=1.0
            )
            self.api.start_model(model_path=model_path, ngl=0)
            self.api._last_metrics = {"tokens_per_second": 15.0}

            status = self.api.get_status()
            self.assertTrue(status["running"])
            self.assertEqual(status["model"], model_path)
            self.assertEqual(status["metrics"]["tokens_per_second"], 15.0)
            self.assertFalse(status["crash_detected"])
        finally:
            os.unlink(model_path)


    @patch("desktop.app.ensure_llama_binary")
    @patch("desktop.app.ensure_model")
    @patch("desktop.app.LlamaRunner")
    def test_start_model_by_catalog_id_downloads(
        self, mock_runner_class, mock_ensure_model, mock_ensure_bin
    ):
        mock_ensure_bin.return_value = "bin/llama-server.exe"
        mock_ensure_model.return_value = "models/TinyLlama-Q4_K_M.gguf"
        mock_runner = MagicMock()
        mock_runner.is_running = True
        mock_runner.start.return_value = MagicMock(
            success=True, pid=7, port=8080, startup_time_s=1.2
        )
        mock_runner_class.return_value = mock_runner

        with patch(
            "desktop.app.os.path.isfile",
            side_effect=lambda p: p != "tinyllama-1.1b-chat",
        ):
            result = self.api.start_model(
                model_path="tinyllama-1.1b-chat", ngl=10
            )

        self.assertTrue(result["success"])
        self.assertEqual(result["model_id"], "tinyllama-1.1b-chat")
        mock_ensure_model.assert_called_once()
        self.assertEqual(self.api._current_model_id, "tinyllama-1.1b-chat")
        status = self.api.get_status()
        self.assertEqual(status["model_id"], "tinyllama-1.1b-chat")
        self.assertIsNone(status["error"])

    @patch("desktop.app.ensure_llama_binary")
    @patch("desktop.app.ensure_model")
    @patch("desktop.app.LlamaRunner")
    def test_start_model_download_error_is_reported(
        self, mock_runner_class, mock_ensure_model, mock_ensure_bin
    ):
        from runner.download import DownloadError

        mock_ensure_bin.return_value = "bin/llama-server.exe"
        mock_ensure_model.side_effect = DownloadError("network unreachable")

        with patch(
            "desktop.app.os.path.isfile",
            side_effect=lambda p: p != "tinyllama-1.1b-chat",
        ):
            result = self.api.start_model(
                model_path="tinyllama-1.1b-chat", ngl=10
            )

        self.assertFalse(result["success"])
        self.assertIn("network unreachable", result["error"])
        mock_runner_class.assert_not_called()
        self.assertEqual(self.api.get_status()["error"], result["error"])

    @patch("desktop.app.LlamaRunner")
    def test_stop_model_failure_keeps_runner_and_reports_error(
        self, mock_runner_class
    ):
        model_fd, model_path = tempfile.mkstemp(suffix=".gguf")
        os.close(model_fd)
        try:
            mock_runner = MagicMock()
            mock_runner.is_running = True
            mock_runner.stop.return_value = False
            mock_runner.start.return_value = MagicMock(
                success=True, pid=1, port=8080, startup_time_s=1.0
            )
            mock_runner_class.return_value = mock_runner

            self.api.start_model(model_path=model_path, ngl=0)
            result = self.api.stop_model()

            self.assertFalse(result["success"])
            self.assertIn("error", result)
            self.assertIsNotNone(self.api._runner)
            self.assertEqual(self.api.get_status()["error"], result["error"])
        finally:
            os.unlink(model_path)


if __name__ == "__main__":
    unittest.main()
