"""EdgeForge M4/M5 — Desktop UI shell (pywebview + React/Vite frontend).

Serves the built React frontend and exposes Python backend functions
(hardware detection, fit estimator, model runner + chat metrics) to the
frontend via pywebview's window API.

Usage:
    .venv\\Scripts\\python.exe desktop\\app.py
"""

import json
import os
import sys
from typing import Optional

import webview

# Add project root to path so we can import cli, catalog, runner
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from cli.hardware_detect import detect_hardware  # noqa: E402
from catalog.fit_estimator import summary  # noqa: E402
from runner.download import DownloadError, ensure_llama_binary, ensure_model  # noqa: E402
from runner.llama_runner import LlamaRunner, PerformanceMetrics  # noqa: E402

# Path to the built React frontend
DIST_DIR = os.path.join(PROJECT_ROOT, "frontend", "dist")
INDEX_HTML = os.path.join(DIST_DIR, "index.html")

# Default llama.cpp server port
DEFAULT_PORT = 8080


class Api:
    """Python API exposed to the frontend via window.pywebview.api."""

    def __init__(self):
        self._runner: Optional[LlamaRunner] = None
        self._current_model: Optional[str] = None
        self._last_metrics: Optional[dict] = None

    # ------------------------------------------------------------------ #
    # Hardware detection
    # ------------------------------------------------------------------ #
    def detect_hardware(self):
        """Detect hardware and return as JSON-serializable dict."""
        spec = detect_hardware()
        return {
            "os": spec.os.to_dict(),
            "cpu": spec.cpu.to_dict(),
            "ram": spec.ram.to_dict(),
            "gpu": spec.gpu.to_dict() if spec.gpu else None,
        }

    def estimate_fit(self, hardware):
        """Run fit estimator against detected hardware."""
        result = summary(hardware)
        return result.get("results", [])

    # ------------------------------------------------------------------ #
    # Model runner (M5)
    # ------------------------------------------------------------------ #
    def start_model(
        self,
        model_path: str,
        ngl: int,
        ctx: int = 2048,
        threads: int = 8,
        port: int = DEFAULT_PORT,
    ) -> dict:
        """Start a llama.cpp model server.

        Returns a dict with success/failure and startup info.
        """
        if self._runner is not None and self._runner.is_running:
            return {
                "success": False,
                "error": "A model is already running. Stop it first.",
            }

        # Ensure llama.cpp binary exists (download if missing).
        # If download fails (e.g. no network), fall back to the default path;
        # LlamaRunner.start() will surface a clear "binary not found" error.
        try:
            bin_path = ensure_llama_binary()
        except DownloadError:
            bin_path = "bin/llama-server.exe"

        # Ensure model file exists (download from catalog if missing).
        if not os.path.isfile(model_path):
            downloaded = self._download_model_from_catalog(model_path)
            if downloaded:
                model_path = downloaded
            else:
                return {"success": False, "error": f"Model not found: {model_path}"}

        runner = LlamaRunner(bin_path=bin_path)
        result = runner.start(
            model_path=model_path,
            ngl=ngl,
            ctx=ctx,
            threads=threads,
            port=port,
        )

        if result.success:
            self._runner = runner
            self._current_model = model_path
            self._last_metrics = None
            return {
                "success": True,
                "pid": result.pid,
                "port": result.port,
                "startup_time_s": result.startup_time_s,
                "model": model_path,
            }
        else:
            return {"success": False, "error": result.error}

    def _download_model_from_catalog(self, model_path: str) -> Optional[str]:
        """Try to download a model from the catalog if its filename matches.

        Looks up ``model_path``'s basename in ``catalog.json``. If a matching
        entry is found, downloads the model via :func:`ensure_model` and
        returns the local path. Returns ``None`` if no match or download fails.

        Args:
            model_path: The model path requested by the frontend.

        Returns:
            The local path to the downloaded model, or None.
        """
        catalog_path = os.path.join(PROJECT_ROOT, "catalog", "catalog.json")
        try:
            with open(catalog_path, "r", encoding="utf-8") as f:
                catalog = json.load(f)
        except (OSError, json.JSONDecodeError):
            return None

        filename = os.path.basename(model_path)
        for m in catalog.get("models", []):
            if m.get("filename") == filename:
                try:
                    return ensure_model(m["id"])
                except DownloadError:
                    return None
        return None

    def stop_model(self) -> dict:
        """Stop the running llama.cpp server.

        Returns a dict with success/failure.
        """
        if self._runner is None or not self._runner.is_running:
            self._runner = None
            self._current_model = None
            self._last_metrics = None
            return {"success": True, "message": "No model was running."}

        ok = self._runner.stop()
        self._runner = None
        self._current_model = None
        self._last_metrics = None
        return {"success": ok, "message": "Model stopped." if ok else "Failed to stop."}

    def get_status(self) -> dict:
        """Return current runner status and last metrics."""
        if self._runner is None:
            return {
                "running": False,
                "model": None,
                "metrics": None,
            }
        return {
            "running": self._runner.is_running,
            "model": self._current_model,
            "metrics": self._last_metrics,
            "crash_detected": self._runner.crash_detected(),
        }

    def chat(self, message: str) -> dict:
        """Send a chat message to the running model and stream the response.

        Returns a dict with the full response and final performance metrics.
        If no model is running, returns a placeholder.
        """
        if self._runner is None or not self._runner.is_running:
            return {
                "response": (
                    "llama.cpp runner not started. Start a model from the "
                    "Catalog page first."
                ),
                "metrics": None,
            }

        port = self._runner.info.port if self._runner.info else DEFAULT_PORT

        full_text = ""
        metrics = None
        for token, m in self._runner.chat_stream(message, port=port):
            full_text += token
            if m is not None:
                metrics = m

        self._last_metrics = (
            {
                "load_time_s": metrics.load_time_s,
                "total_tokens": metrics.total_tokens,
                "generation_time_s": metrics.generation_time_s,
                "tokens_per_second": metrics.tokens_per_second,
                "peak_ram_mb": metrics.peak_ram_mb,
                "peak_vram_mb": metrics.peak_vram_mb,
            }
            if metrics
            else None
        )

        return {"response": full_text, "metrics": self._last_metrics}

    # ------------------------------------------------------------------ #
    # Chat placeholder (original M4 API, kept for compatibility)
    # ------------------------------------------------------------------ #
    def chat_placeholder(self, message: str) -> str:
        """Placeholder chat response (kept for backward compatibility)."""
        return (
            "llama.cpp runner integration coming in M5. "
            f"Your message was: '{message}'"
        )


def main():
    if not os.path.isfile(INDEX_HTML):
        print(f"Frontend not built at {INDEX_HTML}")
        print("Run: cd frontend && npm run build")
        sys.exit(1)

    api = Api()

    window = webview.create_window(
        "EdgeForge",
        f"file://{INDEX_HTML}",
        js_api=api,
        width=1200,
        height=800,
        resizable=True,
    )

    webview.start(debug=False)


if __name__ == "__main__":
    main()
