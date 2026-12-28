"""EdgeForge M4 — Desktop UI shell (pywebview + React/Vite frontend).

Serves the built React frontend and exposes Python backend functions
(hardware detection, fit estimator) to the frontend via pywebview's window API.

Usage:
    .venv\\Scripts\\python.exe desktop\\app.py
"""

import os
import sys

import webview

# Add project root to path so we can import cli and catalog
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from cli.hardware_detect import detect_hardware  # noqa: E402
from catalog.fit_estimator import summary  # noqa: E402

# Path to the built React frontend
DIST_DIR = os.path.join(PROJECT_ROOT, "frontend", "dist")
INDEX_HTML = os.path.join(DIST_DIR, "index.html")


class Api:
    """Python API exposed to the frontend via window.pywebview.api."""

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

    def chat(self, message):
        """Send a chat message. Not yet connected to llama.cpp (M5+).

        Returns a placeholder response until the runner is wired up.
        """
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
