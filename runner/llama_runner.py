"""EdgeForge M2 — llama.cpp runner wrapper.

Starts, stops, and streams the llama.cpp server subprocess. Handles crashes,
timeouts, and graceful shutdown. Pure Python stdlib — no third-party packages.

The llama.cpp server binary is downloaded separately (see M2 notes for the
exact official URL). This module only wraps an existing binary.

Usage:
    from runner.llama_runner import LlamaRunner, RunResult

    def on_log(line: str):
        print(line)

    runner = LlamaRunner(bin_path="bin/llama-server.exe", log_callback=on_log)
    result = runner.start(
        model_path="models/mymodel.Q4_K_M.gguf",
        ngl=20,      # GPU layers to offload
        ctx=2048,    # context size
        threads=8,   # CPU threads
        port=8080,   # HTTP server port
    )
    if result.success:
        # chat via http://127.0.0.1:8080/completion
        runner.stop()
"""

import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class RunResult:
    """Outcome of a runner start attempt."""

    success: bool
    pid: Optional[int] = None
    port: Optional[int] = None
    error: Optional[str] = None
    startup_time_s: Optional[float] = None


@dataclass
class ProcessInfo:
    """Metadata about a running llama.cpp server process."""

    pid: int
    port: int
    start_time: float
    model_path: str
    ngl: int
    ctx: int
    threads: int


class LlamaRunner:
    """Wrapper around the llama.cpp server subprocess.

    Responsibilities:
      * Start llama-server.exe with the right flags (-m, -c, -ngl, -t, --port).
      * Stream stdout/stderr to a caller-provided log callback (live logs).
      * Wait for the HTTP server to become ready before reporting success.
      * Stop the process gracefully (SIGTERM, then SIGKILL).
      * Detect crashes (non-zero exit code) and expose the exit code.
    """

    def __init__(
        self,
        bin_path: str,
        log_callback: Optional[Callable[[str], None]] = None,
    ):
        self.bin_path = bin_path
        self.log_callback = log_callback
        self._proc: Optional[subprocess.Popen] = None
        self._info: Optional[ProcessInfo] = None
        self._stdout_thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------ #
    # Status
    # ------------------------------------------------------------------ #
    @property
    def is_running(self) -> bool:
        """True if the subprocess is still alive."""
        if self._proc is None:
            return False
        return self._proc.poll() is None

    @property
    def info(self) -> Optional[ProcessInfo]:
        """Running process metadata, or None if not started."""
        return self._info

    def exit_code(self) -> Optional[int]:
        """Subprocess exit code, or None if still running / never started."""
        if self._proc is None:
            return None
        return self._proc.poll()

    def crash_detected(self) -> bool:
        """True if the subprocess exited with a non-zero code."""
        if self._proc is None:
            return False
        if self.is_running:
            return False
        code = self._proc.returncode
        return code is not None and code != 0

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def start(
        self,
        model_path: str,
        ngl: int,
        ctx: int = 2048,
        threads: int = 8,
        port: int = 8080,
        timeout_s: int = 30,
    ) -> RunResult:
        """Start llama.cpp server as a subprocess.

        Args:
            model_path: Path to the GGUF model file.
            ngl: Number of GPU layers to offload (-ngl).
            ctx: Context size (-c).
            threads: CPU threads (-t).
            port: HTTP server port.
            timeout_s: Seconds to wait for the server to become ready.

        Returns:
            RunResult with success/failure details.
        """
        if self.is_running:
            return RunResult(success=False, error="Already running")

        if not os.path.isfile(self.bin_path):
            return RunResult(success=False, error=f"Binary not found: {self.bin_path}")

        if not os.path.isfile(model_path):
            return RunResult(success=False, error=f"Model not found: {model_path}")

        cmd = [
            self.bin_path,
            "-m", model_path,
            "-c", str(ctx),
            "-ngl", str(ngl),
            "-t", str(threads),
            "--host", "127.0.0.1",
            "--port", str(port),
        ]

        start = time.time()
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except Exception as exc:  # binary missing, permission, etc.
            return RunResult(success=False, error=f"Failed to start: {exc}")

        self._info = ProcessInfo(
            pid=self._proc.pid,
            port=port,
            start_time=start,
            model_path=model_path,
            ngl=ngl,
            ctx=ctx,
            threads=threads,
        )

        # Stream stdout/stderr in background daemon threads so they don't
        # block the main thread while the server runs.
        self._stdout_thread = threading.Thread(
            target=self._pump_stream, args=(self._proc.stdout, "stdout"), daemon=True
        )
        self._stderr_thread = threading.Thread(
            target=self._pump_stream, args=(self._proc.stderr, "stderr"), daemon=True
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

        # Wait for the HTTP server to become ready.
        pid = self._proc.pid
        ready = self._wait_for_ready(timeout_s)
        if not ready:
            self.stop()
            return RunResult(
                success=False,
                error=(
                    f"Server did not become ready on port {port} within {timeout_s}s"
                ),
                pid=pid,
            )

        return RunResult(
            success=True,
            pid=self._proc.pid,
            port=port,
            startup_time_s=time.time() - start,
        )

    def stop(self, timeout_s: int = 10) -> bool:
        """Stop the running llama.cpp server.

        Sends SIGTERM, then SIGKILL if it doesn't exit in time. Returns True
        if the process exited cleanly.
        """
        if not self.is_running:
            return True

        try:
            self._proc.terminate()  # SIGTERM (or TerminateProcess on Windows)
            self._proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                self._proc.kill()  # SIGKILL
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                return False

        self._proc = None
        self._info = None
        return True

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _pump_stream(self, stream, label: str):
        """Read lines from a subprocess stream and forward to log_callback."""
        try:
            for line in iter(stream.readline, ""):
                if not line:
                    break
                if self.log_callback:
                    self.log_callback(f"[{label}] {line.rstrip()}")
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def _wait_for_ready(self, timeout_s: int) -> bool:
        """Poll the HTTP /completion endpoint until it responds."""
        if self._info is None:
            return False
        deadline = time.time() + timeout_s
        url = f"http://127.0.0.1:{self._info.port}/completion"
        body = json.dumps({"prompt": "", "n_predict": 0}).encode()

        while time.time() < deadline:
            if not self.is_running:
                return False
            try:
                req = urllib.request.Request(
                    url,
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=2) as resp:
                    if resp.status == 200:
                        return True
            except Exception:
                time.sleep(0.5)
        return False
