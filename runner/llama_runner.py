"""EdgeForge M2/M5 — llama.cpp runner wrapper with performance metrics.

Starts, stops, and streams the llama.cpp server subprocess. Handles crashes,
timeouts, and graceful shutdown. Pure Python stdlib — no third-party packages.

The llama.cpp server binary is downloaded separately (see M2 notes for the
exact official URL). This module only wraps an existing binary.

Usage:
    from runner.llama_runner import LlamaRunner, RunResult, PerformanceMetrics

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
        # Stream a chat response and collect metrics
        for token, metrics in runner.chat_stream("Hello, how are you?", port=8080):
            print(token, end="", flush=True)
        print(f"\nTokens/sec: {metrics.tokens_per_second:.1f}")
        runner.stop()
"""

import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Iterator, Optional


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


@dataclass
class PerformanceMetrics:
    """Real measurements from a chat inference run.

    All values are measured, not estimated (unlike M3 fit estimator).
    """

    load_time_s: float = 0.0          # Time from request to first token
    total_tokens: int = 0             # Number of tokens generated
    generation_time_s: float = 0.0    # Time spent generating tokens
    tokens_per_second: float = 0.0    # total_tokens / generation_time_s
    peak_ram_mb: float = 0.0          # Peak RAM used by llama-server process
    peak_vram_mb: float = 0.0         # Peak VRAM used by GPU during inference


class LlamaRunner:
    """Wrapper around the llama.cpp server subprocess.

    Responsibilities:
      * Start llama-server.exe with the right flags (-m, -c, -ngl, -t, --port).
      * Stream stdout/stderr to a caller-provided log callback (live logs).
      * Wait for the HTTP server to become ready before reporting success.
      * Stream chat responses via HTTP /completion with token-level metrics.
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
        self._monitor_thread: Optional[threading.Thread] = None
        self._monitoring = False
        self._peak_ram_mb = 0.0
        self._peak_vram_mb = 0.0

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

        abs_bin_path = os.path.abspath(self.bin_path)
        abs_model_path = os.path.abspath(model_path)

        if not os.path.isfile(abs_bin_path):
            return RunResult(success=False, error=f"Binary not found: {self.bin_path}")

        if not os.path.isfile(abs_model_path):
            return RunResult(success=False, error=f"Model not found: {model_path}")

        cmd = [
            abs_bin_path,
            "-m", abs_model_path,
            "-c", str(ctx),
            "-ngl", str(ngl),
            "-t", str(threads),
            "--host", "127.0.0.1",
            "--port", str(port),
        ]

        # Launch from the binary's directory so Windows resolves sibling DLLs
        # (llama-server-impl.dll, ggml*.dll, etc.) next to llama-server.exe.
        bin_dir = os.path.dirname(abs_bin_path)
        start = time.time()
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                cwd=bin_dir,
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
        self._monitoring = False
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
    # Chat streaming + performance metrics (M5)
    # ------------------------------------------------------------------ #
    def chat_stream(
        self,
        message: str,
        port: int,
        n_predict: int = 128,
        temperature: float = 0.7,
    ) -> Iterator[tuple[str, Optional[PerformanceMetrics]]]:
        """Stream a chat response from the running llama.cpp server.

        Yields (token, metrics) pairs. ``metrics`` is None while streaming
        and contains the final PerformanceMetrics on the last yield.

        Args:
            message: User prompt to send to the model.
            port: HTTP port the llama-server is listening on.
            n_predict: Maximum number of tokens to generate.
            temperature: Sampling temperature.

        Yields:
            (token_text, metrics) where metrics is None for intermediate
            tokens and a PerformanceMetrics object on the final yield.
        """
        if not self.is_running or self._info is None:
            yield "Error: llama.cpp server is not running.", None
            return

        url = f"http://127.0.0.1:{port}/completion"
        payload = {
            "prompt": message,
            "n_predict": n_predict,
            "temperature": temperature,
            "stream": True,
        }
        body = json.dumps(payload).encode()

        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )

        # Start resource monitoring in background
        self._start_monitoring()

        request_start = time.time()
        first_token_time: Optional[float] = None
        token_count = 0
        full_text = ""

        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                for line in resp:
                    line = line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    if line.startswith("data: "):
                        data_str = line[6:]
                        if data_str == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        content = data.get("content", "")
                        if content:
                            now = time.time()
                            if first_token_time is None:
                                first_token_time = now
                            token_count += 1
                            full_text += content
                            yield content, None
        except Exception as exc:  # connection error, timeout, etc.
            yield f"Error: {exc}", None
        finally:
            self._stop_monitoring()

        # Build final metrics
        generation_end = time.time()
        load_time_s = (first_token_time - request_start) if first_token_time else 0.0
        generation_time_s = generation_end - (first_token_time or request_start)
        tokens_per_second = (
            token_count / generation_time_s if generation_time_s > 0 else 0.0
        )

        metrics = PerformanceMetrics(
            load_time_s=round(load_time_s, 3),
            total_tokens=token_count,
            generation_time_s=round(generation_time_s, 3),
            tokens_per_second=round(tokens_per_second, 1),
            peak_ram_mb=round(self._peak_ram_mb, 1),
            peak_vram_mb=round(self._peak_vram_mb, 1),
        )

        yield full_text, metrics

    # ------------------------------------------------------------------ #
    # Resource monitoring (RAM + VRAM during inference)
    # ------------------------------------------------------------------ #
    def _start_monitoring(self):
        """Start background thread sampling RAM and VRAM."""
        self._monitoring = True
        self._peak_ram_mb = 0.0
        self._peak_vram_mb = 0.0
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop, daemon=True
        )
        self._monitor_thread.start()

    def _stop_monitoring(self):
        """Stop the background monitoring thread."""
        self._monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=2)

    def _monitor_loop(self):
        """Sample RAM and VRAM every 0.5s while monitoring is active."""
        while self._monitoring:
            try:
                ram = self._get_process_ram_mb()
                if ram is not None and ram > self._peak_ram_mb:
                    self._peak_ram_mb = ram
            except Exception:
                pass
            try:
                vram = self._get_gpu_vram_mb()
                if vram is not None and vram > self._peak_vram_mb:
                    self._peak_vram_mb = vram
            except Exception:
                pass
            time.sleep(0.5)

    def _get_process_ram_mb(self) -> Optional[float]:
        """Return RSS memory (MB) of the llama-server process, or None."""
        if self._proc is None:
            return None
        try:
            import subprocess as sp

            out = sp.run(
                ["tasklist", "/FI", f"PID eq {self._proc.pid}", "/FO", "CSV"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if out.returncode == 0:
                lines = out.stdout.strip().splitlines()
                if len(lines) >= 2:
                    parts = lines[1].split(",")
                    if len(parts) >= 5:
                        mem_str = parts[4].replace('"', "").replace(",", "").replace(" K", "")
                        try:
                            return float(mem_str) / 1024.0  # KB -> MB
                        except ValueError:
                            pass
        except Exception:
            pass
        return None

    def _get_gpu_vram_mb(self) -> Optional[float]:
        """Return current GPU VRAM usage (MB) via nvidia-smi, or None."""
        try:
            out = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if out.returncode == 0:
                val = out.stdout.strip().splitlines()[0]
                return float(val)
        except Exception:
            pass
        return None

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
