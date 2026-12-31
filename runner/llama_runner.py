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

# System prompt used for OpenAI-compatible chat completions.
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise assistant. "
    "Answer the user's question directly."
)

# Common chat-template end-of-turn markers. llama-server stops on the model's
# EOS token; these guard against template artifacts leaking into output.
DEFAULT_STOP_SEQUENCES = [
    "</s>",
    "<|eot_id|>",
    "<|im_end|>",
    "<|end|>",
    "<|endoftext|>",
]

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _psapi = ctypes.WinDLL("psapi", use_last_error=True)
    _kernel32.OpenProcess.argtypes = [
        wintypes.DWORD,
        wintypes.BOOL,
        wintypes.DWORD,
    ]
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    _psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL

    def _windows_working_set_mb(pid: int) -> Optional[float]:
        """Return working-set size in MB for ``pid`` via Win32 psapi."""
        PROCESS_QUERY_INFORMATION = 0x0400
        PROCESS_VM_READ = 0x0010
        handle = _kernel32.OpenProcess(
            PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, int(pid)
        )
        if not handle:
            return None
        try:
            counters = _PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            if not _psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            ):
                return None
            return counters.WorkingSetSize / (1024.0 * 1024.0)
        finally:
            _kernel32.CloseHandle(handle)

else:

    def _windows_working_set_mb(pid: int) -> Optional[float]:
        return None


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
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> Iterator[tuple[str, Optional[PerformanceMetrics]]]:
        """Stream a chat response from llama-server's chat completions API.

        Uses the OpenAI-compatible ``/v1/chat/completions`` endpoint with a
        proper system/user message list so the model's chat template is applied
        (raw ``/completion`` prompts produce base-model continuations).

        Yields (token, metrics) pairs. ``metrics`` is None while streaming
        and contains the final PerformanceMetrics on the last yield, which
        also carries an empty token string.

        Args:
            message: User prompt to send to the model.
            port: HTTP port the llama-server is listening on.
            n_predict: Maximum number of tokens to generate.
            temperature: Sampling temperature.
            system_prompt: System prompt prepended to the conversation.

        Yields:
            (token_text, metrics) where metrics is None for intermediate
            tokens and a PerformanceMetrics object on the final yield.
        """
        if not self.is_running or self._info is None:
            yield "Error: llama.cpp server is not running.", None
            return

        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": message})
        payload = {
            "messages": messages,
            "max_tokens": n_predict,
            "temperature": temperature,
            "stream": True,
            "stop": DEFAULT_STOP_SEQUENCES,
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
                for raw_line in resp:
                    if isinstance(raw_line, bytes):
                        line = raw_line.decode("utf-8", errors="replace").strip()
                    else:
                        line = str(raw_line).strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    if isinstance(data, dict) and data.get("error"):
                        err = data["error"]
                        if isinstance(err, dict):
                            err = err.get("message", str(err))
                        yield f"Error: {err}", None
                        break

                    choices = data.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0] or {}
                    delta = choice.get("delta") or {}
                    content = delta.get("content") or ""
                    if content:
                        now = time.time()
                        if first_token_time is None:
                            first_token_time = now
                        token_count += 1
                        full_text += content
                        yield content, None
                    if choice.get("finish_reason"):
                        break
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

        yield "", metrics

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
        # Capture a final in-process sample so short replies still report RAM.
        try:
            ram = self._get_process_ram_mb()
            if ram is not None and ram > self._peak_ram_mb:
                self._peak_ram_mb = ram
        except Exception:
            pass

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
        """Return working-set memory (MB) of the llama-server process, or None.

        On Windows this reads the process WorkingSetSize directly via
        GetProcessMemoryInfo (psapi), which is reliable and locale-independent
        (unlike parsing ``tasklist`` CSV where thousands separators in
        "Mem Usage" can produce wrong values).
        """
        if self._proc is None:
            return None
        pid = self._proc.pid
        if os.name == "nt":
            try:
                return _windows_working_set_mb(pid)
            except Exception:
                return None
        # POSIX fallback: RSS from /proc/<pid>/statm.
        try:
            with open(f"/proc/{pid}/statm", "r", encoding="ascii") as f:
                rss_pages = int(f.read().split()[1])
            page_size = os.sysconf("SC_PAGE_SIZE")
            return rss_pages * page_size / (1024.0 * 1024.0)
        except (OSError, ValueError, IndexError, AttributeError):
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
