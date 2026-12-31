"""Unit tests for EdgeForge M2 llama.cpp runner wrapper.

Run with:  python -m unittest tests.test_runner -v

These tests mock subprocess.Popen and urllib.request.urlopen so they run
without a real llama.cpp binary or model file. A temporary empty file is used
as the stand-in binary so os.path.isfile() passes.
"""

import json
import os
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from runner.llama_runner import (
    LlamaRunner,
    PerformanceMetrics,
    ProcessInfo,
    RunResult,
)


class FakeProc:
    """A fake subprocess.Popen for testing."""

    def __init__(self, pid=1234, returncode=None, stdout_lines=None, stderr_lines=None):
        self.pid = pid
        self.returncode = returncode  # read by crash_detected()
        self._stdout_lines = list(stdout_lines or [])
        self._stderr_lines = list(stderr_lines or [])
        self.stdout = FakeStream(self._stdout_lines)
        self.stderr = FakeStream(self._stderr_lines)
        self._terminated = False
        self._killed = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self._terminated = True
        if self.returncode is None:
            self.returncode = 0

    def kill(self):
        self._killed = True
        if self.returncode is None:
            self.returncode = 0

    def wait(self, timeout=None):
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


class FakeStream:
    """A fake stdout/stderr stream that yields lines then closes."""

    def __init__(self, lines):
        self._lines = list(lines)
        self._closed = False

    def readline(self):
        if self._lines:
            return self._lines.pop(0)
        return ""

    def close(self):
        self._closed = True


class FakeUrlopen:
    """A fake urllib.request.urlopen context manager."""

    def __init__(self, status=200):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def make_temp_bin():
    """Create a temporary empty file to stand in for llama-server.exe."""
    fd, path = tempfile.mkstemp(suffix=".exe")
    os.close(fd)
    return path


def make_temp_model():
    """Create a temporary empty file to stand in for a GGUF model."""
    fd, path = tempfile.mkstemp(suffix=".gguf")
    os.close(fd)
    return path


class TestRunResultAndProcessInfo(unittest.TestCase):
    def test_run_result_defaults(self):
        r = RunResult(success=False)
        self.assertFalse(r.success)
        self.assertIsNone(r.pid)
        self.assertIsNone(r.error)

    def test_process_info_fields(self):
        info = ProcessInfo(
            pid=1, port=8080, start_time=0.0,
            model_path="m.gguf", ngl=20, ctx=2048, threads=8,
        )
        self.assertEqual(info.port, 8080)
        self.assertEqual(info.ngl, 20)


class TestLifecycleNoBinary(unittest.TestCase):
    def test_is_running_false_before_start(self):
        runner = LlamaRunner(bin_path="bin/does-not-exist.exe")
        self.assertFalse(runner.is_running)
        self.assertIsNone(runner.exit_code())
        self.assertFalse(runner.crash_detected())

    def test_start_missing_binary(self):
        runner = LlamaRunner(bin_path="bin/missing.exe")
        result = runner.start(model_path="models/m.gguf", ngl=0)
        self.assertFalse(result.success)
        self.assertIn("Binary not found", result.error)
        self.assertFalse(runner.is_running)

    def test_stop_when_not_running(self):
        runner = LlamaRunner(bin_path="bin/llama-server.exe")
        self.assertTrue(runner.stop())


@patch("runner.llama_runner.subprocess.Popen")
@patch("runner.llama_runner.urllib.request.urlopen")
class TestStartSuccess(unittest.TestCase):
    def test_start_creates_process_with_flags(self, mock_urlopen, mock_popen):
        bin_path = make_temp_bin()
        model_path = make_temp_model()
        try:
            mock_popen.return_value = FakeProc(returncode=None)
            mock_urlopen.return_value = FakeUrlopen(status=200)

            runner = LlamaRunner(bin_path=bin_path)
            result = runner.start(
                model_path=model_path, ngl=20, ctx=4096, threads=8, port=8080
            )

            self.assertTrue(result.success)
            self.assertEqual(result.pid, 1234)
            self.assertEqual(result.port, 8080)
            self.assertIsNotNone(result.startup_time_s)
            self.assertTrue(runner.is_running)

            # Check Popen was called with expected flags
            args = mock_popen.call_args[0][0]
            self.assertIn(bin_path, args)
            self.assertIn("-m", args)
            self.assertIn(model_path, args)
            self.assertIn("-ngl", args)
            self.assertIn("20", args)
            self.assertIn("-c", args)
            self.assertIn("4096", args)
            self.assertIn("--port", args)
            self.assertIn("8080", args)

            # Runner must launch from the binary's directory so Windows finds
            # sibling DLLs (llama-server-impl.dll, ggml*.dll).
            self.assertEqual(
                mock_popen.call_args[1].get("cwd"),
                os.path.dirname(os.path.abspath(bin_path)),
            )
        finally:
            os.unlink(bin_path)
            os.unlink(model_path)

    def test_start_resolves_relative_paths_against_binary_dir(
        self, mock_urlopen, mock_popen
    ):
        bin_path = make_temp_bin()
        model_path = make_temp_model()
        try:
            mock_popen.return_value = FakeProc(returncode=None)
            mock_urlopen.return_value = FakeUrlopen(status=200)

            runner = LlamaRunner(bin_path=bin_path)
            result = runner.start(model_path=model_path, ngl=0)

            self.assertTrue(result.success)
            args = mock_popen.call_args[0][0]
            self.assertEqual(args[0], os.path.abspath(bin_path))
            self.assertIn(os.path.abspath(model_path), args)
            self.assertEqual(
                mock_popen.call_args[1].get("cwd"),
                os.path.dirname(os.path.abspath(bin_path)),
            )
        finally:
            os.unlink(bin_path)
            os.unlink(model_path)

    def test_start_already_running(self, mock_urlopen, mock_popen):
        bin_path = make_temp_bin()
        model_path = make_temp_model()
        try:
            mock_popen.return_value = FakeProc(returncode=None)
            mock_urlopen.return_value = FakeUrlopen(status=200)

            runner = LlamaRunner(bin_path=bin_path)
            runner.start(model_path=model_path, ngl=0)

            result = runner.start(model_path=model_path, ngl=0)
            self.assertFalse(result.success)
            self.assertIn("Already running", result.error)
        finally:
            os.unlink(bin_path)
            os.unlink(model_path)


@patch("runner.llama_runner.subprocess.Popen")
@patch("runner.llama_runner.urllib.request.urlopen")
class TestCrashDetection(unittest.TestCase):
    def test_crash_detected_after_nonzero_exit(self, mock_urlopen, mock_popen):
        bin_path = make_temp_bin()
        model_path = make_temp_model()
        try:
            # Start "running" (returncode=None), then simulate crash
            fake = FakeProc(returncode=None)
            mock_popen.return_value = fake
            mock_urlopen.return_value = FakeUrlopen(status=200)

            runner = LlamaRunner(bin_path=bin_path)
            result = runner.start(model_path=model_path, ngl=0)
            self.assertTrue(result.success)

            # Now simulate the process crashing
            fake.returncode = 1

            self.assertFalse(runner.is_running)
            self.assertTrue(runner.crash_detected())
            self.assertEqual(runner.exit_code(), 1)
        finally:
            os.unlink(bin_path)
            os.unlink(model_path)

    def test_no_crash_when_still_running(self, mock_urlopen, mock_popen):
        bin_path = make_temp_bin()
        model_path = make_temp_model()
        try:
            mock_popen.return_value = FakeProc(returncode=None)
            mock_urlopen.return_value = FakeUrlopen(status=200)

            runner = LlamaRunner(bin_path=bin_path)
            runner.start(model_path=model_path, ngl=0)

            self.assertFalse(runner.crash_detected())
        finally:
            os.unlink(bin_path)
            os.unlink(model_path)

    def test_stop_terminates_process(self, mock_urlopen, mock_popen):
        bin_path = make_temp_bin()
        model_path = make_temp_model()
        try:
            fake = FakeProc(returncode=None)
            mock_popen.return_value = fake
            mock_urlopen.return_value = FakeUrlopen(status=200)

            runner = LlamaRunner(bin_path=bin_path)
            runner.start(model_path=model_path, ngl=0)

            self.assertTrue(runner.stop())
            self.assertFalse(runner.is_running)
            self.assertTrue(fake._terminated)
        finally:
            os.unlink(bin_path)
            os.unlink(model_path)


@patch("runner.llama_runner.subprocess.Popen")
@patch("runner.llama_runner.urllib.request.urlopen")
class TestReadinessTimeout(unittest.TestCase):
    def test_start_fails_when_server_not_ready(self, mock_urlopen, mock_popen):
        bin_path = make_temp_bin()
        model_path = make_temp_model()
        try:
            mock_popen.return_value = FakeProc(returncode=None)
            # urlopen always raises -> server never ready
            mock_urlopen.side_effect = OSError("connection refused")

            runner = LlamaRunner(bin_path=bin_path)
            result = runner.start(model_path=model_path, ngl=0, timeout_s=2)

            self.assertFalse(result.success)
            self.assertIn("did not become ready", result.error)
            # stop() was called internally, so process should be cleaned up
            self.assertFalse(runner.is_running)
        finally:
            os.unlink(bin_path)
            os.unlink(model_path)


class TestLogCallback(unittest.TestCase):
    @patch("runner.llama_runner.subprocess.Popen")
    @patch("runner.llama_runner.urllib.request.urlopen")
    def test_stdout_streamed_to_callback(self, mock_urlopen, mock_popen):
        bin_path = make_temp_bin()
        model_path = make_temp_model()
        try:
            lines = ["llama.cpp server starting", "listening on 0.0.0.0:8080"]
            fake = FakeProc(returncode=None, stdout_lines=lines)
            mock_popen.return_value = fake
            mock_urlopen.return_value = FakeUrlopen(status=200)

            captured = []
            runner = LlamaRunner(bin_path=bin_path, log_callback=captured.append)
            result = runner.start(model_path=model_path, ngl=0)
            self.assertTrue(result.success)

            # Give the streaming thread a moment to run
            time.sleep(0.3)

            joined = "\n".join(captured)
            self.assertIn("[stdout] llama.cpp server starting", joined)
            self.assertIn("[stdout] listening on 0.0.0.0:8080", joined)
        finally:
            os.unlink(bin_path)
            os.unlink(model_path)


class TestPerformanceMetrics(unittest.TestCase):
    def test_defaults(self):
        m = PerformanceMetrics()
        self.assertEqual(m.load_time_s, 0.0)
        self.assertEqual(m.total_tokens, 0)
        self.assertEqual(m.generation_time_s, 0.0)
        self.assertEqual(m.tokens_per_second, 0.0)
        self.assertEqual(m.peak_ram_mb, 0.0)
        self.assertEqual(m.peak_vram_mb, 0.0)

    def test_values(self):
        m = PerformanceMetrics(
            load_time_s=0.5,
            total_tokens=50,
            generation_time_s=2.0,
            tokens_per_second=25.0,
            peak_ram_mb=512.0,
            peak_vram_mb=1024.0,
        )
        self.assertEqual(m.load_time_s, 0.5)
        self.assertEqual(m.total_tokens, 50)
        self.assertEqual(m.tokens_per_second, 25.0)


@patch("runner.llama_runner.subprocess.Popen")
@patch("runner.llama_runner.urllib.request.urlopen")
class TestChatStream(unittest.TestCase):
    def test_chat_stream_yields_tokens_and_metrics(self, mock_urlopen, mock_popen):
        bin_path = make_temp_bin()
        model_path = make_temp_model()
        try:
            # Fake SSE response in OpenAI /v1/chat/completions format.
            sse_lines = [
                b'data: {"choices":[{"delta":{"content":"Hello"},"finish_reason":null}]}\n',
                b'data: {"choices":[{"delta":{"content":" world"},"finish_reason":null}]}\n',
                b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n',
                b"data: [DONE]\n",
            ]
            fake_proc = FakeProc(returncode=None)
            mock_popen.return_value = fake_proc

            class FakeResponse:
                status = 200

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def __iter__(self):
                    return iter(sse_lines)

            mock_urlopen.return_value = FakeResponse()

            runner = LlamaRunner(bin_path=bin_path)
            result = runner.start(model_path=model_path, ngl=0)
            self.assertTrue(result.success)

            tokens = []
            final_token = None
            metrics = None
            for token, m in runner.chat_stream("Hello", port=8080):
                if m is None:
                    tokens.append(token)
                else:
                    final_token = token
                    metrics = m

            self.assertEqual("".join(tokens), "Hello world")
            self.assertEqual(final_token, "")
            self.assertIsNotNone(metrics)
            self.assertEqual(metrics.total_tokens, 2)
            self.assertGreater(metrics.tokens_per_second, 0)
            self.assertGreaterEqual(metrics.load_time_s, 0)

            # Verify chat-completions endpoint, messages and stop sequences.
            req = mock_urlopen.call_args[0][0]
            self.assertEqual(
                req.full_url, "http://127.0.0.1:8080/v1/chat/completions"
            )
            payload = json.loads(req.data.decode())
            self.assertTrue(payload["stream"])
            self.assertEqual(payload["max_tokens"], 128)
            self.assertEqual(payload["messages"][0]["role"], "system")
            self.assertTrue(payload["messages"][0]["content"])
            self.assertEqual(
                payload["messages"][-1],
                {"role": "user", "content": "Hello"},
            )
            self.assertIn("</s>", payload["stop"])
        finally:
            os.unlink(bin_path)
            os.unlink(model_path)

    def test_chat_stream_stops_on_finish_reason(self, mock_urlopen, mock_popen):
        bin_path = make_temp_bin()
        model_path = make_temp_model()
        try:
            sse_lines = [
                b'data: {"choices":[{"delta":{"content":"Hi"},"finish_reason":null}]}\n',
                b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n',
                b'data: {"choices":[{"delta":{"content":"IGNORED"},"finish_reason":null}]}\n',
                b"data: [DONE]\n",
            ]
            mock_popen.return_value = FakeProc(returncode=None)

            class FakeResponse:
                status = 200

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def __iter__(self):
                    return iter(sse_lines)

            mock_urlopen.return_value = FakeResponse()
            runner = LlamaRunner(bin_path=bin_path)
            runner.start(model_path=model_path, ngl=0)

            tokens = []
            for token, m in runner.chat_stream("Hello", port=8080):
                if m is None:
                    tokens.append(token)
            self.assertEqual(tokens, ["Hi"])
        finally:
            os.unlink(bin_path)
            os.unlink(model_path)

    def test_chat_stream_when_not_running(self, mock_urlopen, mock_popen):
        bin_path = make_temp_bin()
        try:
            mock_popen.return_value = FakeProc(returncode=None)
            runner = LlamaRunner(bin_path=bin_path)
            # Don't call start() -> not running
            tokens = []
            metrics = None
            for token, m in runner.chat_stream("Hello", port=8080):
                tokens.append(token)
                if m is not None:
                    metrics = m
            self.assertEqual(tokens, ["Error: llama.cpp server is not running."])
            self.assertIsNone(metrics)
        finally:
            os.unlink(bin_path)


class TestProcessRam(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows working-set test")
    def test_reads_working_set_for_current_process(self):
        runner = LlamaRunner(bin_path="bin/llama-server.exe")
        runner._proc = FakeProc(pid=os.getpid())
        ram_mb = runner._get_process_ram_mb()
        self.assertIsNotNone(ram_mb)
        self.assertGreater(ram_mb, 1.0)

    def test_returns_none_without_process(self):
        runner = LlamaRunner(bin_path="bin/llama-server.exe")
        self.assertIsNone(runner._get_process_ram_mb())


if __name__ == "__main__":
    unittest.main()
