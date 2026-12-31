"""Tests for `edgeforge bench` (runner/bench.py) and README table generator.

Unit tests never start a real llama-server: they inject a fake runner and
fake hardware so they pass on any machine. Real measurements are produced
separately by running `edgeforge bench <model>` on the live machine; the
README tables are generated from the resulting benchmarks/*.json files.

Run with:  .venv/Scripts/python.exe -m pytest tests/test_bench.py -v
"""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.generate_tables import (
    END_MARKER,
    START_MARKER,
    check_readme,
    load_benchmarks,
    main as generator_main,
    render_tables,
)
from cli.edgeforge import main as edgeforge_main
from runner.bench import (
    DEFAULT_CTX,
    DEFAULT_MAX_TOKENS,
    BenchError,
    _llama_gpu_devices,
    find_llama_binary,
    format_bench,
    resolve_model,
    run_benchmark,
)

TINYLLAMA_FILE = "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"


def fake_hardware():
    """Same shape as detect_hardware().to_dict() for a 4 GB / 16 GB laptop."""
    return {
        "os": {"name": "TestOS", "version": "1", "architecture": "x64",
               "source": "test", "uncertain": False},
        "cpu": {"name": "Test CPU", "physical_cores": 6, "logical_cores": 12,
                "source": "test", "uncertain": False},
        "ram": {"total_gb": 16.0, "available_gb": 12.0,
                "source": "test", "uncertain": False},
        "gpu": {"name": "Test GPU", "vram_total_mb": 4096,
                "vram_usable_mb": 3686, "source": "test", "uncertain": False,
                "unified_memory": False},
    }


def make_project(root: Path, *, with_binary=True, with_model=True) -> Path:
    (root / "models").mkdir(parents=True, exist_ok=True)
    if with_binary:
        (root / "bin").mkdir(parents=True, exist_ok=True)
        (root / "bin" / "llama-server.exe").write_text("fake", encoding="utf-8")
        (root / "bin" / "llama-server").write_text("fake", encoding="utf-8")
    if with_model:
        (root / "models" / TINYLLAMA_FILE).write_text(
            "fake-gguf", encoding="utf-8")
    return root


def no_benchmark_files(root: Path) -> bool:
    bench_dir = root / "benchmarks"
    return (not bench_dir.exists()) or (not any(bench_dir.iterdir()))


class FakeRunner:
    """Stands in for LlamaRunner; records calls and returns fixed metrics."""

    def __init__(self, bin_path, *, start_success=True, start_error=None,
                 metrics=None, tokens=("Hello", " world")):
        self.bin_path = bin_path
        self.start_success = start_success
        self.start_error = start_error
        self.metrics = metrics or SimpleNamespace(
            load_time_s=0.4,
            total_tokens=2,
            generation_time_s=0.2,
            tokens_per_second=10.0,
            peak_ram_mb=512.0,
            peak_vram_mb=1024.0,
        )
        self.tokens = tokens
        self.start_calls = []
        self.chat_calls = []
        self.stopped = False

    def start(self, **kwargs):
        self.start_calls.append(kwargs)
        return SimpleNamespace(
            success=self.start_success,
            error=self.start_error,
            pid=1234,
            port=kwargs.get("port"),
            startup_time_s=2.5 if self.start_success else None,
        )

    def chat_stream(self, message, port, n_predict=128, temperature=0.7):
        self.chat_calls.append({
            "message": message, "port": port, "n_predict": n_predict,
            "temperature": temperature,
        })
        for token in self.tokens:
            yield token, None
        yield "", self.metrics

    def stop(self):
        self.stopped = True
        return True


def run_with_fake(root: Path, **kwargs):
    """Run run_benchmark against a temp project and a FakeRunner."""
    make_project(root)
    created = []

    def factory(bin_path):
        runner = kwargs.pop("fake_runner", None) or FakeRunner(bin_path)
        created.append(runner)
        return runner

    record = run_benchmark(
        kwargs.pop("model", "tinyllama-1.1b-chat"),
        project_root=str(root),
        out_dir=str(root / "benchmarks"),
        hardware=fake_hardware(),
        runner_factory=factory,
        device_probe=lambda _binary: None,
        vram_baseline_mb=200.0,
        **kwargs,
    )
    return record, created[0]


# --------------------------------------------------------------------------- #
# Binary and model resolution
# --------------------------------------------------------------------------- #

class TestResolve(unittest.TestCase):
    def test_find_llama_binary_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(BenchError) as ctx:
                find_llama_binary(project_root=tmp)
            msg = str(ctx.exception)
            self.assertIn("llama.cpp server binary is missing", msg)
            self.assertIn("runner/download.py --llama", msg)

    def test_find_llama_binary_override_missing(self):
        with self.assertRaises(BenchError) as ctx:
            find_llama_binary(override="/definitely/not/here/llama-server")
        self.assertIn("llama.cpp server binary is missing", str(ctx.exception))

    def test_find_llama_binary_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_project(Path(tmp) / "proj")
            path = find_llama_binary(project_root=str(root))
            self.assertTrue(os.path.isfile(path))
            self.assertIn(os.path.basename(path),
                          ("llama-server.exe", "llama-server"))

    def test_resolve_catalog_id_missing_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_project(Path(tmp) / "proj", with_model=False)
            with self.assertRaises(BenchError) as ctx:
                resolve_model("tinyllama-1.1b-chat", project_root=str(root))
            msg = str(ctx.exception)
            self.assertIn("not downloaded", msg)
            self.assertIn(TINYLLAMA_FILE, msg)
            self.assertIn("runner/download.py tinyllama-1.1b-chat", msg)

    def test_resolve_catalog_id_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_project(Path(tmp) / "proj")
            resolved = resolve_model("tinyllama-1.1b-chat",
                                     project_root=str(root))
            self.assertEqual(resolved["model_id"], "tinyllama-1.1b-chat")
            self.assertEqual(resolved["catalog_entry"]["id"],
                             "tinyllama-1.1b-chat")
            self.assertTrue(os.path.isfile(resolved["path"]))

    def test_resolve_catalog_filename_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_project(Path(tmp) / "proj")
            resolved = resolve_model(TINYLLAMA_FILE, project_root=str(root))
            self.assertEqual(resolved["model_id"], "tinyllama-1.1b-chat")

    def test_resolve_local_gguf_matching_catalog_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / TINYLLAMA_FILE
            p.write_text("fake", encoding="utf-8")
            resolved = resolve_model(str(p))
            self.assertEqual(resolved["model_id"], "tinyllama-1.1b-chat")
            self.assertIsNotNone(resolved["catalog_entry"])

    def test_resolve_local_unknown_gguf(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "my-custom-model.gguf"
            p.write_text("fake", encoding="utf-8")
            resolved = resolve_model(str(p))
            self.assertEqual(resolved["model_id"], "my-custom-model")
            self.assertIsNone(resolved["catalog_entry"])

    def test_resolve_missing_gguf_path(self):
        with self.assertRaises(BenchError) as ctx:
            resolve_model("/no/such/file.gguf")
        self.assertIn("Model file not found", str(ctx.exception))

    def test_resolve_unknown_name(self):
        with self.assertRaises(BenchError) as ctx:
            resolve_model("no-such-model")
        msg = str(ctx.exception)
        self.assertIn("Model not found", msg)
        self.assertIn("tinyllama-1.1b-chat", msg)


# --------------------------------------------------------------------------- #
# GPU backend probe (llama-server --list-devices)
# --------------------------------------------------------------------------- #

class TestDeviceProbe(unittest.TestCase):
    def test_none_devices(self):
        with patch("runner.bench.subprocess.run") as run:
            run.return_value = SimpleNamespace(
                returncode=0,
                stdout="Available devices:\n  (none)\n",
            )
            self.assertEqual(_llama_gpu_devices("llama-server.exe"), 0)

    def test_cuda_device_counted(self):
        with patch("runner.bench.subprocess.run") as run:
            run.return_value = SimpleNamespace(
                returncode=0,
                stdout=(
                    "Available devices:\n"
                    "  CUDA0: NVIDIA GeForce RTX 2050 (4096 MiB, "
                    "3686 MiB free)\n"
                ),
            )
            self.assertEqual(_llama_gpu_devices("llama-server.exe"), 1)

    def test_probe_failure_returns_none(self):
        with patch("runner.bench.subprocess.run", side_effect=OSError("boom")):
            self.assertIsNone(_llama_gpu_devices("llama-server.exe"))


# --------------------------------------------------------------------------- #
# run_benchmark with a fake runner
# --------------------------------------------------------------------------- #

class TestRunBenchmark(unittest.TestCase):
    def test_success_record_has_measured_values_and_estimate(self):
        with tempfile.TemporaryDirectory() as tmp:
            record, runner = run_with_fake(Path(tmp) / "proj")

        # Measured values copied exactly from the fake metrics / start result.
        m = record["measured"]
        self.assertEqual(m["load_time_s"], 2.5)
        self.assertEqual(m["time_to_first_token_s"], 0.4)
        self.assertEqual(m["generation_time_s"], 0.2)
        self.assertEqual(m["tokens_per_second"], 10.0)
        self.assertEqual(m["total_tokens"], 2)
        self.assertEqual(m["peak_ram_mb"], 512.0)
        self.assertEqual(m["peak_vram_mb"], 1024.0)
        self.assertEqual(m["gpu_vram_baseline_mb"], 200.0)
        self.assertEqual(m["peak_vram_above_baseline_mb"], 824.0)
        self.assertEqual(record["response_text"], "Hello world")
        self.assertEqual(
            record["prompt"], "Explain what a KV cache is in one sentence.")
        self.assertEqual(record["model_id"], "tinyllama-1.1b-chat")
        self.assertEqual(record["quantization"], "Q4_K_M")
        self.assertEqual(record["context_size"], DEFAULT_CTX)
        self.assertEqual(record["max_tokens"], DEFAULT_MAX_TOKENS)
        self.assertEqual(record["threads"], 12)

        # B1 estimate for TinyLlama on the 4 GB laptop fake hardware:
        # weights 0.6147 + KV (2 x 22 x 2048 x 4 x 64 x 2 = 0.0430) =
        # 0.6576 GB VRAM; total 1.1576 GB; full GPU 22 layers.
        est = record["estimate"]
        self.assertEqual(est["verdict"], "Runs well")
        self.assertEqual(est["mode"], "full_gpu")
        self.assertEqual(est["gpu_layers"], 22)
        self.assertAlmostEqual(est["vram_used_gb"], 0.6576, places=4)
        self.assertAlmostEqual(est["total_gb"], 1.1576, places=4)
        self.assertTrue(est["estimate"])

        # Estimate vs measured:
        # measured VRAM above baseline = 824 / 1024 = 0.8047 GB;
        # error = 0.8047 - 0.6576 = +0.1471 GB;
        # measured total = (512 + 824) / 1024 = 1.3047 GB;
        # total error = 1.3047 - 1.1576 = +0.1471 GB.
        cmp_ = record["estimate_vs_measured"]
        self.assertAlmostEqual(cmp_["estimated_vram_used_gb"], 0.6576, places=4)
        self.assertAlmostEqual(cmp_["measured_vram_used_gb"], 0.8047, places=4)
        self.assertAlmostEqual(cmp_["vram_error_gb"], 0.1471, places=4)
        self.assertAlmostEqual(cmp_["estimated_total_gb"], 1.1576, places=4)
        self.assertAlmostEqual(cmp_["measured_total_gb"], 1.3047, places=4)
        self.assertAlmostEqual(cmp_["total_error_gb"], 0.1471, places=4)
        self.assertIsNotNone(cmp_["vram_error_pct"])
        self.assertIsNotNone(cmp_["total_error_pct"])

        # Runner was driven with the estimator's GPU layer count and a free
        # port, and was always stopped.
        self.assertEqual(len(runner.start_calls), 1)
        call = runner.start_calls[0]
        self.assertEqual(call["ngl"], 22)
        self.assertEqual(call["ctx"], 2048)
        self.assertEqual(call["threads"], 12)
        self.assertEqual(call["timeout_s"], 120)
        self.assertGreater(call["port"], 0)
        self.assertEqual(runner.chat_calls[0]["n_predict"], 48)
        self.assertEqual(runner.chat_calls[0]["temperature"], 0.0)
        self.assertTrue(runner.stopped)

    def test_json_file_saved_in_out_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "proj"
            record, _ = run_with_fake(root)
            saved = root / record["saved_to"]
            self.assertTrue(saved.is_file())
            self.assertTrue(record["saved_to"].startswith("benchmarks/"))
            with open(saved, "r", encoding="utf-8") as f:
                on_disk = json.load(f)
            self.assertEqual(on_disk, record)
            self.assertTrue(saved.name.startswith("tinyllama-1.1b-chat-"))
            self.assertTrue(saved.name.endswith(".json"))

    def test_ngl_and_ctx_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_project(Path(tmp) / "proj")
            present = []

            def factory(bin_path):
                r = FakeRunner(bin_path)
                present.append(r)
                return r

            record = run_benchmark(
                "tinyllama-1.1b-chat", ctx=4096, ngl=5, max_tokens=8,
                project_root=str(root), out_dir=str(root / "benchmarks"),
                hardware=fake_hardware(), runner_factory=factory,
                device_probe=lambda _binary: None,
                vram_baseline_mb=100.0,
            )
            self.assertEqual(record["ngl"], 5)
            self.assertEqual(record["context_size"], 4096)
            self.assertEqual(record["max_tokens"], 8)
            self.assertEqual(present[0].start_calls[0]["ngl"], 5)
            self.assertEqual(present[0].start_calls[0]["ctx"], 4096)
            self.assertEqual(present[0].chat_calls[0]["n_predict"], 8)
            # The estimate is adjusted for --ngl 5 of 22 layers:
            # weights + KV at 4096 ctx = 0.6147 + 0.0859 = 0.7006 GB;
            # per layer = 0.7006 / 22 = 0.03185; 5 layers = 0.1592 GB VRAM;
            # 17 layers = 0.5415 + 0.5 overhead = 1.0415 GB RAM.
            est = record["estimate"]
            self.assertEqual(est["mode"], "partial_gpu")
            self.assertEqual(est["verdict"], "Runs with offload, slower")
            self.assertEqual(est["gpu_layers"], 5)
            self.assertEqual(est["ram_layers"], 17)
            per_layer = (est["weights_gb"] + est["kv_cache_gb"]) / 22
            self.assertAlmostEqual(est["vram_used_gb"], 5 * per_layer, places=3)
            self.assertAlmostEqual(
                est["ram_used_gb"], 17 * per_layer + 0.5, places=3)

    def test_local_non_catalog_model_has_no_estimate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_project(Path(tmp) / "proj")
            local = Path(tmp) / "custom-model.gguf"
            local.write_text("fake-gguf", encoding="utf-8")

            def factory(bin_path):
                return FakeRunner(bin_path)

            record = run_benchmark(
                str(local), project_root=str(root),
                out_dir=str(root / "benchmarks"), hardware=fake_hardware(),
                runner_factory=factory, device_probe=lambda _binary: None,
                vram_baseline_mb=0.0,
            )
            self.assertEqual(record["model_id"], "custom-model")
            self.assertEqual(record["quantization"], "unknown")
            self.assertIsNone(record["estimate"])
            self.assertIsNone(record["estimate_vs_measured"])
            self.assertEqual(record["ngl"], 0)
            text = format_bench(record)
            self.assertIn("Estimate: n/a", text)
            self.assertIn("Estimate vs measured: n/a", text)

    def test_missing_binary_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_project(Path(tmp) / "proj", with_binary=False)
            called = []

            def factory(bin_path):
                called.append(bin_path)
                return FakeRunner(bin_path)

            with self.assertRaises(BenchError) as ctx:
                run_benchmark(
                    "tinyllama-1.1b-chat", project_root=str(root),
                    hardware=fake_hardware(), runner_factory=factory,
                )
            self.assertIn("llama.cpp server binary is missing",
                          str(ctx.exception))
            self.assertEqual(called, [])

    def test_missing_model_raises_clear_error_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_project(Path(tmp) / "proj", with_model=False)
            with self.assertRaises(BenchError) as ctx:
                run_benchmark(
                    "tinyllama-1.1b-chat", project_root=str(root),
                    out_dir=str(root / "benchmarks"),
                    hardware=fake_hardware(),
                    device_probe=lambda _binary: None,
                    vram_baseline_mb=0.0,
                )
            self.assertIn("not downloaded", str(ctx.exception))
            self.assertTrue(no_benchmark_files(root))

    def test_start_failure_raises_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_project(Path(tmp) / "proj")

            def factory(bin_path):
                return FakeRunner(bin_path, start_success=False,
                                  start_error="Server did not become ready")

            with self.assertRaises(BenchError) as ctx:
                run_benchmark(
                    "tinyllama-1.1b-chat", project_root=str(root),
                    out_dir=str(root / "benchmarks"), hardware=fake_hardware(),
                    runner_factory=factory, device_probe=lambda _binary: None,
                    vram_baseline_mb=0.0,
                )
            self.assertIn("failed to start", str(ctx.exception))
            self.assertIn("Server did not become ready", str(ctx.exception))
            self.assertTrue(no_benchmark_files(root))

    def test_inference_error_stops_runner_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_project(Path(tmp) / "proj")
            created = []

            def factory(bin_path):
                r = FakeRunner(
                    bin_path, tokens=("Error: boom",),
                    metrics=SimpleNamespace(
                        load_time_s=0.0, total_tokens=0,
                        generation_time_s=0.0, tokens_per_second=0.0,
                        peak_ram_mb=0.0, peak_vram_mb=0.0))
                created.append(r)
                return r

            with self.assertRaises(BenchError) as ctx:
                run_benchmark(
                    "tinyllama-1.1b-chat", project_root=str(root),
                    out_dir=str(root / "benchmarks"), hardware=fake_hardware(),
                    runner_factory=factory, device_probe=lambda _binary: None,
                    vram_baseline_mb=0.0,
                )
            self.assertIn("inference failed", str(ctx.exception))
            self.assertTrue(created[0].stopped)
            self.assertTrue(no_benchmark_files(root))

    def test_no_gpu_backend_with_ngl_positive_raises_clear_error(self):
        # A CUDA build missing its CUDA runtime DLLs prints
        # "Available devices: (none)" and would silently run on CPU even with
        # --ngl 22 -> refuse instead of recording a fake GPU-offloaded run.
        with tempfile.TemporaryDirectory() as tmp:
            root = make_project(Path(tmp) / "proj")
            called = []

            def factory(bin_path):
                called.append(bin_path)
                return FakeRunner(bin_path)

            with self.assertRaises(BenchError) as ctx:
                run_benchmark(
                    "tinyllama-1.1b-chat", project_root=str(root),
                    out_dir=str(root / "benchmarks"), hardware=fake_hardware(),
                    runner_factory=factory,
                    device_probe=lambda _binary: 0,
                )
            msg = str(ctx.exception)
            self.assertIn("no GPU backend available", msg)
            self.assertIn("--list-devices", msg)
            self.assertIn("--ngl 0", msg)
            self.assertEqual(called, [])
            self.assertTrue(no_benchmark_files(root))

    def test_ngl_zero_runs_cpu_only_even_without_gpu_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_project(Path(tmp) / "proj")
            created = []

            def factory(bin_path):
                # CPU-only run: the process never touches VRAM.
                r = FakeRunner(
                    bin_path,
                    metrics=SimpleNamespace(
                        load_time_s=0.4, total_tokens=2,
                        generation_time_s=0.2, tokens_per_second=10.0,
                        peak_ram_mb=512.0, peak_vram_mb=0.0))
                created.append(r)
                return r

            record = run_benchmark(
                "tinyllama-1.1b-chat", ngl=0, project_root=str(root),
                out_dir=str(root / "benchmarks"), hardware=fake_hardware(),
                runner_factory=factory, device_probe=lambda _binary: 0,
                vram_baseline_mb=200.0,
            )
            self.assertEqual(record["ngl"], 0)
            self.assertEqual(record["llama_server"]["available_gpu_devices"], 0)
            self.assertEqual(created[0].start_calls[0]["ngl"], 0)
            # CPU-only estimate: GPU removed from the hardware copy ->
            # weights 0.6147 + KV 0.0430 + overhead 0.5 = 1.1576 GB RAM,
            # 0 GB VRAM, verdict "Runs with offload, slower" (CPU only).
            est = record["estimate"]
            self.assertEqual(est["verdict"], "Runs with offload, slower")
            self.assertEqual(est["mode"], "cpu_only")
            self.assertEqual(est["gpu_layers"], 0)
            self.assertEqual(est["vram_used_gb"], 0.0)
            self.assertAlmostEqual(est["total_gb"], 1.1576, places=4)
            cmp_ = record["estimate_vs_measured"]
            self.assertEqual(cmp_["estimated_vram_used_gb"], 0.0)
            self.assertEqual(cmp_["measured_vram_used_gb"], 0.0)
            self.assertEqual(cmp_["vram_error_gb"], 0.0)

    def test_negative_ctx_or_tokens_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_project(Path(tmp) / "proj")
            for kwargs in ({"ctx": 0}, {"max_tokens": 0}):
                with self.assertRaises(BenchError):
                    run_benchmark(
                        "tinyllama-1.1b-chat", project_root=str(root),
                        hardware=fake_hardware(), **kwargs)


# --------------------------------------------------------------------------- #
# Text output and CLI
# --------------------------------------------------------------------------- #

class TestBenchOutputAndCli(unittest.TestCase):
    def make_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            record, _ = run_with_fake(Path(tmp) / "proj")
        return record

    def test_format_bench_contains_measured_and_estimate(self):
        text = format_bench(self.make_record())
        self.assertIn(
            "Benchmark: TinyLlama 1.1B Chat (tinyllama-1.1b-chat) - Q4_K_M, "
            "2048 ctx, 22 GPU layers, 12 threads", text)
        self.assertIn(
            "Measured: load 2.500 s | time to first token 0.400 s | "
            "10.0 tok/s (2 tokens) | peak RAM 512.0 MB | peak VRAM 1024.0 MB",
            text)
        self.assertIn("Estimate: Runs well (full_gpu)", text)
        self.assertIn(
            "Estimate vs measured: VRAM est 0.66 GB vs measured 0.80 GB", text)
        self.assertIn("Saved: benchmarks/", text)

    def test_cli_bench_missing_binary_override_prints_error(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = edgeforge_main([
                "bench", "tinyllama-1.1b-chat",
                "--llama-bin", "/definitely/missing/llama-server",
            ])
        self.assertEqual(rc, 2)
        self.assertIn("llama.cpp server binary is missing", err.getvalue())
        self.assertIn("runner/download.py --llama", err.getvalue())

    def test_cli_bench_success_calls_runner_and_prints_summary(self):
        record = self.make_record()
        calls = []

        def fake_run(model, **kwargs):
            calls.append((model, kwargs))
            return record

        out, err = io.StringIO(), io.StringIO()
        with patch("cli.edgeforge.run_benchmark", side_effect=fake_run):
            with redirect_stdout(out), redirect_stderr(err):
                rc = edgeforge_main([
                    "bench", "tinyllama-1.1b-chat", "--ctx", "4096",
                    "--ngl", "10", "--tokens", "8",
                ])
        self.assertEqual(rc, 0)
        self.assertEqual(err.getvalue(), "")
        self.assertIn("Measured: load 2.500 s", out.getvalue())
        self.assertIn("Saved: benchmarks/", out.getvalue())
        self.assertEqual(len(calls), 1)
        model, kwargs = calls[0]
        self.assertEqual(model, "tinyllama-1.1b-chat")
        self.assertEqual(kwargs["ctx"], 4096)
        self.assertEqual(kwargs["ngl"], 10)
        self.assertEqual(kwargs["max_tokens"], 8)

    def test_cli_bench_json_flag(self):
        record = self.make_record()
        out = io.StringIO()
        with patch("cli.edgeforge.run_benchmark", return_value=record):
            with redirect_stdout(out):
                rc = edgeforge_main(
                    ["bench", "tinyllama-1.1b-chat", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(out.getvalue())
        self.assertEqual(data["model_id"], "tinyllama-1.1b-chat")

    def test_cli_bench_error_exit_code(self):
        out, err = io.StringIO(), io.StringIO()
        with patch("cli.edgeforge.run_benchmark",
                   side_effect=BenchError("model missing")):
            with redirect_stdout(out), redirect_stderr(err):
                rc = edgeforge_main(["bench", "x"])
        self.assertEqual(rc, 2)
        self.assertIn("error: model missing", err.getvalue())


# --------------------------------------------------------------------------- #
# README table generator (numbers only from benchmarks/*.json)
# --------------------------------------------------------------------------- #

SAMPLE_RECORDS = [
    {
        "timestamp_utc": "2026-01-02T03:04:05Z",
        "model_id": "model-b",
        "quantization": "Q4_K_M",
        "context_size": 2048,
        "ngl": 22,
        "threads": 12,
        "measured": {
            "load_time_s": 2.345, "time_to_first_token_s": 0.412,
            "generation_time_s": 1.904, "tokens_per_second": 25.3,
            "total_tokens": 48, "peak_ram_mb": 1234.5,
            "peak_vram_mb": 834.0,
        },
        "estimate": {"verdict": "Runs well"},
        "estimate_vs_measured": {
            "estimated_vram_used_gb": 0.66, "measured_vram_used_gb": 0.81,
            "vram_error_gb": 0.15, "vram_error_pct": 22.7,
            "estimated_total_gb": 1.16, "measured_total_gb": 2.02,
            "total_error_gb": 0.86, "total_error_pct": 74.1,
        },
    },
    {
        "timestamp_utc": "2026-01-01T00:00:00Z",
        "model_id": "model-a",
        "quantization": "unknown",
        "context_size": 1024,
        "ngl": 0,
        "threads": 4,
        "measured": {
            "load_time_s": 1.0, "time_to_first_token_s": 0.5,
            "generation_time_s": 2.0, "tokens_per_second": 7.5,
            "total_tokens": 15, "peak_ram_mb": 300.0,
            "peak_vram_mb": 0.0,
        },
        "estimate": None,
        "estimate_vs_measured": None,
    },
]


class TestGenerator(unittest.TestCase):
    def test_render_tables_reads_only_json_values(self):
        text = render_tables(SAMPLE_RECORDS)
        self.assertIn("Generated from 2 benchmark file(s)", text)
        self.assertIn("### Measured performance", text)
        self.assertIn("### Estimate vs measured (B1 accuracy)", text)
        # Exact values from the sample JSON records:
        self.assertIn("| model-b | Q4_K_M | 2048 | 22 | 12 | 2.345 | 0.412 | "
                      "25.3 | 48 | 1234.5 | 834.0 | 2026-01-02T03:04:05Z |",
                      text)
        self.assertIn("| model-a | unknown | 1024 | 0 | 4 | 1.000 | 0.500 | "
                      "7.5 | 15 | 300.0 | 0.0 | 2026-01-01T00:00:00Z |", text)
        # Estimate vs measured row:
        self.assertIn("| model-b | Q4_K_M | Runs well | 0.66 | 0.81 | 0.15 | "
                      "22.7 | 1.16 | 2.02 | 0.86 | 74.1 |", text)
        # Missing estimate is shown as n/a, never invented:
        self.assertIn("| model-a | unknown | n/a | n/a | n/a | n/a | n/a | "
                      "n/a | n/a | n/a | n/a |", text)

    def test_render_tables_empty_dir(self):
        text = render_tables([])
        self.assertIn("Generated from 0 benchmark file(s)", text)
        self.assertIn("No benchmark runs recorded yet", text)
        self.assertNotIn("| model", text)

    def test_load_benchmarks_sorted_from_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i, rec in enumerate(SAMPLE_RECORDS):
                with open(os.path.join(tmp, f"file{i}.json"), "w",
                          encoding="utf-8") as f:
                    json.dump(rec, f)
            loaded = load_benchmarks(tmp)
            self.assertEqual([r["model_id"] for r in loaded],
                             ["model-a", "model-b"])
            self.assertEqual(loaded[0]["_file"], "file1.json")

    def test_update_and_check_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            bench_dir = os.path.join(tmp, "benchmarks")
            os.makedirs(bench_dir)
            for i, rec in enumerate(SAMPLE_RECORDS):
                with open(os.path.join(bench_dir, f"r{i}.json"), "w",
                          encoding="utf-8") as f:
                    json.dump(rec, f)
            readme = os.path.join(tmp, "README.md")
            with open(readme, "w", encoding="utf-8") as f:
                f.write("# Test\n\n" + START_MARKER + "\nold\n" + END_MARKER +
                        "\n")

            # Stale before generation.
            with redirect_stdout(io.StringIO()), \
                    redirect_stderr(io.StringIO()):
                self.assertEqual(generator_main([
                    "--check", "--readme", readme,
                    "--bench-dir", bench_dir]), 1)

            out = io.StringIO()
            with redirect_stdout(out):
                rc = generator_main([
                    "--readme", readme, "--bench-dir", bench_dir])
            self.assertEqual(rc, 0)
            self.assertIn("Updated benchmark tables", out.getvalue())
            with open(readme, "r", encoding="utf-8") as f:
                updated = f.read()
            self.assertIn("2.345", updated)
            self.assertNotIn("\nold\n", updated)
            self.assertTrue(check_readme(readme, bench_dir))

            # Tamper with one number -> stale again.
            tampered = updated.replace("2.345", "9.999")
            with open(readme, "w", encoding="utf-8") as f:
                f.write(tampered)
            self.assertFalse(check_readme(readme, bench_dir))
            with redirect_stdout(io.StringIO()), \
                    redirect_stderr(io.StringIO()):
                self.assertEqual(generator_main([
                    "--check", "--readme", readme,
                    "--bench-dir", bench_dir]), 1)

    def test_repo_readme_benchmark_tables_match_json(self):
        # The committed README benchmark tables must equal the generator
        # output for the committed benchmarks/*.json files.
        self.assertTrue(
            check_readme(),
            "README benchmark tables are stale; run "
            "`python benchmarks/generate_tables.py`",
        )


if __name__ == "__main__":
    unittest.main()
