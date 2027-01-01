<div align="center">

# EdgeForge

**Local-First AI Inference & Hardware-Fit Estimator**

*Detect hardware → Estimate fit → Download & run locally → Chat*

[![Python 3.10+ · pywebview](https://img.shields.io/badge/Python%203.10%2B-pywebview-blue.svg)](https://www.python.org/)
[![Fit Estimator v2](https://img.shields.io/badge/Fit%20Estimator-v2-blueviolet.svg)](docs/estimator.md)
[![Tests: 253 passing](https://img.shields.io/badge/Tests-253%20passing-brightgreen.svg)](tests/)

</div>

Run large AI models (including Mixture-of-Experts) on low-end laptops — one click, fully local, zero cost.

## Quick Start in One Command

```bash
# Pick the best catalog model for a 16 GB laptop with 4 GB VRAM (simulated profile)
./edgeforge recommend --profile laptop-16gb-4gb-vram

# Measure load time, tokens/sec, peak RAM/VRAM on the live machine
./edgeforge bench <model>
```

Docs: [Fit Estimator v2](docs/estimator.md) · [3-Minute Demo](docs/DEMO.md) · [Interview Pack](docs/INTERVIEW.md)

> **Status: Public showcase (no external contributions).** This is a personal portfolio repository; external pull requests and contributions are not accepted. See [CONTRIBUTING.md](CONTRIBUTING.md).

## What it is

EdgeForge is a desktop app that lets you download and run quantized LLMs (GGUF) entirely on your own machine — no API keys, no accounts, no cloud, nothing to pay. It auto-detects your hardware, estimates whether each model will fit in your VRAM/RAM, downloads the llama.cpp server and model files for you, and gives you a chat window with a performance dashboard (tokens/sec, load time, peak RAM/VRAM); measured numbers not yet recorded.

EdgeForge is **not tuned to any specific laptop**. Hardware detection reads only the machine it runs on and works on Windows, Linux, and macOS. If detection fails or is unsure it returns `"unknown"` and says so — it never guesses.

## Features

- **One-click model run** — pick a model from the catalog, EdgeForge downloads and starts it (M7 auto-download).
- **Hardware auto-detection** — OS, CPU, RAM, GPU, VRAM via each machine's own built-in tools:
  - Windows: `systeminfo`, PowerShell `Get-CimInstance`, `nvidia-smi`
  - Linux: `/etc/os-release`, `uname -m`, `/proc/cpuinfo`, `/proc/meminfo`, `lspci`, `nvidia-smi`
  - macOS: `sw_vers`, `sysctl`, `system_profiler`
  Pure stdlib — no third-party packages, no C compiler, and nothing is tuned to any particular laptop. (M1)
- **Cross-platform detection, tested with fixtures** — the Linux and macOS detectors are exercised against recorded sample outputs of the real commands in `tests/fixtures/`. They are **NOT TESTED ON REAL HARDWARE** (the maintainer's machine is Windows only). See `docs/running-on-any-laptop.md`.
- **Simulated hardware profiles** — JSON profiles in `profiles/` plus a `--profile <name>` flag let anyone test or demo without owning the hardware. See "Test on simulated hardware" below. (A2/A3)
- **Fit estimator (v2)** — computes weights + KV cache + runtime overhead, verdicts as **Runs well / Runs with offload, slower / Won't fit**, handles MoE (total vs active parameters), partial GPU offload (layers on GPU vs RAM), Apple unified memory, and suggests a lighter quantization or smaller context when a model won't fit. Every verdict is labeled as an estimate. See [docs/estimator.md](docs/estimator.md).
- **Model recommender** — `edgeforge recommend [--profile NAME]` picks the best catalog model and quantization that fits the machine (detected or simulated) and prints why, plus the rejected alternatives. See "Recommend a model" below.
- **Benchmarks (measured)** — `edgeforge bench <model>` measures load time, time to first token, tokens/sec, peak RAM and peak VRAM on the live machine, saves JSON records in `benchmarks/`, and the README benchmark tables are generated from those records only (including an estimate-vs-measured table for B1). See "Benchmarks" below.
- **llama.cpp runner** — isolated subprocess with crash detection, SIGTERM→SIGKILL shutdown, live log streaming, HTTP readiness polling (M2/M5).
- **Chat + performance dashboard** — streaming chat UI with a performance dashboard (tokens/sec, load time, peak RAM/VRAM); measured numbers not yet recorded. (M5)
- **Desktop shell** — pywebview + React/TypeScript (Vite) with Hardware, Catalog, and Chat pages (M4).
- **Zero cost, zero auth** — stdlib-only where possible, no paid APIs, nothing committed over ~100 MB (models and binaries are git-ignored).

## Status

✅ All milestones complete (M0–M7).

| Milestone | Goal | Status |
|-----------|------|--------|
| M0 | Architecture document | Done |
| M1 | Hardware detection CLI + tests | Done |
| M2 | llama.cpp runner wrapper | Done |
| M3 | Model catalog + fit estimator | Done |
| M4 | Desktop UI shell | Done |
| M5 | Performance dashboard | Done |
| M6 | Packaging, README, demo script, REPORT.md | Done |
| M7 | Auto-download (llama.cpp binary + GGUF models) | Done |

## Preview

> **Placeholder — preview assets not yet committed.** Add `docs/assets/banner.png` (wide repository banner) and `docs/assets/app-preview.png` (Hardware, Catalog, and Chat pages) to that folder; they will be shown here once present.

## Screenshots

> Screenshots are not included in this repo. To generate them, run the app (see "Install & Run" below) and capture the Hardware, Catalog, and Chat pages.

| Page | What you'll see |
|------|-----------------|
| Hardware | Detected OS, CPU, RAM, GPU, VRAM |
| Catalog | 5 curated models with fit estimates (Runs well / Runs with offload, slower / Won't fit) |
| Chat | Streaming chat with real performance dashboard (tokens/sec, load time, peak RAM/VRAM) |

## Install & Run

### Prerequisites

- **Windows 10/11** (desktop shell target; hardware detection also runs on Linux and macOS)
- **Python 3.10+** (Python 3.13 used for development)
- **Node.js 18+** and **npm** (for building the frontend)
- **Git** (for cloning)
- **WebView2 runtime** (built into Windows 11; may need manual install on Windows 10)

EdgeForge now auto-downloads the llama.cpp server binary and GGUF models on first use, so manual download is no longer required. See "Auto-download" below.

### Step 1: Clone the repo

```bash
git clone https://github.com/deveshtiwari1025-debug/edge-force.git
cd edgeforge
```

### Step 2: Create the Python virtual environment

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1   # PowerShell
# or
.venv\Scripts\activate.bat   # CMD
```

### Step 3: Install Python dependencies

```bash
.venv\Scripts\pip.exe install pywebview pytest
```

### Step 4: Build the React frontend

```bash
cd frontend
npm install
npm run build
cd ..
```

This produces `frontend/dist/index.html` and assets, which the desktop app loads.

### Step 5: Run the app

```bash
.venv\Scripts\python.exe desktop\app.py
```

On first launch, EdgeForge will auto-download the llama.cpp server binary and your chosen GGUF model (if they're not already present). You can also pre-download them manually:

```bash
# Download llama-server.exe only
.venv\Scripts\python.exe runner/download.py --llama

# Download a specific model from the catalog
.venv\Scripts\python.exe runner/download.py tinyllama-1.1b-chat
```

Auto-download uses SHA-256 hash verification when hashes are provided, and supports resuming interrupted downloads.

## Test on simulated hardware (`--profile`)

You do not need to own a GPU (or any specific machine) to test EdgeForge. The `profiles/` directory contains simulated hardware profiles, and `cli/hardware_detect.py` has a `--profile <name>` flag that runs detection against a profile instead of the live machine:

```bash
# List available profiles
.venv\Scripts\python.exe cli/hardware_detect.py --list-profiles

# Detect as if running on an entry-level laptop (16 GB RAM, 4 GB VRAM)
.venv\Scripts\python.exe cli/hardware_detect.py --profile laptop-16gb-4gb-vram

# Detect as if running on an Apple Silicon Mac (16 GB unified memory)
.venv\Scripts\python.exe cli/hardware_detect.py --profile apple-m-16gb-unified
```

The six profiles are:

| Profile | OS | RAM | GPU / VRAM |
|---------|----|-----|------------|
| `cpu-only-8gb` | Linux | 8 GB | none (CPU only) |
| `laptop-16gb-4gb-vram` | Windows | 16 GB | 4 GB VRAM |
| `laptop-16gb-8gb-vram` | Linux | 16 GB | 8 GB VRAM |
| `desktop-32gb-24gb-vram` | Windows | 32 GB | 24 GB VRAM |
| `apple-m-16gb-unified` | macOS | 16 GB | unified memory (no dedicated VRAM) |
| `workstation-64gb-48gb-vram` | Linux | 64 GB | 48 GB VRAM |

Tests run against all six profiles (parametrized), so they pass on any machine — not only the one that runs the tests. See `tests/test_hardware.py` and `tests/test_fit_estimator.py`.

## Example machines

EdgeForge adapts to whatever machine it runs on. Here are three different machines and what the fit estimator v2 (an estimate, labeled `"estimate": true`) predicts for two catalog models:

| Machine | RAM | GPU/VRAM | TinyLlama 1.1B (Q4_K_M, 2048 ctx) | Phi-3 Mini 3.8B (Q4_K_M, 4096 ctx) |
|---------|-----|----------|-----------------------------------|-----------------------------------|
| Entry-level laptop | 16 GB | 4 GB VRAM | Runs well (full GPU offload) | Runs with offload, slower (31 GPU / 1 RAM) |
| Apple Silicon Mac | 16 GB | unified memory | Runs well (shared unified memory) | Runs well (shared unified memory) |
| Workstation | 64 GB | 48 GB VRAM | Runs well (full GPU offload) | Runs well (full GPU offload) |

Verdicts come from `profiles/` via `--profile`, not from the maintainer's laptop. Every verdict carries `"estimate": true` until backed by real measurement. See [docs/estimator.md](docs/estimator.md) for the formulas and a hand-worked example.

## Fit estimator (v2)

```bash
# Estimate every catalog model on a simulated 4 GB laptop
.venv\Scripts\python.exe -m catalog.fit_estimator --profile laptop-16gb-4gb-vram

# Estimate one model as JSON
.venv\Scripts\python.exe -m catalog.fit_estimator --profile laptop-16gb-4gb-vram --model phi-3-mini-4k-instruct --json
```

Verdicts: **Runs well** (weights + KV cache fit in VRAM), **Runs with offload, slower** (partial GPU offload or CPU only), **Won't fit** (with a suggested lighter quantization or smaller context). Memory = weights + KV cache + a 0.5 GB runtime overhead; every formula is explained in [docs/estimator.md](docs/estimator.md).

## Recommend a model (`edgeforge recommend`)

`edgeforge recommend [--profile <name>]` picks the best catalog model and quantization for the machine (detected live or from a simulated profile) and prints why: the verdict, memory breakdown, GPU/RAM layer split, quantization choice, and the alternatives it rejected. `--json` prints the full result.

```bash
# Git Bash / Linux / macOS (from the repo root)
./edgeforge recommend --profile laptop-16gb-4gb-vram

# Windows CMD / PowerShell
edgeforge.cmd recommend --profile laptop-16gb-4gb-vram

# Any platform through Python
.venv\Scripts\python.exe -m cli.edgeforge recommend --profile laptop-16gb-4gb-vram
```

Ranking policy:

1. Prefer **Runs well** (full GPU offload or shared unified memory) over **Runs with offload, slower** (partial GPU offload or CPU only).
2. Within the same verdict, prefer the largest model (more parameters), then the highest-quality quantization (most bits per weight).
3. Within "Runs with offload, slower", prefer partial GPU offload over CPU only.
4. Only quantizations listed in the catalog are considered; models that **Won't fit** are never recommended.

Example output (`./edgeforge recommend --profile laptop-16gb-4gb-vram`):

```text
Hardware: profile laptop-16gb-4gb-vram | usable VRAM 3.60 GB, usable RAM 14.40 GB
Recommended: Gemma 2 2B Instruct (gemma-2-2b-it) - Q4_K_M, 8192 tokens
  Verdict: Runs well (full GPU offload)
  Memory: weights 1.46 GB + KV cache 0.81 GB + runtime overhead 0.50 GB = 2.77 GB
  Layers: 26 on GPU / 0 in RAM of 26 total
  Why:
    - Largest model that fits fully in VRAM: all 26 layers fit in 3.60 GB usable VRAM (weights + KV cache = 2.27 GB).
    - Quantization Q4_K_M (4.8 bits/weight) is the only quantization listed in the catalog for this model.
    - Verdict: Runs well (full GPU offload). All 26 layers fit in 3.60 GB usable VRAM (weights 1.46 GB + KV cache 0.81 GB); 0.50 GB runtime overhead in RAM.
  Alternatives considered:
    - TinyLlama 1.1B Chat (1.1B, Q4_K_M): Runs well (full GPU offload) - smaller model (1.1B vs 2.61B parameters) at the same verdict
    - Qwen2.5 0.5B Instruct (0.49B, Q4_K_M): Runs well (full GPU offload) - smaller model (0.49B vs 2.61B parameters) at the same verdict
    - Phi-3 Mini 4K Instruct (3.82B, Q4_K_M): Runs with offload, slower (partial GPU offload) - slower tier: the recommended model runs fully in VRAM or unified memory
    - Llama-3.2 1B Instruct (1.24B, Q4_K_M): Runs with offload, slower (partial GPU offload) - slower tier: the recommended model runs fully in VRAM or unified memory
  Note: all values are estimates ("estimate": true), not measured on hardware yet.
```

Tested against all six simulated profiles in `tests/test_recommend.py`: Gemma 2B wins on the 4 GB laptop, Phi-3 Mini on the 8 GB laptop / desktop / Apple unified / workstation, and Phi-3 Mini runs CPU-only on `cpu-only-8gb`.

## Benchmarks (measured)

`edgeforge bench <model>` runs a real inference on the **live machine** (never a simulated profile), measures load time, time to first token, tokens per second, peak RAM and peak VRAM, compares the result with the B1 estimate, and saves a JSON record in `benchmarks/`. If the llama.cpp server binary or the model file is missing it prints a clear message and exits non-zero — it never downloads and never fakes numbers.

```bash
# Real benchmark of a catalog model (expects the model in models/ and llama-server in bin/)
./edgeforge bench tinyllama-1.1b-chat --ctx 2048

# Override GPU layers / tokens / prompt / output directory
./edgeforge bench qwen2.5-0.5b-instruct --ctx 2048 --ngl 24 --tokens 48

# Local GGUF files work too (no estimate is shown for non-catalog files)
./edgeforge bench path/to/model.gguf
```

Options: `--ctx` (default 2048), `--ngl` (default: estimator's `gpu_layers` for the live machine), `--tokens` (default 48), `--prompt`, `--threads`, `--llama-bin`, `--out-dir`, `--json`.

The benchmark checks `llama-server --list-devices` before starting: if the binary reports no GPU device (for example a CUDA build whose CUDA runtime DLLs are missing from `bin/`), `--ngl > 0` is refused with a clear error instead of silently recording a CPU run as GPU-offloaded; pass `--ngl 0` to benchmark CPU only.

<!-- BENCHMARKS_START -->
Generated from 2 benchmark file(s) in `benchmarks/` by `benchmarks/generate_tables.py`. Do not edit these tables by hand.

### Measured performance

| Model | Quant | Context | GPU layers | Threads | Load time (s) | Time to first token (s) | Tokens/sec | Tokens | Peak RAM (MB) | Peak VRAM (MB) | Run (UTC) | Record |
|-------|-------|---------|------------|---------|---------------|-------------------------|------------|--------|---------------|----------------|-----------|--------|
| qwen2.5-0.5b-instruct | Q4_K_M | 2048 | 0 | 16 | 1.086 | 0.126 | 31.3 | 32 | 519.7 | 1061.0 | 2026-12-31T17:57:30Z | `qwen2.5-0.5b-instruct-20261231T175730Z.json` |
| tinyllama-1.1b-chat | Q4_K_M | 2048 | 0 | 16 | 1.115 | 0.138 | 46.0 | 48 | 1139.5 | 1057.0 | 2026-12-31T17:57:57Z | `tinyllama-1.1b-chat-20261231T175757Z.json` |

### Estimate vs measured (B1 accuracy)

| Model | Quant | Estimate verdict | Est. VRAM used (GB) | Measured VRAM above baseline (GB) | VRAM error (GB) | VRAM error (%) | Est. total memory (GB) | Measured peak RAM + VRAM (GB) | Total error (GB) | Total error (%) |
|-------|-------|------------------|---------------------|-----------------------------------|-----------------|----------------|------------------------|-------------------------------|------------------|-----------------|
| qwen2.5-0.5b-instruct | Q4_K_M | Runs with offload, slower | 0.00 | 0.01 | 0.01 | n/a | 0.80 | 0.52 | -0.28 | -34.7 |
| tinyllama-1.1b-chat | Q4_K_M | Runs with offload, slower | 0.00 | 0.00 | 0.00 | n/a | 1.16 | 1.11 | -0.04 | -3.8 |

Notes: measurements come from real runs on the live machine recorded in each JSON file (never simulated). Load time = llama-server start to HTTP ready; time to first token = request to first streamed token; peak RAM = llama-server process working set; peak VRAM = `nvidia-smi memory.used` sampled every 0.5 s (whole GPU, includes other apps). A GPU layers value of 0 means the run executed on CPU only (for example --ngl 0, or no GPU backend was available). Estimate comparisons subtract the idle VRAM baseline captured before each run. Positive error = measured above estimate.
<!-- BENCHMARKS_END -->

Regenerate the tables after adding runs: `python benchmarks/generate_tables.py` (add `--check` to verify they are in sync with `benchmarks/*.json`).

## Hardware detection

Detection reads only the machine it runs on. There are **no default hardware values** anywhere — if a value cannot be determined it is reported as `"unknown"` with `"uncertain": true`, and the app keeps running.

Run the detector directly:

```bash
.venv\Scripts\python.exe cli/hardware_detect.py
```

Sample output shape (values vary by machine):

```json
{
  "os": { "name": "Microsoft Windows 11", "version": "10.0.22631", "architecture": "x64-based PC", "source": "systeminfo", "uncertain": false },
  "cpu": { "name": "...", "physical_cores": 6, "logical_cores": 12, "source": "powershell Win32_Processor", "uncertain": false },
  "ram": { "total_gb": 16.0, "available_gb": 12.0, "source": "systeminfo", "uncertain": false },
  "gpu": { "name": "NVIDIA GPU", "vram_total_mb": 4096, "vram_usable_mb": 3686, "source": "nvidia-smi", "uncertain": false }
}
```

On a machine without an NVIDIA GPU, `gpu` falls back to the OS video-controller query (name only, VRAM reported as `unknown`), or `null` on a CPU-only machine.

### Alternative: Run components individually

```bash
# Hardware detection only (M1)
python cli/hardware_detect.py

# Run tests (all milestones)
.venv\Scripts\python.exe -m pytest tests/ -v   # 253 tests
```

## Auto-download (M7)

`runner/download.py` provides functions to download the llama.cpp server binary and GGUF models:

| Function | What it does |
|----------|-------------|
| `ensure_llama_binary()` | Returns path to `bin/llama-server.exe`, downloading from GitHub releases if missing |
| `ensure_model(model_id)` | Returns path to a catalog model file, downloading from HuggingFace if missing |
| `download_file(url, dest, ...)` | Generic resume-capable download with optional SHA-256 verification |
| `download_llama_binary(...)` | Downloads + extracts `llama-server.exe` from a llama.cpp release zip |
| `download_model(...)` | Downloads a GGUF model using its catalog entry |

CLI usage:
```bash
# Pre-download the llama.cpp binary
.venv\Scripts\python.exe runner/download.py --llama

# Pre-download a specific model
.venv\Scripts\python.exe runner/download.py tinyllama-1.1b-chat
```

Downloads resume if interrupted and verify SHA-256 hashes when provided.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                  EdgeForge Desktop App                       │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐       │
│  │ Hardware page│  │ Catalog page │  │ Chat page    │       │
│  │ (React/TS)   │  │ (React/TS)   │  │ (React/TS)   │       │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘       │
│         │                 │                 │               │
│         └─────────────────┼─────────────────┘               │
│                           │ pywebview JS↔Python bridge       │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐       │
│  │ Hardware     │  │ Model Catalog│  │ Model Runner │       │
│  │ Detector     │  │ + Fit Estim. │  │ (llama.cpp   │       │
│  │ (Python)     │  │ (Python)     │  │  subprocess) │       │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘       │
│         │                 │                 │               │
│         └─────────────────┴─────────────────┘               │
│                           │ subprocess stdout/stderr         │
│                  llama-server.exe (downloaded release)      │
└─────────────────────────────────────────────────────────────┘
```

### Stack decisions (and why)

| Layer | Choice | Why |
|-------|--------|-----|
| Frontend | React + TypeScript (Vite) | Familiar, fast iteration, rich ecosystem |
| Desktop shell | pywebview (Python) | No C compiler needed; uses OS WebView2 |
| Inference | llama.cpp server (subprocess) | Industry standard for local GGUF inference; subprocess isolation keeps the app alive if llama.cpp crashes |
| Model catalog | JSON (user-editable) | Transparent, no database needed |
| Hardware detection | Python stdlib | Runs on Windows/Linux/macOS with no compiler or third-party package |
| Packaging | venv + manual frontend build | Zero-cost, no installer tooling |

## Documentation

- [docs/estimator.md](docs/estimator.md) — estimator v2 formulas in plain words + hand-worked example
- [docs/running-on-any-laptop.md](docs/running-on-any-laptop.md) — portability, profiles and hardware expectations
- [docs/INTERVIEW.md](docs/INTERVIEW.md) — interview pack: pitch, architecture, design decisions, 12 Q&As, limitations, questions to ask
- [docs/DEMO.md](docs/DEMO.md) — 3-minute demo script with exact commands and expected output

## Final Report

See [`REPORT.md`](REPORT.md) for the honest end-of-project report.

## Safety Rules

- No API keys, tokens, or passwords in the repo. Use a local `.env` (git-ignored).
- No model weights committed to git. Models live in `models/` (git-ignored).
- No `*.gguf`, `*.bin`, `*.pt`, etc. committed.
- Work on a git branch per milestone.
- No machine-specific values in code or docs — no specific GPU models, CPU names, or RAM sizes as "this machine's" specs. Use generic values in tests and illustrative examples.

## Contributing

EdgeForge is a learning/demonstration project — contributions are welcome.

1. **Create a branch per milestone or fix**, e.g. `m7/auto-download` or `fix/readme-typo`.
2. **Keep hardware out of the code and docs** — no specific GPU models, CPU names, or RAM sizes as "this machine's" specs. Use generic values in tests and illustrative examples.
3. **Label estimates as estimates** — any fit or performance claim must carry `"estimate": true` unless backed by real measurement.
4. **Tests first** — add or update tests for new behavior; the full suite must stay green (`253 tests`).
5. **No secrets, no weights** — never commit keys, tokens, or model binaries.

To run the test suite:

```bash
.venv\Scripts\python.exe -m pytest tests/ -v   # 253 tests
```

## License

MIT — see `LICENSE`.
