# EdgeForge

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Windows 10/11](https://img.shields.io/badge/Windows-10%2F11-blue.svg)](https://www.microsoft.com/windows)
[![Milestones M0–M7 complete](https://img.shields.io/badge/Milestones-M0%20%E2%80%93%20M7-green.svg)](REPORT.md)
[![63 tests passing](https://img.shields.io/badge/Tests-63%20passing-brightgreen.svg)](tests/)

Run large AI models (including Mixture-of-Experts) on low-end laptops — one click, fully local, zero cost.

## What it is

EdgeForge is a desktop app that lets you download and run quantized LLMs (GGUF) entirely on your own machine — no API keys, no accounts, no cloud, nothing to pay. It auto-detects your hardware, estimates whether each model will fit in your VRAM/RAM, downloads the llama.cpp server and model files for you, and gives you a chat window with a real performance dashboard (tokens/sec, load time, peak RAM/VRAM).

## Features

- **One-click model run** — pick a model from the catalog, EdgeForge downloads and starts it (M7 auto-download).
- **Hardware auto-detection** — OS, CPU, RAM, GPU, VRAM via Windows built-ins (`systeminfo`, PowerShell CIM, `nvidia-smi`) (M1).
- **Fit estimator** — predicts full GPU offload / partial offload / CPU only / will not run for every catalog model, labeled as an estimate (M3).
- **llama.cpp runner** — isolated subprocess with crash detection, SIGTERM→SIGKILL shutdown, live log streaming, HTTP readiness polling (M2/M5).
- **Chat + performance dashboard** — streaming chat with real tokens/sec, load time, peak RAM/VRAM metrics (M5).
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

## Screenshots

> Screenshots are not included in this repo. To generate them, run the app (see "Install & Run" below) and capture the Hardware, Catalog, and Chat pages.

| Page | What you'll see |
|------|-----------------|
| Hardware | Detected OS, CPU, RAM, GPU, VRAM |
| Catalog | 5 curated models with fit estimates (full GPU offload / partial / CPU only / will not run) |
| Chat | Streaming chat with real performance dashboard (tokens/sec, load time, peak RAM/VRAM) |

## Install & Run

### Prerequisites

- **Windows 10/11** (targeted at low-end laptops, but works on other hardware)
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


### Alternative: Run components individually

```bash
# Hardware detection only (M1)
python cli/hardware_detect.py

# Run tests (all milestones)
.venv\Scripts\python.exe -m pytest tests/ -v   # 63 tests
```

### Auto-download (M7)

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
┌─────────────────────────────────────────────────────────┐
│                   EdgeForge Desktop App                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐   │
│  │ Hardware page│  │ Catalog page │  │ Chat page    │   │
│  │ (React/TS)   │  │ (React/TS)   │  │ (React/TS)   │   │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘   │
│         │                 │                 │           │
│         └─────────────────┼─────────────────┘           │
│                           │ pywebview JS↔Python bridge   │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐   │
│  │ Hardware     │  │ Model Catalog│  │ Model Runner │   │
│  │ Detector     │  │ + Fit Estim. │  │ (llama.cpp   │   │
│  │ (Python)     │  │ (Python)     │  │  subprocess) │   │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘   │
│         │                 │                 │           │
│         └─────────────────┴─────────────────┘           │
│                           │ subprocess stdout/stderr     │
│                  llama-server.exe (downloaded release)   │
└─────────────────────────────────────────────────────────┘
```

### Stack decisions (and why)

| Layer | Choice | Why |
|-------|--------|-----|
| Frontend | React + TypeScript (Vite) | Familiar, fast iteration, rich ecosystem |
| Desktop shell | pywebview (Python) | No C compiler needed on this machine (Tauri/Rust was blocked by missing Windows SDK linker). Uses OS WebView2. |
| Inference | llama.cpp server (subprocess) | Industry standard for local GGUF inference; subprocess isolation keeps the app alive if llama.cpp crashes |
| Model catalog | JSON (user-editable) | Transparent, no database needed |
| Packaging | venv + manual frontend build | Zero-cost, no installer tooling |

## Demo Script

See [`demo/demo_script.md`](demo/demo_script.md) for a step-by-step walkthrough.

## Final Report

See [`REPORT.md`](REPORT.md) for the honest end-of-project report.

## Safety Rules

- No API keys, tokens, or passwords in the repo. Use a local `.env` (git-ignored).
- No model weights committed to git. Models live in `models/` (git-ignored).
- No `*.gguf`, `*.bin`, `*.pt`, etc. committed.
- Work on a git branch per milestone.

## Contributing

EdgeForge is a learning/demonstration project — contributions are welcome.

1. **Create a branch per milestone or fix**, e.g. `m7/auto-download` or `fix/readme-typo`.
2. **Keep hardware out of the code and docs** — no specific GPU models, CPU names, or RAM sizes as "this machine's" specs. Use generic values in tests and illustrative examples.
3. **Label estimates as estimates** — any fit or performance claim must carry `"estimate": true` unless backed by real measurement.
4. **Tests first** — add or update tests for new behavior; the full suite must stay green (`63 tests`).
5. **No secrets, no weights** — never commit keys, tokens, or model binaries.

To run the test suite:

```bash
.venv\Scripts\python.exe -m pytest tests/ -v   # 63 tests
```

## License

MIT — see `LICENSE`.
