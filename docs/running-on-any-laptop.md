# Running EdgeForge on Any Machine

EdgeForge is designed to run on low-end laptops — you do **not** need a specific
machine, a specific GPU model, or 16 GB of RAM. This page covers the minimum
requirements, supported GPUs, and what to expect on different hardware.

EdgeForge auto-detects the machine it runs on (Windows, Linux, or macOS) and
reports `"unknown"` for anything it cannot determine. It never guesses.

## Minimum requirements

| Component | Minimum | Notes |
|-----------|---------|-------|
| OS | Windows 10/11, Linux, or macOS | Hardware detection is cross-platform; the desktop shell (pywebview + WebView2) targets Windows |
| Python | 3.10+ | 3.13 used for development |
| Node.js | 18+ | Only needed to build the React frontend (`npm install && npm run build`) |
| GPU | Any GPU supported by the llama.cpp build you use | CPU-only fallback works but is slow |
| VRAM | 2–4 GB recommended | Small quantized models (0.5B–3B) fit with full or partial GPU offload |
| RAM | 4 GB | 8 GB+ gives more headroom for larger models |
| Disk | ~5 GB | llama.cpp binary (~100 MB) + one GGUF model (~0.4–2.5 GB) |
| Network | Required once | To download the llama.cpp binary and model on first launch |

There is no account, no API key, and no paid service. Everything runs locally.

## Supported GPUs

EdgeForge uses [llama.cpp](https://github.com/ggerganov/llama.cpp) with its CUDA
build by default, so any CUDA-capable NVIDIA GPU works. llama.cpp also ships
CPU-only and other builds; you can point `runner/download.py` at a different
release via its `url` parameter.

- **Entry-level laptop GPUs** (~4 GB VRAM): small models (TinyLlama 1.1B,
  Qwen2.5 0.5B, Llama-3.2 1B) run well with full or partial GPU offload. Larger
  models fall back to CPU or partial offload and run slower.
- **Mid-range laptop GPUs** (6–8 GB VRAM): most catalog models (up to ~3B–7B
  quantized) fit comfortably with partial GPU offload.
- **No GPU / CPU only**: llama.cpp still runs on CPU. The fit estimator reports
  "Runs with offload, slower" with `mode: cpu_only` (0 layers on GPU, all
  layers in RAM).
- **Apple Silicon**: unified memory is shared between CPU and GPU; there is no
  separate dedicated VRAM. Detection reports the GPU with `unified_memory: true`
  and `vram_total_mb: null`. The estimator treats usable RAM (90% of total) as
  one shared pool; if weights + KV cache + overhead fit, the verdict is
  "Runs well" with all layers on the GPU from shared memory.

You do not need to install the CUDA Toolkit to run EdgeForge — the llama.cpp
binary bundles what it needs. You only need an NVIDIA driver that supports the
CUDA version the build requires.

## VRAM budget — what fits where

llama.cpp offloads model layers to GPU VRAM with the `-ngl` flag. EdgeForge's
fit estimator v2 (`catalog/fit_estimator.py`) predicts this for you. Memory is
`weights + KV cache + 0.5 GB runtime overhead`; every formula and a hand-worked
example are in [docs/estimator.md](estimator.md). Results for the catalog on
simulated 4 GB and 8 GB VRAM machines (Q4_K_M, model context size, `"estimate":
true`):

| Model | Weights + KV cache | Total incl. 0.5 GB overhead | ~4 GB VRAM (3.60 GB usable) | ~8 GB VRAM (7.20 GB usable) |
|-------|--------------------|-----------------------------|-----------------------------|-----------------------------|
| Qwen2.5 0.5B (131072 ctx) | 1.77 GB | 2.27 GB | Runs well (24 GPU / 0 RAM) | Runs well (24 GPU / 0 RAM) |
| TinyLlama 1.1B (2048 ctx) | 0.66 GB | 1.16 GB | Runs well (22 GPU / 0 RAM) | Runs well (22 GPU / 0 RAM) |
| Gemma 2 2B (8192 ctx) | 2.27 GB | 2.77 GB | Runs well (26 GPU / 0 RAM) | Runs well (26 GPU / 0 RAM) |
| Phi-3 Mini 3.8B (4096 ctx) | 3.63 GB | 4.13 GB | Runs with offload, slower (31 GPU / 1 RAM) | Runs well (32 GPU / 0 RAM) |
| Llama-3.2 1B (131072 ctx) | 4.69 GB | 5.19 GB | Runs with offload, slower (12 GPU / 4 RAM) | Runs well (16 GPU / 0 RAM) |

These are estimates — EdgeForge labels every verdict `"estimate": true` and the
M5 dashboard measures real tokens/sec, RAM, and VRAM during actual inference
(measured runs and the generated estimate-vs-measured table are in the README's
Benchmarks section, generated from `benchmarks/*.json`).

## Test on simulated hardware (`--profile`)

You do not need to own any of these machines. The `profiles/` directory holds six
simulated hardware profiles and `cli/hardware_detect.py --profile <name>` runs
detection against one:

```bash
# Entry-level laptop (16 GB RAM, 4 GB VRAM)
.venv\Scripts\python.exe cli/hardware_detect.py --profile laptop-16gb-4gb-vram

# Apple Silicon Mac (16 GB unified memory)
.venv\Scripts\python.exe cli/hardware_detect.py --profile apple-m-16gb-unified

# Workstation (64 GB RAM, 48 GB VRAM)
.venv\Scripts\python.exe cli/hardware_detect.py --profile workstation-64gb-48gb-vram

# List all profiles
.venv\Scripts\python.exe cli/hardware_detect.py --list-profiles
```

The full list: `cpu-only-8gb`, `laptop-16gb-4gb-vram`,
`laptop-16gb-8gb-vram`, `desktop-32gb-24gb-vram`,
`apple-m-16gb-unified`, `workstation-64gb-48gb-vram`.

## Cross-platform detection — NOT TESTED ON REAL HARDWARE

The Linux and macOS hardware detectors are implemented and tested against
recorded sample outputs of the real commands in `tests/fixtures/`. They are
**NOT TESTED ON REAL HARDWARE** — the maintainer's machine is Windows only.
Windows detection runs live on this machine; Linux/macOS detection is exercised
only via fixtures. See `tests/test_hardware.py`.

## How to run (any machine)

```bash
# 1. Clone
git clone https://github.com/deveshtiwari1025-debug/edge-force.git
cd edgeforge

# 2. Python environment
python -m venv .venv
.venv\Scripts\Activate.ps1     # PowerShell (Windows)
# source .venv/bin/activate    # Linux/macOS

# 3. Python dependencies
.venv\Scripts\pip.exe install pywebview pytest   # Windows
# pip install pywebview pytest                    # Linux/macOS

# 4. Build the React frontend
cd frontend && npm install && npm run build && cd ..

# 5. Run the app
.venv\Scripts\python.exe desktop\app.py   # Windows
# python desktop/app.py                     # Linux/macOS
```

On first launch, EdgeForge auto-downloads `llama-server` and your chosen GGUF
model (SHA-256 verified, resume-capable). You can also pre-download:

```bash
# llama.cpp binary only
.venv\Scripts\python.exe runner/download.py --llama

# A specific catalog model
.venv\Scripts\python.exe runner/download.py tinyllama-1.1b-chat
```

## What to expect on low-end hardware

- **Startup:** First model download takes a few minutes depending on your
  connection; downloads resume if interrupted.
- **First token:** Can take several seconds on entry-level GPUs as layers are
  loaded into VRAM.
- **Tokens per second:** Varies by model size, quantization, and GPU. The
  Chat page shows a live dashboard (tokens/sec, load time, peak RAM/VRAM) so
  you can measure your own machine.
- **Model switching:** Stop the current model, then start another — only one
  model runs at a time.

## Troubleshooting

| Problem | Likely cause | Fix |
|---------|--------------|-----|
| Window doesn't open / blank | WebView2 missing | Install WebView2 runtime from Microsoft |
| `llama-server` not found | Download failed or blocked | Re-run `runner/download.py --llama`; check firewall/proxy |
| Download hash mismatch | Corrupted download | File is deleted automatically; re-run the download |
| Model won't start | VRAM too small | Pick a smaller model from the catalog or use CPU-only |
| Chat is slow | CPU fallback / partial offload | Expected on low-end VRAM; try a smaller quantized model |
| Hardware detection returns "unknown" | Command not available or output changed | Detection is defensive; the app keeps running with what it knows |
