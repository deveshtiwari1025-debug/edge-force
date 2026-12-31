# EdgeForge — 3-Minute Demo Script

**Goal:** show that EdgeForge adapts to the machine, estimates memory with
explainable math, recommends a model and quantization, measures real
performance into JSON, and generates the README tables from those JSON files.

**Length:** about 3 minutes. **Machine needed:** any — hardware/estimator/
recommender use simulated profiles, so no GPU or model download is required.
The bench step needs a model in `models/` and `llama-server` in `bin/`; if they
are missing the command prints a clear message and exits (that's also a demo
point).

**Run everything from the repo root.** On Git Bash / Linux / macOS use
`./edgeforge ...`; on Windows CMD / PowerShell use `edgeforge.cmd ...` or
`.venv\Scripts\python.exe -m cli.edgeforge ...`.

---

## Before the clock starts (setup)

```bash
# 1. Repo root with the Python environment that has pytest
cd /path/to/edgeforge
.venv/Scripts/python.exe -m pytest -q        # should end with: 253 passed

# 2. Optional for the bench segment: a model file in models/
#    (downloads over the network if missing)
.venv/Scripts/python.exe runner/download.py tinyllama-1.1b-chat

# 3. Optional: llama.cpp binary in bin/ (bin/llama-server.exe on Windows,
#    bin/llama-server on Linux/macOS). If it is missing, bench prints a
#    clear error instead of downloading anything.
```

No network, no GPU and no model are needed for segments 1–3 below.

---

## 0:00–0:15 — Hook (talk, no command)

> "EdgeForge is a local desktop app that runs quantized LLMs on your own
> machine with no API keys and no cloud. I'll show four things: it detects
> whatever machine it's on, explains the memory math, recommends the best model
> that fits, and measures real performance into JSON that generates the README
> tables. Everything is local, and every estimate is labeled as an estimate."

---

## 0:15–0:45 — It adapts to any machine (`--profile`)

**Say:** "Hardware detection reads only the real machine using built-in OS
commands. For a demo I can pretend to be any of six profiles in `profiles/` —
here's an Apple Silicon Mac with shared unified memory."

**Command:**

```bash
.venv/Scripts/python.exe cli/hardware_detect.py --profile apple-m-16gb-unified
```

**Expected output (exact):**

```json
{
  "os": {
    "name": "macOS",
    "version": "unknown",
    "architecture": "arm64",
    "source": "profile",
    "uncertain": true
  },
  "cpu": {
    "name": "Apple M-series",
    "physical_cores": 4,
    "logical_cores": 8,
    "source": "profile",
    "uncertain": true
  },
  "ram": {
    "total_gb": 16.0,
    "available_gb": null,
    "source": "profile",
    "uncertain": false
  },
  "gpu": {
    "name": "Apple M-series GPU (unified memory)",
    "vram_total_mb": null,
    "vram_usable_mb": null,
    "source": "profile",
    "uncertain": false,
    "unified_memory": true
  }
}
```

**Say (one line):** "Profiles are JSON; real detection uses `systeminfo` /
PowerShell / `nvidia-smi` on Windows, `/proc` and `lspci` on Linux, `sw_vers` /
`sysctl` / `system_profiler` on macOS. Linux and macOS detection is fixture-tested
only — **not tested on real hardware**."

---

## 0:45–1:20 — The memory math, one model at a time

**Say:** "The estimator adds three things: weights, KV cache, and a fixed
0.5 GB runtime overhead. Here is Phi-3 Mini 3.8B on a simulated 4 GB laptop.
Weights are 3.82 billion parameters times 4.8 effective bits divided by 8 —
about 2.13 GB. KV cache is 2 times 32 layers times 4096 tokens times 32 KV heads
times 96 head_dim times 2 bytes — 1.5 GB. Plus 0.5 GB overhead. That's 4.13 GB,
which is more than 3.6 GB usable VRAM, so it splits: 31 of 32 layers fit in
VRAM, 1 stays in RAM, and the verdict is 'Runs with offload, slower'."

**Command:**

```bash
.venv/Scripts/python.exe -m catalog.fit_estimator --profile laptop-16gb-4gb-vram --model phi-3-mini-4k-instruct
```

**Expected output (exact):**

```text
Phi-3 Mini 4K Instruct (phi-3-mini-4k-instruct) - Q4_K_M, 4096 tokens
  Verdict: Runs with offload, slower (partial GPU offload)
  Memory: weights 2.13 GB + KV cache 1.50 GB + runtime overhead 0.50 GB = total 4.13 GB
  Layers: 31 on GPU / 1 in RAM of 32 total
  GPU memory: 3.52 GB used of 3.60 GB usable VRAM
  RAM: 0.61 GB used of 14.40 GB usable
  Detail: 31 of 32 layers fit in 3.60 GB usable VRAM (3.52 GB used); 1 layer stays in RAM (0.61 GB incl. 0.50 GB overhead). Slower: CPU layers bottleneck generation.
```

**Say (one line):** "If a model won't fit at all, the same command prints a
lighter quantization or a smaller context that would fit. Every formula is in
`docs/estimator.md`."

---

## 1:20–1:55 — Recommend the best model + quantization

**Say:** "`edgeforge recommend` runs that estimate over every catalog model and
quantization, prefers models that fit fully in VRAM, then the largest model,
then the best quantization, and prints why plus the alternatives it rejected."

**Command:**

```bash
./edgeforge recommend --profile laptop-16gb-4gb-vram
```

**Expected output (exact):**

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

**Say (one line):** "Gemma 2B wins because it's the biggest model that runs
*fully* on the GPU. Phi-3 is bigger but needs partial offload, which is slower."

**Optional alternate profile (if asked about no GPU):**

```bash
./edgeforge recommend --profile cpu-only-8gb
```

Expected first three lines:

```text
Hardware: profile cpu-only-8gb | usable VRAM 0.00 GB, usable RAM 7.20 GB
Recommended: Phi-3 Mini 4K Instruct (phi-3-mini-4k-instruct) - Q4_K_M, 4096 tokens
  Verdict: Runs with offload, slower (CPU only)
```

---

## 1:55–2:35 — Real benchmark → JSON → generated README tables

**Say:** "Estimates are not measurements. `edgeforge bench` starts the real
llama.cpp server on this machine, sends one fixed prompt, measures load time,
time to first token, tokens per second, peak RAM and peak VRAM, compares that
with the estimate, and saves a JSON file in `benchmarks/`."

**Command (CPU-only run; safe on any machine with the model + binary):**

```bash
./edgeforge bench tinyllama-1.1b-chat --ctx 2048 --ngl 0
```

**Expected output (format is fixed; timings vary per run. These are the values
saved in `benchmarks/tinyllama-1.1b-chat-20261231T175757Z.json`):**

```text
Benchmark: TinyLlama 1.1B Chat (tinyllama-1.1b-chat) - Q4_K_M, 2048 ctx, 0 GPU layers, 16 threads
Measured: load 1.115 s | time to first token 0.138 s | 46.0 tok/s (48 tokens) | peak RAM 1139.5 MB | peak VRAM 1057.0 MB
Estimate: Runs with offload, slower (cpu_only) - total 1.16 GB (weights 0.61 + KV cache 0.04 + overhead 0.50); estimated VRAM used 0.00 GB
Estimate vs measured: VRAM est 0.00 GB vs measured 0.00 GB (+0.00 GB); total est 1.16 GB vs measured 1.11 GB (-0.04 GB, -3.8%)
Saved: benchmarks/tinyllama-1.1b-chat-20261231T175757Z.json
```

Notes to say if needed:

- Your run prints **new** timings and saves a new timestamped file; the two
  committed records are
  `benchmarks/tinyllama-1.1b-chat-20261231T175757Z.json` and
  `benchmarks/qwen2.5-0.5b-instruct-20261231T175730Z.json` (both CPU-only,
  `--ngl 0`).
- On a machine where llama.cpp has a working GPU backend, omit `--ngl 0`:
  `--ngl` defaults to the estimator's `gpu_layers` for the live machine.
- If the model or `llama-server` is missing, bench prints a clear error and
  exits 2; it never downloads or fakes numbers.
- If the binary has no GPU backend (my local CUDA build is missing its CUDA
  runtime DLLs: `--list-devices` reports `(none)`), bench refuses `--ngl > 0`
  instead of silently running on CPU.

**Show the missing-model error path (exact, ~1 second):**

```bash
./edgeforge bench no-such-model
```

Expected output (stderr, exit code 2):

```text
error: Model not found: 'no-such-model'. Use a catalog model id (tinyllama-1.1b-chat, qwen2.5-0.5b-instruct, llama-3.2-1b-instruct, gemma-2-2b-it, phi-3-mini-4k-instruct), a catalog filename, or a path to a local .gguf file.
```

**Show the README tables are generated only from JSON:**

```bash
.venv/Scripts/python.exe benchmarks/generate_tables.py --check
```

Expected output (exact):

```text
README benchmark tables are up to date.
```

**Say:** "The README's measured table and estimate-vs-measured table are
generated from `benchmarks/*.json` by `benchmarks/generate_tables.py`; a test
fails if they ever drift apart. In the committed run TinyLlama's total memory
estimate was 1.16 GB vs 1.11 GB measured — 3.8% low."

---

## 2:35–3:00 — Tests, limitations, close

**Command:**

```bash
.venv/Scripts/python.exe -m pytest -q
```

**Expected output (exact count; time varies):**

```text
253 passed
```

**Say (close):**

> "The suite has 253 tests and passes on any machine because hardware,
> estimator, recommender, bench and generator tests run against profiles,
> fixtures and fakes. Honest limitations: the only measured runs are two
> CPU-only runs with 48 tokens and one prompt; GPU-offloaded numbers are
> UNVERIFIED because my local llama.cpp build lacks the CUDA runtime DLLs;
> Linux/macOS detection is fixture-tested, not tested on real hardware; and the
> live pywebview window is not covered by automated tests. Next I'd add the
> CUDA runtime, repeat benchmarks on GPU, and calibrate the estimator from the
> JSON records. Thanks!"

---

## Timing cheat sheet

| Time | Segment | Command | Output |
|------|---------|---------|--------|
| 0:00–0:15 | Hook | — | talk |
| 0:15–0:45 | Machine profile | `python cli/hardware_detect.py --profile apple-m-16gb-unified` | JSON above |
| 0:45–1:20 | Fit estimator | `python -m catalog.fit_estimator --profile laptop-16gb-4gb-vram --model phi-3-mini-4k-instruct` | text above |
| 1:20–1:55 | Recommend | `./edgeforge recommend --profile laptop-16gb-4gb-vram` | text above |
| 1:55–2:35 | Bench + generated tables | `./edgeforge bench tinyllama-1.1b-chat --ctx 2048 --ngl 0`; `bench no-such-model`; `generate_tables.py --check` | above |
| 2:35–3:00 | Tests + close | `python -m pytest -q` | `253 passed` |

## Quick troubleshooting during a live demo

| Symptom | What to do / say |
|---------|------------------|
| `edgeforge` not found in PowerShell/CMD | Use `.\edgeforge.cmd ...` or `.venv\Scripts\python.exe -m cli.edgeforge ...` |
| `error: Model ... is not downloaded: expected models\...` | Run `python runner/download.py <model-id>` first (needs network), or skip the bench segment and show the committed JSON/README tables |
| `error: llama.cpp server binary is missing: expected bin\llama-server.exe...` | Run `python runner/download.py --llama` first (needs network), or skip the bench segment |
| `error: llama.cpp has no GPU backend available ... --list-devices reports '(none)'` | Use `--ngl 0` for a CPU-only benchmark (this is what the committed records did) |
| `error: unknown profile ...` | Available profiles: `cpu-only-8gb`, `laptop-16gb-4gb-vram`, `laptop-16gb-8gb-vram`, `desktop-32gb-24gb-vram`, `apple-m-16gb-unified`, `workstation-64gb-48gb-vram` |
| bench prints different timings than above | Expected: timings depend on the live machine; the committed JSON files hold the quoted values |

All commands and outputs above match the repo on the `docs/interview` branch
(built on `feat/bench`, which includes B1–B3). No numbers here are hand-typed
performance claims: the measured values are quoted from
`benchmarks/tinyllama-1.1b-chat-20261231T175757Z.json` and
`benchmarks/qwen2.5-0.5b-instruct-20261231T175730Z.json`, and the README tables
are regenerated from those files by `benchmarks/generate_tables.py`.
