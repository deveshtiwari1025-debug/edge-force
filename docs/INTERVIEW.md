# EdgeForge — Interview Pack

Everything here is written in simple words so I can explain it myself.
Every claim matches the repo. Anything not implemented is marked **planned**.
Performance numbers (load time, tokens/sec, peak RAM/VRAM) come only from the
JSON files in `benchmarks/` and are cited by filename. Estimated memory numbers
come from `catalog/fit_estimator.py` + `catalog/catalog.json` (formulas in
`docs/estimator.md`), not from benchmarks.

Measured runs in the repo right now (only two, both CPU-only):

- `benchmarks/tinyllama-1.1b-chat-20261231T175757Z.json` — TinyLlama 1.1B,
  Q4_K_M, context 2048, 0 GPU layers (CPU only), 48 tokens generated.
- `benchmarks/qwen2.5-0.5b-instruct-20261231T175730Z.json` — Qwen2.5 0.5B,
  Q4_K_M, context 2048, 0 GPU layers (CPU only), 32 tokens generated.

---

## 1. 60-second pitch

"EdgeForge is a local desktop app that helps you run quantized LLMs (GGUF
files) on your own laptop with no API keys, no accounts, and no cloud.

It does four things. First, it detects the machine it is running on — OS, CPU,
RAM, GPU and VRAM — on Windows, Linux and macOS, using the machine's own built-in
commands, and reports `unknown` instead of guessing. Second, it estimates whether
each model in a small JSON catalog will fit: weights plus KV cache plus runtime
overhead, compared with usable VRAM and RAM. Third, `edgeforge recommend` picks
the best catalog model and quantization for that machine and explains why.
Fourth, `edgeforge bench` runs a real inference through llama.cpp and saves the
measured load time, time to first token, tokens per second, peak RAM and peak
VRAM as JSON; the README tables are generated from those JSON files only.

The point isn't to beat Ollama — it's to show the whole path, from hardware
detection to honest measurements, in a way I can explain line by line. It's a
learning project, and I label every estimate and every limitation honestly."

---

## 2. 2-minute architecture walkthrough

EdgeForge has five layers:

1. **Hardware detection** (`cli/hardware_detect.py`) — runs OS commands
   (`systeminfo` / PowerShell / `nvidia-smi` on Windows, `/etc/os-release`,
   `/proc/*`, `lspci`, `nvidia-smi` on Linux, `sw_vers`, `sysctl`,
   `system_profiler` on macOS). It can also load a simulated profile from
   `profiles/` with `--profile <name>`. Missing values are `"unknown"` with
   `"uncertain": true`.
2. **Catalog** (`catalog/catalog.json`) — 5 small models, each with filename,
   SHA-256, size, quantization list, context size, parameters, and architecture
   (layers, kv_heads, head_dim).
3. **Estimator and recommender** (`catalog/fit_estimator.py`,
   `catalog/recommend.py`) — estimates weights + KV cache + 0.5 GB overhead,
   decides full GPU offload vs partial vs CPU-only vs won't fit, suggests a
   lighter quantization or smaller context, and ranks fitting models for
   `edgeforge recommend`.
4. **Runner and download** (`runner/llama_runner.py`,
   `runner/download.py`, `desktop/app.py`) — starts `llama-server` (llama.cpp)
   as an isolated subprocess, streams chat over `/v1/chat/completions`, monitors
   RAM/VRAM, downloads the binary and models when the desktop app asks it to.
   `runner/bench.py` runs one fixed prompt, measures real performance, and saves
   a JSON record.
5. **UI and reporting** (React + TypeScript in `frontend/`, served by pywebview;
   `benchmarks/generate_tables.py`) — Hardware, Catalog and Chat pages; the
   README benchmark tables are regenerated from `benchmarks/*.json` only, with a
   `--check` mode so stale tables fail a test.

```mermaid
flowchart LR
    UI["React UI in pywebview"] --> API["desktop/app.py API"]
    CLI["edgeforge CLI"] --> HW["cli/hardware_detect.py"]
    CLI --> EST["catalog/fit_estimator.py"]
    CLI --> REC["catalog/recommend.py"]
    CLI --> BENCH["runner/bench.py"]
    API --> HW
    API --> EST
    API --> RUN["runner/llama_runner.py"]
    API --> DL["runner/download.py"]
    HW --> EST
    EST --> REC
    CAT["catalog/catalog.json"] --> EST
    CAT --> REC
    BENCH --> RUN
    BENCH --> EST
    RUN --> LS["llama-server subprocess (llama.cpp)"]
    DL --> LS
    BENCH --> JSON["benchmarks/*.json"]
    JSON --> GEN["benchmarks/generate_tables.py"]
    GEN --> README["README.md benchmark tables"]
```

**Walkthrough in two minutes:**

- "The user either opens the desktop app (`desktop/app.py`, pywebview) or uses
  the CLI launcher `./edgeforge` (or `edgeforge.cmd` on Windows)."
- "Hardware detection reads the actual machine with standard OS commands. For
  demos and tests, `--profile` loads one of six JSON profiles from `profiles/`
  instead — for example a 4 GB laptop or an Apple Silicon Mac with unified
  memory."
- "The catalog is plain JSON. The estimator uses each model's parameter count
  and architecture to calculate three memory pieces: weights = parameters ×
  effective bits per weight / 8; KV cache = 2 × layers × context × kv_heads ×
  head_dim × 2 bytes; and a fixed 0.5 GB runtime overhead. It compares against
  usable VRAM and RAM and returns one of three verdicts: Runs well, Runs with
  offload slower, or Won't fit — with a suggestion to try a lighter
  quantization or smaller context."
- "`edgeforge recommend` runs that estimator over every catalog model and
  quantization, prefers models that run fully in VRAM/unified memory, then the
  largest model, then the highest-quality quantization, and prints the reason
  plus the alternatives it rejected."
- "`edgeforge bench` starts the real llama.cpp server on the live machine with
  the model, sends one fixed prompt, measures load time, time to first token,
  tokens per second, peak RAM and peak VRAM, compares those with the estimator,
  and writes a JSON file into `benchmarks/`."
- "`benchmarks/generate_tables.py` reads those JSON files and replaces the
  benchmark tables in the README; a test fails if the README and JSON disagree."
- "The desktop app exposes the same Python functions to the React frontend
  through pywebview's API: detect hardware, estimate fit, start/stop a model
  (with auto-download), and chat with a performance dashboard."

---

## 3. Major design decisions (and what I rejected)

1. **llama.cpp server as a subprocess, not PyTorch/Transformers.**
   - Chosen: `llama-server` from llama.cpp; talk HTTP; GGUF quantized files.
   - Rejected: PyTorch + Transformers. Why: needs a big CUDA/PyTorch install,
     more RAM, and I wanted CPU fallback and quantized small models on a laptop.
     Rejected: embedding inference code in my own process. Why: if llama.cpp
     crashes, a subprocess can be detected and the app keeps running.

2. **Python standard library for detection/estimation, not psutil/GPUtil/Rust.**
   - Chosen: `subprocess`, `platform`, `os`, `json`, small pure functions.
   - Rejected: `psutil`/`GPUtil` or a Rust `sysinfo` crate. Why: no extra
     dependency, no compiler (the machine had no Windows C linker for Tauri),
     and every detector can be tested with recorded command output.
   - Also rejected: hardcoding my laptop's specs. Why: the tool must work on
     anyone's machine; detection reads only the machine it runs on.

3. **pywebview + React/TypeScript instead of Tauri or Electron.**
   - Chosen: pywebview uses the OS WebView2 (Windows) and lets Python expose an
     API to a React UI; Vite builds static files loaded from `file://`.
   - Rejected: Tauri (Rust). Why: no C toolchain on my machine. Rejected:
     Electron. Why: huge download and heavier than needed for a local UI.

4. **Analytic fit estimator instead of an empirical/ML model.**
   - Chosen: a hand-checkable formula with named constants; results carry
     `"estimate": true`; suggestions when a model won't fit.
   - Rejected: a trained model or lookup table. Why: no training data, and I
     want every number to be explainable. The cost is approximation — the
     estimate-vs-measured table exists to show that.

5. **Three verdicts with a mode field, not a yes/no "fits".**
   - Chosen: "Runs well", "Runs with offload, slower", "Won't fit"; plus
     `mode` (`full_gpu`, `partial_gpu`, `cpu_only`, `unified`, `none`) and
     gpu_layers / ram_layers.
   - Rejected: simple "fits / doesn't fit". Why: partial GPU offload is the
     normal case on a 4 GB laptop, and "fits but slow" is very different from
     "fits fully in VRAM".

6. **Simulated profiles and recorded fixtures instead of live-only tests.**
   - Chosen: six profiles in `profiles/` and recorded Linux/macOS command
     outputs in `tests/fixtures/`; tests are parametrized over all profiles.
   - Rejected: testing only on my Windows machine. Why: that would make the
     suite machine-specific and couldn't cover Linux/macOS at all. Limitation:
     fixtures test parsing, not real hardware — Linux/macOS detection is
     **NOT TESTED ON REAL HARDWARE**.

7. **Real measurements only, generated README tables.**
   - Chosen: `edgeforge bench` runs the real model, saves JSON; README tables
     are generated from `benchmarks/*.json` by a script, with `--check` tested.
   - Rejected: typing numbers into the README. Why: hand-copied numbers rot and
     can be wrong. Rejected: auto-downloading inside bench. Why: a benchmark
     should clearly fail if the binary/model is missing rather than downloading
     silently. Rejected: pretending CPU/generic numbers are GPU numbers — if
     llama.cpp reports no GPU backend, `--ngl > 0` is refused.

8. **Benchmark JSON carries both estimate and measured values.**
   - Chosen: every record stores the B1 estimate for the same model, context
     and `--ngl`, the measured values, the comparison, the hardware, and notes.
   - Rejected: comparing by hand in the README. Why: the "estimate vs measured"
     table must regenerate automatically. It already shows the estimate can be
     off: for the two CPU-only runs in `benchmarks/`, TinyLlama total memory was
     estimated at 1.1576 GB vs measured 1.1138 GB (−3.8%), while Qwen2.5 0.5B
     was estimated at 0.7972 GB vs measured 0.5202 GB (−34.7%).

---

## 4. Memory math with a worked example

**Three pieces:**

```
weights  = parameters × bits_per_weight / 8          (bytes, then / 1024^3 for GB)
KV cache = 2 × layers × context × kv_heads × head_dim × bytes_per_element
overhead = 0.5 GB (runtime buffers, llama-server process, host working set)
total    = weights + KV cache + overhead
```

- 2 in the KV formula = one for Keys, one for Values.
- `bytes_per_element = 2` because the KV cache is assumed fp16.
- `kv_heads` can be much smaller than attention heads (grouped-query attention).
- `bits_per_weight` is an *effective* value: Q4_K_M = 4.8, Q3_K_M = 3.9,
  Q2_K = 2.6, Q5_K_M = 5.7, Q6_K = 6.6, Q8_0 = 8.5, F16 = 16.0 (table in
  `catalog/fit_estimator.py`).
- Usable VRAM is already 90% of the card (`vram_usable_mb` from detection).
  Usable RAM = 90% of total RAM. The 0.5 GB overhead is counted against RAM;
  the 10% VRAM reserve is assumed to cover GPU-side buffers.
- GB here means GiB (1024^3 bytes), matching `nvidia-smi`/OS reporting.

**Worked example by hand — Phi-3 Mini 4K Instruct on the 4 GB laptop profile
(`laptop-16gb-4gb-vram`), Q4_K_M, context 4096:**

Catalog: 3.82B parameters, 32 layers, 32 KV heads, head_dim 96.

```
usable VRAM = 3686 MiB / 1024 = 3.5996 GiB
usable RAM  = 16 × 0.90 = 14.4 GiB

weights  = 3.82e9 × 4.8 / 8 = 2.292e9 bytes / 1024^3 = 2.1346 GiB
KV cache = 2 × 32 × 4096 × 32 × 96 × 2 = 1,610,612,736 bytes / 1024^3 = 1.5 GiB
overhead = 0.5 GiB
total    = 2.1346 + 1.5 + 0.5 = 4.1346 GiB
```

Does it fit fully in VRAM? weights + KV = 3.6346 > 3.5996 → no, partial
offload:

```
per layer  = 3.6346 / 32 = 0.11358 GiB
gpu_layers = floor(3.5996 / 0.11358) = floor(31.69) = 31
ram_layers = 1
VRAM used  = 31 × 0.11358 = 3.5210 GiB  (≤ 3.5996)
RAM used   = 1 × 0.11358 + 0.5 = 0.6136 GiB  (≤ 14.4)
verdict    = "Runs with offload, slower" (31 GPU / 1 RAM)
```

I can reproduce this with:

```bash
.venv/Scripts/python.exe -m catalog.fit_estimator --profile laptop-16gb-4gb-vram --model phi-3-mini-4k-instruct
```

**How well does the estimate match reality?** The only measured data in the repo
is the two CPU-only runs in `benchmarks/` (48 max tokens, one prompt each):

- TinyLlama 1.1B, Q4_K_M, context 2048, 0 GPU layers:
  estimate total 1.1576 GB vs measured 1.1138 GB → −3.8%
  (`benchmarks/tinyllama-1.1b-chat-20261231T175757Z.json`).
- Qwen2.5 0.5B, Q4_K_M, context 2048, 0 GPU layers:
  estimate total 0.7972 GB vs measured 0.5202 GB → −34.7%
  (`benchmarks/qwen2.5-0.5b-instruct-20261231T175730Z.json`).

So the estimate was close for TinyLlama and too high for Qwen. That's why the
README's estimate-vs-measured table is generated from the JSON and not hidden.
GPU-offloaded measurements are **UNVERIFIED** on this machine (see limitations).

---

## 5. 12 likely interview questions (honest, repo-specific answers)

### Q1. Why not just use Ollama or LM Studio?

If I only wanted to chat with a local model, Ollama or LM Studio would be the
better choice — they are more polished, support more backends, and I'd recommend
them to a friend. EdgeForge is a learning project: I wanted to own and be able
to explain the whole path — hardware detection, the memory estimate, the
catalog, llama.cpp process management, and honest benchmarks saved in the repo.
It also has no extra daemon and shows where every number comes from. I don't
claim it's faster or better than Ollama.

### Q2. What is quantization and what does it cost?

Quantization stores each model weight with fewer bits instead of 16-bit floats.
EdgeForge uses effective bits per weight: Q4_K_M ≈ 4.8, Q3_K_M ≈ 3.9,
Q2_K ≈ 2.6, Q8_0 ≈ 8.5, F16 = 16.0. Fewer bits means a smaller file and less
memory to read per token, so it can fit and run faster on small hardware.
The cost is accuracy: below 4 bits the model can lose quality. My repo only
*models memory*; it does not measure model quality, and I haven't benchmarked
quality loss — that would be the honest next step. The catalog currently lists
only Q4_K_M files; other values are used for suggestions in the estimator.

### Q3. Why does an MoE model need lots of memory but run fast?

A Mixture-of-Experts model has many expert sub-networks, and each token is routed
to only a few of them. The router can pick any expert for the next token, so
**all** experts must be in memory — weights use the **total** parameter count.
But only the **active** parameters are read and multiplied per token, so speed is
closer to a dense model with that active count. My estimator supports
`parameters_total_b`, `parameters_active_b` and `is_moe`, reports total weights
(what must fit) and active weights (read per token), and a synthetic
Mixtral-like test (46.7B total, 12.9B active) checks it. There is **no MoE model
in the current catalog**, and measured MoE speed is **UNVERIFIED** — that part is
supported in code/tests but not benchmarked.

### Q4. What does the KV cache grow with?

`2 × layers × context_length × kv_heads × head_dim × bytes_per_element`
(2 for Keys and Values; 2 bytes for fp16). So it grows linearly with context
length, number of layers, KV heads, and head dimension. With grouped-query
attention, `kv_heads` is much smaller than `attention_heads`, which keeps the
cache small. Two catalog examples: Gemma 2 2B at 8192 tokens needs
2 × 26 × 8192 × 4 × 256 × 2 = 872,415,232 bytes = 0.8125 GiB; Llama-3.2 1B at
131,072 tokens needs 4.0 GiB — more than its own weights (0.6929 GiB estimated).
That's why long context can make a small model not fit.

### Q5. What breaks on an unusual GPU?

Several things, and I try to fail loudly instead of guessing:

- My detector gets NVIDIA VRAM from `nvidia-smi`, but for AMD/Intel it only
  reads the name from `lspci` (Linux) or WMI (Windows fallback); VRAM stays
  `null`/uncertain, so the estimator treats usable VRAM as 0 and falls back to
  CPU-only rather than inventing a number.
- Apple Silicon has unified memory: no dedicated VRAM; detection sets
  `unified_memory: true`, and the estimator treats 90% of RAM as one shared pool.
- `runner/download.py` auto-downloads only the Windows CUDA x64 zip asset; other
  OSes/backends need a different release URL and are **planned**.
- I hit a real example: my downloaded CUDA build is missing its CUDA runtime
  DLLs, so `llama-server --list-devices` prints `(none)` and it would silently
  run on CPU even with `--ngl 24`. `edgeforge bench` now checks this first and
  refuses `--ngl > 0` with a clear error rather than recording a fake GPU run;
  `--ngl 0` does a real CPU-only benchmark.
- Hybrid laptops, eGPUs, MIG, permission problems or missing `nvidia-smi` can
  all reduce detection to `unknown` — which is visible, not hidden.

### Q6. How do you test hardware code without the hardware?

Three ways in the repo:

1. **Recorded command output (fixtures).** The Linux/macOS detectors take
   injectable `run` / `read_text` callables; `tests/fixtures/` stores real
   sample outputs (`/etc/os-release`, `/proc/cpuinfo`, `lspci`, `sysctl`,
   `system_profiler` JSON, etc.). `tests/test_hardware.py` feeds those in and
   checks parsing (39 tests). Limitation: that proves parsing, not real-machine
   behavior — I label Linux/macOS detection **NOT TESTED ON REAL HARDWARE**.
2. **Simulated hardware profiles.** `profiles/` has six JSON profiles (CPU-only
   8 GB, 16 GB/4 GB VRAM, 16 GB/8 GB VRAM, 32 GB/24 GB VRAM, Apple 16 GB
   unified, 64 GB/48 GB VRAM). Estimator and recommender tests are parametrized
   over all six.
3. **Fakes at the boundary.** The benchmark tests never start llama-server: they
   inject a fake runner and fake hardware, and a fake `--list-devices` probe.
   The desktop API tests mock the runner and the downloader.

### Q7. Walk me through what happens when I click Start on a model in the desktop app.

The React Catalog page calls `window.pywebview.api.start_model(model_id, ngl,
ctx, threads)`. `desktop/app.py` checks that nothing else is running, ensures
the llama.cpp binary exists (downloading it via `runner/download.py` if
missing), resolves the model id against the catalog and downloads the GGUF if
needed, then creates a `LlamaRunner` and calls `start()`. `LlamaRunner` spawns
`llama-server -m <model> -c <ctx> -ngl <ngl> -t <threads> --host 127.0.0.1
--port <port>` with `cwd` set to the binary's folder so Windows finds the DLLs,
waits for the HTTP server to answer, and returns the PID, port and startup
time. The Chat page calls `chat_stream()`, which posts to `/v1/chat/completions`
with system + user messages and stop sequences, streams tokens, and samples
process RAM (psapi on Windows) and GPU VRAM (`nvidia-smi memory.used`). Stop
sends a terminate, then kills if needed. The desktop backend API is covered by
13 unit tests; the live pywebview window is not covered by automated tests.

### Q8. Why did you set `base: './'` in Vite, and what other bugs were hard?

The desktop app loads `frontend/dist/index.html` with `file://`. Vite's default
`base: '/'` builds `/assets/index-*.js` links, which on `file://` point to the
filesystem root and 404 → **blank white window**. Setting `base: './'` fixed it.
Other bugs I had to debug: the llama.cpp zip stores `llama-server.exe` in a
subfolder and needs its DLLs, so extraction now flattens the exe and every
`*.dll` into `bin/` and the runner uses `cwd=bin/`; the RAM metric showed 0 MB
because parsing `tasklist` CSV broke on thousands separators, so it now calls
Windows `GetProcessMemoryInfo` via `ctypes`; and chat replies were garbled
because I posted a raw prompt to `/completion` — using `/v1/chat/completions`
with chat messages and stop sequences fixed the template.

### Q9. How do you decide whether a model fits, and when do you suggest changes?

The estimator compares weights + KV cache with usable VRAM. If it fits, verdict
"Runs well" (full GPU offload, or unified shared memory on Apple). If not, it
computes how many layers fit: `per_layer = (weights + KV) / layers`,
`gpu_layers = floor(usable VRAM / per_layer)`. If some layers fit and the rest
plus 0.5 GB overhead fit in usable RAM, that's "Runs with offload, slower"; if
there is no GPU it's CPU-only with the same verdict string and `mode: cpu_only`.
If nothing fits: "Won't fit", and the estimator tries lighter quantizations
(highest quality first: Q4_K_M → Q3_K_M → Q2_K …) and solves for the largest
context that fits, returning those as suggestions.

### Q10. How do you keep your benchmark numbers honest?

`edgeforge bench <model>` runs the real llama-server on the live machine, sends
one fixed prompt, and saves a JSON record in `benchmarks/`. If the binary or
model is missing it prints a clear error and exits — it never downloads or
fakes. Before running it asks `llama-server --list-devices`; if there is no GPU
backend it refuses `--ngl > 0`. Every record stores the exact prompt, context,
threads, GPU layers, measured values, the B1 estimate and the comparison. The
README benchmark tables (including the estimate-vs-measured table) are
generated only from those JSON files by `benchmarks/generate_tables.py`; a
pytest checks the README matches the generator output (`--check` exists too).
The catch: the two current runs are CPU-only, 48 max tokens, one prompt, one
run each. That's weak evidence — I say so in the limitations. GPU measurements
are **UNVERIFIED** so far.

### Q11. Why are your benchmark runs CPU-only? (What would you do to fix the GPU path?)

The llama.cpp binary I downloaded is a CUDA build, but the CUDA runtime DLLs
(e.g. `cudart64_*.dll`) are not in `bin/` — the release ships them in a separate
runtime zip. `llama-server --list-devices` prints `(none)`, so it falls back to
CPU. I didn't download more files without asking. Bench now detects that and
refuses to label a run as GPU-offloaded; I ran with `--ngl 0` and labeled the
records CPU-only. The fix is to install/fetch the matching CUDA runtime DLLs
and rerun `edgeforge bench <model>` without `--ngl` so the estimator's GPU layer
count is used, then regenerate the README tables. Until then, GPU numbers are
UNVERIFIED.

### Q12. What was the most surprising result in your benchmarks?

The estimate was very close for TinyLlama but 34.7% too high for Qwen2.5 0.5B
(`benchmarks/qwen2.5-0.5b-instruct-20261231T175730Z.json`: estimated total
0.7972 GB vs measured 0.5202 GB). Both runs were CPU-only. Likely reasons are
the fixed 0.5 GB overhead being too large for a tiny model, working-set
measurement not counting all mmap'd pages, and my effective bits-per-weight
approximation. With one short run per model I can't separate those causes; more
runs and a real GPU run would tell me. That's exactly why the estimate-vs-measured
table is generated rather than claimed.

---

## 6. What I would build next (all **planned** unless stated)

1. **Real GPU benchmarks.** Fetch the matching CUDA runtime DLLs (or pick the
   right llama.cpp build per OS/GPU) and rerun `edgeforge bench` with GPU
   offload; add Vulkan/ROCm/Metal build selection to `runner/download.py`.
2. **Calibrate the estimator from measured data.** Use `benchmarks/*.json`
   (more runs, repeats, different models/quantizations) to tune the 0.5 GB
   overhead, RAM reserve and bits-per-weight constants; report median/spread,
   not a single run.
3. **Expand the catalog.** More models, several quantizations per model
   (Q3_K_M, Q2_K, Q5_K_M, …), and an actual MoE entry (estimator support exists,
   catalog entry does not).
4. **Better VRAM measurement.** Per-process VRAM where the driver exposes it
   (`nvidia-smi --query-compute-apps` returned `[N/A]` on this Windows machine),
   finer sampling than 0.5 s, and a clean room/baseline protocol.
5. **Surface recommend + bench in the desktop UI.** The CLI exists; showing the
   recommended model and measured tables in the app is not implemented yet.
6. **CI and packaging.** GitHub Actions for the 253 tests plus
   `benchmarks/generate_tables.py --check`; an installer; automated live smoke
   test of the pywebview window.

---

## 7. Honest limitations

- **Only two real benchmark runs exist**, both **CPU-only** (`--ngl 0`), one
  fixed prompt ("Explain what a KV cache is in one sentence."), 48 max tokens
  (32 tokens generated for Qwen, 48 for TinyLlama), one run each, no repeats or
  variance.
- **GPU-offloaded measurements are UNVERIFIED.** The local `llama-server.exe` is
  a CUDA build without CUDA runtime DLLs; `--list-devices` reports `(none)`.
  Bench refuses `--ngl > 0` in that state. No GPU benchmark has been recorded.
- **Linux and macOS hardware detection is NOT TESTED ON REAL HARDWARE.** It is
  only tested against recorded command outputs in `tests/fixtures/`.
- **The estimator is an approximation:** 0.5 GB fixed overhead, 90% RAM reserve,
  effective bits-per-weight table, uniform layer split (weights and KV spread
  evenly per layer), fp16 KV cache assumed, no sliding-window attention modeling
  (Gemma 2), unified memory approximated as 90% of RAM. The Qwen run showed a
  −34.7% total-memory error; TinyLlama −3.8%.
- **Peak VRAM in bench is whole-GPU `nvidia-smi memory.used`** sampled every
  0.5 s and includes other apps; the idle baseline is recorded and subtracted.
  On the two CPU-only runs the above-baseline VRAM was 13.0 MB and 1.0 MB — noise,
  not model usage.
- **Desktop UI:** `desktop/app.py` API and frontend build are tested (`npm run
  build` passes; 13 desktop API tests), but the live pywebview window is not
  exercised by automated tests. The desktop shell targets Windows/WebView2.
- **Catalog is small:** 5 models (0.5B–3.8B), each with only Q4_K_M listed. No
  model-quality evaluation exists in the repo.
- **Auto-download** picks the latest Windows CUDA x64 zip asset and verifies
  SHA-256 hashes for catalog models; the CUDA runtime DLLs were not included in
  my `bin/` (the real issue above). Other backends (Vulkan/ROCm/Metal) are not
  implemented.
- **No CI**; tests were run locally (253 passed). No auth/cloud/training —
  local-only by design.

---

## 8. Five questions I can ask the interviewer

1. "How does your team measure model quality after quantization — do you have
   an eval harness, or is it task-by-task validation?"
2. "How do you benchmark on shared or CI hardware so numbers stay comparable
   between machines and over time?"
3. "How do you handle GPU backend diversity in production — CUDA only, or
   Vulkan/ROCm/Metal too — and what's your fallback when a driver is unusual?"
4. "For a junior engineer on this team, what does a successful first three
   months look like, and how do code reviews usually go?"
5. "Are there parts of your stack where a small, well-documented tool like this
   would be useful, or where you've had to build similar measurement scripts
   yourself?"

---

## 9. Quick facts to memorize

- Stack: Python (stdlib) detection/estimator/recommender/bench/download/runner,
  llama.cpp `llama-server` subprocess, pywebview + React/TypeScript (Vite).
- Tests: 253 passed, 0 failed (bench 34, desktop_api 13, download 22,
  fit_estimator 92, hardware 39, recommend 33, runner 20).
- Catalog: 5 models, all Q4_K_M; contexts 2048 / 131072 / 131072 / 8192 / 4096.
- Benchmarks: 2 real records in `benchmarks/`, both CPU-only (`--ngl 0`),
  TinyLlama total error −3.8%, Qwen total error −34.7%.
- Branches: main has M0–M7 + fixes + PART A; PART B1/B2/B3 and this interview
  pack live on branches stacked on each other and are **not merged into main**.
