# Research Notes — Problems Solved in EdgeForge

This article documents the hard technical decisions in EdgeForge, why each was
made, and what was learned. It is written for interview prep and for anyone
building a local-LLM desktop app on constrained hardware.

## 1. VRAM budget analysis — fitting models on a 4 GB GPU

### The problem

A low-end laptop GPU (e.g. entry-level (~4 GB VRAM)) advertises 4 GB of VRAM, but the
model cannot use all of it. Windows and the display driver reserve memory, and
llama.cpp itself needs VRAM for the KV cache and runtime overhead. Naively
comparing "model size vs. total VRAM" overcommits and causes out-of-memory
failures or silent falls back to CPU.

### The approach

- **Usable VRAM = 90% of total VRAM.** EdgeForge reserves ~10% for the system
  (`VRAM_RESERVE_FRACTION = 0.90` in `catalog/fit_estimator.py`). A 5120 MB
  GPU reports 4608 MB usable.
- **Fit formula (estimate):**

  ```
  needed_vram = model_size_gb + kv_cache_gb
  kv_cache_gb = context_size * 0.00001   # rough upper bound, ~10 KB per 1000 tokens
  ```

- **Verdicts:**
  - `needed_vram <= usable_vram` → "Will run (full GPU offload)", `-ngl 99`
  - model > usable VRAM but fits in system RAM → "May run (partial GPU offload,
    slower)", `-ngl = floor(99 * usable / model_size)`
  - fits in RAM, no GPU → "Will run (CPU only, likely slow)"
  - larger than RAM → "Will not run"

### What was learned

Every verdict is labeled `"estimate": true`. Real KV cache depends on layer
count, hidden size, and grows during generation, so the M3 math is a planning
tool, not a guarantee — M5 measures real tokens/sec and peak VRAM to validate
it. On a 4–5 GB usable-VRAM machine, 0.5B–3.8B Q4_K_M models fully offload;
7B models need partial offload or run on CPU.

## 2. llama.cpp partial GPU offload

### The problem

On low-end VRAM, a model's weights won't all fit on the GPU. Running entirely
on CPU is slow; running entirely on GPU is impossible. llama.cpp solves this
with `-ngl` (number of GPU layers): some layers live in VRAM, the rest in
system RAM, and the CPU computes the CPU-resident layers.

### The approach

EdgeForge's `LlamaRunner` (`runner/llama_runner.py`) treats llama.cpp as an
isolated subprocess:

- Spawns `llama-server.exe` with `-m`, `-c`, `-ngl`, `-t`, `--port` flags.
- Polls `http://127.0.0.1:<port>/completion` for readiness instead of sleeping
  — faster on slow machines, doesn't waste time on fast ones.
- Streams stdout/stderr through dedicated daemon threads so OS pipe buffers
  (~64 KB) never fill and stall the server.
- Shuts down with `terminate()` (SIGTERM, clean exit) then `kill()` as a
  fallback.
- Detects crashes via `poll()` (non-zero exit) and reports them to the UI.

### What was learned

Subprocess isolation is the right boundary: if llama.cpp segfaults, only the
subprocess dies — the desktop app survives and can start a different model.
This is the same pattern browsers use (one process per tab).

## 3. wmic → PowerShell Get-CimInstance pivot

### The problem

M1's hardware detector initially used `wmic.exe` to query CPU, RAM, and GPU on
Windows. On newer Windows 11 builds, `wmic.exe` is removed
(`FileNotFoundError`), so detection crashed on exactly the machines EdgeForge
targets.

### The approach

Switched to PowerShell's `Get-CimInstance Win32_Processor` /
`Win32_PhysicalMemory` / `Win32_VideoController`, wrapped in thin
`_run(["powershell", "-Command", ...])` calls with defensive parsing:

- Every detection function returns a safe default ("Unknown", 0, None) if its
  command fails — the app never crashes because hardware detection failed.
- Output is parsed as CSV/text with `.strip()` and `isdigit()` guards.

### What was learned

Don't assume deprecated Windows tools exist. PowerShell CIM is the modern,
always-present replacement for WMI/wmic on Windows 10 and 11. This pivot is
documented in M1's notes (`docs/notes/M1.md`, section 2).

## 4. Python/pywebview instead of Rust/Tauri

### The problem

The M0 architecture planned a Rust/Tauri backend, but this machine had no
Windows SDK / C linker (`link.exe`), so Tauri could not compile. Installing
the build tools is a heavy system change outside the project scope.

### The approach

Pivoted to Python + pywebview:

- pywebview installs via `pip` — no compiler needed.
- It uses the OS's built-in webview (Edge/WebView2 on Windows), so the
  desktop shell is ~1 MB of Python plus the web frontend.
- The React/TypeScript frontend (Vite) is built to static files and loaded via
  `file://`; Python exposes `detect_hardware`, `estimate_fit`,
  `start_model`, `stop_model`, and `chat` through `window.pywebview.api`.

### What was learned

Match the toolchain to the machine you actually have. Python/pywebview
delivered the same product (desktop chat app with a React UI) without the C
compiler dependency, and the JS↔Python bridge is simpler than Tauri IPC for
this scale.

## 5. Zero-cost, no-auth, no-weights-in-git

### Constraints

- No paid APIs or accounts (zero budget).
- No model weights committed to git (safety rule).
- Single project folder, branch per milestone.

### Approach

- Models download on demand from HuggingFace via the catalog
  (`runner/download.py`), with resume support and SHA-256 hash verification.
- `bin/` and `models/` are git-ignored; nothing over ~100 MB is committed.
- All detection and monitoring uses Python stdlib + Windows built-ins
  (`systeminfo`, PowerShell CIM, `nvidia-smi`, `tasklist`) — no `psutil`,
  no `requests`, nothing beyond `pywebview` and `pytest`.
