# EdgeForge — Architecture Document (M0)

**Project:** EdgeForge — one-click local AI model runner for low-end laptops
**Maintained by:** the EdgeForge project
**Target machine:** any low-end laptop with a GPU (not tuned to a specific machine)
**Milestone:** M0 — Architecture
**Status:** Draft / proposed

---

## 1. Goals & Scope

Run large AI models (including Mixture-of-Experts) on a low-end laptop with one click.

**MVP scope (per product brief):**

| # | Feature |
|---|---------|
| 1 | Hardware auto-detection: CPU, RAM, GPU, VRAM, OS |
| 2 | Curated model catalog (editable JSON) with size, quantizations, fit verdict |
| 3 | One-click download + run via llama.cpp subprocess, partial GPU offload tuned to VRAM |
| 4 | Model switching (stop one, start another) |
| 5 | Performance dashboard: tokens/sec, RAM/VRAM, load time |
| 6 | Simple chat window to talk to the running model |

**Out of scope for MVP (explicitly not building):**

- Model training or fine-tuning
- Multi-user / auth / accounts
- Cloud inference or any paid API
- Model quantisation/conversion (we download pre-quantised GGUFs)
- Voice, vision, or multimodal input
- Mobile / web deployment (desktop only)
- Automatic model updates (user picks from catalog)

---

## 2. Stack

| Layer | Choice | Why |
|-------|--------|-----|
| Backend | Rust (Tauri) | Native subprocess control, low overhead, safe concurrency, good Windows support |
| Frontend | React + TypeScript (Vite) | Familiar to the user (basic TS with AI help), fast iteration, rich ecosystem |
| Inference engine | llama.cpp (binary subprocess) | Industry standard for local GGUF inference, CUDA/Metal/CPU offload, actively maintained |
| Model catalog | JSON file (user-editable) | Simple, transparent, no database needed |
| Packaging | Tauri installer (MSI) | Single desktop app, auto-updater later |

**Rejected alternatives and why:**

- **Electron:** Higher RAM overhead; on a memory-constrained machine every MB counts.
- **Pure Python backend:** Easier for the user to read, but subprocess management and packaging a desktop installer is clunkier; Rust/Tauri gives a smaller, faster binary.
- **llama.cpp as a Rust library (cargo-llama):** Possible, but running it as a subprocess keeps the backend isolated from crashes and makes stdout streaming simpler. Revisited if subprocess proves fragile.

---

## 3. Components

```
┌─────────────────────────────────────────────────────────┐
│                   Tauri Desktop App                      │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐   │
│  │ Hardware page│  │ Catalog page │  │ Chat page    │   │
│  │ (React/TS)   │  │ (React/TS)   │  │ (React/TS)   │   │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘   │
│         │                 │                 │           │
│         └─────────────────┼─────────────────┘           │
│                           │ IPC (commands/events)       │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐   │
│  │ Hardware     │  │ Model Catalog│  │ Model Runner │   │
│  │ Detector     │  │ + Fit Estim. │  │ (llama.cpp   │   │
│  │ (Rust)       │  │ (Rust)       │  │  subprocess) │   │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘   │
│         │                 │                 │           │
│         └─────────────────┼─────────────────┘           │
│                           │ File I/O                    │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐   │
│  │ catalog.json │  │ .env         │  │ models/      │   │
│  │ (user edits) │  │ (git-ignored)│  │ (GGUF files) │   │
│  └──────────────┘  └──────────────┘  └──────────────┘   │
└─────────────────────────────────────────────────────────┘
                        ▲
                        │ subprocess stdout/stderr
                llama.cpp binary (downloaded release)
```

### 3.1 Hardware Detector (Rust)

- Reads OS, CPU name/count, total RAM via `sysinfo` crate.
- Reads GPU name + VRAM via `nvidia-smi` (NVIDIA) or direct WMI/DXGI on Windows.
- Returns a `HardwareSpec` struct to the frontend over Tauri IPC.

### 3.2 Model Catalog + Fit Estimator (Rust)

- Loads `catalog.json` (editable by user).
- Each entry: id, name, repo/HF URL, GGUF filename, size in GB, quantizations (Q4_K_M, Q8_0, etc.), context size.
- Fit estimator: compares model size + KV cache overhead + llama.cpp overhead against available VRAM + RAM.
- Returns a verdict: "Will run", "May run (slow)", "Will not run".

### 3.3 Model Runner (Rust)

- Downloads GGUF via HTTP (reqwest) with progress.
- Spawns `llama.cpp` server binary as a subprocess with flags:
  - `-m <model>`, `-c <ctx>`, `-ngl <layers>` (GPU offload), `-t <threads>`.
- Streams stdout/stderr back to frontend via Tauri events.
- Can stop/kill the subprocess (model switching).
- Detects crashes (non-zero exit) and reports error.

### 3.4 Frontend (React + TypeScript)

- **Hardware page:** displays detected specs, VRAM ceiling warning.
- **Catalog page:** lists models with size, quantization options, fit verdict; download + run button.
- **Chat page:** message input, message history, stop/new model button.
- **Dashboard (overlay or tab):** live tokens/sec, RAM/VRAM usage, load time.

---

## 4. Data Flow

### 4.1 Startup
1. App launches → Tauri invokes `detect_hardware` → frontend renders hardware page.
2. Frontend loads `catalog.json` → fit estimator runs against hardware → catalog page shows verdicts.

### 4.2 Download + run a model
1. User clicks "Download & run" on catalog page.
2. Frontend → `run_model(id, quantization)` Tauri command.
3. Runner downloads GGUF to `models/` with progress events.
4. Runner spawns llama.cpp subprocess with `-ngl` tuned to VRAM.
5. Subprocess stdout (server startup, token stream) forwarded to frontend.
6. Frontend opens chat page; websocket/HTTP to llama.cpp server (localhost:8080).

### 4.3 Chat
1. User types message → frontend sends HTTP POST to llama.cpp `/completion`.
2. llama.cpp streams tokens → frontend renders them in real time.
3. Dashboard polls runner for RAM/VRAM + tokens/sec.

### 4.4 Model switching
1. User clicks "Stop model" → runner sends `SIGTERM` to llama.cpp, waits for exit.
2. New model selected → repeat download/run flow.

---

## 5. Fit Estimator Memory Maths (plain words)

A model's GGUF file size is the **weight memory** — it must fit in RAM (and ideally VRAM for GPU offload).

To run on GPU, llama.cpp loads layers into VRAM. With low-end laptop GPU VRAM:

- **Q4_K_M (4-bit):** ~1 GB per 1B parameters. A 7B model ≈ 4–5 GB weights → too big for full GPU offload; partial offload (some layers on GPU, rest on CPU RAM) or CPU-only.
- **Q8_0 (8-bit):** ~2 GB per 1B parameters. A 3B model ≈ 6 GB → won't fit low-end laptop GPU even partially.
- **Small models (0.5B–3B, Q4_K_M):** 0.5–4 GB weights → can partially or fully offload to GPU.

**Formula (estimate):**

```
needed_vram = model_weight_size_gb * offload_fraction + kv_cache_overhead
```

If `needed_vram` exceeds usable VRAM, verdict = "Will not run (GPU)" — suggest CPU-only or a smaller quantized model.

This is labeled an **estimate** until we measure with M5.

---

## 6. Risks

| Risk | Mitigation |
|------|------------|
| llama.cpp subprocess crashes or hangs | Backend watches exit code, restarts or reports error; timeout on startup |
| Limited VRAM on entry-level laptop GPUs (too small for most 7B+ models) | Fit estimator warns; catalog prioritises small quantised models |
| Downloading multi-GB models on slow network | Progress bar, resume support, user can cancel |
| Tauri IPC latency for streaming tokens | Batch events; use llama.cpp HTTP server for chat instead of IPC stream |
| GGUF files are large — must not be committed to git | `.gitignore` blocks `*.gguf`; models stored outside repo |
| No CUDA on the low-end laptop GPU? | Verify nvidia-smi works; fallback to CPU with clear warning |

---

## 7. What We Will Not Build (M0–M6)

- No model training or fine-tuning
- No authentication, accounts, or cloud sync
- No paid APIs (zero budget rule)
- No automatic quantisation (download pre-quantised GGUFs)
- No mobile/web builds (desktop only)
- No model auto-updates

---

## 8. Milestones (recap)

- **M0 (now):** `docs/architecture.md` — this file. ✅
- **M1:** Hardware detection CLI + tests.
- **M2:** llama.cpp runner wrapper (start/stop/stream/crash).
- **M3:** Model catalog + fit estimator.
- **M4:** Desktop UI shell (hardware/catalog/chat).
- **M5:** Performance dashboard with real measurements.
- **M6:** Packaging, README with screenshots, demo script, `REPORT.md`.

Stop at M0 — waiting for your "go" before starting M1.
