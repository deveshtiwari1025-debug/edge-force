# The Fit Estimator (v2) — Every Formula in Plain Words

The fit estimator answers one question:

> **Will this model run on this machine, and if so, how?**

It is an **estimate**, not a measurement. Every result carries
`"estimate": true`. Real measured numbers (tokens/sec, load time, peak RAM,
peak VRAM) will come from the benchmark command (`edgeforge bench`, part B3).

The code lives in `catalog/fit_estimator.py`. Model details live in
`catalog/catalog.json`. Hardware comes from `cli/hardware_detect.py`, either
detected live or from a simulated profile in `profiles/`.

**Units:** "GB" in this document and in the estimator means **GiB**
(1 GB = 1024 × 1024 × 1024 bytes), matching how `nvidia-smi` and OS memory
tools report memory.

---

## 1. The big picture

To run a model, three things must fit in memory:

```
total memory needed = model weights + KV cache + runtime overhead
```

Each piece has its own formula:

| Piece | Formula | What it represents |
|-------|---------|--------------------|
| Model weights | `parameters × bits per weight / 8` | The model file itself |
| KV cache | `2 × layers × context × kv_heads × head_dim × bytes_per_element` | Memory for attention keys and values during a conversation |
| Runtime overhead | constant `0.5 GB` | llama.cpp compute buffers, server process, host working memory |

Then we compare that total against the machine's usable VRAM and usable RAM.

---

## 2. Model weights

```
weights (bytes) = parameters × bits_per_weight / 8
weights (GB)    = weights (bytes) / 1024^3
```

- **parameters** is the total number of parameters in billions (`parameters_b`
  in the catalog). "1B" means 1,000,000,000 parameters.
- **bits_per_weight** is how many bits each parameter takes after
  quantization. Fewer bits = smaller file, slightly lower quality.
- `/ 8` converts bits to bytes.

Quantization is just storing each weight with fewer bits. EdgeForge uses
**effective** bits per weight — typical averages for llama.cpp GGUF types.
They are slightly higher than the nominal bit width because block-scale
metadata and embedding/output tensors stay at higher precision:

| Quantization | Effective bits per weight | Meaning |
|--------------|---------------------------|---------|
| `Q2_K` | 2.6 | smallest, most quality loss |
| `Q3_K_M` | 3.9 | small |
| `Q4_K_M` | 4.8 | default balanced choice |
| `Q5_K_M` | 5.7 | higher quality |
| `Q6_K` | 6.6 | near-lossless |
| `Q8_0` | 8.5 | very close to original |
| `F16` | 16.0 | original 16-bit weights |

**Example:** a 3.82B model in `Q4_K_M` needs
`3.82e9 × 4.8 / 8 = 2,292,000,000 bytes = 2.1346 GiB` for its weights.

The estimator ignores `size_gb` in the catalog for this calculation; that
field is the actual download size shown in the UI for the listed file.
Small differences between the formula and the file size are expected.

---

## 3. KV cache

When a model reads a prompt, each layer stores a **Key** and a **Value**
vector for every token it has seen. That cache grows with the context
length:

```
kv_cache (bytes) = 2 × layers × context_length × kv_heads × head_dim × bytes_per_element
kv_cache (GB)    = kv_cache (bytes) / 1024^3
```

What each factor means, in plain words:

- **2** — one copy for Keys, one for Values.
- **layers** — every transformer layer has its own attention cache.
- **context_length** — number of tokens the model can remember at once
  (the prompt plus its answer). This is the model's `context_size` or a
  smaller value you pass with `--context`.
- **kv_heads** — number of key/value heads. Many modern models use
  **grouped-query attention (GQA)**, where several query heads share one
  KV head; this is why `kv_heads` is often much smaller than
  `attention_heads` (the catalog stores both).
- **head_dim** — size of each head's vector. It is **not always**
  `hidden_size / attention_heads`! Gemma 2 2B has hidden size 2304 and 8
  attention heads, but `head_dim` is 256 (not 288), so the catalog stores
  it explicitly.
- **bytes_per_element** — KV cache is stored in fp16 by default, so
  **2 bytes**. (llama.cpp can quantize the KV cache to q8_0 to halve this,
  but the estimator does not assume that.)

**Example:** Gemma 2 2B has 26 layers, 4 KV heads, head_dim 256, and a
context of 8192 tokens:

```
2 × 26 × 8192 × 4 × 256 × 2 = 872,415,232 bytes = 0.8125 GiB
```

The KV cache is often bigger than the weights for small models at long
context lengths. For example, Llama-3.2 1B at 131,072 tokens:

```
2 × 16 × 131072 × 8 × 64 × 2 = 4,294,967,296 bytes = 4.0 GiB
```

— larger than its 0.69 GiB of weights.

---

## 4. Runtime overhead (the stated constant)

```
RUNTIME_OVERHEAD_GB = 0.5
```

Why 0.5 GB (512 MiB), counted once against **system RAM**:

- llama.cpp needs host-side compute buffers (logits, attention scratch
  space, batch buffers).
- The `llama-server` process itself has a working set.
- Python, the OS, and the desktop shell need some memory too.

GPU-side context and compute buffers are already covered by the **10% VRAM
reserve** applied during hardware detection (`vram_usable_mb` is 90% of the
card's total VRAM). System RAM is planned with its own **10% reserve**:
usable RAM = `total_gb × 0.90`, leaving 10% for the OS and other apps.

This is a single documented approximation. Real overhead varies with batch
size, context length, and backend; the measured peak RAM/VRAM from
`edgeforge bench` (B3) will show how close it is.

---

## 5. Fit rules and verdicts

Let:

- `W` = weights, `K` = KV cache, `O` = 0.5 GB runtime overhead
- `L` = total layers
- `VRAM` = usable VRAM (90% of the card; `0` on CPU-only machines)
- `RAM` = usable RAM (`0.90 × total RAM`)

There are exactly **three verdicts**:

| Verdict | Meaning |
|---------|---------|
| **Runs well** | All layers fit in VRAM (or shared unified memory). Fast path. |
| **Runs with offload, slower** | Partial GPU offload (some layers in VRAM, the rest in RAM) or CPU only. |
| **Won't fit** | Too large for VRAM + RAM at this quantization and context. Suggestions are printed. |

### 5.1 Full GPU offload → "Runs well"

```
if W + K <= VRAM and O <= RAM:
    verdict = "Runs well"
    gpu_layers = L
    ram_layers = 0
    VRAM used  = W + K
    RAM used   = O
```

The weights and KV cache live in VRAM; the 0.5 GB runtime overhead lives
in system RAM.

### 5.2 Partial GPU offload → "Runs with offload, slower"

If not everything fits in VRAM, we fill VRAM with as many layers as fit.
Weights and KV cache are assumed to be spread evenly across layers:

```
per_layer = (W + K) / L
gpu_layers = floor(VRAM / per_layer)
ram_layers = L - gpu_layers
VRAM used  = gpu_layers × per_layer
RAM used   = ram_layers × per_layer + O
```

- If `gpu_layers > 0` and `RAM used <= RAM`: verdict is
  **"Runs with offload, slower"** (mode `partial_gpu`). The CPU layers are
  the bottleneck, so generation is slower than full GPU offload.
- If `gpu_layers == 0` (the GPU cannot hold even one layer): fall back to
  CPU-only, below.
- If the remaining layers and overhead do not fit in usable RAM: **"Won't
  fit"** (mode `none`).

### 5.3 CPU only → "Runs with offload, slower"

When there is no usable GPU (or the GPU is too small for any layer):

```
if W + K + O <= RAM:
    verdict = "Runs with offload, slower"   (mode cpu_only)
    gpu_layers = 0, ram_layers = L
    RAM used = W + K + O
else:
    verdict = "Won't fit"
```

The verdict string is one of the three standard ones; the `mode` field and
`detail` text say that this is CPU-only operation with zero GPU layers.

### 5.4 Apple Silicon unified memory

On Apple Silicon, CPU and GPU share one pool of memory — there is no
separate VRAM. Hardware detection reports `unified_memory: true` with
`vram_total_mb: null` and `vram_usable_mb: null`. The estimator treats the
usable RAM pool (`0.90 × total RAM`) as shared memory:

```
if W + K + O <= RAM:
    verdict = "Runs well"   (mode unified)
    gpu_layers = L, ram_layers = 0
    dedicated VRAM used = 0; shared RAM used = W + K + O
else:
    verdict = "Won't fit"
```

All layers run on the GPU from shared memory when the total fits. The
actual macOS GPU wired limit can be lower than the whole RAM pool; this is
a documented estimate, not a measured limit.

---

## 6. MoE models: all experts fit, active parameters set speed

A Mixture-of-Experts (MoE) model has many "expert" sub-networks; each token
is routed to only a few of them.

- **Memory** must hold **ALL experts**, because the router can pick any of
  them for the next token. So weights use the **total** parameter count.
- **Speed** depends on the **active** parameters — only those are read and
  multiplied for each token. A 46.7B-parameter MoE with 12.9B active
  parameters needs the memory of a 46.7B model but behaves more like a
  dense 12.9B model in compute and memory bandwidth per token.

Model JSON fields:

```json
{
  "parameters_total_b": 46.7,
  "parameters_active_b": 12.9,
  "is_moe": true
}
```

Dense models only need `parameters_b`; the estimator defaults
`active = total` and `is_moe = false`.

The estimator reports **both**:

- `memory.weights_gb` — all parameters at this quantization (what must fit)
- `memory.active_weights_gb` — active parameters only (read per token)

**Worked MoE example** — Mixtral 8x7B-shaped model (46.7B total, 12.9B
active, 32 layers, 8 KV heads, head_dim 128, context 32768, `Q4_K_M`):

```
Total weights  = 46.7e9 × 4.8 / 8 = 28.02e9 bytes / 2^30 = 26.0957 GiB
Active weights = 12.9e9 × 4.8 / 8 =  7.74e9 bytes / 2^30 =  7.2084 GiB
KV cache       = 2 × 32 × 32768 × 8 × 128 × 2 = 4,294,967,296 B = 4.0 GiB
Total memory   = 26.0957 + 4.0 + 0.5 = 30.5957 GiB
```

On a 48 GB VRAM workstation (usable 43.20 GB): **Runs well**, all 32
layers on GPU. On a 24 GB desktop: **Runs with offload, slower** (22
layers in VRAM, 10 in RAM). On a 4 GB laptop: **Won't fit**.

The estimator does not predict tokens/sec — that is what the benchmark
(B3) is for. It reports the active-parameter footprint so you can see why
an MoE can run fast while still needing a lot of memory.

---

## 7. Suggestions when a model won't fit

When the verdict is **"Won't fit"**, the estimator tries two fixes:

**1. A lighter quantization.** It tries quantization types with fewer bits
than the current one, highest quality first (`Q4_K_M → Q3_K_M → Q2_K → ...`),
and suggests the first one that would fit. Example:

> Use Q2_K instead of Q4_K_M: weights drop from 2.13 GB to 1.16 GB
> (saves 0.98 GB) -> Runs with offload, slower (CPU only).

**2. A smaller context.** It solves for the largest context length that
fits the budget:

```
kv_bytes_per_token = 2 × layers × kv_heads × head_dim × bytes_per_element
max_context        = floor((VRAM - weights) / kv_bytes_per_token)   # if GPU fits weights
                     or
                     floor((RAM - overhead - weights) / kv_bytes_per_token)
```

The result is rounded down to a tidy multiple of 256 (or 128/64 for tiny
contexts). Example: Phi-3 Mini on a 4 GB RAM CPU-only machine:

> Reduce context from 4096 to 2560 tokens: KV cache shrinks from 1.50 GB
> to 0.94 GB and the model fits in 3.60 GB usable RAM.

If neither fix works, the suggestion is to choose a smaller model.

---

## 8. Worked example done by hand

**Machine:** `laptop-16gb-4gb-vram` profile — 16 GB RAM, 4 GB VRAM GPU.
**Model:** Phi-3 Mini 4K Instruct — 3.82B parameters, 32 layers, 32 KV
heads, head_dim 96, context 4096, `Q4_K_M`.

### Step 1 — Usable memory

```
Usable VRAM = 3686 MiB / 1024 = 3.5996 GiB
              (the profile already reserves 10% of the 4096 MiB card)
Usable RAM  = 16 × 0.90 = 14.4 GiB
```

### Step 2 — Weights

```
3.82e9 parameters × 4.8 bits/weight = 18.336e9 bits
18.336e9 / 8 = 2.292e9 bytes
2.292e9 / 1024^3 = 2.1346 GiB
```

### Step 3 — KV cache

```
2 (K and V) × 32 layers × 4096 tokens × 32 KV heads × 96 head_dim × 2 bytes
= 1,610,612,736 bytes
= 1,610,612,736 / 1024^3 = 1.5 GiB
```

### Step 4 — Runtime overhead

```
0.5 GiB
```

### Step 5 — Total memory

```
2.1346 + 1.5 + 0.5 = 4.1346 GiB total
```

### Step 6 — Does everything fit in VRAM?

```
weights + KV cache = 2.1346 + 1.5 = 3.6346 GiB
3.6346 > 3.5996 usable VRAM  ->  not full GPU offload
```

### Step 7 — Partial offload: how many layers fit?

```
per-layer memory = 3.6346 / 32 = 0.11358 GiB per layer
gpu_layers = floor(3.5996 / 0.11358) = floor(31.69) = 31
ram_layers = 32 - 31 = 1
```

### Step 8 — Check both memory pools

```
VRAM used = 31 × 0.11358 = 3.5210 GiB  <= 3.5996 usable VRAM   OK
RAM used  = 1 × 0.11358 + 0.5 = 0.6136 GiB <= 14.4 usable RAM  OK
```

### Result

```
Phi-3 Mini 4K Instruct (phi-3-mini-4k-instruct) - Q4_K_M, 4096 tokens
  Verdict: Runs with offload, slower (partial GPU offload)
  Memory: weights 2.13 GB + KV cache 1.50 GB + runtime overhead 0.50 GB = total 4.13 GB
  Layers: 31 on GPU / 1 in RAM of 32 total
  GPU memory: 3.52 GB used of 3.60 GB usable VRAM
  RAM: 0.61 GB used of 14.40 GB usable
```

(That is the real output of the CLI; small decimal differences above are
just rounding from the 4-decimal stored values.)

If you want the whole model on the GPU, the suggestions machinery can also
show that `Q2_K` (1.16 GB of weights) would fit fully in VRAM.

---

## 9. How to run it

```bash
# All catalog models against a simulated profile (text output)
.venv\Scripts\python.exe -m catalog.fit_estimator --profile laptop-16gb-4gb-vram

# One model, machine-readable JSON
.venv\Scripts\python.exe -m catalog.fit_estimator --profile laptop-16gb-4gb-vram \
    --model phi-3-mini-4k-instruct --json

# Override quantization or context
.venv\Scripts\python.exe -m catalog.fit_estimator --profile laptop-16gb-4gb-vram \
    --model phi-3-mini-4k-instruct --quant Q2_K --context 2048

# Live machine instead of a profile
.venv\Scripts\python.exe -m catalog.fit_estimator
```

To pick the best model and quantization for the machine, use the recommender
(`edgeforge recommend [--profile NAME]`, which builds on this estimator; see
README.md for the ranking policy and sample output).

The same functions are used by the desktop UI (`desktop/app.py` →
`estimate_fit`) and by the tests.

Each result dict contains:

- `verdict`, `mode` (`full_gpu`, `partial_gpu`, `cpu_only`, `unified`, `none`)
- `memory`: `weights_gb`, `active_weights_gb`, `kv_cache_gb`,
  `runtime_overhead_gb`, `total_gb`
- `total_layers`, `gpu_layers`, `ram_layers`
- `usable_vram_gb`, `usable_ram_gb`, `vram_used_gb`, `ram_used_gb`
- `quantization`, `context_size`
- `moe`, `total_parameters_b`, `active_parameters_b`
- `detail` (one-sentence explanation) and `suggestions`
- `estimated_ngl` (GPU layer count to pass to llama.cpp `-ngl`)
- `estimate: true`

---

## 10. Model metadata required by the estimator

Each catalog model needs:

```json
{
  "parameters_b": 1.1,
  "context_size": 2048,
  "quantizations": ["Q4_K_M"],
  "architecture": {
    "layers": 22,
    "hidden_size": 2048,
    "attention_heads": 32,
    "kv_heads": 4,
    "head_dim": 64
  }
}
```

For MoE models add `parameters_total_b`, `parameters_active_b`, and
`is_moe: true` (see section 6). The estimator validates these fields and
fails loudly (`ValueError`) instead of silently guessing if any are missing
or invalid.

---

## 11. Limitations and honesty notes

- **Everything here is an estimate.** The constants are documented, not
  measured on your machine. `edgeforge bench <model>` records real load
  time, first-token time, tokens/sec, peak RAM and peak VRAM in
  `benchmarks/`; the README's generated estimate-vs-measured table compares
  them (see the "Benchmarks" section there).
- **Even layer split.** We assume weights and KV cache are spread evenly
  across layers. Real models are close, but embeddings/output layers are
  not identical to transformer layers.
- **No sliding-window modeling.** Gemma 2 uses alternating local/global
  attention; a real runtime may allocate a smaller KV cache than the full
  formula suggests. Our number is a safe upper-bound style estimate.
- **KV cache dtype is assumed fp16** (2 bytes/element). Quantized KV cache
  or FlashAttention-style optimizations may change real usage.
- **Runtime overhead is a constant 0.5 GB.** Actual overhead depends on
  batch size, context, backend, and OS.
- **Unified memory is estimated as 90% of total RAM.** macOS may impose a
  lower GPU wired-memory limit; check Activity Monitor when running large
  models.
- **CPU-only is labeled "Runs with offload, slower"** because the verdict
  vocabulary has three values; the `mode` (`cpu_only`) and `detail` say the
  truth clearly.
