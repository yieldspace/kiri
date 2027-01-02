# KIRI

[![Live Demo: WebGPU Playground](https://img.shields.io/badge/Live%20Demo-WebGPU%20Playground-6366f1.svg)](https://yieldspace.github.io/kiri-runtime/#demo)
[![PyPI: kiri-opt](https://img.shields.io/badge/PyPI-kiri--opt-3776ab.svg)](https://pypi.org/project/kiri-opt/)
[![Runtime: kiri-runtime](https://img.shields.io/badge/Runtime-kiri--runtime-10b981.svg)](https://github.com/yieldspace/kiri-runtime)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**Compress PyTorch models down to sub-2bit (and even sub-1bit) without distillation — and run them with zero runtime heap allocations across CUDA, Apple Metal, CPU, and directly in your browser (Core WebGPU + 0-import WASM).**

> **Try it live in your browser (0 install, 100% local):**
> Run **Qwen3-0.6B** shrunk from **1.2 GB FP16 → 309 MB (3.9× smaller)** at **~100 tok/s** with Thinking Mode (`/think` ↔ `/no_think`), live telemetry HUD (`0` heap allocs), WebGPU ↔ WASM switching, and offline Cache API support at **[https://yieldspace.github.io/kiri-runtime/#demo](https://yieldspace.github.io/kiri-runtime/#demo)**.

<!-- Tip: Replace this comment with a 10–15s GIF or screenshot of the browser WebGPU playground HUD (309 MB · ~100 tok/s · 0 allocs). -->

---

## Verified Results

All numbers below are measured end-to-end with KIRI-compiled bundles on [`kiri-runtime`](https://github.com/yieldspace/kiri-runtime) (zero PyTorch at inference time):

| Model / Task | Compression & Optimization | Speed / Quality | Static Arena | `run()` Heap Allocs |
|---|---|---|---:|---:|
| **Qwen3-0.6B** (LLM · 151,936 vocab · [HF Bundle](https://huggingface.co/yieldspace/qwen3-0.6b-kiri)) | **1.2 GB FP16 → 309 MB** (`3.9×` smaller) | **2,556 tok/s** (RTX 5090 CUDA Graph, `0.374 ms/step`) · **~100 tok/s** (Chrome WebGPU on M4) | `28.0 MB` | **`0`** |
| **Qwen3-0.6B** (Sub-1bit / 1.0 bpw Loop Folding) | Inter-layer loop folding + frozen-code polish (`47.15 MB` linear weights) | `1.00 bpw + polish` beats uniform `1.20 bpw` on KL (`3.369` vs `3.736`), PPL, & top-1; `0.80 bpw + polish` cuts PPL **7.2×** | — | — |
| **Haas-ja v1.5** (Streaming Speech ASR) | Hybrid WebGPU Encoder + 0-import WASM Decoder | **RTF 0.360×** (`2.78×` real-time · `415 ms/chunk` in Chrome on Apple M4) | `47.1 MB` | **`0`** |
| **Laya 421M** (Typed-Decisions) | 2D Output-Fisher (`kl_gn`) mixed-rate + Zipf embeddings | **-28.7% held-out KL** at equal bytes (`62.79 MB`); embeddings **206.3 MB FP32 → 9.19 MB** (`-33.4%` vs uniform 2-bit) | — | — |

---

## Try It in 30 Seconds

### Option 1: Zero Install (Browser)

Open the **[Live WebGPU Playground](https://yieldspace.github.io/kiri-runtime/#demo)** and click **Load Model** — no backend server, no extensions, no data leaves your device.

### Option 2: Install CLI & Python SDK (`kiri-opt`)

Pre-built platform wheels bundle the standalone **C++23 Graph IR optimizer** (`libkiri_optimizer`):

```bash
# Install library + CLI
pip install kiri-opt
# or with uv
uv add kiri-opt

# Or run the CLI without creating a project virtualenv
uv tool install kiri-opt
uvx --from kiri-opt kiri doctor
```

Optimize an existing Graph IR bundle to a target size budget:

```bash
kiri calibrate --device auto -o target.json
kiri opt bundle/kiri_graph.json -o bundle_opt \
  --precision auto --size-budget 350MB \
  --embedding-precision 2bit --scale-format compact \
  --auto-fp16 --target-file target.json
```

Run or benchmark any compiled bundle immediately via `kiri-runtime`:

```bash
kiri run llm_bundle "Which is larger: 9.11 or 9.9?" --max-tokens 64 --no-think
kiri run asr_bundle speech.wav
kiri bench bundle_opt --device auto --function main --seq-len 64
```

---

## How `kiri` and `kiri-runtime` Fit Together

```text
  PyTorch Model (LLM / ASR / TTS / Vision / Custom)
        │
        ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │  kiri  (this repo: Python SDK + C++23 Compute Core & IR Compiler)   │
  │  • Col-Trellis / E8 / W4 / W8 OBQ + 2D Fisher mixed-rate solver     │
  │  • Sub-1bit inter-layer loop folding, KV-head & MLP folding, Zipf   │
  │  • Graph IR passes (fusion, shared FWHT, weight dedup, arena plan)  │
  └─────────────────────────────────────────────────────────────────────┘
        │  emits portable bundle: kiri_graph.json + model.safetensors
        ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │  kiri-runtime  (github.com/yieldspace/kiri-runtime)                 │
  │  • C++20 static-arena core (0 heap allocs in run(), zero PyTorch)   │
  │  • CUDA · Apple Metal · CPU (NEON/AVX2) · Rust · NumPy-only Python  │
  │  • Browser Core WebGPU (no extensions) + 0-import WASM32+SIMD128    │
  └─────────────────────────────────────────────────────────────────────┘
```

- Want to **compress, prune, fold, and compile** your own PyTorch model? **Start here (`kiri`).**
- Want to **deploy or embed** an already-exported bundle with zero PyTorch dependency? **Go to [`kiri-runtime`](https://github.com/yieldspace/kiri-runtime).**

---

## How KIRI Compares

| Capability | **KIRI + `kiri-runtime`** | `llama.cpp` (GGUF) | ONNX Runtime | WebLLM / MLC |
|---|---|---|---|---|
| **Beyond weight-only quantization** | Col-Trellis (1–3bit), sub-1bit loop folding, Zipf embeddings, KV/MLP folding, cross-residual sharing | Weight quantization (GGUF `Q*` / `IQ*`) | Mostly INT8 / INT4 / FP16 | Weight quantization (INT4 / INT3) |
| **Live activation memory** | Pre-planned **static activation arena** (`0` heap allocs in `run()`) | Pre-allocated graph buffers | Dynamic arena allocator | GPU buffer pool |
| **Modalities in one bundle** | **LLMs, streaming ASR, neural TTS, vision, custom PyTorch graphs** | LLMs & VLMs (primary) | General graphs | LLMs & VLMs |
| **Browser execution** | **Core WGSL WebGPU (`requiredFeatures: []`) + 0-import WASM32+SIMD128** | WASM ports (community) | WebGPU / WASM (large JS/WASM bundle) | WebGPU (extension-dependent) |
| **No distillation required** | Yes (C++23 OBQ + optional short validation-guarded polish) | Yes | Yes | Yes |

---

## Why KIRI?

Shrinking a model for edge, local, or browser deployment usually hits four hard walls:

1. **Quantization alone hits an architectural floor.** Even aggressive weight-only quantization leaves redundant layers, channels, and operators untouched. KIRI pairs sub-4bit quantization (`1bit`–`3bit` Col-Trellis / E8, `4bit`/`8bit`) with **inter-layer loop folding**, KV-head/MLP-neuron folding, residual block bypass, and Graph IR fusion.
2. **Smaller weight files do not guarantee lower live RAM/VRAM.** Dequantizing back to FP16/FP32 or allocating dynamic intermediate tensors keeps peak memory high. KIRI lowers models into a pre-planned **static activation arena** with fused on-the-fly dequantization so *actual* execution memory drops alongside disk size.
3. **Distillation requires large GPUs and long training runs.** KIRI focuses on fast, non-distillation compression you can iterate on in minutes — C++23 Hessian-guided OBQ, zero-`nvcc` NVRTC TensorCore Col-Trellis encoding, Graph IR passes, and short validation-guarded frozen-code polish.
4. **Compression pipelines are notoriously hard to tune.** KIRI exposes a single CLI (`kiri`), automatic budget solving (`--precision auto --size-budget`), live hardware calibration (`kiri calibrate`), and a bundled AI agent skill (`kiri skills`).

---

## Core Capabilities

- **Sub-4bit Vector & Group Quantization**:
  - `1bit`, `1.5bit`, `2bit`, `2.5bit`, `3bit` (**Col-Trellis** vector quantization by default for `nn.Linear`; explicit `e8-1bit`..`e8-3bit` available), `4bit`, `8bit`, `fp16`, `keep`, and `auto`.
  - Hessian-guided Reverse-Cholesky OBQ, Hadamard (FWHT) rotation, compact 8-bit scales (`--scale-format compact`, ~50% smaller scale overhead), low-rank residuals (`--low-rank-residual`), sequential asymmetric OBQ (`asymmetric_blocks`), and zero-`nvcc` NVRTC CUDA TensorCore encoding.
- **Zero-Distillation Structural & Sub-1bit Compression (C++23 `engine/`)**:
  - **Inter-Layer Loop Folding (`--fold-loops` / `Recipe.fold_loops`)**: lossless gauge alignment across isomorphic blocks/sub-blocks with packed INT4/INT8 low-rank residuals or diagonal IA3 adapters and zero base weight duplication.
  - **Zipf Frequency-Adaptive Embeddings**: splits vocabularies into hot (`4bit`/`2.5bit`) and cold tail (`1bit`/`1.5bit`) tables (`zipf_4_1`..`zipf_2.5_1.5`).
  - **Intra-Layer Folding & Sharing**: RMSNorm absorption, KV-head merging, MLP neuron folding, LM-head Gram-weighted SVD bottleneck, cross-layer KV sharing (`--share-kv-stride`), cross-residual weight sharing, and zero-extra-byte self-speculative `draft_decode` (`--generate-draft`).
- **Sensitivity-Driven Rate Allocation & Validation-Guarded Polish**:
  - **2D Output-Fisher Mixed-Rate Allocation** (`kl_gn` / `mse_gn` via Hutchinson probes) + Lagrangian budget solver in C++23.
  - **Validation-Guarded Frozen-Code Polish & PV-Tuning (`refine_trellis_codes`)**: refines scales/biases/norms (or discrete codes) with automatic rollback to the best held-out validation snapshot, plus built-in perceptual audio losses (`hf_mr_stft_loss`, `spectral_band_report`).
- **Standalone C++23 Graph IR Optimizer (`engine/`)**:
  - Zero-LibTorch C++23 compiler with DCE, CSE, constant folding, algebraic simplification, horizontal sibling-linear fusion, shared FWHT hoisting, mixed-precision lowering, automatic weight deduplication, and static arena planning.
  - See [docs/KIRI_TRELLIS_SPEC.md](docs/KIRI_TRELLIS_SPEC.md) for the Col-Trellis specification.

---

## Quick Start

### Python SDK (`kiri.Recipe`)

```python
import torch
import kiri

recipe = (
    kiri.Recipe(model, name="my-model")
    .quantize(
        default="2.5bit",
        rules={
            "*attn*": "4bit",
            "*blocks.0.*": "4bit",
            "*embed*": "2bit",
        },
        group_size=64,
        scale_quant="uint8_row",
        calibrate=lambda m: [m(x) for x in calib_batches],
    )
    .polish(
        loss_fn=step_loss_fn,
        val_fn=val_loss_fn,
        steps=200,
        eval_every=40,
    )
)

report = recipe.export(
    "out_bundle",
    functions=[
        kiri.GraphFn(
            name="main",
            module=model,
            inputs={"x": torch.zeros(1, 16, 64)},
            outputs=["y"],
            dynamic={"x": {1: "T"}},
            max_dims={"T": 512},
        )
    ],
    verify=True,
    runtime_device="auto",
)
```

### Unified CLI (`kiri`)

Every command supports `--json` for clean, ANSI-free machine-readable output.

```bash
# Inspect environment, recipes, passes, and targets
kiri doctor
kiri list recipes
kiri list passes --domain graph
kiri list targets

# One-shot build: export + C++23 optimize + parity check + benchmark
kiri build my_adapter.py --ckpt path/to/ckpt -o out_bundle \
  --precision 4bit --embedding-precision 2bit --scale-format compact \
  --auto-fp16 --verify --bench

# Optimize with inter-layer loop folding & size budget
kiri opt out_bundle -o out_opt \
  --precision auto --size-budget 350MB --fold-loops --target auto

# Run any bundle with auto-detected modality UI
kiri run llm_bundle --chat
kiri run asr_bundle speech.wav
kiri run tts_bundle "Hello world." --steps 16 -o out.wav
kiri run generic_bundle --function main --input x=randn -o out.npz
```

<details>
<summary>All 10 CLI commands</summary>

| Command | Purpose |
|---|---|
| `kiri build <recipe_or_file>` | `load → [optimize/polish] → [eval] → export → [C++23 opt] → [verify/bench]` |
| `kiri opt <bundle_or_graph>` | Optimize an existing Graph IR bundle directory or `kiri_graph.json` |
| `kiri run <bundle> [input]` | Run a bundle via `kiri-runtime` (`llm` / `asr` / `tts` / `tensor`) |
| `kiri bench <target>` | Auto-detect and benchmark a Graph IR bundle or `.onnx` model |
| `kiri export <recipe_or_file>` | Export a model recipe/adapter to `onnx` or `coreml` |
| `kiri info <bundle>` | Inspect a Graph IR bundle (task, functions, ops, arena, size) |
| `kiri list <what> [recipe]` | List `recipes`, `profiles`, `passes`, or `targets` |
| `kiri calibrate` | Measure live hardware TTI parameters and emit TargetSpec JSON |
| `kiri doctor` | Verify Python, PyTorch, `kiri-runtime`, and C++23 optimizer setup |
| `kiri skills [install]` | Print or install the bundled `kiri-optimize` agent skill |

</details>

---

## Built-in Agent Skill

A standalone, redistributable agent skill is bundled under [`skills/kiri-optimize/`](skills/kiri-optimize/SKILL.md) (and shipped inside PyPI wheels) so coding agents can design, run, and verify KIRI compression pipelines automatically:

```bash
# Inspect skill docs
kiri skills
kiri skills --all --raw

# Install directly into your agent's skills directory
kiri skills install --agent antigravity
kiri skills install --agent claude --global
```

---

## Current Limitations & Non-Goals

- **Not a drop-in GGUF runner**: KIRI compiles models into its own portable `kiri_graph.json` + `model.safetensors` bundle format rather than executing existing `.gguf` checkpoints.
- **Focused on edge, local, and browser execution**: Designed for low-memory, zero-allocation single-stream inference rather than multi-tenant cloud continuous batching (use vLLM / SGLang for high-throughput datacenter serving).
- **Calibration matters at extreme low bitrates**: Sub-2bit and loop-folded models benefit from a small representative calibration set (and optionally a short frozen-code polish pass) to preserve held-out quality.
- **Explicit graph export**: Exporting custom PyTorch architectures requires tracing entrypoints via `kiri.GraphFn` or a lightweight `kiri.ModelAdapter` (see [`examples/qwen3/`](examples/qwen3/) and [`examples/laya/`](examples/laya/)).

---

## Building from Source & Development

```bash
# Python development environment + tests
uv sync --group dev
uv run kiri doctor
uv run pytest -q
```

### C++23 Optimizer (`engine/`)

```bash
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j
ctest --test-dir engine/build --output-on-failure
```

If a sibling `../kiri-runtime` checkout is not present, CMake automatically fetches `kiri-runtime` headers via `FetchContent`. For offline builds, pass `-DKIRI_RUNTIME_DIR=/path/to/kiri-runtime` (or set `KIRI_RUNTIME_DIR`).

<details>
<summary>Repository layout</summary>

```text
kiri/
├── kiri/           # Python SDK (`kit.py`, `runner.py`, `cli.py`, `optimizer/`, `runtime/`, `kernels/`)
├── engine/         # Standalone C++23 compute core, Graph IR optimizer library & `kiri-opt` CLI
├── skills/         # Distributable `kiri-optimize` agent skill (`SKILL.md` + `references/`)
├── examples/       # Self-contained reference examples (`qwen3/`, `laya/`)
├── benchmarks/     # Kernel & model benchmarks
├── docs/           # Technical specifications (e.g. `KIRI_TRELLIS_SPEC.md`)
└── tests/          # Unit & integration test suite
```

External model adapters can be packaged separately and auto-discovered by `kiri build` and `kiri list recipes` via the `kiri.adapters` Python entry-point group, or passed directly as a standalone `.py` adapter file.

</details>

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

<sub>*KIRI stands for **K**eep **I**nvariant **R**otated **I**ntervention.*</sub>
