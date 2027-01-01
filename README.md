# KIRI

**KIRI** (**K**eep **I**nvariant **R**otated **I**ntervention) is a PyTorch model compression, quantization, and Graph IR optimizing compiler paired with [`kiri-runtime`](https://github.com/yieldspace/kiri-runtime) for fast, low-memory inference across **CPU (NEON/AVX2)**, **CUDA**, **Apple Metal**, **WASM**, and **Browser WebGPU**.

- **Unified 10-Command Rich CLI**: build, optimize, run (LLM / ASR / TTS / tensor), benchmark, inspect, calibrate, and export from a single `kiri` entrypoint (`--json` supported everywhere).
- **Flexible Precision Ladder**: intuitive modes from `1bit`–`3bit` E8 lattice quantization and `4bit`/`8bit` integer group quantization to `fp16` and `keep`, plus `auto` budget solving.
- **Fluent Python SDK (`kiri.Recipe`)**: combine activation-calibrated OBQ, glob precision rules, cross-residual weight sharing, custom perceptual losses, and monotonic validation-guarded polish in a few lines of Python.
- **Distributable Agent Skill**: inspect or install the built-in `kiri-optimize` skill directly via `kiri skills`.

---

## Why KIRI?

When you want to cut a model's memory footprint (RAM/VRAM), the usual options are grabbing an off-the-shelf quantized checkpoint or distilling a smaller model from scratch. In practice, both hit four hard walls:

1. **Quantization alone cannot break past the original architecture's floor.**
   Even aggressive weight-only quantization leaves redundant layers, channels, and operators intact. KIRI combines sub-4bit quantization (`1bit`–`3bit` E8, `4bit`/`8bit`) with structural width/conv pruning, residual block bypass, cross-residual weight sharing, and Graph IR optimization.
2. **Shrinking weight files does not guarantee lower live memory usage.**
   Dequantizing weights back to FP16/FP32 or allocating dynamic activation buffers keeps actual RAM/VRAM high. Paired with [`kiri-runtime`](https://github.com/yieldspace/kiri-runtime), KIRI lowers models into a pre-planned **static activation arena** (0 runtime allocations, fused on-the-fly dequantization, optional FP16 activations) to reduce *actual* execution memory, not just disk size.
3. **Distillation demands large-VRAM GPUs and long training runs.**
   KIRI focuses on fast, non-distillation compression you can iterate on quickly — Zero-SGD activation-calibrated OBQ, C++23 Graph IR passes, and short validation-guarded frozen-code polish — without expensive retraining.
4. **Building and tuning small models takes specialized expertise.**
   KIRI makes optimization accessible to anyone (and AI agents) through a single CLI (`kiri`), automatic budget solving (`--precision auto --size-budget`), live hardware calibration (`kiri calibrate`), and the built-in `kiri-optimize` skill (`kiri skills`).

KIRI is a practical optimizer and CLI for rapidly experimenting with non-distillation model compression — and shipping the result directly to `kiri-runtime`.

---

## Installation

Install from PyPI as both a Python library (`import kiri`) and CLI (`kiri` / `python -m kiri`), with the C++23 Graph IR optimizer pre-bundled in platform wheels:

```bash
# Library + CLI
pip install kiri-opt
# or with uv
uv add kiri-opt

# Standalone CLI tool (no project virtualenv needed)
uv tool install kiri-opt
# or run ephemerally
uvx --from kiri-opt kiri --help
```

`kiri-runtime` handles execution across CPU, CUDA, Apple Metal, WASM, and WebGPU.

### From Source (Development)

```bash
uv sync --group dev
uv run kiri doctor
```

### Building the C++23 Optimizer (`engine/`)

```bash
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j
```

If a sibling `../kiri-runtime` checkout is not present, CMake automatically fetches the `kiri-runtime` headers via `FetchContent`. For offline builds, pass `-DKIRI_RUNTIME_DIR=/path/to/kiri-runtime` (or set `KIRI_RUNTIME_DIR`).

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

Running `kiri` with no arguments prints styled Rich help; pass **`--json`** to any command for clean, ANSI-free JSON output.

| Command | Purpose |
|---|---|
| `kiri build <recipe_or_file>` | `load → [optimize/polish] → [eval] → export → [C++23 opt] → [verify/bench]` |
| `kiri opt <bundle_or_graph>` | Optimize an existing Graph IR bundle directory or `kiri_graph.json` |
| `kiri run <bundle> [input]` | Run a bundle via `kiri-runtime` with model-aware UI (`llm` / `asr` / `tts` / `tensor`) |
| `kiri bench <target>` | Auto-detect and benchmark a Graph IR bundle, checkpoint, or `.onnx` model |
| `kiri export <checkpoint>` | Export a standalone checkpoint to `onnx` or `coreml` |
| `kiri info <target>` | Inspect a Graph IR bundle (task, functions, ops, arena, size) or checkpoint |
| `kiri list <what> [recipe]` | List `recipes`, `profiles`, `passes`, `targets`, or `stages` |
| `kiri calibrate` | Measure live hardware TTI parameters and emit TargetSpec JSON |
| `kiri doctor` | Verify Python, PyTorch, `kiri-runtime`, and C++23 optimizer setup |
| `kiri skills [install]` | Print or install the bundled `kiri-optimize` agent skill |

```bash
# Discover capabilities & recipes
kiri doctor
kiri list recipes
kiri list passes --domain graph
kiri list targets

# Build (Zero-SGD C++23 optimization + parity check + benchmark)
kiri build my_adapter.py --ckpt path/to/ckpt -o out_bundle \
  --precision 4bit --embed-precision 2bit --scale-quant uint8_row \
  --fp16 --verify --bench

# Build with profile-driven PyTorch optimization + frozen-code polish
kiri build my_recipe.py --ckpt path/to/ckpt -o out_bundle \
  --profile balanced --polish --eval -O none --verify

# Optimize an existing Graph IR bundle to a size budget
kiri calibrate --device auto -o target.json
kiri opt out_bundle -o out_opt --precision auto --size-budget 350MB --target-file target.json

# Run any bundle with auto-detected modality interface
kiri run llm_bundle "Hello!" --max-tokens 64 --no-think
kiri run llm_bundle --chat
kiri run asr_bundle speech.wav
kiri run tts_bundle "Hello world." --steps 16 -o out.wav
kiri run generic_bundle --function main --input x=randn -o out.npz

# Inspect & benchmark
kiri info out_opt
kiri bench out_opt --device auto --function main --seq-len 64
```

---

## Core Capabilities

- **Quantization Modes**: `auto`, `keep`, `fp16`, `8bit`, `4bit`, `3bit`, `2.5bit`, `2bit`, `1.5bit`, and `1bit`, supporting Hessian-guided OBQ, sign-FWHT rotation, `uint8_row` scale compression (~50% smaller scale storage for `1bit`–`3bit` layers), low-rank residual recovery (`--residual-rank`), and entropy regularization (`--entropy-weight`).
- **C++23 Graph IR Optimizer (`engine/`)**: dead-code elimination, CSE, algebraic simplification, constant folding, width/conv pruning, residual block bypass, sibling linear fusion, shared FWHT hoisting, mixed-precision lowering, weight deduplication, and static arena planning.
- **Cross-Residual Weight Sharing**: shares base weights across highly correlated submodules (`y = base(x) * alpha + delta(x)`) and encodes only a compact low-bit delta, deduplicated automatically on export.
- **Validation-Guarded Frozen-Code Polish**: keeps discrete quantized codes frozen while refining scales, biases, norms, and small parameters with automatic rollback to the best held-out validation snapshot.
- **Perceptual & Sensitivity Losses**: built-in `kiri.hf_mr_stft_loss`, `kiri.compute_jacobian_metric`, and `kiri.spectral_band_report` for diagnosing and recovering high-frequency/perceptual quality.

---

## Agent Skill

A standalone, redistributable agent skill is bundled under [`skills/kiri-optimize/`](skills/kiri-optimize/SKILL.md) (and included in built wheels):

```bash
# Print Markdown (for pipes or AI agents)
kiri skills
kiri skills --all --raw
kiri skills --json

# Install into an agent skills directory
kiri skills install --agent antigravity
kiri skills install --agent claude --global
```

---

## Repository Layout

```text
kiri/
├── kiri/           # Python SDK (`kit.py`, `runner.py`, `cli.py`, `optimizer/`, `runtime/`, `kernels/`)
├── engine/         # C++23 Graph IR optimizer library & CLI
├── skills/         # Distributable `kiri-optimize` agent skill (`SKILL.md` + `references/`)
├── examples/       # Self-contained reference examples (`qwen3/`, `laya/`)
├── benchmarks/     # Kernel & model benchmarks
└── tests/          # Unit & integration test suite
```

Additional model-specific recipes (`chibi-asr`, `chibi-asr-v2`, `chibi-tts`, `haas`, `irodori-tts`, `whisper`) live in the companion **`kiri-recipes`** repository and auto-register with `kiri` via the `kiri.adapters` Python entry-point group (`uv pip install -e ../kiri-recipes`).

---

## Development & Testing

```bash
uv sync --group dev
uv run kiri doctor
uv run pytest -q
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
