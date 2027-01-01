---
name: kiri-optimize
description: >-
  Guides designing, running, verifying, and deploying PyTorch model optimization
  pipelines with KIRI (`kiri` CLI, `kiri.Recipe` / `kiri.kit` Python SDK, and
  `kiri-runtime`) across CPU, CUDA, Metal, WASM, and WebGPU. Use when asked to
  compress, quantize, prune, speed up, lower memory usage, recover quality after
  compression, export Graph IR bundles, or deploy an optimized model with KIRI.
---

# KIRI Optimization Guide

KIRI optimizes PyTorch neural networks into compact, fused Graph IR bundles executed by `kiri-runtime` across CPU, CUDA, Apple Metal, WASM, and Browser WebGPU. Rather than prescribing fixed recipes for specific architectures, this skill maps KIRI's flags, passes, and SDK levers to the tradeoffs they control so you can design the right pipeline for any model.

## 0. Discover Available Capabilities

Run these first in any environment to see what backends, compiler passes, and hardware targets are installed (pass `--json` to any command for clean machine-readable output):

```bash
kiri doctor              # Check Python, PyTorch, kiri-runtime backends, C++23 optimizer library
kiri list passes         # List all available model/bridge/graph optimization passes
kiri list targets        # List registered hardware targets and bandwidth/launch specs
kiri info <bundle_dir>   # Inspect an existing Graph IR bundle (functions, op counts, arena, size)
```

### Unified 10-Command CLI Map

| Command | Role |
|---|---|
| `kiri build <recipe_or_file>` | `load → [optimize/polish] → [eval] → export → [C++23 opt] → [verify/bench]` |
| `kiri opt <bundle_or_graph>` | Optimize an existing Graph IR bundle directory or `kiri_graph.json` |
| `kiri run <bundle> [input]` | Run a bundle via `kiri-runtime` with model-aware interface (`llm` / `asr` / `tts` / `tensor`) |
| `kiri bench <target>` | Auto-detect and benchmark a Graph IR bundle, checkpoint, or `.onnx` model |
| `kiri export <checkpoint>` | Export a standalone checkpoint to `onnx` or `coreml` |
| `kiri info <target>` | Inspect a Graph IR bundle or standalone checkpoint |
| `kiri list <what> [recipe]` | List `recipes`, `profiles`, `passes`, `targets`, or `stages` |
| `kiri calibrate` | Measure live hardware TTI parameters and emit TargetSpec JSON |
| `kiri doctor` | Verify Python, PyTorch, `kiri-runtime`, and C++23 optimizer setup |
| `kiri skills [install]` | Print or install this bundled agent skill |

See [cli_reference.md](./references/cli_reference.md) for every subcommand option and example.

## 1. Choose an Entry Point

| Entry Point | Best When | Key Capability |
|---|---|---|
| `kiri opt <kiri_graph.json>` | You already have an exported Graph IR bundle | Runs the C++23 pass pipeline (structural rewrites, quantization, fusion, mixed precision, arena planning) |
| `kiri build <adapter.py>` | You want one-shot export + optimize + verify + bench | Loads a model via `kiri.ModelAdapter`, exports Graph IR, runs C++23 optimization, verifies parity, and benchmarks |
| `kiri.Recipe` (Python SDK) | You need fine-grained programmatic control | Per-glob mixed precision, activation-calibrated OBQ, cross-residual weight sharing, custom perceptual losses, validation-guarded polish, and multi-function export |

## 2. Pipeline Design Workflow

1. **Measure baseline**: Record physical weight size, peak memory/arena, latency, and the true held-out task metric (not just proxy MSE).
2. **Choose objective & budgets**: Decide whether the constraint is model size (`--size-budget`), latency (`--latency-budget`), or a balance (`--goal speed|size|balanced`) for a given `--target` and `--batch-size`.
3. **Select compression & structural flags**: Pick precision modes, per-layer rules, scale format, and structural rewrites using [flags_and_levers.md](./references/flags_and_levers.md).
4. **Calibrate & refine**: Supply representative calibration data (`--calib` or `calibrate=`) for Hessian-guided OBQ and safe folding/pruning. If accuracy drops below target, add `--residual-rank`, raise precision on sensitive layers, or run monotonic validation-guarded `polish`.
5. **Export, verify & benchmark**: Check physical size, numerical parity against PyTorch on the target runtime backend, held-out task quality, and backend-specific constraints using [verification_and_runtime.md](./references/verification_and_runtime.md).

### Goal-to-Lever Quick Map

| Goal | Primary CLI Flags | Primary `kiri.Recipe` / SDK Levers |
|---|---|---|
| Shrink model size | `--precision`, `--embed-precision`, `--size-budget`, `--scale-quant uint8_row`, `--entropy-weight` | `default="1bit".."4bit"`, `scale_quant="uint8_row"`, `ecvq_lambda=...`, `.cross_residual(...)` |
| Reduce latency / compute | `--goal speed`, `--fuse-siblings`, `--optimize-conv`, `--prune-width`, `--prune-conv`, `--skip-blocks`, `--fp16`, `--batch-size` | Choose decode-fast modes (`4bit`, `8bit`, `1bit`), export tight `max_dims` |
| Preserve accuracy at low bits | `--calib`, `--layer-rules`, `--protect`, `--group-size 64`, `--residual-rank`, `--quant-effort max` | `calibrate=...` (Cholesky OBQ), `rules={...}`, `.polish(...)`, custom/perceptual losses |
| Minimize peak runtime memory | `--scale-quant uint8_row`, `-O Os` / `-O Oz`, tight `max_dims`, `--target` | Deduplicated shared weights, `kiri.physical_size_breakdown(...)` |

## 3. Minimal Generic Examples

### Optimize an existing bundle (`kiri opt`)

```bash
kiri opt bundle/kiri_graph.json -o bundle_opt \
  --precision auto --size-budget 0.25 \
  --embed-precision 2bit --scale-quant uint8_row \
  --fp16 --calib calib.safetensors \
  --target auto --goal balanced --profile-passes
```

### One-shot build via custom adapter (`kiri build`)

Wrap any PyTorch model in a standalone `.py` file implementing `kiri.ModelAdapter` (`load()` and `functions()` returning `kiri.GraphFn` entries, plus optional `optimize()` / `evaluate()` hooks), then run:

```bash
# Zero-SGD C++23 optimization + parity check + benchmark
kiri build my_adapter.py --ckpt path/to/checkpoint -o bundle_out \
  --precision 4bit --embed-precision 2bit \
  --layer-rules '*proj*:4bit|*blocks.0.*:4bit|*mlp*:2.5bit' \
  --scale-quant uint8_row --group-size 64 \
  --fp16 --verify --bench

# Profile-driven PyTorch optimization + polish + eval
kiri build my_recipe.py --ckpt path/to/checkpoint -o bundle_out \
  --profile balanced --polish --eval -O none --verify
```

### Calibrate, inspect, and benchmark

```bash
kiri calibrate --device auto -o target.json
kiri info bundle_out
kiri bench bundle_out --device auto --function main --seq-len 64
```

### Programmatic pipeline (`kiri.Recipe`)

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
    # Optional: share weights between two highly correlated submodules (cos >= 0.75)
    # .cross_residual(target=model.branch_b, base=model.branch_a, delta_mode="1bit",
    #                 calibrate=lambda m: [m(x) for x in branch_b_batches])
    .polish(
        loss_fn=step_loss_fn,
        val_fn=val_loss_fn,
        steps=200,
        lr=3e-4,
        scale_lr_mult=4.0,
        grad_accum=4,
        eval_every=40,
        tag="main",
    )
)

print(recipe.summary())

report = recipe.export(
    "bundle_out",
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
    graph_opt="none",   # or "O3" to also run C++23 graph optimization passes
    verify=True,
    runtime_device="auto",
)
```

## 4. General Design Principles

- **Remove redundancy before cutting precision on critical layers.** Apply `--scale-quant uint8_row` on `1bit`–`3bit` layers, ensure shared/tied weights are deduplicated, and consider `.cross_residual(...)` when two submodules share strongly correlated weights (cosine similarity ≥ 0.75).
- **Allocate bits by error amplification and parameter share.** Boundary layers, attention/conditioning projections, and final output stages typically amplify quantization error most; keep them at higher precision (`4bit`, `8bit`, or `fp16`) and reclaim budget from large bulk intermediate layers (`2bit`–`3bit`).
- **Use calibration whenever compressing to ≤ 4 bits.** Uncalibrated round-to-nearest treats all input channels equally; activation-calibrated OBQ (`--calib` / `calibrate=`) compensates error along high-variance input directions.
- **Optimize the metric that matters.** Uniform MSE can hide perceptual or slice-level regressions. When polishing, align `loss_fn` with the downstream metric (for example, weighted spectral or sensitivity-weighted losses) and always guard with a held-out `val_fn`.
- **Quantize multi-stage graphs upstream → downstream.** When a model consists of sequential stages, finalize each upstream stage before calibrating the next so downstream layers adapt to the actual quantized activation distribution.

## 5. References & Release Gates

- [cli_reference.md](./references/cli_reference.md) — Complete reference for all 10 `kiri` CLI commands and `--json` usage.
- [flags_and_levers.md](./references/flags_and_levers.md) — Complete reference for precision modes, CLI flags, structural passes, and `kiri.kit` / `kiri.Recipe` levers.
- [verification_and_runtime.md](./references/verification_and_runtime.md) — Size audits, parity verification, diagnostic matrix, tracing rules, and backend deployment checklist.

Before shipping any optimized bundle, verify all four gates:

1. **Physical size & deduplication**: `model.safetensors` meets the budget and shared/tied weights are stored only once.
2. **Numerical parity**: `BundleSession` verification passes with finite outputs and acceptable `rel_l2` / `max_abs_err` on the target backend.
3. **Held-out task quality**: Evaluated on unseen data using the actual task metric (and slice/spectral checks where relevant).
4. **Target backend compatibility**: Verified directly on each deployment backend (CPU, CUDA, Metal, WASM, or WebGPU).
