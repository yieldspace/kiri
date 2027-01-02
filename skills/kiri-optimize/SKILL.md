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
| `kiri bench <target>` | Auto-detect and benchmark a Graph IR bundle or `.onnx` model |
| `kiri export <recipe_or_file>` | Export a model recipe/adapter to `onnx` or `coreml` |
| `kiri info <bundle>` | Inspect a Graph IR bundle (`kiri_graph.json` + `model.safetensors`) |
| `kiri list <what> [recipe]` | List `recipes`, `profiles`, `passes`, or `targets` |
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
4. **Calibrate & refine**: Supply representative calibration data (`--calibration-data` or `calibrate=`) for Hessian-guided OBQ and safe folding/pruning. If accuracy drops below target, add `--low-rank-residual`, raise precision on sensitive layers, or run monotonic validation-guarded `polish`.
5. **Export, verify & benchmark**: Check physical size, numerical parity against PyTorch on the target runtime backend, held-out task quality, and backend-specific constraints using [verification_and_runtime.md](./references/verification_and_runtime.md).

### Goal-to-Lever Quick Map

| Goal | Primary CLI Flags | Primary `kiri.Recipe` / SDK Levers |
|---|---|---|
| Shrink model size | `--precision`, `--embedding-precision`, `--hot-vocab-ratio`, `--size-budget`, `--scale-format compact`, `--fold-loops`, `--low-rank-weight-budget`, `--share-linear-basis`, `--dedup-scaled-weights`, `--entropy-weight` | `default="1bit".."3bit"` (Col-Trellis for `nn.Linear`, E8 for embeddings), `zipf_4_1`..`zipf_2.5_1.5`, `budget_like_mode` / `budget_bpw` / `budget_bytes`, `scale_quant="uint8_row"`, `ecvq_lambda=...`, `.cross_residual(...)`, `.fold_loops(...)` (inter-layer full-block & `.mlp` sub-block loop sharing), `.fold_kv_heads(...)` / `.fold_mlp_neurons(...)` / `.factorize_mlp_inputs(...)` (C++23 zero-distillation intra-layer folding) |
| Reduce latency / compute | `--goal speed`, `--merge-parallel-linears`, `--conv1x1-to-linear`, `--keep-mlp-width`, `--keep-conv-channels`, `--drop-redundant-blocks`, `--keep-block-ratio`, `--bypass-scope`, `--share-kv-stride`, `--lm-head-rank`, `--specialize-decode`, `--generate-draft`, `--auto-fp16`, `--batch-size` | Col-Trellis (`1bit`–`3bit`) uses hardware GEMM on CUDA/Metal for `M >= 16`; prefer `e8-1bit`..`e8-3bit` when `M=1` GEMV latency dominates; `-O3` automatically runs `egraph-opt` (transpose sinking, constant folding, cast absorption), `demanded-elements`, `fuse-elementwise` (RPN chain fusion on CPU/WASM/Metal/CUDA), and `schedule-locality`; `fuse-norm-linear` + quantized `horizontal-linear-fuse` (`w4`/`w8`/`e8`/`trellis`) cut QKV/Gate+Up launches with zero accuracy loss; `.absorb_rms_norms()`, `.fold_kv_heads(...)`, `.fold_mlp_neurons(...)`, `.factorize_lm_head(...)`; `--specialize-decode` emits a dedicated `T=1` decode graph with minimal arena; `--bypass-scope attn` skips Attention sub-blocks; `--share-kv-stride 2` enables CLA cross-layer KV sharing; `--generate-draft` adds a zero-extra-byte self-speculative `draft_decode` function |
| Preserve accuracy at low bits | `--calibration-data`, `--layer-rules`, `--protect`, `--group-size 64`, `--low-rank-residual`, `--effort max` | `budget_like_mode=...` + `fisher_fn=...` (`kl_gn` 2D sensitivity-driven mixed-rate allocation), `.fold_loops(..., full_rank_only=True, allow_subblock_loops=True)` (reclaims late-layer budget via lossless-aligned loops to upgrade high-Fisher early layers), `asymmetric_blocks=...` (lockstep teacher/student OBQ), `refine_trellis_codes(...)`, selective `lrq_rank`, `calibrate=...`, `.polish(...)` |
| Minimize peak runtime memory | `--scale-format compact`, `-O Os` / `-O Oz`, tight `max_dims`, `--target` | Deduplicated shared weights, `kiri.physical_size_breakdown(...)` |

## 3. Minimal Generic Examples

### Optimize an existing bundle (`kiri opt`)

```bash
kiri opt bundle/kiri_graph.json -o bundle_opt \
  --precision auto --size-budget 0.25 \
  --embedding-precision 2bit --scale-format compact \
  --auto-fp16 --calibration-data calib.safetensors \
  --target auto --goal balanced --profile-passes
```

### One-shot build via custom adapter (`kiri build`)

Wrap any PyTorch model in a standalone `.py` file implementing `kiri.ModelAdapter` (`load()` and `functions()` returning `kiri.GraphFn` entries, plus optional `optimize()` / `evaluate()` hooks), then run:

```bash
# Zero-SGD C++23 optimization + parity check + benchmark
kiri build my_adapter.py --ckpt path/to/checkpoint -o bundle_out \
  --precision 4bit --embedding-precision 2bit \
  --layer-rules '*proj*:4bit|*blocks.0.*:4bit|*mlp*:2.5bit' \
  --scale-format compact --group-size 64 \
  --auto-fp16 --verify --bench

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
    # Optional: C++23 zero-distillation structural & lossless pre-quantization passes
    # .absorb_rms_norms()                                   # lossless RMSNorm gamma absorption into QKV / Gate+Up
    # .fold_kv_heads(calib_fn, keep_kv_heads=4, align_v_procrustes=True, refit_o_proj=True)
    # .fold_mlp_neurons(calib_fn, keep_ratio=0.75, merge_similar=True, refit_down_proj=True)
    # .factorize_mlp_inputs(calib_fn, rank_ratio=0.65)
    # .factorize_lm_head(calib_fn, rank_ratio=0.5)          # Gram-weighted SVD bottleneck for large-vocab lm_head
    # .smooth_mlp_gauge(calib_fn, alpha=0.5, group_size=64) # lossless FP32; best for unrotated W4/W8
    .quantize(
        default="1.5bit",  # Col-Trellis default for nn.Linear (e8-1.5bit for explicit E8)
        rules={
            "*blocks.0.*": "4bit",
            "*embed*": "zipf_4_1",  # or "2bit" (E8 for nn.Embedding)
        },
        group_size=64,
        scale_quant="uint8_row",
        calibrate=lambda m: [m(x) for x in calib_batches],
        # Optional: 2D sensitivity-driven mixed-rate allocation (KL-GN Fisher + input Gram)
        # budget_like_mode="1.5bit",
        # rate_candidates=("1bit", "1.5bit", "2bit", "2.5bit"),
        # fisher_fn=lambda m: (m(x) for x in calib_batches),
        # fisher_mode="kl_gn",
        # Optional: sequential error-absorbing OBQ over a block stack
        # asymmetric_blocks="encoder.layers",
    )
    # Optional: share weights between two highly correlated submodules (cos >= 0.75)
    # .cross_residual(target=model.branch_b, base=model.branch_a, delta_mode="1bit",
    #                 calibrate=lambda m: [m(x) for x in branch_b_batches])
    # Optional: inter-layer full-block & sub-block (.mlp) loop folding + gauge alignment + Joint-Centroid asymmetric OBQ
    # .fold_loops(
    #     "encoder.layers",
    #     calibrate=lambda m: [m(x) for x in calib_batches],
    #     budget_bpw=1.15,              # iso-1bit quality boost or sub-1bit (<1.0 bpw) compression
    #     block_indices=list(range(2, 26)),
    #     fisher_fn=lambda m: (m(x) for x in calib_batches),
    #     full_rank_only=True,          # True: preserves asymmetric OBQ absorption; False: adds pure_lrq_r* for <1 bpw
    #     allow_subblock_loops=True,    # also fold isomorphic `.mlp` sub-blocks across alternating-attention stacks
    #     max_cluster_size=3,           # 2 = pairwise; 3..4 = K-layer clusters sharing one base (breaks <1.0 bpw)
    #     multi_base=True,              # causal 2-anchor linear combination (`alpha_0 * W_b1 + alpha_1 * W_b2 + delta`)
    #     data_driven_align=True,       # Hessian-weighted lossless gauge alignment in activation space
    #     quantized_base_rd=True,       # evaluate RD loop distortion against actual 1-bit quantized base
    #     joint_centroid=True,          # Hessian-weighted Joint-Centroid base + Joint-OBQ across exact-reuse followers
    #     vector_beta=True,             # Empirical-Bayes per-channel residual gate `beta` (~2KB/branch)
    #     allow_non_adjacent=False,     # True: also match non-adjacent isomorphic layers (e.g. global-to-global)
    # )
    .polish(
        loss_fn=step_loss_fn,
        val_fn=val_loss_fn,
        steps=200,
        lr=3e-4,
        scale_lr_mult=4.0,
        lrq_lr_mult=0.25,               # gentle LR multiplier for INT4/INT8 LRQ QAT-STE weights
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
    metadata={"task": "classification"},          # stored in kiri_graph.json["metadata"]
    extra_files={"tokenizer.json": tok_json_str}, # copied alongside graph & weights
)
```

### Canonical Export Format (What to Emit)

KIRI uses **one canonical deployment format** — a self-contained **Graph IR bundle directory** containing `kiri_graph.json` + `model.safetensors` (+ optional `extra_files`), produced by `Recipe.export(...)`, `kiri build`, or `kiri_runtime.export_kiri_bundle(...)`. Never emit raw `torch.save(...)` weights:

```text
bundle_out/
├── kiri_graph.json      # KIRI Graph IR ("format": "kiri_graph_ir", "version": 2): functions, ops,
│                        #   static arena layout, dynamic_axes/max_dims, pipeline config & metadata
├── model.safetensors    # Single deduplicated weight file (zero-copy mmap'd once by kiri-runtime;
│                        #   shared/tied/cross-residual/loop-folded bases stored exactly once)
└── tokenizer.json       # Optional extra_files (tokenizer, vocab, config, labels, etc.)
```

- **Keep exact filenames (`kiri_graph.json` + `model.safetensors`)**: `Session.load(bundle_dir)`, `kiri opt`, `kiri run`, `kiri info`, and `kiri bench` auto-discover these two exact names.
- **Why two files (`kiri_graph.json` + `model.safetensors`)**: WebGPU/WASM/HTTP clients can fetch the lightweight `kiri_graph.json` first to plan the static arena and select backends while streaming/mmap'ing `model.safetensors` zero-copy, and `kiri opt` can rewrite or inspect graphs without touching weights.
- **External runtimes (`kiri export <recipe_or_file> --format onnx|coreml`)**: Use only when integrating with ONNX Runtime or Apple CoreML instead of `kiri-runtime`.
- See [verification_and_runtime.md](./references/verification_and_runtime.md) for the full bundle schema, deduplication audit, and tracing/backend rules.

## 4. General Design Principles

- **Remove redundancy before cutting precision on critical layers.** Apply `--scale-format compact` on `1bit`–`3bit` layers, ensure shared/tied weights are deduplicated, and consider `.cross_residual(...)` when two submodules share strongly correlated weights (cosine similarity ≥ 0.75).
- **Allocate bits with 2D sensitivity (`kl_gn` Fisher + input Gram).** Boundary layers, attention/conditioning projections, and final output stages typically amplify quantization error most; keep them at higher precision (`4bit`, `8bit`, or `fp16`) and reclaim budget from bulk intermediate layers. For sub-2-bit bulk stacks, prefer `collect_output_fisher(..., mode="kl_gn")` + `allocate_trellis_rates` (or `Recipe.quantize(budget_like_mode=..., fisher_fn=...)`): pairing output Fisher with input Gram avoids forward-only Hessian scale bias and significantly improves held-out KL/Brier at the exact same byte budget. Staying on a pure Col-Trellis candidate ladder (`("1bit", "1.5bit", "2bit", "2.5bit")`) is often stronger than spending tight budget on isolated `4bit` layers.
- **Use canonical mode names (`1bit`–`3bit` = Col-Trellis for `nn.Linear`, `e8-1bit`–`e8-3bit` = explicit E8).** Embeddings and `cross_residual` use E8 for `1bit`–`3bit`, and `zipf_4_1`..`zipf_2.5_1.5` handle frequency-split embeddings. In the C++23 offline compiler (`kiri opt` / `graph-quantize`), `1bit`–`3bit` emit `e8_linear` while `trellis-1bit`..`trellis-3bit` emit native `trellis_linear` with OBQ, FWHT, compact 8-bit scales, and shared input rotation hoisting. In the Python SDK, legacy aliases (`trellis_1p0`..`trellis_3p0`, `trellis-1.5bit`, `t1.5bit`, `e8_1p5`, `w4`, `w8`) raise `ValueError`.
- **Use `lrq_rank` selectively, not uniformly on small calibration sets.** Adding a uniform low-rank residual (`lrq_rank=16`) to every `1bit` Col-Trellis layer can cut worst-case `max_kl` outlier spikes in half, but on small calibration sets it can overfit and degrade mean KL/agreement (and add eager matmul cost) compared to Fisher-guided mixed-rate allocation. Prefer mixed-rate allocation first, and reserve LRQ for targeted high-outlier layers with sufficient calibration data.
- **Use calibration whenever compressing to ≤ 4 bits.** Uncalibrated round-to-nearest treats all input channels equally; activation-calibrated OBQ (`--calibration-data` / `calibrate=`) compensates error along high-variance input directions. For deep sequential stacks at `1bit`–`1.5bit`, use `asymmetric_blocks=...` (`quantize_blocks_asymmetric`) so downstream blocks absorb upstream quantization error.
- **Break the 1-bit quantization floor with Inter-Layer Loop Folding (`Recipe.fold_loops` & `--fold-loops`).** Independent per-layer quantization hits a ~1.1–1.2 bpw floor. `Recipe.fold_loops(...)` automatically detects isomorphic full blocks *and* sub-blocks (e.g. `.mlp` across alternating global/local attention stacks) as well as K-layer clusters (`max_cluster_size=3,4`) and non-adjacent matches (`allow_non_adjacent=True`), applies **Hessian-weighted exact lossless gauge alignment** (`data_driven_align=True` for GeGLU/SwiGLU/plain-FFN neuron permutation + signed scale, and MHA **+ GQA** 2-level head permutation + per-KV-group `V/Wo` Orthogonal Procrustes with QK-Norm & V-bias support), evaluates RD curves against the actual quantized base (`quantized_base_rd=True`), and chooses globally across exact reuse (`loop_exact`/`sub_loop_exact`), double-sided diagonal adapters (`loop_ia3`/`sub_loop_ia3`, ~0.005–0.01 bpw), packed INT4 & INT8 low-rank residuals (`loop_lrq4_r*`, `loop_lrq_r*`, `sub_loop_lrq4_r*`), and causal 2-anchor multi-base linear combinations (`multi_base=True`). Joint-Centroid OBQ (`joint_centroid=True`) optimizes shared bases over exact-reuse followers, and `polish_model(..., lrq_learn_weights=True, lrq_lr_mult=0.25)` + `capture_block_hiddens` / `composite_kd_loss` refine shared-base scales, `beta`, diagonal `s_in`/`s_out`, `extra_alphas`, and INT4/INT8 QAT-STE low-rank deltas. All loop-folded modules (`SharedLoopBlock`, `SharedLoopSubBlock`, `DiagonalAdaptedLoopLinear`, `QuantizedLowRankLinear`) export natively to Graph IR (`w4_linear`/`w8_linear`/`trellis_linear`/`mul`/`add`) with zero base weight duplication and zero bespoke runtime opcodes. For zero-PyTorch Graph IR bundles, pass `--fold-loops --loop-cluster-size 3 --loop-max-distance 4` to `kiri opt`.
- **Optimize the metric that matters.** Uniform MSE can hide perceptual or slice-level regressions. When polishing, align `loss_fn` with the downstream metric (for example, weighted spectral or sensitivity-weighted losses) and always guard with a held-out `val_fn`.
- **Quantize multi-stage graphs upstream → downstream.** When a model consists of sequential stages, finalize each upstream stage before calibrating the next so downstream layers adapt to the actual quantized activation distribution.

## 5. References & Release Gates

- [cli_reference.md](./references/cli_reference.md) — Complete reference for all 10 `kiri` CLI commands and `--json` usage.
- [flags_and_levers.md](./references/flags_and_levers.md) — Complete reference for precision modes, CLI flags, structural passes, and `kiri.kit` / `kiri.Recipe` levers.
- [verification_and_runtime.md](./references/verification_and_runtime.md) — Size audits, parity verification, diagnostic matrix, tracing rules, and backend deployment checklist.

Before shipping any optimized bundle, verify all four gates:

1. **Physical size & deduplication**: `model.safetensors` meets the budget and shared/tied weights are stored only once.
2. **Numerical parity**: `Session` verification passes with finite outputs and acceptable `rel_l2` / `max_abs_err` on the target backend.
3. **Held-out task quality**: Evaluated on unseen data using the actual task metric (and slice/spectral checks where relevant).
4. **Target backend compatibility**: Verified directly on each deployment backend (CPU, CUDA, Metal, WASM, or WebGPU).
