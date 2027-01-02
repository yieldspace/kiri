# Verification, Diagnostics & Runtime Deployment

Generic checklist for auditing size, verifying numerical parity, diagnosing quality regressions, and deploying KIRI Graph IR bundles across CPU, CUDA, Metal, WASM, and Browser WebGPU.

---

## 1. Size & Weight-Deduplication Audit

Check both the in-memory PyTorch model (before export) and the serialized bundle (after export):

```python
import kiri
print(kiri.physical_size_breakdown(model))
```

```bash
kiri info bundle_out
```

Confirm:

- **Total size**: `bundle_out/model.safetensors` meets your physical budget.
- **Weight deduplication**: shared/tied weights (such as tied embeddings and output heads, or `CrossResidual` base weights) are stored **once**. Inspect safetensors tensor keys if a bundle is unexpectedly larger than `physical_size_breakdown(model)`:
  ```python
  from safetensors import safe_open
  with safe_open("bundle_out/model.safetensors", framework="pt") as f:
      keys = list(f.keys())
      scales_u8 = [k for k in keys if k.endswith(".scales") and f.get_slice(k).get_dtype() == "U8"]
      print(f"tensors={len(keys)}, uint8_row_scales={len(scales_u8)}")
  ```
- **Scale format & layer buffers**: when `scale_quant="uint8_row"` is enabled, confirm `.scales` tensors for `1bit`–`3bit` layers (`TrellisVQLinear` and `SeedVQLinear`) are stored as `U8` (paired with FP16 `.scale_row`), not expanded back to `F16`. For `TrellisVQLinear`, confirm packed codes are stored in `.codes` (and for `ZipfMixedEmbedding`, hot/cold embedding splits reflect `zipf_hot_k` and token counts).

---

## 2. Numerical Parity & Performance Verification

### Verify Pass Invariants & Timing

When running `kiri opt` or `kiri build`, use:

- `--verify-each` to validate Graph IR invariants after every compiler pass.
- `--profile-passes` to inspect per-pass latency and `ops_before -> ops_after` reductions.

### Verify Bundle Parity Against PyTorch

- Via CLI: `kiri build ... --verify --device <cpu|cuda|metal|auto>`.
- Via Python SDK: `recipe.export(..., verify=True, runtime_device="auto")` or directly:
  ```python
  report = kiri.verify_bundle_functions(
      "bundle_out",
      calls=[("main", {"x": sample_x}, {"y": ref_y})],
      device="auto",
  )
  print(report)
  ```
- Check `finite == True` and confirm `rel_l2` and `max_abs_err` are small and consistent across every target backend you plan to ship.

### Benchmark Runtime Latency

```bash
# Single-function latency benchmark
kiri bench bundle_out --device auto --function main --seq-len 64

# Autoregressive generation benchmark (for models with AR pipeline metadata)
kiri bench bundle_out --device auto --generate 64 --prompt 1,2,3,4
```

Look for `total_cpu_fallback_ops` (should be `0` or minimal on GPU/Metal targets) and `total_arena_bytes` (confirm static arena fits comfortably within target RAM/VRAM).

For `trellis_linear` (KIRI-Trellis `ih4`), native Graph IR parity (`< 1e-4f` vs CPU) and hardware acceleration are supported on:
- **CPU / Rust / WASM**: NEON (`vfmaq_f32` FP32 path) / AVX2 / WASM-SIMD128 / scalar fallback, exposed in C11 (`kiri_cpu_trellis_*`), Python (`Session`), and Rust (`trellis_dequant_rows_f32`, `trellis_linear_f32`, `fwht_trellis_linear_f32`, `KiriSession`), plus optional `KIRI_TRELLIS_INT8=1` activation quantization for single-row `ih4` projections on compatible CPUs.
- **Apple Metal**: `simdgroup_float8x8` Trellis GEMM (`M >= 16`) with bit-width specialized kernels.
- **CUDA**: coalesced packed code streams & warp-level split-K Tensor Core MMA (`BM=16, BN=16, BK=16`, zero K-loop barriers, zero shared weight memory) for `M >= 16` (`(tile_n & 15) == 0`, `(group_size & 15) == 0`, `group_size >= 16`), plus CUDA Graph capture-friendly same-dtype constants for loop-folded models.
- **Browser WebGPU**: Core WGSL `trellis_linear` compute shader (`codebook_mode='ih4'`, standard/FWHT + `uint8_row` scales, automatic weight/buffer splitting at device binding limits; graphs with `gauss_inv`, `col_perm`, or unsupported embedded LRQ fall back cleanly to WASM).
- **Compressed Zipf Embeddings (`zipf_embedding`)**: `ZipfMixedEmbedding` exports natively as two compressed `zipf_embedding` ops sharing `row_map` (hot/cold partitions fused at runtime) and is supported by `kiri opt` (`OpRegistry` + `graph-mixed-precision`).
- **C++23 `SharedFwhtPass` & `GraphQuantizePass`**: `graph-quantize<mode=trellis_1p0..trellis_3p0>` encodes Col-Trellis natively in `libkiri_optimizer`, and `SharedFwhtPass` hoists `shared_fwht` (kept in FP32 for `trellis_linear` to prevent butterfly overflow) across sibling `e8_linear` and `trellis_linear` ops sharing the same input tensor (automatically skips ops with CSR sparse outliers `sp_row_ptr` / `sp_vals`).
- **Lossless Self-Speculative Decoding across ALL 5 Backends (CPU, Metal, CUDA, WASM, WebGPU)**:
  - `kiri opt --generate-draft` emits BOTH a batched `verify_step` (`+0 B` weights, full `[1, S, V]` logits, `S <= --verify-max-tokens`) and an optional `draft_decode_step` (`--draft-keep-ratio`, `--draft-bypass-scope`, `--draft-early-exit`, `--draft-keep-layers`, `--draft-kv-stride`, `--draft-lm-head-vocab`).
  - **Unified API & Identical Algorithm**:
    - Python (`CPU` / `Metal` / `CUDA`): `Session.kv_truncate(new_len)` & `Session.generate_speculative(...)` backed by C++20 `kiri_session_kv_truncate` & `kiri_session_generate_speculative`.
    - Browser / JS (`WASM32+SIMD128` & `WebGPU` + Paged KV): `KiriWebSession` / `KiriBundleSession` `.kvTruncate(newLen)` & `.generateSpeculative(...)` (WASM delegates directly to native C++20 `kiri_session_generate_speculative` inside zero-import `kiri_runtime.wasm`; WebGPU executes the identical batched-verify + O(layers) KV rollback + adaptive EMA/cooldown + shortlist remap loop asynchronously on GPU).
  - **Hardware-Accelerated Batched Verify (`M = 2..8`)**:
    - **Apple Metal**: `kiri_w4_gemm_m8` (`BM=8, BN=16, BK=128` `simdgroup_float8x8` AMX, coalesced 64B loads; `M=5` in `~11.6–14.2 ms` on M4).
    - **NVIDIA CUDA**: `kiri_cuda_w4_vector_gemv_mn` (coalesced `uint4` packed weight reuse across `M <= 8`; `M=5` in `1.99 ms` / `M=8` in `2.74 ms` = `0.34 ms/tok` on RTX 5090).
    - **ARM64 CPU**: NEON `unpack_w4_tile` + `4×4`/`2×4`/`1×4` micro-kernels with zero-copy inline scale loading (`M=4` runs at lower ms/token than `M=1`).
    - **WASM & WebGPU**: native WASM32+SIMD128 `kiri_session_generate_speculative` + WebGPU batched `verify_step` (`M=8` in `17.4 ms` = `2.18 ms/tok`, up to `83.1 tok/s` / `1.49×` on Apple M4 Chrome WebGPU).
  - On small dense models (e.g. `Qwen3-0.6B`), zero-training layer skipping yields low neural draft acceptance ($\alpha < 0.25$), so pure Prompt/N-gram Lookup (`use_draft=False`, `+0 B`) or a trained/smaller-family draft model delivers the strongest lossless wall-clock speedups (`1.1×–1.6×` with `exact=True`). On larger models (7B–70B) or with calibrated/trained draft heads, hybrid N-gram + neural draft maximizes throughput across all domains.

---

## 3. Diagnostic Matrix

| Symptom | Likely Cause | Action / Lever |
|---|---|---|
| Sudden global accuracy collapse, `NaN`, or `inf` | Unprotected FP16 overflow, bad calibration stats, or broken custom graph op | Disable `--auto-fp16` to isolate; inspect input/output ranges; check `--calibration-data` covers representative inputs; rerun with `--verify-each` |
| `ValueError: Unsupported quantization mode ...` | Passing a removed alias (`trellis_1p5`, `trellis-1.5bit`, `t1.5bit`, `e8_1p5`, `w4`, `w8`, etc.) | Switch to canonical names: `1bit`, `1.5bit`, `2bit`, `2.5bit`, `3bit` (Col-Trellis for `nn.Linear`, E8 for embeddings), `e8-1bit`..`e8-3bit` (explicit E8), `4bit`, `8bit`, `fp16`, `keep`, or `zipf_*` |
| Poor mean KL/agreement at `1bit`–`1.5bit` (even with `lrq_rank`) | Uniform rate allocation wasting bits on insensitive layers, forward-only Hessian bias, or uniform `lrq_rank` overfitting small calibration data | Run `Recipe.quantize(budget_like_mode=..., fisher_fn=..., fisher_mode="kl_gn")` (pure Col-Trellis ladder `1bit`..`2.5bit`) and `asymmetric_blocks=...` before applying `lrq_rank`; keep `lrq_rank` selective for high-outlier layers |
| Moderate accuracy loss across all outputs | Default bit budget too tight for error-amplifying layers | Raise precision on sensitive layers via `--layer-rules` (e.g. `4bit`/`8bit`); lower `--group-size` from `128` to `64`; add `--low-rank-residual` on `1bit`–`3bit` layers |
| Errors concentrated in one stage of a multi-stage model | Upstream quantization shift or one starved stage | Quantize upstream → downstream using actual quantized upstream activations; protect boundary/output layers with `--protect` or `4bit`/`fp16` |
| `polish_model` prints no `*` improvements (rolls back to `val_init`) | `lr` / `scale_lr_mult` too large for tightly spaced scales, noisy mini-batch loss, or validation mismatch | Lower `lr` (e.g. `5e-5`–`1e-4`), reduce `scale_lr_mult` (`1.5`–`2.5`), use `lrq_lr_mult=0.25` for INT4/INT8 LRQ, add hidden-state KD (`composite_kd_loss`), increase `grad_accum` (`8`+), and verify `val_fn` is deterministic and disjoint from calibration |
| Proxy MSE looks fine, but perceived quality drops (e.g. dull/muffled audio) | Uniform MSE under-weights high-frequency or perceptually sensitive directions | Inspect band energy with `kiri.spectral_band_report(ref_wav, pred_wav, sr=...)`; switch polish objective to `kiri.hf_mr_stft_loss` and/or `kiri.compute_jacobian_metric` |
| Bundle much larger than expected | Duplicate shared weights, `fp16` scales instead of `compact`, or large unquantized embeddings/heads | Check `physical_size_breakdown(model)` and safetensors keys; set `--scale-format compact`; set `--embedding-precision`; lower `--min-layer-size` if many medium-small layers were skipped |
| High latency despite small weight file | Decode overhead on compute-bound batches, unfused siblings, or excessive CPU fallbacks | Pass `--batch-size` matching real usage; enable `--merge-parallel-linears` / `--conv1x1-to-linear`; promote hot compute-bound layers to `4bit`/`8bit`/`fp16`; check `total_cpu_fallback_ops` |
| High peak memory (`total_arena_bytes`) | Overly generous `max_dims` on dynamic axes | Tighten `max_dims` in `kiri.GraphFn` to actual deployment limits and use `-O Os` / `-O Oz` |

---

## 4. Export Format, Tracing & Target Backend Checklist

### Canonical Export Directory Layout & Formats

Choose the export artifact format based on the target consumer:

| Artifact Format | Files Emitted | Produced By | Target Consumer |
|---|---|---|---|
| **KIRI Graph IR Bundle** *(canonical default)* | `kiri_graph.json` (`functions` + `pipeline` + `metadata`) + `model.safetensors` (+ optional `extra_files`) | `Recipe.export(...)`, `kiri build`, `kiri_runtime.export_kiri_bundle(...)`, `kiri opt` | Zero-PyTorch `kiri-runtime` (`Session` on CPU / CUDA / Metal / WASM / WebGPU) and `kiri opt` / `kiri run` / `kiri bench` |
| **External Runtime** | `*.onnx` / `*.mlpackage` | `kiri export <recipe_or_file> --format onnx\|coreml` | ONNX Runtime or Apple CoreML (outside `kiri-runtime`) |

#### Standard KIRI Graph IR Bundle Directory

```text
bundle_out/
├── kiri_graph.json      # KIRI Graph IR schema (exact filename required)
├── model.safetensors    # Single deduplicated weight archive (exact filename required)
├── tokenizer.json       # Optional runtime assets passed via extra_files={...}
└── config.json          # Optional model/task config if needed by host app
```

What belongs where inside a KIRI Graph IR bundle:

- **`kiri_graph.json`**:
  - Top-level keys: `format` (`"kiri_graph_ir"`), `version` (`2`), `name`, `default_function`, `functions`, `pipeline`, `metadata`.
  - Each entry in `functions` stores its own static-arena plan, `inputs`/`outputs`, `dynamic_axes`/`max_dims`, `preferred_backend` (`"auto" | "webgpu" | "cpu"`), and `ops` whose `weights` slots reference keys in `model.safetensors`.
  - Put declarative execution wiring (`{"type": "single" | "autoregressive" | "tdt_greedy" | "rnnt_greedy" | "streaming_cached", ...}`) in `pipeline`, and small model/task parameters (e.g. `sample_rate`, `eos_token_id`, `class_labels`, `adapter`) in `metadata`.
- **`model.safetensors`**:
  - Single file memory-mapped zero-copy **once** across all functions in the bundle.
  - Shared/tied tensors (tied `embed`/`lm_head`, `CrossResidual` bases, `SharedLoopBlock` / `SharedLoopSubBlock` / `QuantizedLowRankLinear` bases, shared FWHT signs) are deduplicated by storage pointer during export and stored **once**; unreferenced weights from folding passes are pruned automatically.
  - Keep quantized buffers in their compact native dtypes (`U8`/`I8` codes, `U8` `.scales` + `F16` `.scale_row` under `scale_quant="uint8_row"`).
- **`extra_files`**:
  - Pass companion non-weight files (e.g. `tokenizer.json`, `vocab.json`, `labels.json`) via `extra_files={"tokenizer.json": ...}` in `Recipe.export(...)` / `export_kiri_bundle(...)` so the bundle directory is completely self-contained.
- **Do not rename** `kiri_graph.json` or `model.safetensors` — `Session`, `kiri opt`, `kiri run`, `kiri info`, and `kiri bench` all resolve those exact filenames when given a bundle directory.

### Graph IR Tracing Rules

- Keep traced `forward()` paths free of data-dependent Python branching.
- Wrap custom 1D/2D RMSNorm modules with `kiri.TraceableRMSNorm`.
- Pick dummy trace sequence lengths using `kiri.choose_safe_trace_len(...)` so sequence dimensions never accidentally equal hidden/head dimensions during symbolic shape tracing.
- For iterative or autoregressive graphs, split into explicit `kiri.GraphFn` functions (e.g. encoder, step, decoder) and tie persistent states with `state_pairs`.
- Run `kiri.prepare_for_export(model)` (automatically called by `Recipe.export`) so models are in CPU eval mode with normalized FP16 dense weights and deduplicated tied buffers.

### Browser WebGPU Deployment Checklist

- **Tensor rank ≤ 4D**: fold any 5D intermediate tensors to 4D before exporting/dispatching ops that lack 5D WGSL kernels.
- **Buffer size limits**: ensure the runtime requests raised `maxBufferSize` and `maxStorageBufferBindingSize` when weight tensors exceed default WebGPU limits (128 MB / 256 MB).
- **Scale & op support**: confirm the deployed web runtime build matches your exported quantization ops (e.g. `uint8_row` scales, quantized embeddings, custom activation/padding ops) and resolves WGSL assets relative to `import.meta.url`.
- **Large outputs & memory**: chunk long decoding passes instead of materializing giant single-shot activation buffers.
- **Caching**: bump Cache Storage / IndexedDB version keys whenever replacing a bundle under the same URL so browsers do not mix old graphs with new weights.
- **End-to-end smoke test**: verify initialization (zero console/WebGPU validation errors), run a real inference end-to-end, and confirm finite non-degenerate output values.
