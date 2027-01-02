# Changelog

All notable changes to **KIRI** will be documented in this file.

## [0.11.0] - 2027-01-02

### Added

- **C++23 Zero-Distillation Intra-Layer Structural Folding (`engine/src/kiri_intra_fold.cpp`, `kiri/intra_fold.py`, `Recipe`)**:
  - Added `Recipe.absorb_rms_norms()`, `Recipe.fold_kv_heads(...)` (GQA KV-head clustering + Orthogonal Procrustes alignment + anchored ridge `o_proj` refit), `Recipe.fold_mlp_neurons(...)`, `Recipe.factorize_mlp_inputs(...)`, `Recipe.factorize_lm_head(...)`, and `Recipe.smooth_mlp_gauge(...)` implemented directly in C++23 (`libkiri_optimizer`).
- **Self-Speculative Draft Generation (`kiri/speculative.py`, `--generate-draft`, `--share-kv-stride`, `--bypass-scope`)**:
  - Zero-extra-byte `draft_decode` + batched `verify_step` Graph IR generation for lossless self-speculative decoding across CPU, Metal, CUDA, WASM, and WebGPU (`kiri-runtime>=0.5.0`), plus CLA cross-layer KV sharing and attention sub-block bypass passes in C++23 `engine/`.
- **Upgraded Laya Typed-Decisions Recipe & Exporter (`examples/laya/recipe.py`, `examples/laya/export.py`)**:
  - Expanded strictly-disjoint calibration to 60 diverse typed-decision cases, added 2D Output Fisher (`kl_gn`) mixed-rate Col-Trellis (`ih4`, `uint8_row`) + Sequential Asymmetric OBQ + 3-bit E8 embedding + Hidden-KD Frozen-Code Polish (`hero` profile: **804 MB FP16 → 146.7 MB, 5.5× smaller**, `23/23` `act_score` agreement, `mean_kl = 0.0135`), and switched export defaults to `preferred_backend="auto"` with canonical Graph IR v2.
- **4K Context Defaults for Qwen3 (`examples/qwen3/export.py`)**:
  - Upgraded Qwen3 export defaults to `max_seq_len=4096`, `prefill_chunk_size=64`, and `pipeline.max_tokens=3072`.

## [0.10.0] - 2027-01-02

### Breaking Changes

- **Intuitive `kiri opt` / `kiri-opt` CLI Flag Names**: Replaced cryptic acronyms and ambiguous numeric flags 1-to-1 across Python CLI (`kiri/cli.py`, `kiri/kit.py`), C++23 CLI (`engine/src/kiri_opt_main.cpp`), and skill docs (e.g. `--no-error-compensation`, `--no-rotation`, `--no-shared-rotation`, `--scale-format compact|fp16`, `--effort`, `--min-layer-size`, `--embedding-precision`, `--auto-fp16`, `--low-rank-residual`, `--calibration-data`, `--merge-parallel-linears`, `--keep-mlp-width`, `--conv1x1-to-linear`, `--keep-conv-channels`, `--drop-redundant-blocks`, `--keep-block-ratio`, `--no-constant-folding`), and added first-class loop-folding flags (`--fold-loops`, `--loop-min-similarity`, `--loop-cluster-size`, `--loop-max-distance`).
- **Retired Legacy Checkpoint & Redundant Python Optimizer Layers**: Removed `kiri/checkpoint.py`, `kiri/codec.py`, and superseded Python optimizer pipeline modules in favor of the unified C++23 `libkiri_optimizer` engine (`engine/`) and canonical Graph IR bundles (`kiri_graph.json` + `model.safetensors`).

### Added

- **Inter-Layer Loop Folding (`kiri/loop_fold.py`, `Recipe.fold_loops`, C++23 `engine/src/kiri_loop_align.cpp` & `graph-loop-fold`)**:
  - Automatic detection of isomorphic full blocks and sub-blocks (e.g. `.mlp` across alternating global/local attention stacks), K-layer cluster anchors (`max_cluster_size=3,4`), and similarity-ranked non-adjacent anchors (`allow_non_adjacent=True`).
  - Exact lossless gauge alignment for GeGLU/SwiGLU/plain-FFN (with Hessian-weighted activation-space matching `data_driven_align=True`) and MHA/GQA attention (2-level KV-group/Q-head permutation + per-KV-group `V/Wo` Orthogonal Procrustes with QK-Norm and V-bias support).
  - Sub-1-bit compression modes: packed INT4 & INT8 low-rank residuals (`QuantizedLowRankLinear`, `loop_lrq4_r16/32/64`, `sub_loop_lrq4_r*`), double-sided diagonal IA3 adapters (`DiagonalAdaptedLoopLinear`, `loop_ia3`, `sub_loop_ia3`), causal 2-anchor multi-base linear combinations (`multi_base=True`), Hessian-weighted Joint-Centroid bases + Joint-OBQ (`joint_centroid=True`), Empirical-Bayes per-channel `vector_beta` gates, and quantized-base RD evaluation (`quantized_base_rd=True`).
  - First-class Graph IR export via `kiri-runtime>=0.4.0` (`w4_linear`/`w8_linear`/`trellis_linear`/`mul`/`add`, zero base weight duplication).
  - On RTX 5090, Qwen3-0.6B at `1.00 bpw+polish` (`47.15 MB`) beats uniform `1.20 bpw` on every metric (`KL=3.369`, `PPL=840.1`, `top1=19.37%` vs `KL=3.736`, `PPL=1097.8`, `top1=19.01%`), and `0.80 bpw+polish` improves PPL 7.2× (`9978.4 → 1392.4`). On Laya 421M, `1.20 bpw` reaches `82.61%` agreement (`19/23` vs `16/23` baseline) and `0.80 bpw` (`-34%` size) still reaches `73.91%` (`17/23`).
- **Composite Hidden-MSE + Logit-KL Polish (`kiri/polish.py`, `kiri/kit.py`)**: Added `capture_block_hiddens` and `composite_kd_loss`, plus `lrq_lr_mult=0.25`, `DiagonalAdaptedLoopLinear`, and `extra_alphas` support in `polish_model`.
- **Zero-`nvcc` NVRTC TensorCore Col-Trellis CUDA Encoder (`kiri/kernels/cuda_trellis_nvrtc.py`)**: Bank-conflict-free transposed-LUT SMEM Viterbi + Blocked Group-64 cuBLAS TensorCore OBQ, accelerating full Qwen3-0.6B quantization by ~4.8× on RTX 5090 (`169.9s → 35.3s`), alongside NEON/AVX2 CPU Viterbi & C++23 BLAS-3 alignment speedups.
- **Repository Policy (`AGENTS.md`)**: Documented the Thin Python + Thick C++23 Compute Core boundary, intuitive CLI flag naming policy, and no-versioned-systems policy.

## [0.9.0] - 2027-01-01

### Breaking Changes

- **Canonical Quantization Mode Names**: Unified `1bit`, `1.5bit`, `2bit`, `2.5bit`, `3bit` as the default **Col-Trellis** modes for `nn.Linear` (embeddings, `cross_residual`, and the C++23 CLI remain E8), added explicit `e8-1bit`..`e8-3bit` for `nn.Linear`, and removed all legacy aliases (`trellis_1p0`..`trellis_3p0`, `trellis-1.5bit`, `t1.5bit`, `e8_1p5`, `w4`, `w8`, etc., which now raise `ValueError`).

### Added

- **2D Sensitivity-Driven Mixed-Rate Allocation (`kiri/rate_alloc.py`)**:
  - Added `linear_mode_bytes`, `collect_output_fisher` (`kl_gn` / `mse_gn` / `loss` via Hutchinson Rademacher probes), `allocate_trellis_rates` (`analytical` / `empirical` Lagrangian + swap repair), and `TrellisAllocationReport`, wired into `Recipe.quantize`.
  - On 421M `laya-typed-decisions` at identical byte budget (`62.79 MB` bulk), `kl_gn` Fisher mixed-rate allocation cuts held-out KL by **`-28.7%`** (`0.03657 → 0.02608`) and Brier by **`-30.3%`** (`0.02023 → 0.01410`).
- **Trellis Low-Rank Residual (`kiri/lrq.py`, `kiri/kit.py`)**: Added `TrellisVQSpec` support in `LRQLinear` and wired `lrq_rank` / `lrq_bits` into `quantize_model`, `quantize_blocks_asymmetric`, and `Recipe.quantize`.
- **C++23 `engine/` `SharedFwhtPass` for `trellis_linear`**: Hoists `shared_fwht` across sibling `e8_linear` and `trellis_linear` ops (skipping CSR sparse-outlier ops) and registers `trellis_linear` in `kiri_op_registry.hpp`.
- **Skill & Tests/Benchmarks**: Updated `skills/kiri-optimize/` (`SKILL.md`, `flags_and_levers.md`, `verification_and_runtime.md`) and added `tests/test_trellis_allocator.py`, `benchmarks/bench_trellis_mixed_rate.py`, and `benchmarks/bench_trellis_lrq.py`.

## [0.8.0] - 2027-01-01

### Added

- **KIRI-Trellis v1 (`Col-Trellis`) Vector Quantization** (`kiri/trellis_vq.py`, `kiri/kernels/cpu/kiri_cpu_trellis_kernels.cpp`, `docs/KIRI_TRELLIS_V1_SPEC.md`):
  - Output-axis tiled Bitshift-Trellis (`tile_n=256`, `V=2`, `L=12`, `ih4` / `gauss_inv`) with exact 1-column Reverse-Cholesky OBQ, zero-`g_idx` `act_order`, Hessian scale refit, and opt-in CSR sparse outlier lane.
  - Drop-in `TrellisVQLinear`, `TrellisVQSpec`, `make_trellis_spec`, `encode_trellis_vq_obq`, and `compute_asymmetric_target`.
- **Generic Sequential Asymmetric OBQ (`quantize_blocks_asymmetric`)**: Lockstep `(X_teacher, X_student)` error-absorbing quantization for arbitrary block stacks (supporting `intra_block=True` and per-layer `(args, kwargs)` templates via `Recipe.quantize(..., asymmetric_blocks=...)`).
- **Zipf Frequency-Adaptive Embeddings (`ZipfMixedEmbedding`, `collect_token_counts`)**: Splits vocabulary into hot (`4bit`/`2.5bit`) and cold tail (`1bit`/`1.5bit`) embeddings (`"zipf_4_1"`, `"zipf_4_1.5"`, `"zipf_2.5_1"`, `"zipf_2.5_1.5"`), reducing Laya 421M embeddings from `206.31 MB` FP32 (`13.80 MB` uniform 2-bit) to `9.19 MB` (`zipf_4_1`, `-33.4%`).
- **Trellis Scale Polish & PV-Tuning Discrete Code Refinement (`refine_trellis_codes`, `Recipe.refine_trellis`)**: Zero-jump frozen-code group-scale polish via `polish_model` (activation-side differentiable FWHT) and alternating continuous STE → C++20 Hessian-aware Viterbi re-projection → scale polish with strict monotonic validation guards.
- **Tests & Benchmarks**: Added `tests/test_trellis_vq.py`, `tests/test_trellis_runtime_e2e.py`, `tests/test_trellis_higher_order.py`, `benchmarks/bench_trellis_vs_e8.py`, and `benchmarks/bench_trellis_stack.py`.

### Changed

- Bumped minimum runtime dependency to `kiri-runtime[torch]>=0.3.0`.

## [0.7.0] - 2027-01-01

### Added
- PyPI package **`kiri-opt`** providing both library (`import kiri`) and CLI (`kiri` / `python -m kiri`) with platform wheels bundling the C++23 `libkiri_optimizer` shared library and self-contained sdist staging `kiri-runtime` headers.
- GitHub Actions release workflow (`.github/workflows/release.yml`) with `cibuildwheel` (Linux/macOS/Windows) and PyPI Trusted Publishing.
- Unified 10-command Rich CLI (`build`, `opt`, `run`, `bench`, `export`, `info`, `list`, `calibrate`, `doctor`, `skills`) with `--json` output across every command.
- Model-aware `kiri run` powered by `kiri-runtime` supporting `llm`, `asr`, `tts`, and generic `tensor` bundles.
- Standalone Python SDK (`kiri.Recipe`, `kiri.GraphFn`, `kiri.ModelAdapter`, `kiri.apply_cross_residual`, `kiri.polish_model`, `kiri.hf_mr_stft_loss`, `kiri.compute_jacobian_metric`, `kiri.spectral_band_report`).
- Distributable `kiri-optimize` agent skill bundled under `skills/kiri-optimize/` and shipped in wheels via `kiri skills`.
- C++23 vertical Graph IR optimizer (`engine/`) with `FetchContent` standalone header support for `kiri-runtime`.
- Apache-2.0 `LICENSE`, `CONTRIBUTING.md`, `SECURITY.md`, and modernized `uv` + wheel + C++23 CI workflow.

### Fixed
- Removed local editable `kiri-runtime` path override from `pyproject.toml` so standalone clones resolve `kiri-runtime[torch]>=0.2.1` from PyPI.
- Packaged `kiri/kernels/cpu/*.cpp` alongside `cuda/*.cu` in built wheels.
- Fixed Windows DLL extension lookup in `kiri.optimizer.native_engine.find_native_optimizer_lib()`.
- Added explicit compatibility error message in `kiri.apply_cross_residual()` when running against an older `kiri-runtime` without `CrossResidualLinear` / `CrossResidualEmbedding`.
