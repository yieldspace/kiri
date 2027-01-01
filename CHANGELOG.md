# Changelog

All notable changes to **KIRI** will be documented in this file.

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
