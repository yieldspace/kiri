# Changelog

All notable changes to **KIRI** will be documented in this file.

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
