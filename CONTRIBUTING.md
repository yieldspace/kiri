# Contributing to KIRI

Thank you for your interest in contributing to **KIRI**!

## Prerequisites

- **Python**: `>=3.10` managed with [`uv`](https://docs.astral.sh/uv/)
- **C++23 toolchain** *(optional, for `engine/`)*: CMake `>=3.18` and a C++23-capable compiler (Clang 17+, GCC 13+, or MSVC 19.38+)
- **C++17 toolchain** *(optional)*: used to JIT-compile `kiri/kernels/cpu/kiri_cpu_quant_kernels.cpp` for fast offline CPU quantization

## Local Setup

```bash
uv sync --group dev
uv run kiri doctor
```

If you are co-developing against a sibling checkout of [`kiri-runtime`](https://github.com/yieldspace/kiri-runtime):

```bash
uv pip install --no-deps --no-build-isolation -e ../kiri-runtime/bindings/python
```

## Building the C++23 Optimizer (`engine/`)

```bash
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j
```

When a sibling `../kiri-runtime` repository is absent, CMake automatically fetches only the `kiri-runtime` headers via `FetchContent`. For offline builds, pass `-DKIRI_RUNTIME_DIR=/path/to/kiri-runtime` (or set `KIRI_RUNTIME_DIR`). If `libkiri_runtime` is already built inside that directory, run the C++23 tests with:

```bash
ctest --test-dir engine/build --output-on-failure
```

## Running Tests & Packaging Checks

```bash
# Python unit & integration tests
uv run pytest -q

# Wheel packaging check (verifies platform tag, bundled C++23 lib, kernels, and skill)
uv build --wheel --sdist
```

## Pull Request Checklist

- [ ] `uv run pytest -q` passes with zero failures
- [ ] `uv run kiri doctor` and `uv run kiri skills --json` run cleanly
- [ ] If `engine/` changed, C++23 build succeeds (`cmake --build engine/build -j`)
- [ ] If `pyproject.toml` changed, `uv.lock` is regenerated with `uv lock`
- [ ] No hardcoded local paths, secrets, large model weights, or temporary artifacts are committed

## License

By contributing to KIRI, you agree that your contributions will be licensed under the [Apache License, Version 2.0](LICENSE).
