# KIRI Repository Guidelines (`AGENTS.md`)

## Architecture Policy: Thin Python Control + Thick C++23 Compute Core

KIRI separates responsibilities strictly between **C++23 (`engine/`)** and **Python (`kiri/`)** to maximize compression speed, distribution portability (lightweight wheel / WASM / zero-PyTorch `kiri opt`), and research velocity:

| Layer | Language / Location | Owns |
|---|---|---|
| **Compute Core & IR Compiler** | **C++23** (`engine/`) | Heavy numerical encoders (**Col-Trellis / E8 / W4 / W8 OBQ** + Viterbi / scale refit), global **Rate-Distortion solver** (`kiri_solver.cpp` as single source of truth), data-free **gauge / permutation alignment**, and offline **Graph IR passes** (`kiri opt`, `GraphLoopFoldPass`, `WeightDedupPass`, arena planning, fusion). |
| **Orchestration & Gradients** | **Python** (`kiri/`) | Fluent SDK (`kiri.Recipe`), CLI (`kiri`), arbitrary PyTorch model execution (calibration hooks, Gram collection, lockstep `X_teacher` / `X_student` capture for sequential asymmetric OBQ), **Autograd-dependent routines** (`kl_gn` / `mse_gn` Output Fisher, Frozen-Code Polish, QAT-STE, PV-Tuning, custom perceptual losses), and rapid prototyping of new compression algorithms. |

### Concrete Boundary Rules

1. **C++23 First — build every compute kernel, structural folding solver, and IR pass directly in C++23 (`engine/`) from day one**:
   - **Never prototype compute-heavy algorithms in Python first and plan to port them later.** Every CPU/numerical routine that takes plain tensors/matrices and computes quantized codes, scales, permutations, Procrustes rotations, balanced head/neuron clusters, anchored ridge refits, gauge smoothing scales, SVD decompositions, or RD allocations (e.g. Col-Trellis OBQ, E8 VQ, Cholesky OBQ, inter-layer & intra-layer folding, KV-head merging, neuron folding, SwiGLU gauge smoothing, RD Lagrangian solver) **must be implemented directly in C++23 (`engine/`) from the start** and exposed via C ABI (`engine/include/kiri_optimizer.h` + `kiri/optimizer/native_engine.py`).
   - **No duplicate solvers or encoders**: keep `engine/src/kiri_solver.cpp`, `engine/src/kiri_loop_align.cpp`, `engine/src/kiri_intra_fold.cpp`, and `engine/src/passes/` as the single source of truth; Python wrappers (`kiri/`) must only collect PyTorch activations/tensors, call the C ABI, and write results back into PyTorch modules.
2. **Keep `engine/` zero-LibTorch and lightweight**:
   - Never introduce LibTorch or Python runtime dependencies into `engine/`. `libkiri_optimizer` and `kiri-opt` must stay standalone C++23 so wheels, CI, and offline `kiri opt` binaries remain fast and portable.
3. **Restrict Python (`kiri/`) strictly to PyTorch orchestration & Autograd**:
   - Do not re-invent autograd in C++. Only PyTorch-specific orchestration (forward hooks, calibration capture, module replacement, `kiri.Recipe`, CLI) and gradient-based routines (`collect_output_fisher`, `collect_block_output_fisher`, `polish_model`, `refine_trellis_codes`, user-supplied `loss_fn` / `val_fn`) belong in Python.
   - All numerical math invoked by those Python orchestrators must call into `engine/` via the C ABI rather than implementing compute loops in Python/NumPy.
4. **Offline Graph IR passes vs. Runtime kernels**:
   - Structural rewrites that share weights (e.g. inter-layer loop folding) rely on `WeightDedupPass` and existing runtime ops (`trellis_linear`, `e8_linear`, `w4_linear`, `w8_linear`, etc.)—avoid adding bespoke runtime opcodes unless existing ops cannot represent the computation without memory/precision loss.

---

## No Versioned Systems in Code

This repository is managed with Git. **Never create versioned systems, parallel versioned implementations, or version-suffixed identifiers in code**:

1. **Single canonical implementation only**:
   - Never name modules, classes, functions, tests, benchmarks, compiler passes, or docs with version suffixes (`*_v1`, `*_v2`, `*_v3`, `Loop v2`, `Graph IR v2`, `Trellis v1`, `test_v6_*`, `test_bundle_v2.py`).
   - Do not keep legacy fallback branches or duplicate older code paths side-by-side when evolving a subsystem.
2. **Evolve directly in place, rely on Git for history**:
   - Modify the canonical implementation directly and delete superseded code paths cleanly in the same change. Git history is the version archive—the working tree must always represent one clean, current architecture.

---

## CLI & Public Option Naming Policy

All CLI flags (`kiri opt`, `kiri build`, `kiri-opt`, etc.) and public SDK option names must be **immediately intuitive from day one**—never introduce cryptic acronyms or internal implementation jargon first and plan to rename them later:

1. **Use plain, self-explanatory English words (zero paper acronyms or internal jargon)**:
   - Prefer `--no-error-compensation` over `--no-obq`, `--no-rotation` over `--no-fwht`, `--calibration-data` over `--calib`/`--pgo`, `--low-rank-residual` over `--lrq-rank`, `--merge-parallel-linears` over `--fuse-siblings`, `--scale-format compact|fp16` over `--scale-quant uint8_row|f16`, `--embedding-precision` over `--embed-precision`, `--min-layer-size` over `--min-quant-params`.
2. **Make numeric direction unmistakable**:
   - Never use an ambiguous verb+noun like `--prune-width 0.75` or `--skip-blocks 0.8` where a user cannot tell whether `0.75` is the fraction kept, the fraction removed, or an error threshold.
   - Always encode direction explicitly: `--keep-mlp-width 0.75`, `--keep-conv-channels 0.75`, `--keep-block-ratio 0.8`, `--drop-redundant-blocks 0.05`.
3. **Expose first-class flags for major capabilities**:
   - Every user-facing optimization pass (such as inter-layer loop folding: `--fold-loops`, `--loop-min-similarity`, `--loop-cluster-size`, `--loop-max-distance`) must have clean, intuitive CLI flags rather than requiring raw `--passes` DSL strings.
4. **Keep `kiri opt` (Python CLI) and `kiri-opt` (C++23 CLI) 1-to-1 identical**:
   - Whenever adding or renaming an optimization flag, update `kiri/cli.py`, `kiri/kit.py`, `engine/src/kiri_opt_main.cpp`, tests, and `skills/kiri-optimize/` in the same change.

---

## Development & Verification

- **Python tests**:
  ```bash
  uv run pytest -q
  ```
- **C++23 engine build & tests**:
  ```bash
  cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
  cmake --build engine/build -j
  ctest --test-dir engine/build --output-on-failure
  ```
- **Agent skill sync**:
  - `.agents/skills/kiri-optimize` is a symlink to `skills/kiri-optimize`. Whenever public CLI flags, `kiri.Recipe` methods, or compression principles change, update `skills/kiri-optimize/SKILL.md` and `skills/kiri-optimize/references/` in the same change.
- **No evaluation leakage**:
  - Calibration, Gram matrices, Fisher estimation, RD allocation, asymmetric OBQ, and Polish gradients must strictly use calibration/validation splits—never held-out evaluation cases.
