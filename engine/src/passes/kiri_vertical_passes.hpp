#pragma once

/*
 * kiri_vertical_passes.hpp — Vertical PGO-Guided C++23 Compiler Passes.
 *
 * Implements the 4 vertical Graph IR optimization passes leveraging extended PGO
 * signals (`__gram`, `__mean`, `__var`, `__rms`, `__out_*`, `__absmax`, `__token_freq`,
 * `__res_ratio`) and unified TargetTransformInfo (TTI):
 *
 *   1. `graph-quantize-embed`  — Native W8 / W4 / E8 quantization for `embedding` and tied `lm_head`
 *   2. `graph-mixed-precision` — PGO absmax-guarded automatic FP16 lowering (F32-safe norms/I/O)
 *   3. `graph-conv1d-opt`      — PGO RD channel pruning + pointwise Conv1d->Linear lowering + FP16 pack
 *   4. `graph-block-bypass`    — Direct Graph IR Depth / Sub-block Bypass (zero / const)
 */

#include "../kiri_pass_manager.hpp"

namespace kiri::compiler {

void register_vertical_passes(PassRegistry& pass_reg);

} // namespace kiri::compiler
