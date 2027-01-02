#pragma once

/*
 * kiri_weight_passes.hpp — Lossless & Structural Weight-Reduction Graph IR Passes.
 *
 * Implements 4 compiler passes targeting aggressive model size reduction using
 * existing kiri-runtime ops (zero new runtime opcodes required):
 *   1. `demanded-elements`  — Lossless backward slice row-pruning on linear/w4/w8/e8
 *                             + zero-bias elimination
 *   2. `graph-zipf-embed`   — Frequency-aware mixed-precision `zipf_embedding` split
 *                             (hot high-precision + cold low-bit E8/W4)
 *   3. `graph-shared-basis` — Cross-layer shared right-basis extraction into
 *                             `shared_basis_linear`
 *   4. `graph-low-rank`     — Global RD-guided PGO-SVD low-rank factorization across
 *                             all eligible dense linear layers (`solve_global_rd`)
 */

#include "../kiri_pass_manager.hpp"

namespace kiri::compiler {

void register_weight_reduction_passes(PassRegistry& pass_reg);

} // namespace kiri::compiler
