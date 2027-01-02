#pragma once

/*
 * kiri_specialize_pass.hpp — Registration entry point for Graph IR Function
 * Specialization (`specialize-fn` / `specialize-decode`), cloning and
 * specializing symbolic dimensions (e.g. T=1 for Decode vs T>1 for Prefill)
 * with zero extra weight bytes and per-workload E-graph + Arena optimization.
 */

#include "../kiri_pass_manager.hpp"

namespace kiri::compiler {

void register_specialize_passes(PassRegistry& pass_reg);

} // namespace kiri::compiler
