#pragma once

/*
 * kiri_egraph_pass.hpp — Registration entry point for the C++23 Equality
 * Saturation (`egraph-opt`) Graph IR optimization pass.
 */

#include "../kiri_pass_manager.hpp"

namespace kiri::compiler {

void register_egraph_passes(PassRegistry& pass_reg);

} // namespace kiri::compiler
