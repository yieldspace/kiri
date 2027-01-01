#pragma once

/*
 * kiri_builtin_passes.hpp — Registration entry point for the 15 production
 * KIRI C++23 built-in optimization passes and default rewrite pattern groups.
 */

#include "../kiri_pass_manager.hpp"
#include "../kiri_pattern.hpp"

namespace kiri::compiler {

void register_builtin_passes(
    PassRegistry& pass_reg = PassRegistry::global(),
    PatternRegistry& pat_reg = PatternRegistry::global()
);

} // namespace kiri::compiler
