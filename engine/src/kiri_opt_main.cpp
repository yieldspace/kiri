#include "kiri_ir.hpp"
#include "kiri_op_registry.hpp"
#include "kiri_pass_manager.hpp"
#include "kiri_pattern.hpp"
#include "kiri_pgo.hpp"
#include "kiri_target.hpp"
#include "passes/kiri_builtin_passes.hpp"
#include "passes/kiri_quant_passes.hpp"

#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>

namespace {

void print_help() {
    std::cout
        << "kiri-opt — KIRI C++23 Model Optimizer\n\n"
        << "Usage:\n"
        << "  kiri-opt <kiri_graph.json> [options]\n"
        << "  kiri-opt --list-passes\n"
        << "  kiri-opt --list-targets\n\n"
        << "Core Options:\n"
        << "  -o, --out <dir>                   Output directory for optimized bundle\n"
        << "  -w, --weights <path>              Input model.safetensors (auto-detected if sibling)\n"
        << "  -O0|-O1|-O2|-O3|-Os|-Oz           Optimization level (default: -O3)\n"
        << "  --goal <mode>                     speed | size | balanced (default: speed)\n"
        << "  --target <name>                   cpu | metal | cuda | rtx_5090 | apple_m4_metal | ...\n"
        << "  --target-file <path>              Load calibrated hardware profile JSON from `kiri calibrate`\n"
        << "  --batch-size <M>                  Expected tokens per step for cost model (default: 1)\n"
        << "  --threads <N>                     Max CPU worker threads for compression (default: auto)\n\n"
        << "Compression & Precision:\n"
        << "  --precision <mode>                auto | fp16 | 8bit | 4bit | 3bit | 2.5bit | 2bit | 1.5bit | 1bit | trellis-1bit..3bit\n"
        << "  --embedding-precision <mode>      Same choices for embedding & tied output head\n"
        << "  --hot-vocab-ratio <ratio>         Fraction of frequent vocab rows kept at higher precision (e.g. 0.1)\n"
        << "  --hot-embedding-precision <mode>  Precision for hot vocab rows: fp16 | 8bit | 4bit (default: fp16)\n"
        << "  --cold-embedding-precision <mode> Precision for cold vocab rows: 4bit | 3bit..1bit (default: 2bit)\n"
        << "  --size-budget <val>               Target size for --precision auto (e.g. 0.25, 350MB, 1.2GB)\n"
        << "  --latency-budget <val>            Target latency for --precision auto (e.g. 5ms, 500us)\n"
        << "  --auto-fp16                       Auto FP16 activations/weights (keeps norms/softmax/I/O FP32)\n"
        << "  --scale-format <fmt>              Scale format for 1-3bit layers: fp16 | compact (default: fp16)\n"
        << "  --low-rank-residual <R>           Low-rank residual rank for accuracy recovery on 1-3bit (default: 0)\n"
        << "  --entropy-weight <lambda>         Entropy penalty weight for smaller compressed archives (default: 0.0)\n"
        << "  --effort <lvl>                    fast | balanced | max (default: balanced)\n"
        << "  --min-layer-size <N>              Minimum parameters required to quantize a layer (default: 256)\n"
        << "  --layer-rules <spec>              Per-layer overrides, e.g. 'dec.*:3bit:rank=16|enc.*:2bit'\n"
        << "  --embedding-rules <spec>          Per-embedding precision overrides\n"
        << "  --protect <globs>                 Comma-separated layer patterns to keep unquantized/unpruned\n"
        << "  --group-size <N>                  Weights per quantization scale group (default: 128)\n"
        << "  --no-shared-rotation              Disable sharing input Hadamard rotation across parallel linears\n"
        << "  --no-error-compensation           Disable Hessian-guided quantization error compensation\n"
        << "  --no-rotation                     Disable Hadamard rotation before 1-3bit quantization\n\n"
        << "Structural Optimization & Loop Folding:\n"
        << "  --calibration-data <path>         Calibration stats .safetensors for accuracy-aware optimization\n"
        << "  --fold-loops                      Share weights across similar repeated transformer blocks\n"
        << "  --loop-min-similarity <cos>       Min weight cosine similarity to fold a block (default: 0.75)\n"
        << "  --loop-cluster-size <K>           Max blocks sharing one loop base (default: 2)\n"
        << "  --loop-max-distance <D>           Max layer distance for non-adjacent loop matching (default: 1)\n"
        << "  --merge-parallel-linears          Merge parallel linears sharing an input (Q/K/V, Gate/Up)\n"
        << "  --keep-mlp-width <ratio>          Fraction of MLP/FFN hidden width to keep (e.g. 0.75)\n"
        << "  --conv1x1-to-linear               Convert 1x1 Conv1d layers into quantized Linear layers\n"
        << "  --keep-conv-channels <ratio>      Fraction of Conv1d hidden channels to keep (e.g. 0.75)\n"
        << "  --drop-redundant-blocks <thresh>  Drop residual blocks with relative output change <= threshold\n"
        << "  --keep-block-ratio <ratio>        Fraction of residual blocks to keep (e.g. 0.8)\n"
        << "  --bypass-scope <scope>            Residual bypass scope: all | attn | mlp (default: all)\n"
        << "  --share-kv-stride <K>             Cross-Layer KV sharing stride across attention layers (e.g. 2)\n"
        << "  --lm-head-rank <R>                Low-rank SVD bottleneck rank for large-vocab lm_head\n"
        << "  --low-rank-weight-budget <ratio>  Fraction of dense linear weight bytes to keep via global RD SVD (e.g. 0.75)\n"
        << "  --share-linear-basis              Share a common input-projection basis across same-width linear layers\n"
        << "  --shared-basis-rank-ratio <ratio> Fraction of input width kept in shared linear basis (default: 0.5)\n"
        << "  --dedup-scaled-weights            Deduplicate scalar-multiple weights (W2 = alpha * W1) into shared weight + scale\n"
        << "  --specialize-decode               Emit a dedicated T=1 decode-specialized function with minimized arena\n"
        << "  --generate-draft                  Emit zero-extra-byte self-speculative draft function in bundle\n"
        << "  --draft-keep-ratio <ratio>        Fraction of residual sub-blocks kept in draft (default: 0.5)\n"
        << "  --draft-bypass-scope <scope>      Draft bypass scope: all | attn | mlp (default: all)\n"
        << "  --draft-kv-stride <K>             Cross-Layer KV sharing stride inside draft (default: 1)\n"
        << "  --draft-lm-head-vocab <V>         Shortlist lm_head vocab size for draft (e.g. 8192)\n"
        << "  --draft-early-exit <N>            Keep only first N layers in draft (Early-Exit / LayerSkip)\n"
        << "  --draft-keep-layers <indices>     Comma-separated calibrated layer indices to keep in draft\n"
        << "  --verify-max-tokens <M>           Max batched verify tokens per step (default: 8)\n"
        << "  --no-constant-folding             Disable folding constant channels when --calibration-data is given\n\n"
        << "Advanced / Debug:\n"
        << "  --passes <dsl>             Custom pass pipeline DSL, e.g. fixpoint(dce,cse),arena-plan\n"
        << "  --verify-each              Verify IR integrity after every pass\n"
        << "  --profile-passes           Print per-pass wall-clock timing breakdown\n"
        << "  --remarks                  Print structured optimization remarks\n"
        << "  --cost-report              Print JSON cost/pass report\n"
        << "  --dump-ir                  Dump human-readable SSA IR after optimization\n";
}

bool parse_size_budget(std::string_view raw, double& out_bytes, double& out_ratio) {
    out_bytes = 0.0;
    out_ratio = 0.0;
    std::string s(raw);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (s.empty()) return false;
    auto parse_num = [&](std::string_view num, double mult) -> bool {
        try {
            double v = std::stod(std::string(num));
            if (v <= 0.0) return false;
            if (mult == 0.0 && v <= 1.0) out_ratio = v;
            else out_bytes = v * (mult == 0.0 ? 1.0 : mult);
            return true;
        } catch (...) { return false; }
    };
    if (s.ends_with("gb")) return parse_num(std::string_view(s).substr(0, s.size() - 2), 1e9);
    if (s.ends_with("mb")) return parse_num(std::string_view(s).substr(0, s.size() - 2), 1e6);
    if (s.ends_with("kb")) return parse_num(std::string_view(s).substr(0, s.size() - 2), 1e3);
    if (s.ends_with("g"))  return parse_num(std::string_view(s).substr(0, s.size() - 1), 1e9);
    if (s.ends_with("m"))  return parse_num(std::string_view(s).substr(0, s.size() - 1), 1e6);
    if (s.ends_with("k"))  return parse_num(std::string_view(s).substr(0, s.size() - 1), 1e3);
    if (s.ends_with("b"))  return parse_num(std::string_view(s).substr(0, s.size() - 1), 1.0);
    return parse_num(s, 0.0);
}

bool parse_latency_budget(std::string_view raw, double& out_us) {
    out_us = 0.0;
    std::string s(raw);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (s.empty()) return false;
    auto parse_num = [&](std::string_view num, double mult) -> bool {
        try {
            double v = std::stod(std::string(num));
            if (v <= 0.0) return false;
            out_us = v * mult;
            return true;
        } catch (...) { return false; }
    };
    if (s.ends_with("ms")) return parse_num(std::string_view(s).substr(0, s.size() - 2), 1000.0);
    if (s.ends_with("us")) return parse_num(std::string_view(s).substr(0, s.size() - 2), 1.0);
    if (s.ends_with("s"))  return parse_num(std::string_view(s).substr(0, s.size() - 1), 1e6);
    return parse_num(s, 1.0);
}

} // namespace

int main(int argc, char** argv) {
    using namespace kiri::compiler;

    auto op_reg = OpRegistry::make_default();
    auto target_reg = TargetRegistry::make_default();
    PatternRegistry pat_reg;
    PassRegistry pass_reg;
    register_builtin_passes(pass_reg, pat_reg);

    std::string graph_path;
    std::optional<std::filesystem::path> weights_path;
    std::optional<std::filesystem::path> pgo_path;
    std::string width_budget;
    std::string quant_mode;
    std::string quant_embed_mode;
    std::string hot_vocab_ratio;
    std::string hot_embed_precision;
    std::string cold_embed_precision;
    std::string low_rank_weight_budget;
    bool share_linear_basis = false;
    std::string shared_basis_rank_ratio;
    bool dedup_scaled_weights = false;
    bool specialize_decode = false;
    std::string lrq_rank;
    std::string quant_rules;
    std::string protect_globs;
    std::string group_size;
    std::string conv1d_budget;
    std::string block_bypass_ratio;
    std::string keep_blocks_ratio;
    std::string bypass_scope;
    std::string share_kv_stride;
    std::string lm_head_rank;
    bool generate_draft = false;
    std::string draft_keep_ratio;
    std::string draft_bypass_scope;
    std::string draft_kv_stride;
    std::string draft_lm_head_vocab;
    std::string draft_early_exit;
    std::string draft_keep_layers;
    std::string verify_max_tokens;
    std::string size_budget_str;
    std::string latency_budget_str;
    std::string entropy_weight;
    std::string quant_effort;
    std::string min_quant_params;
    std::string scale_quant;
    std::string embed_rules;
    std::string target_json_path;
    bool fold_loops = false;
    std::string loop_min_similarity;
    std::string loop_cluster_size;
    std::string loop_max_distance;
    int threads = 0;
    bool mixed_precision = false;
    bool conv1d_opt = false;
    bool fuse_siblings = false;
    bool no_shared_fwht = false;
    bool no_obq = false;
    bool no_fwht = false;
    bool no_const_fold = false;
    std::string out_dir;
    std::string pipeline_dsl = "O3";
    std::string target_name = "apple_m4_cpu";
    int64_t batch_tokens = 1;
    OptObjective objective = OptObjective::Latency;
    bool verify_each = false;
    bool profile_passes = false;
    bool show_remarks = false;
    bool show_cost = false;
    bool dump_ir = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_help();
            return 0;
        }
        if (arg == "--list-passes") {
            std::cout << "Registered KIRI C++23 Optimization Passes:\n";
            for (const auto& m : pass_reg.list_passes()) {
                std::cout << "  " << std::left << std::setw(24) << m.name
                          << " [" << std::setw(11) << pass_phase_name(m.phase) << "] "
                          << (m.is_module_pass ? "(module) " : "         ")
                          << m.description << "\n";
            }
            return 0;
        }
        if (arg == "--list-targets") {
            std::cout << "Registered KIRI Target Machines:\n";
            for (const auto& tname : target_reg.list_targets()) {
                const auto* ts = target_reg.find(tname);
                if (!ts) continue;
                std::cout << "  " << std::left << std::setw(18) << ts->name
                          << " backend=" << std::setw(7) << backend_kind_name(ts->backend)
                          << " launch=" << ts->launch_overhead_us << "us"
                          << " bw=" << (ts->mem_bandwidth_bps / 1e9) << "GB/s"
                          << " fp16=" << (ts->peak_flops_fp16 / 1e12) << "TFLOP/s\n";
            }
            return 0;
        }
        if ((arg == "-w" || arg == "--weights") && i + 1 < argc) {
            weights_path = std::filesystem::path(argv[++i]);
        } else if (arg == "--calibration-data" && i + 1 < argc) {
            pgo_path = std::filesystem::path(argv[++i]);
        } else if (arg == "--keep-mlp-width" && i + 1 < argc) {
            width_budget = argv[++i];
        } else if (arg == "--precision" && i + 1 < argc) {
            quant_mode = argv[++i];
        } else if (arg == "--embedding-precision" && i + 1 < argc) {
            quant_embed_mode = argv[++i];
        } else if (arg == "--hot-vocab-ratio" && i + 1 < argc) {
            hot_vocab_ratio = argv[++i];
        } else if (arg == "--hot-embedding-precision" && i + 1 < argc) {
            hot_embed_precision = argv[++i];
        } else if (arg == "--cold-embedding-precision" && i + 1 < argc) {
            cold_embed_precision = argv[++i];
        } else if (arg == "--low-rank-weight-budget" && i + 1 < argc) {
            low_rank_weight_budget = argv[++i];
        } else if (arg == "--share-linear-basis") {
            share_linear_basis = true;
        } else if (arg == "--shared-basis-rank-ratio" && i + 1 < argc) {
            shared_basis_rank_ratio = argv[++i];
        } else if (arg == "--dedup-scaled-weights") {
            dedup_scaled_weights = true;
        } else if (arg == "--specialize-decode") {
            specialize_decode = true;
        } else if (arg == "--auto-fp16") {
            mixed_precision = true;
        } else if (arg == "--conv1x1-to-linear") {
            conv1d_opt = true;
        } else if (arg == "--keep-conv-channels" && i + 1 < argc) {
            conv1d_budget = argv[++i];
        } else if (arg == "--drop-redundant-blocks" && i + 1 < argc) {
            block_bypass_ratio = argv[++i];
        } else if (arg == "--keep-block-ratio" && i + 1 < argc) {
            keep_blocks_ratio = argv[++i];
        } else if (arg == "--bypass-scope" && i + 1 < argc) {
            bypass_scope = argv[++i];
        } else if (arg == "--share-kv-stride" && i + 1 < argc) {
            share_kv_stride = argv[++i];
        } else if (arg == "--lm-head-rank" && i + 1 < argc) {
            lm_head_rank = argv[++i];
        } else if (arg == "--generate-draft") {
            generate_draft = true;
        } else if (arg == "--draft-keep-ratio" && i + 1 < argc) {
            draft_keep_ratio = argv[++i];
        } else if (arg == "--draft-bypass-scope" && i + 1 < argc) {
            draft_bypass_scope = argv[++i];
        } else if (arg == "--draft-kv-stride" && i + 1 < argc) {
            draft_kv_stride = argv[++i];
        } else if (arg == "--draft-lm-head-vocab" && i + 1 < argc) {
            draft_lm_head_vocab = argv[++i];
        } else if (arg == "--draft-early-exit" && i + 1 < argc) {
            draft_early_exit = argv[++i];
        } else if (arg == "--draft-keep-layers" && i + 1 < argc) {
            draft_keep_layers = argv[++i];
        } else if (arg == "--verify-max-tokens" && i + 1 < argc) {
            verify_max_tokens = argv[++i];
        } else if (arg == "--fold-loops") {
            fold_loops = true;
        } else if (arg == "--loop-min-similarity" && i + 1 < argc) {
            loop_min_similarity = argv[++i];
        } else if (arg == "--loop-cluster-size" && i + 1 < argc) {
            loop_cluster_size = argv[++i];
        } else if (arg == "--loop-max-distance" && i + 1 < argc) {
            loop_max_distance = argv[++i];
        } else if (arg == "--size-budget" && i + 1 < argc) {
            size_budget_str = argv[++i];
        } else if (arg == "--latency-budget" && i + 1 < argc) {
            latency_budget_str = argv[++i];
        } else if (arg == "--entropy-weight" && i + 1 < argc) {
            entropy_weight = argv[++i];
        } else if (arg == "--effort" && i + 1 < argc) {
            quant_effort = argv[++i];
        } else if (arg == "--min-layer-size" && i + 1 < argc) {
            min_quant_params = argv[++i];
        } else if (arg == "--scale-format" && i + 1 < argc) {
            std::string sf = argv[++i];
            if (sf == "compact") scale_quant = "uint8_row";
            else if (sf == "fp16" || sf == "f16") scale_quant = "f16";
            else scale_quant = sf;
        } else if (arg == "--embedding-rules" && i + 1 < argc) {
            embed_rules = argv[++i];
        } else if (arg == "--threads" && i + 1 < argc) {
            threads = std::stoi(argv[++i]);
        } else if (arg == "--merge-parallel-linears") {
            fuse_siblings = true;
        } else if (arg == "--no-shared-rotation") {
            no_shared_fwht = true;
        } else if (arg == "--no-error-compensation") {
            no_obq = true;
        } else if (arg == "--no-rotation") {
            no_fwht = true;
        } else if (arg == "--profile-passes") {
            profile_passes = true;
        } else if (arg == "--target-file" && i + 1 < argc) {
            target_json_path = argv[++i];
        } else if (arg == "--low-rank-residual" && i + 1 < argc) {
            lrq_rank = argv[++i];
        } else if (arg == "--layer-rules" && i + 1 < argc) {
            quant_rules = argv[++i];
        } else if (arg == "--protect" && i + 1 < argc) {
            protect_globs = argv[++i];
        } else if (arg == "--group-size" && i + 1 < argc) {
            group_size = argv[++i];
        } else if (arg == "--no-constant-folding") {
            no_const_fold = true;
        } else if (arg == "--passes" && i + 1 < argc) {
            pipeline_dsl = argv[++i];
        } else if (arg == "-O0" || arg == "-O1" || arg == "-O2" || arg == "-O3" || arg == "-Os" || arg == "-Oz") {
            pipeline_dsl = arg.substr(1);
            if (pipeline_dsl == "Os" || pipeline_dsl == "Oz") objective = OptObjective::Size;
        } else if (arg == "--target" && i + 1 < argc) {
            target_name = argv[++i];
        } else if (arg == "--batch-size" && i + 1 < argc) {
            batch_tokens = std::stoll(argv[++i]);
        } else if (arg == "--goal" && i + 1 < argc) {
            std::string o = argv[++i];
            if (o == "size") objective = OptObjective::Size;
            else if (o == "balanced") objective = OptObjective::Balanced;
            else objective = OptObjective::Latency;
        } else if ((arg == "-o" || arg == "--out") && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (arg == "--verify-each") {
            verify_each = true;
        } else if (arg == "--remarks") {
            show_remarks = true;
        } else if (arg == "--cost-report") {
            show_cost = true;
        } else if (arg == "--dump-ir") {
            dump_ir = true;
        } else if (!arg.empty() && arg[0] != '-' && graph_path.empty()) {
            graph_path = arg;
        } else {
            std::cerr << "Unknown or incomplete option: " << arg << "\n";
            return 2;
        }
    }

    if (graph_path.empty()) {
        print_help();
        return 1;
    }

    auto mod = IRModule::load_from_files(graph_path, weights_path);
    if (!mod) {
        std::cerr << "Error loading module: " << mod.error() << "\n";
        return 1;
    }

    if (pgo_path) {
        auto pgo = PgoProfile::load_safetensors_file(*pgo_path);
        if (!pgo) {
            std::cerr << "Error loading PGO profile: " << pgo.error() << "\n";
            return 1;
        }
        mod->pgo = std::make_shared<PgoProfile>(std::move(*pgo));
    }

    if (threads > 0) {
        kiri_cpu_quant_set_num_threads(threads);
    }

    std::string prefix_dsl;
    const bool has_quant_stage = !quant_embed_mode.empty() || !quant_mode.empty() || !quant_rules.empty();
    if (conv1d_opt || !conv1d_budget.empty()) {
        std::string copts = "lower_pointwise=" + std::string(conv1d_opt ? "1" : "0");
        if (!conv1d_budget.empty()) copts += ";budget=" + conv1d_budget;
        if (!protect_globs.empty()) copts += ";protect=" + protect_globs;
        prefix_dsl += "graph-conv1d-opt<" + copts + ">,";
    }
    if (!block_bypass_ratio.empty() || !keep_blocks_ratio.empty()) {
        std::string bopts;
        if (!block_bypass_ratio.empty()) bopts += "max_ratio=" + block_bypass_ratio;
        if (!keep_blocks_ratio.empty()) {
            if (!bopts.empty()) bopts += ";";
            bopts += "keep_ratio=" + keep_blocks_ratio;
        }
        if (!bypass_scope.empty()) {
            if (!bopts.empty()) bopts += ";";
            bopts += "scope=" + bypass_scope;
        }
        if (!protect_globs.empty()) bopts += ";protect=" + protect_globs;
        prefix_dsl += "graph-block-bypass<" + bopts + ">,";
    }
    if (!share_kv_stride.empty()) {
        prefix_dsl += "graph-kv-share<stride=" + share_kv_stride + ">,dce,";
    }
    if (!lm_head_rank.empty()) {
        std::string hopts = "rank=" + lm_head_rank;
        if (!protect_globs.empty()) hopts += ";protect=" + protect_globs;
        prefix_dsl += "graph-lm-head-opt<" + hopts + ">,";
    }
    if (pgo_path && !no_const_fold) prefix_dsl += "graph-const-fold,";
    if (fold_loops || !loop_min_similarity.empty() || !loop_cluster_size.empty() || !loop_max_distance.empty()) {
        std::string lopts = "align_gauge=1;keep_own_norms=1;centroid=1";
        if (!loop_min_similarity.empty()) lopts += ";min_cosine=" + loop_min_similarity;
        if (!loop_cluster_size.empty()) lopts += ";max_cluster_size=" + loop_cluster_size;
        if (!loop_max_distance.empty()) lopts += ";max_distance=" + loop_max_distance;
        if (!protect_globs.empty()) lopts += ";protect=" + protect_globs;
        prefix_dsl += "graph-loop-fold<" + lopts + ">,";
    }
    if (!width_budget.empty()) {
        std::string wopts = "budget=" + width_budget;
        if (!protect_globs.empty()) wopts += ";protect=" + protect_globs;
        prefix_dsl += "graph-width-carve<" + wopts + ">,";
    }
    if (!low_rank_weight_budget.empty()) {
        std::string lropts = "budget=" + low_rank_weight_budget;
        if (!protect_globs.empty()) lropts += ";protect=" + protect_globs;
        prefix_dsl += "graph-low-rank<" + lropts + ">,";
    }
    if (share_linear_basis || !shared_basis_rank_ratio.empty()) {
        std::string sbopts = "rank_ratio=" + (shared_basis_rank_ratio.empty() ? std::string("0.5") : shared_basis_rank_ratio);
        if (!protect_globs.empty()) sbopts += ";protect=" + protect_globs;
        prefix_dsl += "graph-shared-basis<" + sbopts + ">,";
    }
    if (has_quant_stage || fuse_siblings) {
        prefix_dsl += "dce,identity-elim,cse,algebraic-simplify,";
    }
    if (fuse_siblings) {
        std::string fopts = "force=1";
        if (!protect_globs.empty()) fopts += ";protect=" + protect_globs;
        if (!quant_rules.empty()) fopts += ";rules=" + quant_rules;
        prefix_dsl += "horizontal-linear-fuse<" + fopts + ">,";
    }
    if (!hot_vocab_ratio.empty() || !hot_embed_precision.empty() || !cold_embed_precision.empty()) {
        std::string zopts = "hot_ratio=" + (hot_vocab_ratio.empty() ? std::string("0.1") : hot_vocab_ratio);
        zopts += ";hot_mode=" + (hot_embed_precision.empty() ? std::string("fp16") : hot_embed_precision);
        zopts += ";cold_mode=" + (cold_embed_precision.empty() ? std::string("2bit") : cold_embed_precision);
        if (!group_size.empty()) zopts += ";group_size=" + group_size;
        if (!quant_effort.empty()) zopts += ";effort=" + quant_effort;
        if (no_fwht) zopts += ";use_fwht=0";
        if (!protect_globs.empty()) zopts += ";protect=" + protect_globs;
        prefix_dsl += "graph-zipf-embed<" + zopts + ">,";
    } else if (!quant_embed_mode.empty() || !embed_rules.empty()) {
        std::string eopts = "mode=" + (quant_embed_mode.empty() ? "2bit" : quant_embed_mode);
        if (!group_size.empty()) eopts += ";group_size=" + group_size;
        if (!min_quant_params.empty()) eopts += ";min_elements=" + min_quant_params;
        if (!scale_quant.empty()) eopts += ";scale_quant=" + scale_quant;
        if (!quant_effort.empty()) eopts += ";effort=" + quant_effort;
        if (!embed_rules.empty()) eopts += ";rules=" + embed_rules;
        if (no_obq) eopts += ";use_obq=0";
        if (no_fwht) eopts += ";use_fwht=0";
        if (!protect_globs.empty()) eopts += ";protect=" + protect_globs;
        if (threads > 0) eopts += ";threads=" + std::to_string(threads);
        prefix_dsl += "graph-quantize-embed<" + eopts + ">,";
    }
    if (!quant_mode.empty() || !quant_rules.empty()) {
        std::string qopts = "mode=" + (quant_mode.empty() ? "2bit" : quant_mode);
        if (!group_size.empty()) qopts += ";group_size=" + group_size;
        if (!lrq_rank.empty()) qopts += ";lrq_rank=" + lrq_rank;
        if (!entropy_weight.empty()) qopts += ";ecvq_lambda=" + entropy_weight;
        if (!quant_effort.empty()) qopts += ";effort=" + quant_effort;
        if (!scale_quant.empty()) qopts += ";scale_quant=" + scale_quant;
        if (!min_quant_params.empty()) qopts += ";min_elements=" + min_quant_params;
        if (!quant_rules.empty()) qopts += ";rules=" + quant_rules;
        if (!protect_globs.empty()) qopts += ";protect=" + protect_globs;
        if (no_shared_fwht) qopts += ";shared_fwht=0";
        if (no_obq) qopts += ";use_obq=0";
        if (no_fwht) qopts += ";use_fwht=0";
        if (!size_budget_str.empty()) {
            double bb = 0.0, br = 0.0;
            if (!parse_size_budget(size_budget_str, bb, br)) {
                std::cerr << "Invalid --size-budget value: " << size_budget_str << "\n";
                return 2;
            }
            if (bb > 0.0) qopts += ";budget_bytes=" + std::to_string(bb);
            if (br > 0.0) qopts += ";budget_ratio=" + std::to_string(br);
        }
        if (!latency_budget_str.empty()) {
            double bus = 0.0;
            if (!parse_latency_budget(latency_budget_str, bus)) {
                std::cerr << "Invalid --latency-budget value: " << latency_budget_str << "\n";
                return 2;
            }
            qopts += ";budget_latency_us=" + std::to_string(bus);
        }
        if (threads > 0) qopts += ";threads=" + std::to_string(threads);
        prefix_dsl += "graph-quantize<" + qopts + ">,";
    }
    if (mixed_precision) {
        std::string mopts = "keep_io_f32=1";
        if (!protect_globs.empty()) mopts += ";protect=" + protect_globs;
        prefix_dsl += "graph-mixed-precision<" + mopts + ">,";
    }
    if (!prefix_dsl.empty()) pipeline_dsl = prefix_dsl + pipeline_dsl;
    if (dedup_scaled_weights) {
        pipeline_dsl += ",weight-dedup<dedup_scaled=1>,arena-plan";
    }
    if (specialize_decode) {
        pipeline_dsl += ",specialize-fn";
    }
    if (generate_draft || !draft_keep_ratio.empty() || !draft_lm_head_vocab.empty() ||
        !draft_early_exit.empty() || !draft_keep_layers.empty()) {
        std::string dopts;
        dopts += "keep_ratio=" + (draft_keep_ratio.empty() ? std::string("0.5") : draft_keep_ratio);
        if (!draft_bypass_scope.empty()) dopts += ";scope=" + draft_bypass_scope;
        if (!draft_kv_stride.empty()) dopts += ";kv_share_stride=" + draft_kv_stride;
        if (!draft_lm_head_vocab.empty()) dopts += ";lm_head_vocab=" + draft_lm_head_vocab;
        if (!draft_early_exit.empty()) dopts += ";early_exit_layers=" + draft_early_exit;
        if (!draft_keep_layers.empty()) dopts += ";keep_layers=" + draft_keep_layers;
        if (!verify_max_tokens.empty()) dopts += ";max_verify_tokens=" + verify_max_tokens;
        if (!protect_globs.empty()) dopts += ";protect=" + protect_globs;
        pipeline_dsl += ",graph-gen-draft<" + dopts + ">";
    }

    if (!target_json_path.empty()) {
        std::ifstream ifs(target_json_path);
        if (!ifs) {
            std::cerr << "Error opening target JSON: " << target_json_path << "\n";
            return 1;
        }
        std::stringstream ss;
        ss << ifs.rdbuf();
        auto reg_res = target_reg.register_target_from_json(ss.str());
        if (!reg_res) {
            std::cerr << "Error registering target JSON: " << reg_res.error() << "\n";
            return 1;
        }
        target_name = *reg_res;
    }

    const auto* tspec = target_reg.find(target_name);
    if (!tspec) {
        std::cerr << "Unknown target: " << target_name << "\n";
        return 1;
    }
    TargetTransformInfo tti(*tspec, op_reg);

    auto pipe = pass_reg.parse_pipeline(pipeline_dsl);
    if (!pipe) {
        std::cerr << "Invalid pipeline DSL: " << pipe.error() << "\n";
        return 1;
    }

    WorkloadSpec wl;
    wl.batch_tokens = batch_tokens > 0 ? batch_tokens : 1;
    wl.objective = objective;

    auto report = pipe->run(*mod, tti, wl, verify_each, op_reg);
    if (!report) {
        std::cerr << "Compilation failed: " << report.error() << "\n";
        return 1;
    }

    if (!out_dir.empty()) {
        auto saved = mod->save_to_files(out_dir, true);
        if (!saved) {
            std::cerr << "Error saving bundle: " << saved.error() << "\n";
            return 1;
        }
    }

    if (show_remarks) {
        for (const auto& r : report->remarks) {
            std::cerr << "[" << remark_kind_name(r.kind) << ":" << r.pass_name << "] "
                      << r.function_name << ": " << r.message << "\n";
        }
    }

    if (dump_ir) {
        for (const auto& fn : mod->functions) {
            std::cout << fn.dump_ir();
        }
    }

    if (profile_passes) {
        std::cerr << "Pass timing breakdown:\n";
        for (const auto& pr : report->passes) {
            std::cerr << "  " << std::left << std::setw(26) << pr.name
                      << std::right << std::setw(9) << std::fixed << std::setprecision(2) << pr.elapsed_ms << " ms"
                      << "  ops " << pr.ops_before << " -> " << pr.ops_after
                      << (pr.changed ? " [changed]" : "")
                      << (pr.rolled_back ? " [rolled_back]" : "") << "\n";
        }
    }

    if (show_cost) {
        std::cout << report->to_json(true) << "\n";
    } else if (!dump_ir) {
        double sp = report->after_cost.total_latency_us > 0.0
            ? report->before_cost.total_latency_us / report->after_cost.total_latency_us
            : 1.0;
        std::cout << "kiri-opt: " << mod->name
                  << " | target=" << target_name
                  << " | ops " << report->before_cost.op_count << " -> " << report->after_cost.op_count
                  << " | est " << std::fixed << std::setprecision(2)
                  << report->before_cost.total_latency_us << " -> " << report->after_cost.total_latency_us
                  << " us (" << sp << "x)"
                  << " | arena=" << report->after_cost.arena_bytes << " B"
                  << " | verified=" << (report->verified ? "ok" : "fail") << "\n";
    }

    return 0;
}
