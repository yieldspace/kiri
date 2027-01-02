#include "kiri_optimizer.h"
#include "kiri_runtime.h"

#include "kiri_analysis.hpp"
#include "kiri_ir.hpp"
#include "kiri_loop_align.hpp"
#include "kiri_op_registry.hpp"
#include "kiri_orchestrator.hpp"
#include "kiri_pass_manager.hpp"
#include "kiri_pattern.hpp"
#include "kiri_pgo.hpp"
#include "kiri_solver.hpp"
#include "kiri_target.hpp"
#include "kiri_verifier.hpp"
#include "passes/kiri_builtin_passes.hpp"
#include "passes/kiri_quant_passes.hpp"

#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace kiri::compiler;

namespace {

int g_passed = 0;
#define CHECK(cond) do { \
    if (!(cond)) { \
        std::cerr << "FAIL at line " << __LINE__ << ": " #cond "\n"; \
        std::exit(1); \
    } \
} while (0)

#define RUN_TEST(fn) do { \
    fn(); \
    ++g_passed; \
    std::cout << "PASS: " #fn "\n"; \
} while (0)

std::vector<double> rand_vec(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> dist(0.0, 0.25);
    std::vector<double> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

std::string add_f32_weight(WeightStore& ws, std::string_view key, const std::vector<double>& vals, std::vector<int64_t> shape) {
    auto wt = WeightTensor::from_f64(vals, std::move(shape), KIRI_DTYPE_F32);
    CHECK(wt.has_value());
    return ws.add_unique(key, std::move(*wt));
}

TensorId add_f32_tensor(IRFunction& fn, std::string name, std::vector<int64_t> shape) {
    TensorNode tn;
    tn.name = std::move(name);
    tn.dtype = KIRI_DTYPE_F32;
    tn.shape = std::move(shape);
    tn.recompute_bytes();
    return fn.add_tensor(std::move(tn));
}

std::vector<float> run_session(const IRModule& mod, const std::string& in_name, const std::vector<float>& input,
                               const std::vector<int64_t>& shape, const std::string& out_name, uint64_t* out_allocs = nullptr) {
    std::string gj = mod.to_json(false);
    CHECK(mod.weights.has_value());
    auto wb = mod.weights->serialize_safetensors();
    CHECK(wb.has_value());

    KiriSession* sess = kiri_session_load_memory(
        reinterpret_cast<const uint8_t*>(gj.data()), gj.size(),
        wb->data(), wb->size(), 1, nullptr
    );
    if (!sess) {
        std::cerr << "kiri_session_load_memory failed!\n";
        std::exit(1);
    }
    int rc = kiri_session_set_input(sess, in_name.c_str(), input.data(), KIRI_DTYPE_F32, shape.data(), static_cast<int>(shape.size()));
    CHECK(rc == KIRI_OK);
    rc = kiri_session_run(sess);
    if (rc != KIRI_OK) {
        std::cerr << "kiri_session_run failed: " << kiri_session_last_error(sess) << "\n";
        kiri_session_free(sess);
        std::exit(1);
    }
    if (out_allocs) {
        KiriSessionStats st{};
        CHECK(kiri_session_stats(sess, &st) == KIRI_OK);
        *out_allocs = st.run_alloc_count;
    }
    const void* ptr = nullptr;
    int64_t oshape[KIRI_MAX_RANK];
    int ondim = 0;
    CHECK(kiri_session_get_output(sess, out_name.c_str(), KIRI_DTYPE_F32, &ptr, oshape, &ondim) == KIRI_OK);
    size_t n = 1;
    for (int i = 0; i < ondim; ++i) n *= static_cast<size_t>(oshape[i]);
    const float* fptr = static_cast<const float*>(ptr);
    std::vector<float> out(fptr, fptr + n);
    kiri_session_free(sess);
    return out;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

// =========================================================================
// Test 1: v1/v2 IR + Safetensors Roundtrip
// =========================================================================

void test_ir_v1_v2_and_safetensors_roundtrip() {
    WeightStore ws;
    add_f32_weight(ws, "w0", rand_vec(16, 1), {4, 4});
    auto bytes = ws.serialize_safetensors();
    CHECK(bytes.has_value());
    auto ws2 = WeightStore::load_safetensors_memory(*bytes);
    CHECK(ws2.has_value());
    CHECK(ws2->tensors.size() == 1);
    CHECK(ws2->find("w0")->exact_equals(*ws.find("w0")));

    IRModule mod;
    mod.version = 2;
    mod.name = "bundle_test";
    mod.default_function = "enc";
    IRFunction f1;
    f1.name = "enc";
    TensorId x = add_f32_tensor(f1, "x", {1, 4});
    TensorId y = add_f32_tensor(f1, "y", {1, 4});
    f1.input_ids = {x};
    f1.output_ids = {y};
    OpNode op;
    op.op = "linear";
    op.inputs = {x};
    op.outputs = {y};
    op.weights["weight"] = "w0";
    f1.append_op(op);

    IRFunction f2 = f1;
    f2.name = "dec";
    mod.functions = {f1, f2};
    mod.weights = ws;

    std::string j = mod.to_json(true);
    auto mod2 = IRModule::from_json(j);
    CHECK(mod2.has_value());
    CHECK(mod2->version == 2);
    CHECK(mod2->functions.size() == 2);
    CHECK(mod2->find_function("enc") != nullptr);
    CHECK(mod2->find_function("dec") != nullptr);
}

// =========================================================================
// Test 2: Verifier catches SSA dominance, missing tensor, missing weight, legality
// =========================================================================

void test_verifier_diagnostics() {
    IRFunction fn;
    fn.name = "bad";
    TensorId x = add_f32_tensor(fn, "x", {1, 4});
    TensorId t1 = add_f32_tensor(fn, "t1", {1, 4});
    TensorId y = add_f32_tensor(fn, "y", {1, 4});
    fn.input_ids = {x};
    fn.output_ids = {y};

    // Out-of-order: uses t1 before it is produced
    OpNode op_use;
    op_use.op = "silu";
    op_use.inputs = {t1};
    op_use.outputs = {y};
    fn.append_op(op_use);

    OpNode op_def;
    op_def.op = "linear";
    op_def.inputs = {x};
    op_def.outputs = {t1};
    op_def.weights["weight"] = "missing_w";
    fn.append_op(op_def);

    WeightStore empty_ws;
    auto vr = verify_function(fn, &empty_ws);
    CHECK(!vr.has_value());
    CHECK(vr.error().size() >= 2);
}

// =========================================================================
// Test 3: End-to-End Realistic Block Optimization + Runtime Numerical Parity
// =========================================================================

void test_e2e_o3_optimization_and_runtime_parity() {
    auto op_reg = OpRegistry::make_default();
    auto target_reg = TargetRegistry::make_default();
    PatternRegistry pat_reg;
    PassRegistry pass_reg;
    register_builtin_passes(pass_reg, pat_reg);

    constexpr int B = 1, T = 4, D = 16, H = 32;
    WeightStore ws;
    IRModule mod;
    mod.version = 2;
    mod.name = "conformer_block";
    mod.default_function = "main";

    IRFunction fn;
    fn.name = "main";
    TensorId x = add_f32_tensor(fn, "x", {B, T, D});
    fn.input_ids = {x};

    // Redundant reshape + identity transpose + transpose/transpose cancellation + scale(1)
    TensorId x_r1 = add_f32_tensor(fn, "x_r1", {B, T, D});
    OpNode nop_r; nop_r.op = "reshape"; nop_r.inputs = {x}; nop_r.outputs = {x_r1};
    fn.append_op(nop_r);

    TensorId x_t1 = add_f32_tensor(fn, "x_t1", {B, D, T});
    OpNode t1; t1.op = "transpose"; t1.inputs = {x_r1}; t1.outputs = {x_t1};
    json_set(t1.attrs, "perm", make_json_int_array(std::array<int64_t, 3>{0, 2, 1}));
    fn.append_op(t1);

    TensorId x_t2 = add_f32_tensor(fn, "x_t2", {B, T, D});
    OpNode t2; t2.op = "transpose"; t2.inputs = {x_t1}; t2.outputs = {x_t2};
    json_set(t2.attrs, "perm", make_json_int_array(std::array<int64_t, 3>{0, 2, 1}));
    fn.append_op(t2);

    // Dead branch (must be eliminated by DCE)
    TensorId dead_t = add_f32_tensor(fn, "dead_t", {B, T, D});
    OpNode dead_op; dead_op.op = "relu"; dead_op.inputs = {x_t2}; dead_op.outputs = {dead_t};
    fn.append_op(dead_op);

    // RMSNorm(gamma) -> Q, K, V sibling Linears (tests horizontal-linear-fuse!)
    std::string g_key = add_f32_weight(ws, "norm_g", rand_vec(D, 10), {D});
    TensorId xn = add_f32_tensor(fn, "xn", {B, T, D});
    OpNode norm; norm.op = "rms_norm"; norm.inputs = {x_t2}; norm.outputs = {xn};
    norm.weights["weight"] = g_key;
    json_set(norm.attrs, "eps", make_json_double(1e-5));
    fn.append_op(norm);

    std::string wq = add_f32_weight(ws, "wq", rand_vec(D * D, 11), {D, D});
    std::string bq = add_f32_weight(ws, "bq", rand_vec(D, 12), {D});
    std::string wk = add_f32_weight(ws, "wk", rand_vec(D * D, 13), {D, D});
    std::string wv = add_f32_weight(ws, "wv", rand_vec(D * D, 14), {D, D});

    TensorId q = add_f32_tensor(fn, "q", {B, T, D});
    TensorId k = add_f32_tensor(fn, "k", {B, T, D});
    TensorId v = add_f32_tensor(fn, "v", {B, T, D});
    OpNode opq; opq.op = "linear"; opq.inputs = {xn}; opq.outputs = {q}; opq.weights = {{"weight", wq}, {"bias", bq}};
    OpNode opk; opk.op = "linear"; opk.inputs = {xn}; opk.outputs = {k}; opk.weights = {{"weight", wk}};
    OpNode opv; opv.op = "linear"; opv.inputs = {xn}; opv.outputs = {v}; opv.weights = {{"weight", wv}};
    fn.append_op(opq); fn.append_op(opk); fn.append_op(opv);

    // Sum Q + K + V (also test CSE duplicate add!)
    TensorId qk1 = add_f32_tensor(fn, "qk1", {B, T, D});
    OpNode a1; a1.op = "add"; a1.inputs = {q, k}; a1.outputs = {qk1};
    fn.append_op(a1);
    TensorId qk2 = add_f32_tensor(fn, "qk2", {B, T, D});
    OpNode a2; a2.op = "add"; a2.inputs = {k, q}; a2.outputs = {qk2}; // commutative duplicate of a1!
    fn.append_op(a2);
    TensorId qkv = add_f32_tensor(fn, "qkv", {B, T, D});
    OpNode a3; a3.op = "add"; a3.inputs = {qk1, v}; a3.outputs = {qkv};
    fn.append_op(a3);

    // FFN: Linear(D->H) -> Scale(1.5) -> SiLU -> Linear(H->D) -> ResidualAdd(x)
    std::string w1 = add_f32_weight(ws, "ffn_w1", rand_vec(H * D, 20), {H, D});
    std::string b1 = add_f32_weight(ws, "ffn_b1", rand_vec(H, 21), {H});
    std::string w2 = add_f32_weight(ws, "ffn_w2", rand_vec(D * H, 22), {D, H});
    TensorId h1 = add_f32_tensor(fn, "h1", {B, T, H});
    OpNode f1; f1.op = "linear"; f1.inputs = {qkv}; f1.outputs = {h1}; f1.weights = {{"weight", w1}, {"bias", b1}};
    fn.append_op(f1);

    TensorId h1s = add_f32_tensor(fn, "h1s", {B, T, H});
    OpNode sc1; sc1.op = "scale"; sc1.inputs = {h1}; sc1.outputs = {h1s};
    json_set(sc1.attrs, "alpha", make_json_double(1.5));
    fn.append_op(sc1);

    TensorId h1a = add_f32_tensor(fn, "h1a", {B, T, H});
    OpNode act1; act1.op = "silu"; act1.inputs = {h1s}; act1.outputs = {h1a};
    fn.append_op(act1);

    TensorId h2 = add_f32_tensor(fn, "h2", {B, T, D});
    OpNode f2; f2.op = "linear"; f2.inputs = {h1a}; f2.outputs = {h2}; f2.weights = {{"weight", w2}};
    fn.append_op(f2);

    TensorId out = add_f32_tensor(fn, "y", {B, T, D});
    OpNode res; res.op = "residual_add"; res.inputs = {x, h2}; res.outputs = {out};
    json_set(res.attrs, "alpha", make_json_double(0.5));
    fn.append_op(res);

    // Conv1d -> BatchNorm branch fused in parallel
    TensorId ct = add_f32_tensor(fn, "ct", {B, D, T});
    OpNode c_in; c_in.op = "transpose"; c_in.inputs = {out}; c_in.outputs = {ct};
    json_set(c_in.attrs, "perm", make_json_int_array(std::array<int64_t, 3>{0, 2, 1}));
    fn.append_op(c_in);

    std::string cw = add_f32_weight(ws, "conv_w", rand_vec(D * D * 3, 30), {D, D, 3});
    TensorId c_out = add_f32_tensor(fn, "c_out", {B, D, T});
    OpNode conv; conv.op = "conv1d"; conv.inputs = {ct}; conv.outputs = {c_out};
    conv.weights["weight"] = cw;
    json_set(conv.attrs, "stride", make_json_int(1));
    json_set(conv.attrs, "padding", make_json_int(1));
    fn.append_op(conv);

    std::string rm = add_f32_weight(ws, "bn_rm", rand_vec(D, 31), {D});
    std::vector<double> rv_v(D, 1.2);
    std::string rv = add_f32_weight(ws, "bn_rv", rv_v, {D});
    std::string bg = add_f32_weight(ws, "bn_g", rand_vec(D, 32), {D});
    std::string bb = add_f32_weight(ws, "bn_b", rand_vec(D, 33), {D});
    TensorId bn_out = add_f32_tensor(fn, "bn_out", {B, D, T});
    OpNode bn; bn.op = "batch_norm"; bn.inputs = {c_out}; bn.outputs = {bn_out};
    bn.weights = {{"running_mean", rm}, {"running_var", rv}, {"weight", bg}, {"bias", bb}};
    fn.append_op(bn);

    TensorId final_y = add_f32_tensor(fn, "final_y", {B, T, D});
    OpNode c_back; c_back.op = "transpose"; c_back.inputs = {bn_out}; c_back.outputs = {final_y};
    json_set(c_back.attrs, "perm", make_json_int_array(std::array<int64_t, 3>{0, 2, 1}));
    fn.append_op(c_back);

    // Extra reference to qk2 so we test CSE directly (we want a3 to use qk1 + v, wait: add qk2 into unused branch? No, let's check both!)
    fn.output_ids = {final_y};
    CHECK(fn.plan_arena(true).has_value());

    mod.functions = {fn};
    mod.weights = ws;

    auto inp_d = rand_vec(B * T * D, 99);
    std::vector<float> inp(inp_d.begin(), inp_d.end());
    uint64_t base_allocs = 999;
    auto ref_out = run_session(mod, "x", inp, {B, T, D}, "final_y", &base_allocs);
    CHECK(base_allocs == 0);

    // Optimize with -O3 and --verify-each!
    IRModule opt_mod = mod;
    TargetTransformInfo tti(*target_reg.find("apple_m4_cpu"), op_reg);
    auto pipe = pass_reg.parse_pipeline("O3");
    CHECK(pipe.has_value());
    WorkloadSpec wl;
    wl.batch_tokens = T;
    auto rep = pipe->run(opt_mod, tti, wl, true, op_reg);
    if (!rep) {
        std::cerr << "O3 failed: " << rep.error() << "\n";
        std::exit(1);
    }
    CHECK(rep->verified);
    CHECK(rep->after_cost.op_count < rep->before_cost.op_count);
    CHECK(rep->after_cost.total_latency_us < rep->before_cost.total_latency_us);

    uint64_t opt_allocs = 999;
    auto opt_out = run_session(opt_mod, "x", inp, {B, T, D}, "final_y", &opt_allocs);
    CHECK(opt_allocs == 0);
    float diff = max_abs_diff(ref_out, opt_out);
    std::cout << "  [O3 parity] ops " << rep->before_cost.op_count << " -> " << rep->after_cost.op_count
              << " | est " << rep->before_cost.total_latency_us << " -> " << rep->after_cost.total_latency_us
              << " us | max_abs_diff=" << diff << "\n";
    CHECK(diff < 1e-4f);

    // Verify target legalization: compile for a strict target with no fused epilogues!
    TargetSpec strict_ts = *target_reg.find("wasm_simd128");
    strict_ts.name = "wasm_no_epilogue";
    strict_ts.supports_fused_act = false;
    strict_ts.supports_fused_residual = false;
    TargetTransformInfo strict_tti(strict_ts, op_reg);
    IRModule legal_mod = opt_mod;
    auto leg_pipe = pass_reg.parse_pipeline("target-legalize,arena-plan");
    CHECK(leg_pipe.has_value());
    auto leg_rep = leg_pipe->run(legal_mod, strict_tti, wl, true, op_reg);
    CHECK(leg_rep.has_value());
    auto leg_out = run_session(legal_mod, "x", inp, {B, T, D}, "final_y", &opt_allocs);
    CHECK(opt_allocs == 0);
    CHECK(max_abs_diff(ref_out, leg_out) < 1e-4f);
}

// =========================================================================
// Test 4: Shared-FWHT, Linear-Fusion, Weight-Dedup, Schedule-Min-Arena
// =========================================================================

void test_specialized_passes() {
    auto op_reg = OpRegistry::make_default();
    auto target_reg = TargetRegistry::make_default();
    PatternRegistry pat_reg;
    PassRegistry pass_reg;
    register_builtin_passes(pass_reg, pat_reg);
    TargetTransformInfo tti(*target_reg.find("apple_m4_cpu"), op_reg);
    WorkloadSpec wl{1, OptObjective::Latency};

    // 4a. Shared FWHT across 2 sibling e8_linear ops
    {
        WeightStore ws;
        std::vector<double> signs(16, 1.0);
        std::string s1 = add_f32_weight(ws, "s1", signs, {16});
        std::string s2 = add_f32_weight(ws, "s2", signs, {16}); // duplicate content!
        IRModule mod; mod.version = 2;
        IRFunction fn; fn.name = "main";
        TensorId x = add_f32_tensor(fn, "x", {1, 16});
        TensorId y1 = add_f32_tensor(fn, "y1", {1, 8});
        TensorId y2 = add_f32_tensor(fn, "y2", {1, 8});
        fn.input_ids = {x}; fn.output_ids = {y1, y2};
        OpNode e1; e1.op = "e8_linear"; e1.inputs = {x}; e1.outputs = {y1};
        e1.weights["fwht_signs"] = s1; json_set(e1.attrs, "fwht_block_size", make_json_int(16));
        OpNode e2; e2.op = "e8_linear"; e2.inputs = {x}; e2.outputs = {y2};
        e2.weights["fwht_signs"] = s2; json_set(e2.attrs, "fwht_block_size", make_json_int(16));
        fn.append_op(e1); fn.append_op(e2);
        mod.functions = {fn}; mod.weights = ws;

        auto pipe = pass_reg.parse_pipeline("shared-fwht,weight-dedup");
        CHECK(pipe.has_value());
        auto rep = pipe->run(mod, tti, wl, true, op_reg);
        CHECK(rep.has_value());
        bool found_fwht = false;
        for (OpId oid : mod.functions[0].op_order) {
            if (mod.functions[0].get_op(oid)->op == "shared_fwht") found_fwht = true;
        }
        CHECK(found_fwht);
    }

    // 4b. Weight deduplication across v2 bundle functions
    {
        WeightStore ws;
        auto data = rand_vec(64, 77);
        std::string w1 = add_f32_weight(ws, "dup_a", data, {8, 8});
        std::string w2 = add_f32_weight(ws, "dup_b", data, {8, 8});
        add_f32_weight(ws, "unused_c", rand_vec(32, 78), {4, 8});
        CHECK(ws.tensors.size() == 3);

        IRModule mod; mod.version = 2;
        IRFunction f1; f1.name = "f1";
        TensorId x1 = add_f32_tensor(f1, "x", {1, 8}); TensorId y1 = add_f32_tensor(f1, "y", {1, 8});
        f1.input_ids = {x1}; f1.output_ids = {y1};
        OpNode o1; o1.op = "linear"; o1.inputs = {x1}; o1.outputs = {y1}; o1.weights["weight"] = w1;
        f1.append_op(o1);
        IRFunction f2; f2.name = "f2";
        TensorId x2 = add_f32_tensor(f2, "x", {1, 8}); TensorId y2 = add_f32_tensor(f2, "y", {1, 8});
        f2.input_ids = {x2}; f2.output_ids = {y2};
        OpNode o2; o2.op = "linear"; o2.inputs = {x2}; o2.outputs = {y2}; o2.weights["weight"] = w2;
        f2.append_op(o2);
        mod.functions = {f1, f2}; mod.weights = ws;

        auto pipe = pass_reg.parse_pipeline("weight-dedup");
        CHECK(pipe.has_value());
        CHECK(pipe->run(mod, tti, wl, true, op_reg).has_value());
        CHECK(mod.weights->tensors.size() == 1);
    }

    // 4c. Linear-fusion exact runtime parity
    {
        WeightStore ws;
        std::string w1 = add_f32_weight(ws, "lf_w1", rand_vec(16 * 8, 50), {16, 8});
        std::string w2 = add_f32_weight(ws, "lf_w2", rand_vec(8 * 16, 51), {8, 16});
        IRModule mod; mod.version = 2;
        IRFunction fn; fn.name = "main";
        TensorId x = add_f32_tensor(fn, "x", {1, 8});
        TensorId m = add_f32_tensor(fn, "m", {1, 16});
        TensorId y = add_f32_tensor(fn, "y", {1, 8});
        fn.input_ids = {x}; fn.output_ids = {y};
        OpNode o1; o1.op = "linear"; o1.inputs = {x}; o1.outputs = {m}; o1.weights["weight"] = w1;
        OpNode o2; o2.op = "linear"; o2.inputs = {m}; o2.outputs = {y}; o2.weights["weight"] = w2;
        fn.append_op(o1); fn.append_op(o2);
        CHECK(fn.plan_arena(true).has_value());
        mod.functions = {fn}; mod.weights = ws;

        auto xd = rand_vec(8, 52);
        std::vector<float> xf(xd.begin(), xd.end());
        auto ref = run_session(mod, "x", xf, {1, 8}, "y");
        auto pipe = pass_reg.parse_pipeline("linear-fusion,arena-plan");
        CHECK(pipe.has_value());
        CHECK(pipe->run(mod, tti, wl, true, op_reg).has_value());
        CHECK(mod.functions[0].live_op_count() == 1);
        auto opt = run_session(mod, "x", xf, {1, 8}, "y");
        CHECK(max_abs_diff(ref, opt) < 1e-4f);
    }
}

// =========================================================================
// Test 5: Full Extensibility (Custom Op, Analysis, Pass, Guard, Bisect, Target, RD Solver)
// =========================================================================

struct CustomTagAnalysis {
    static constexpr std::string_view id() { return "custom_op_count"; }
    static size_t compute(const IRFunction& fn, const WeightStore*, const TargetTransformInfo&, const WorkloadSpec&) {
        return fn.live_op_count();
    }
};

void test_extensibility_and_bisect_and_solver() {
    auto op_reg = OpRegistry::make_default();
    op_reg.register_op(OpSpec{"my_custom_op", {"mco"}, to_bits(OpTraits::Pure), {}, {}});
    CHECK(op_reg.has_trait("mco", OpTraits::Pure));

    auto target_reg = TargetRegistry::make_default();
    auto reg_res = target_reg.register_target_from_json(
        R"({"name":"edge_npu","inherits":"apple_m4_cpu","backend":"custom","launch_overhead_us":2.0,"supports_fused_act":true})"
    );
    CHECK(reg_res.has_value() && *reg_res == "edge_npu");
    TargetTransformInfo tti(*target_reg.find("edge_npu"), op_reg);

    // Custom Analysis caching & invalidation
    IRFunction fn;
    fn.name = "ext";
    TensorId x = add_f32_tensor(fn, "x", {1, 4});
    TensorId y = add_f32_tensor(fn, "y", {1, 4});
    fn.input_ids = {x}; fn.output_ids = {y};
    OpNode o; o.op = "my_custom_op"; o.inputs = {x}; o.outputs = {y};
    fn.append_op(o);
    AnalysisManager am;
    WorkloadSpec wl{1, OptObjective::Latency};
    CHECK(am.get<CustomTagAnalysis>(fn, nullptr, tti, wl) == 1);
    CHECK(am.get<CustomTagAnalysis>(fn, nullptr, tti, wl) == 1);
    CHECK(am.hits() == 1 && am.misses() == 1);
    am.invalidate(PreservedAnalyses::all());
    CHECK(am.get<CustomTagAnalysis>(fn, nullptr, tti, wl) == 1);
    CHECK(am.hits() == 2);
    am.invalidate(PreservedAnalyses::none());
    CHECK(am.get<CustomTagAnalysis>(fn, nullptr, tti, wl) == 1);
    CHECK(am.misses() == 2);

    // CostGuardedPass automatic rollback on regression
    PassPipeline guarded_pipe;
    auto bad_bloat_pass = make_function_pass("bloat", [](IRFunction& f, PassContext&) -> std::expected<PreservedAnalyses, std::string> {
        TensorId out = f.output_ids[0];
        TensorId mid = add_f32_tensor(f, "mid_bloat", {1, 4});
        OpNode sc; sc.op = "scale"; sc.inputs = {out}; sc.outputs = {mid};
        json_set(sc.attrs, "alpha", make_json_double(1.0));
        f.append_op(sc);
        f.output_ids[0] = mid;
        return PreservedAnalyses::none();
    });
    PipelineStep inner;
    inner.kind = PipelineStep::Kind::Function;
    inner.label = "bloat";
    inner.fn_pass = bad_bloat_pass;
    guarded_pipe.add_cost_guarded(inner);

    IRModule mod; mod.version = 2; mod.functions = {fn};
    auto grep = guarded_pipe.run(mod, tti, wl, true, op_reg);
    CHECK(grep.has_value());
    CHECK(mod.functions[0].live_op_count() == 1); // rolled back!
    CHECK(grep->passes[0].rolled_back == true);

    // Auto-bisect pinpoints faulty pass index 1
    PassPipeline bpipe;
    bpipe.add_function_pass(make_function_pass("good0", [](IRFunction&, PassContext&) { return PreservedAnalyses::all(); }));
    bpipe.add_function_pass(make_function_pass("culprit", [](IRFunction& f, PassContext&) -> std::expected<PreservedAnalyses, std::string> {
        f.get_op(f.op_order[0])->op = "broken_op";
        return PreservedAnalyses::none();
    }));
    bpipe.add_function_pass(make_function_pass("good2", [](IRFunction&, PassContext&) { return PreservedAnalyses::all(); }));
    IRModule bmod; bmod.version = 2; bmod.functions = {fn};
    auto br = bisect_pipeline(bmod, bpipe, tti, wl, [](const IRModule& m) {
        return m.functions[0].get_op(m.functions[0].op_order[0])->op == "my_custom_op";
    }, op_reg);
    CHECK(br.found);
    CHECK(br.failing_step_index == 1);
    CHECK(br.failing_pass_name == "culprit");

    // Unified Global Multi-Pass Cost-Distortion Solver (budget mode & distortion mode)
    std::string req = R"({
      "objective": "latency",
      "budget_cost": 15.0,
      "sites": [
        {"name": "layer0", "weight": 1.0, "options": [
          {"option_id": "drop", "pass_name": "depth", "cost_latency_us": 2.0, "cost_bytes": 10, "distortion": 0.9},
          {"option_id": "affine", "pass_name": "affine_bypass", "cost_latency_us": 6.0, "cost_bytes": 50, "distortion": 0.15},
          {"option_id": "e8", "pass_name": "quant", "cost_latency_us": 10.0, "cost_bytes": 100, "distortion": 0.02}
        ]},
        {"name": "layer1", "weight": 1.0, "options": [
          {"option_id": "drop", "pass_name": "depth", "cost_latency_us": 2.0, "cost_bytes": 10, "distortion": 0.4},
          {"option_id": "affine", "pass_name": "affine_bypass", "cost_latency_us": 6.0, "cost_bytes": 50, "distortion": 0.12},
          {"option_id": "e8", "pass_name": "quant", "cost_latency_us": 10.0, "cost_bytes": 100, "distortion": 0.03}
        ]}
      ]
    })";
    auto sol_j = solve_global_rd_json(req, false);
    CHECK(sol_j.has_value());
    kiri::json::Value sj;
    kiri::Str perr;
    CHECK(kiri::json::parse(*sol_j, sj, perr));
    CHECK(sj.get_bool("feasible", false));
    CHECK(sj.get_double("total_cost", 999.0) <= 15.0 + 1e-9);
    // Optimal within budget=15: layer0=e8(10,0.02) + layer1=drop(2,0.40) -> cost 12, dist 0.42
    // vs layer0=affine(6,0.15) + layer1=affine(6,0.12) -> cost 12, dist 0.27 (BEST!)
    CHECK(sj.find("selected_option_ids")->get_string("layer0") == "affine");
    CHECK(sj.find("selected_option_ids")->get_string("layer1") == "affine");
}

// =========================================================================
// Test 6: Unified C ABI smoke check (`kiri_optimizer.h`)
// =========================================================================

void test_c_abi() {
    CHECK(kiri_opt_abi_version() == KIRI_OPTIMIZER_ABI_VERSION);
    KiriOptimizer* c = kiri_opt_create();
    CHECK(c != nullptr);
    char* passes = kiri_opt_list_passes_json(c);
    char* targets = kiri_opt_list_targets_json(c);
    CHECK(passes != nullptr && std::strstr(passes, "horizontal-linear-fuse") != nullptr);
    CHECK(targets != nullptr && std::strstr(targets, "apple_m4_cpu") != nullptr);
    double lat = 0.0;
    CHECK(kiri_opt_estimate_linear_latency_us(c, "apple_m4_cpu", 256, 256, 4.0, 1, 64, 1, 1, &lat, nullptr) == 0);
    CHECK(lat > 0.0);
    kiri_opt_free_buffer(passes);
    kiri_opt_free_buffer(targets);
    kiri_opt_destroy(c);
}

// =========================================================================
// Test 7: Unified Vertical Orchestrator (Analyses + Cache + Invalidation + Fixpoint)
// =========================================================================

struct MockModelState {
    int raw_sites_runs = 0;
    int pgo_runs = 0;
    int fold_runs = 0;
    int depth_runs = 0;
    int iter_budget = 2;
    double score = 1.0;
    double saved_score = 1.0;
    std::map<int64_t, double> snapshots;
    int64_t next_snap = 1;
    std::string bridge_graph_path;
    std::string bridge_weights_path;
};

int mock_analysis_fn(const char* name, const char*, char**, void* ud) {
    auto* st = static_cast<MockModelState*>(ud);
    if (std::strcmp(name, "raw_sites") == 0) ++st->raw_sites_runs;
    if (std::strcmp(name, "pgo_neurons") == 0) ++st->pgo_runs;
    return 0;
}

int mock_pass_fn(const char* name, const char*, int* out_changed, char** out_metrics, char**, char**, void* ud) {
    auto* st = static_cast<MockModelState*>(ud);
    std::string p(name);
    if (p == "constant_folding") {
        ++st->fold_runs;
        if (st->iter_budget > 0) {
            --st->iter_budget;
            st->score *= 0.9;
            *out_changed = 1;
        } else {
            *out_changed = 0;
        }
        return 0;
    }
    if (p == "depth_pruning") {
        ++st->depth_runs;
        st->score *= 0.8;
        *out_changed = 1;
        return 0;
    }
    if (p == "worsen_pass") {
        st->score = 5.0; // worse than before!
        *out_changed = 1;
        return 0;
    }
    if (p == "export_graph") {
        std::string j = "{\"__graph_path__\":\"" + st->bridge_graph_path +
                        "\",\"__weights_path__\":\"" + st->bridge_weights_path + "\"}";
        *out_metrics = static_cast<char*>(std::malloc(j.size() + 1));
        std::memcpy(*out_metrics, j.c_str(), j.size() + 1);
        *out_changed = 1;
        return 0;
    }
    *out_changed = 0;
    return 0;
}

int mock_snap_fn(int action, int64_t* handle_io, double* out_score, char**, void* ud) {
    auto* st = static_cast<MockModelState*>(ud);
    if (action == 0) {
        int64_t h = st->next_snap++;
        st->snapshots[h] = st->score;
        *handle_io = h;
        *out_score = st->score;
        return 0;
    }
    if (action == 1) {
        st->score = st->snapshots[*handle_io];
        return 0;
    }
    if (action == 2) {
        st->snapshots.erase(*handle_io);
        return 0;
    }
    if (action == 3) {
        *out_score = st->score;
        return 0;
    }
    return -1;
}

void test_vertical_orchestrator_analyses_and_fixpoint() {
    UnifiedOrchestrator orch;
    MockModelState st;
    orch.analyses.register_provider("raw_sites", mock_analysis_fn, &st);
    orch.analyses.register_provider("pgo_neurons", mock_analysis_fn, &st);

    CHECK(orch.register_model_pass(
        UnifiedPassSpec{"constant_folding", {"const_fold"}, PassDomain::Model, "graph_cleanup", 1, false, false,
                        "fold constants", {"raw_sites", "pgo_neurons"}, {"pgo_neurons"}},
        mock_pass_fn, &st).has_value());
    CHECK(orch.register_model_pass(
        UnifiedPassSpec{"depth_pruning", {"depth"}, PassDomain::Model, "structure", 3, true, false,
                        "drop blocks", {"raw_sites"}, {"raw_sites", "pgo_neurons"}},
        mock_pass_fn, &st).has_value());

    // Canonical planning should sort depth_pruning after constant_folding and predict reuse/recompute
    auto plan = orch.plan_canonical({"depth", "const_fold"});
    CHECK(plan.has_value() && plan->size() == 2);
    CHECK((*plan)[0].name == "constant_folding");
    CHECK((*plan)[1].name == "depth_pruning");
    CHECK((*plan)[1].will_reuse_analyses.size() == 1);

    std::optional<IRModule> active_mod;
    WorkloadSpec wl{1, OptObjective::Latency};
    auto rep = orch.run_vertical(
        "fixpoint<max_iters=5>(constant_folding), depth_pruning, constant_folding",
        "apple_m4_cpu", wl, active_mod, false, true
    );
    CHECK(rep.has_value());
    // fixpoint runs fold 3 times (2 changes + 1 noop), then depth invalidates raw_sites & pgo, then final fold runs once
    CHECK(st.fold_runs == 4);
    CHECK(st.depth_runs == 1);
    CHECK(st.raw_sites_runs == 2); // initial + recomputed after depth_pruning!
    CHECK(st.pgo_runs == 4);       // recomputed each time constant_folding invalidated it
    CHECK(rep->analysis_hits > 0);
}

// =========================================================================
// Test 8: Guarded Model Rollback & Vertical Model -> Bridge -> Graph O3
// =========================================================================

void test_vertical_guarded_rollback_and_bridge() {
    UnifiedOrchestrator orch;
    MockModelState st;
    orch.set_snapshot_handler(mock_snap_fn, &st);
    orch.analyses.register_provider("raw_sites", mock_analysis_fn, &st);

    // Prepare tiny Graph IR on disk for the export_graph bridge pass
    auto tmp = std::filesystem::temp_directory_path() / "kiri_opt_bridge_test";
    std::filesystem::create_directories(tmp);
    IRModule seed;
    seed.version = 2;
    IRFunction fn;
    fn.name = "main";
    TensorId x = add_f32_tensor(fn, "x", {1, 4});
    TensorId t1 = add_f32_tensor(fn, "t1", {1, 4});
    TensorId y = add_f32_tensor(fn, "y", {1, 4});
    fn.input_ids = {x}; fn.output_ids = {y};
    OpNode s1; s1.op = "scale"; s1.inputs = {x}; s1.outputs = {t1}; json_set(s1.attrs, "alpha", make_json_double(2.0));
    OpNode s2; s2.op = "scale"; s2.inputs = {t1}; s2.outputs = {y}; json_set(s2.attrs, "alpha", make_json_double(0.5));
    fn.append_op(s1); fn.append_op(s2);
    seed.functions = {fn};
    seed.weights = WeightStore{};
    CHECK(seed.save_to_files(tmp, true).has_value());
    st.bridge_graph_path = (tmp / "kiri_graph.json").string();
    st.bridge_weights_path = (tmp / "model.safetensors").string();

    CHECK(orch.register_model_pass(
        UnifiedPassSpec{"worsen_pass", {}, PassDomain::Model, "structure", 5, true, false,
                        "regresses metric", {}, {}},
        mock_pass_fn, &st).has_value());
    CHECK(orch.register_model_pass(
        UnifiedPassSpec{"export_graph", {}, PassDomain::Bridge, "bridge", 50, false, false,
                        "bridge model to Graph IR", {}, {}},
        mock_pass_fn, &st).has_value());

    std::optional<IRModule> active_mod;
    WorkloadSpec wl{1, OptObjective::Latency};
    auto rep = orch.run_vertical(
        "guarded(worsen_pass), export_graph, O3",
        "apple_m4_cpu", wl, active_mod, true, true
    );
    CHECK(rep.has_value());
    CHECK(std::abs(st.score - 1.0) < 1e-12); // worsen_pass was automatically rolled back!
    CHECK(rep->steps[0].rolled_back == true);
    CHECK(active_mod.has_value());
    // Graph O3 eliminated scale(0.5 * 2.0) == scale(1.0) -> 0 ops!
    CHECK(active_mod->functions[0].live_op_count() == 0);
    std::filesystem::remove_all(tmp);
}

// =========================================================================
// Test 9: PGO Safetensors Roundtrip + graph-const-fold + width-carve + e8_2p0
// =========================================================================

void test_pgo_roundtrip_and_native_quant_passes() {
    auto op_reg = OpRegistry::make_default();
    auto target_reg = TargetRegistry::global();
    PatternRegistry pat_reg;
    PassRegistry pass_reg;
    register_builtin_passes(pass_reg, pat_reg);
    TargetTransformInfo tti(*target_reg.find("apple_m4_cpu"), op_reg);
    WorkloadSpec wl{4, OptObjective::Latency};

    // Build synthetic 2-layer MLP: linear(32->64) -> silu -> linear(64->32)
    WeightStore ws;
    auto w1_vals = rand_vec(64 * 32, 101);
    auto b1_vals = rand_vec(64, 102);
    // Make 4 channels strictly constant (zero weight row, fixed bias)
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 32; ++c) w1_vals[static_cast<size_t>(r * 32 + c)] = 0.0;
        b1_vals[static_cast<size_t>(r)] = 1.25;
    }
    auto w2_vals = rand_vec(32 * 64, 103);
    auto b2_vals = rand_vec(32, 104);

    std::string wk1 = add_f32_weight(ws, "up.weight", w1_vals, {64, 32});
    std::string bk1 = add_f32_weight(ws, "up.bias", b1_vals, {64});
    std::string wk2 = add_f32_weight(ws, "down.weight", w2_vals, {32, 64});
    std::string bk2 = add_f32_weight(ws, "down.bias", b2_vals, {32});

    IRModule mod;
    mod.version = 2;
    IRFunction fn;
    fn.name = "main";
    TensorId x = add_f32_tensor(fn, "x", {1, 4, 32});
    TensorId h = add_f32_tensor(fn, "h", {1, 4, 64});
    TensorId a = add_f32_tensor(fn, "a", {1, 4, 64});
    TensorId y = add_f32_tensor(fn, "y", {1, 4, 32});
    fn.input_ids = {x};
    fn.output_ids = {y};

    OpNode o1; o1.op = "linear"; o1.inputs = {x}; o1.outputs = {h};
    o1.weights["weight"] = wk1; o1.weights["bias"] = bk1;
    OpNode o2; o2.op = "silu"; o2.inputs = {h}; o2.outputs = {a};
    OpNode o3; o3.op = "linear"; o3.inputs = {a}; o3.outputs = {y};
    o3.weights["weight"] = wk2; o3.weights["bias"] = bk2;
    fn.append_op(o1); fn.append_op(o2); fn.append_op(o3);
    CHECK(fn.plan_arena(true).has_value());
    mod.functions = {fn};
    mod.weights = ws;

    // Build matching PgoProfile and verify safetensors roundtrip
    PgoProfile pgo;
    OpPgoStats up_st;
    up_st.key = "up.weight";
    up_st.dim = 32;
    up_st.out_dim = 64;
    up_st.gram.assign(32 * 32, 0.0);
    for (int i = 0; i < 32; ++i) up_st.gram[static_cast<size_t>(i * 32 + i)] = 1.0;
    up_st.out_mean.assign(64, 0.0);
    up_st.out_var.assign(64, 1.0);
    up_st.out_rms.assign(64, 1.0);
    for (int r = 0; r < 4; ++r) {
        up_st.out_mean[static_cast<size_t>(r)] = 1.25;
        up_st.out_var[static_cast<size_t>(r)] = 0.0;
        up_st.out_rms[static_cast<size_t>(r)] = 1.25;
    }
    pgo.stats["up.weight"] = up_st;

    auto pgo_bytes = pgo.serialize_safetensors(KIRI_DTYPE_F32);
    CHECK(pgo_bytes.has_value());
    auto pgo_rt = PgoProfile::load_safetensors_memory(*pgo_bytes);
    CHECK(pgo_rt.has_value());
    CHECK(pgo_rt->find_by_key("up.weight") != nullptr);
    CHECK(pgo_rt->find_by_key("up.weight")->has_gram());

    // Multi-function v2 & wrapper-flattened PGO key matching
    PgoProfile v2_pgo;
    for (const char* k : {
        "encoder.blocks.0.expand.weight",
        "encoder.blocks.0.attention.qkv.weight",
        "acoustic_stack.blocks.0.attention.qkv.weight",
    }) {
        OpPgoStats s;
        s.key = k;
        s.dim = 4;
        v2_pgo.stats[k] = s;
    }
    {
        IRFunction fn_te; fn_te.name = "text_encoder";
        OpNode op_exp; op_exp.weights["weight"] = "text_encoder.encoder.blocks.0.expand.weight";
        OpNode op_qkv; op_qkv.weights["weight"] = "text_encoder.encoder.blocks.0.qkv.weight";
        const auto* h1 = v2_pgo.find_for_op(op_exp, &fn_te);
        const auto* h2 = v2_pgo.find_for_op(op_qkv, &fn_te);
        CHECK(h1 != nullptr && h1->key == "encoder.blocks.0.expand.weight");
        CHECK(h2 != nullptr && h2->key == "encoder.blocks.0.attention.qkv.weight");
        IRFunction fn_ac; fn_ac.name = "acoustic_stack";
        OpNode op_ac_qkv; op_ac_qkv.weights["weight"] = "acoustic_stack.blocks.0.qkv.weight";
        const auto* h3 = v2_pgo.find_for_op(op_ac_qkv, &fn_ac);
        CHECK(h3 != nullptr && h3->key == "acoustic_stack.blocks.0.attention.qkv.weight");
    }

    mod.pgo = std::make_shared<PgoProfile>(std::move(*pgo_rt));

    auto pipe = pass_reg.parse_pipeline(
        "graph-const-fold,graph-width-carve<budget=0.75;align=8>,"
        "graph-quantize<mode=e8_2p0;group_size=32;use_obq=1;use_fwht=1;min_elements=64>,O3"
    );
    CHECK(pipe.has_value());
    auto rep = pipe->run(mod, tti, wl, true, op_reg);
    CHECK(rep.has_value() && rep->verified);

    // Run in real kiri-runtime with zero runtime allocations
    auto xd = rand_vec(4 * 32, 105);
    std::vector<float> xf(xd.begin(), xd.end());
    uint64_t allocs = 999;
    auto out = run_session(mod, "x", xf, {1, 4, 32}, "y", &allocs);
    CHECK(allocs == 0);
    CHECK(out.size() == 4 * 32);
    for (float v : out) CHECK(std::isfinite(v));
}

// =========================================================================
// Test 10: E8 LRQ + Glob Rules + Multi-Function v2 Shared-Weight Quantization
// =========================================================================

void test_e8_lrq_rules_and_multifn_v2_sharing() {
    auto op_reg = OpRegistry::make_default();
    auto target_reg = TargetRegistry::global();
    PatternRegistry pat_reg;
    PassRegistry pass_reg;
    register_builtin_passes(pass_reg, pat_reg);
    TargetTransformInfo tti(*target_reg.find("apple_m4_cpu"), op_reg);
    WorkloadSpec wl{4, OptObjective::Latency};

    auto make_mod = [&]() {
        WeightStore ws;
        std::string wk_shared = add_f32_weight(ws, "shared.weight", rand_vec(32 * 32, 201), {32, 32});
        std::string wk_head   = add_f32_weight(ws, "head.weight",   rand_vec(32 * 32, 202), {32, 32});

        IRModule mod;
        mod.version = 2;
        mod.weights = ws;

        // fn0: x -> shared -> head -> y
        IRFunction fn0; fn0.name = "fn0";
        TensorId x0 = add_f32_tensor(fn0, "x", {1, 4, 32});
        TensorId m0 = add_f32_tensor(fn0, "m", {1, 4, 32});
        TensorId y0 = add_f32_tensor(fn0, "y", {1, 4, 32});
        fn0.input_ids = {x0}; fn0.output_ids = {y0};
        OpNode o1; o1.op = "linear"; o1.inputs = {x0}; o1.outputs = {m0}; o1.weights["weight"] = wk_shared;
        OpNode o2; o2.op = "linear"; o2.inputs = {m0}; o2.outputs = {y0}; o2.weights["weight"] = wk_head;
        fn0.append_op(o1); fn0.append_op(o2);
        CHECK(fn0.plan_arena(true).has_value());

        // fn1: x -> shared -> y (shares `shared.weight` with fn0!)
        IRFunction fn1; fn1.name = "fn1";
        TensorId x1 = add_f32_tensor(fn1, "x", {1, 4, 32});
        TensorId y1 = add_f32_tensor(fn1, "y", {1, 4, 32});
        fn1.input_ids = {x1}; fn1.output_ids = {y1};
        OpNode o3; o3.op = "linear"; o3.inputs = {x1}; o3.outputs = {y1}; o3.weights["weight"] = wk_shared;
        fn1.append_op(o3);
        CHECK(fn1.plan_arena(true).has_value());

        mod.functions = {fn0, fn1};
        return mod;
    };

    auto xd = rand_vec(4 * 32, 203);
    std::vector<float> xf(xd.begin(), xd.end());

    // Reference dense output on fn0
    IRModule m_ref = make_mod();
    IRModule m_ref0 = m_ref; m_ref0.version = 2; m_ref0.functions = {m_ref.functions[0]};
    auto ref = run_session(m_ref0, "x", xf, {1, 4, 32}, "y");

    // E8 2.0 WITHOUT LRQ
    IRModule m_nolrq = make_mod();
    auto p_no = pass_reg.parse_pipeline("graph-quantize<mode=e8_2p0;group_size=32;lrq_rank=0;rules=head.*:fp16;min_elements=64>,O3");
    CHECK(p_no.has_value());
    CHECK(p_no->run(m_nolrq, tti, wl, true, op_reg).has_value());
    // Verify shared weight quantized ONCE and reused bit-identically across fn0 & fn1
    CHECK(m_nolrq.functions[0].get_op(0)->op == "e8_linear");
    CHECK(m_nolrq.functions[1].get_op(0)->op == "e8_linear");
    CHECK(m_nolrq.functions[0].get_op(0)->weights.at("codes") == m_nolrq.functions[1].get_op(0)->weights.at("codes"));
    // Verify glob rule kept head.weight dense linear
    CHECK(m_nolrq.functions[0].get_op(1)->op == "linear");

    IRModule m_no0 = m_nolrq; m_no0.version = 2; m_no0.functions = {m_nolrq.functions[0]};
    uint64_t a0 = 999;
    auto out_no = run_session(m_no0, "x", xf, {1, 4, 32}, "y", &a0);
    CHECK(a0 == 0);

    // E8 2.0 WITH LRQ rank=8
    IRModule m_lrq = make_mod();
    auto p_lrq = pass_reg.parse_pipeline("graph-quantize<mode=2bit;group_size=32;lrq_rank=8;rules=head.*:fp16;min_elements=64>,O3");
    CHECK(p_lrq.has_value());
    CHECK(p_lrq->run(m_lrq, tti, wl, true, op_reg).has_value());
    CHECK(m_lrq.functions[0].get_op(0)->weights.contains("lrq_u"));
    CHECK(m_lrq.functions[0].get_op(0)->weights.at("lrq_u") == m_lrq.functions[1].get_op(0)->weights.at("lrq_u"));

    IRModule m_lrq0 = m_lrq; m_lrq0.version = 2; m_lrq0.functions = {m_lrq.functions[0]};
    uint64_t a1 = 999;
    auto out_lrq = run_session(m_lrq0, "x", xf, {1, 4, 32}, "y", &a1);
    CHECK(a1 == 0);

    auto l2_err = [&](const std::vector<float>& a, const std::vector<float>& b) {
        double s = 0.0;
        for (size_t i = 0; i < a.size(); ++i) { double d = a[i] - b[i]; s += d * d; }
        return std::sqrt(s);
    };
    double e_no = l2_err(ref, out_no);
    double e_lrq = l2_err(ref, out_lrq);
    CHECK(e_lrq < e_no);
}

// =========================================================================
// Test 11: TargetRegistry short backend aliases & apple_m4_metal preset
// =========================================================================

void test_target_aliases_and_metal_preset() {
    auto target_reg = TargetRegistry::make_default();
    const auto* m4_metal = target_reg.find("apple_m4_metal");
    CHECK(m4_metal != nullptr);
    CHECK(m4_metal->backend == BackendKind::Metal);
    CHECK(m4_metal->name == "apple_m4_metal");

    const auto* t_cuda = target_reg.find("cuda");
    const auto* t_metal = target_reg.find("metal");
    const auto* t_cpu = target_reg.find("cpu");
    const auto* t_webgpu = target_reg.find("webgpu");
    const auto* t_wasm = target_reg.find("wasm");
    CHECK(t_cuda != nullptr && t_cuda->name == "rtx_5090");
    CHECK(t_metal != nullptr && t_metal->name == "apple_m4_metal");
    CHECK(t_cpu != nullptr && t_cpu->name == "apple_m4_cpu");
    CHECK(t_webgpu != nullptr && t_webgpu->name == "webgpu_m4");
    CHECK(t_wasm != nullptr && t_wasm->name == "wasm_simd128");
}

// =========================================================================
// Test 12: Vertical Passes — Tied Embed/LMHead, Auto-FP16, Conv1d Opt, Block Bypass
// =========================================================================

void test_vertical_passes_embed_mixed_conv1d_bypass() {
    auto op_reg = OpRegistry::make_default();
    auto target_reg = TargetRegistry::global();
    PatternRegistry pat_reg;
    PassRegistry pass_reg;
    register_builtin_passes(pass_reg, pat_reg);
    TargetTransformInfo tti(*target_reg.find("apple_m4_cpu"), op_reg);
    WorkloadSpec wl{4, OptObjective::Latency};

    // 1. Tied Embedding + LM Head W4 quantization (single shared buffer)
    {
        WeightStore ws;
        std::string tie_k = add_f32_weight(ws, "embed.weight", rand_vec(64 * 32, 301), {64, 32});
        std::string mid_k = add_f32_weight(ws, "mid.weight", rand_vec(32 * 32, 302), {32, 32});

        IRModule mod; mod.version = 2; mod.weights = ws;
        IRFunction fn; fn.name = "main";
        TensorNode id_tn; id_tn.name = "ids"; id_tn.dtype = KIRI_DTYPE_I64; id_tn.shape = {1, 4}; id_tn.recompute_bytes();
        TensorId ids = fn.add_tensor(std::move(id_tn));
        TensorId h0 = add_f32_tensor(fn, "h0", {1, 4, 32});
        TensorId h1 = add_f32_tensor(fn, "h1", {1, 4, 32});
        TensorId logits = add_f32_tensor(fn, "logits", {1, 4, 64});
        fn.input_ids = {ids}; fn.output_ids = {logits};
        OpNode e_op; e_op.op = "embedding"; e_op.inputs = {ids}; e_op.outputs = {h0}; e_op.weights["weight"] = tie_k;
        OpNode m_op; m_op.op = "linear"; m_op.inputs = {h0}; m_op.outputs = {h1}; m_op.weights["weight"] = mid_k;
        OpNode l_op; l_op.op = "linear"; l_op.inputs = {h1}; l_op.outputs = {logits}; l_op.weights["weight"] = tie_k;
        fn.append_op(e_op); fn.append_op(m_op); fn.append_op(l_op);
        mod.functions = {fn};

        auto pipe = pass_reg.parse_pipeline("graph-quantize-embed<mode=4bit;group_size=32;min_elements=64>,weight-dedup,O3");
        CHECK(pipe.has_value());
        auto rep = pipe->run(mod, tti, wl, true, op_reg);
        CHECK(rep.has_value() && rep->verified);
        const OpNode* e_after = mod.functions[0].get_op(0);
        const OpNode* l_after = mod.functions[0].get_op(2);
        CHECK(e_after->op == "embedding" && l_after->op == "w4_linear");
        CHECK(e_after->weights.at("qweight") == l_after->weights.at("qweight"));
        CHECK(e_after->weights.at("scales") == l_after->weights.at("scales"));
        CHECK(!mod.weights->contains("embed.weight")); // GC'd by weight-dedup!
        CHECK(mod.weights->find(e_after->weights.at("qweight"))->dtype == KIRI_DTYPE_U8);
    }

    // 2. PGO-guarded Automatic Mixed-Precision (keeps high-absmax & rms_norm & I/O in F32)
    {
        WeightStore ws;
        std::string g_k = add_f32_weight(ws, "norm.weight", rand_vec(16, 310), {16});
        std::string w_safe = add_f32_weight(ws, "safe.weight", rand_vec(16 * 16, 311), {16, 16});
        std::string w_hot = add_f32_weight(ws, "hot.weight", rand_vec(16 * 16, 312), {16, 16});

        PgoProfile pgo;
        OpPgoStats hot_st; hot_st.key = "hot.weight"; hot_st.in_absmax = 50000.0;
        pgo.stats["hot.weight"] = hot_st;
        OpPgoStats safe_st; safe_st.key = "safe.weight"; safe_st.in_absmax = 12.0; safe_st.out_absmax = 18.0;
        pgo.stats["safe.weight"] = safe_st;

        IRModule mod; mod.version = 2; mod.weights = ws;
        mod.pgo = std::make_shared<PgoProfile>(std::move(pgo));
        IRFunction fn; fn.name = "main";
        TensorId x = add_f32_tensor(fn, "x", {1, 4, 16});
        TensorId xn = add_f32_tensor(fn, "xn", {1, 4, 16});
        TensorId hs = add_f32_tensor(fn, "hs", {1, 4, 16});
        TensorId y = add_f32_tensor(fn, "y", {1, 4, 16});
        fn.input_ids = {x}; fn.output_ids = {y};
        OpNode o_norm; o_norm.op = "rms_norm"; o_norm.inputs = {x}; o_norm.outputs = {xn}; o_norm.weights["weight"] = g_k;
        json_set(o_norm.attrs, "eps", make_json_double(1e-5));
        OpNode o_safe; o_safe.op = "linear"; o_safe.inputs = {xn}; o_safe.outputs = {hs}; o_safe.weights["weight"] = w_safe;
        OpNode o_hot; o_hot.op = "linear"; o_hot.inputs = {hs}; o_hot.outputs = {y}; o_hot.weights["weight"] = w_hot;
        fn.append_op(o_norm); fn.append_op(o_safe); fn.append_op(o_hot);
        mod.functions = {fn};

        auto pipe = pass_reg.parse_pipeline("graph-mixed-precision<keep_io_f32=1;fp16_safe_max=16384>,O3");
        CHECK(pipe.has_value());
        auto rep = pipe->run(mod, tti, wl, true, op_reg);
        CHECK(rep.has_value() && rep->verified);

        bool saw_f16_safe = false, saw_f32_hot = false, saw_f32_norm = false;
        for (OpId oid : mod.functions[0].op_order) {
            const auto* op = mod.functions[0].get_op(oid);
            if (!op) continue;
            const auto* otn = mod.functions[0].get_tensor(op->outputs[0]);
            if (op->op == "rms_norm") saw_f32_norm = (otn->dtype == KIRI_DTYPE_F32);
            if (op->weights.contains("weight") && op->weights.at("weight").starts_with("safe.weight"))
                saw_f16_safe = (otn->dtype == KIRI_DTYPE_F16);
            if (op->weights.contains("weight") && op->weights.at("weight").starts_with("hot.weight"))
                saw_f32_hot = (otn->dtype == KIRI_DTYPE_F32);
        }
        CHECK(saw_f32_norm && saw_f16_safe && saw_f32_hot);
        CHECK(mod.functions[0].get_tensor(mod.functions[0].output_ids[0])->dtype == KIRI_DTYPE_F32);

        auto xd = rand_vec(4 * 16, 315);
        std::vector<float> xf(xd.begin(), xd.end());
        uint64_t allocs = 999;
        auto out = run_session(mod, "x", xf, {1, 4, 16}, "y", &allocs);
        CHECK(allocs == 0 && out.size() == 4 * 16);
        for (float v : out) CHECK(std::isfinite(v));
    }

    // 3. Conv1d pointwise lowering + channel pruning + W8 quantization + runtime parity
    {
        WeightStore ws;
        std::string cu = add_f32_weight(ws, "c_up.weight", rand_vec(32 * 16 * 1, 320), {32, 16, 1});
        std::string cd = add_f32_weight(ws, "c_dn.weight", rand_vec(16 * 32 * 1, 321), {16, 32, 1});

        IRModule mod; mod.version = 2; mod.weights = ws;
        IRFunction fn; fn.name = "main";
        TensorId x = add_f32_tensor(fn, "x", {1, 16, 8});
        TensorId m = add_f32_tensor(fn, "m", {1, 32, 8});
        TensorId a = add_f32_tensor(fn, "a", {1, 32, 8});
        TensorId y = add_f32_tensor(fn, "y", {1, 16, 8});
        fn.input_ids = {x}; fn.output_ids = {y};
        OpNode o1; o1.op = "conv1d"; o1.inputs = {x}; o1.outputs = {m}; o1.weights["weight"] = cu;
        OpNode oa; oa.op = "silu"; oa.inputs = {m}; oa.outputs = {a};
        OpNode o2; o2.op = "conv1d"; o2.inputs = {a}; o2.outputs = {y}; o2.weights["weight"] = cd;
        fn.append_op(o1); fn.append_op(oa); fn.append_op(o2);
        mod.functions = {fn};

        auto pipe = pass_reg.parse_pipeline("graph-conv1d-opt<lower_pointwise=1;budget=0.5;align=8>,graph-quantize<mode=8bit;group_size=16;min_elements=64>,O3");
        CHECK(pipe.has_value());
        auto rep = pipe->run(mod, tti, wl, true, op_reg);
        CHECK(rep.has_value() && rep->verified);
        bool any_conv = false, any_w8 = false;
        for (OpId oid : mod.functions[0].op_order) {
            const auto* op = mod.functions[0].get_op(oid);
            if (op->op == "conv1d") any_conv = true;
            if (op->op == "w8_linear") any_w8 = true;
        }
        CHECK(!any_conv && any_w8);

        auto xd = rand_vec(16 * 8, 325);
        std::vector<float> xf(xd.begin(), xd.end());
        uint64_t allocs = 999;
        auto out = run_session(mod, "x", xf, {1, 16, 8}, "y", &allocs);
        CHECK(allocs == 0 && out.size() == 16 * 8);
    }

    // 4. Graph IR direct Depth / Sub-block Bypass (zero + const)
    {
        WeightStore ws;
        std::string w_zero = add_f32_weight(ws, "blk0.weight", rand_vec(16 * 16, 330), {16, 16});
        std::string w_const = add_f32_weight(ws, "blk1.weight", rand_vec(16 * 16, 331), {16, 16});
        std::vector<double> mean_vec(16, 0.25);
        std::vector<double> var_vec(16, 1e-5);
        std::vector<double> zero_rms(16, 0.01);
        std::vector<double> in_rms(16, 1.0);

        PgoProfile pgo;
        OpPgoStats s0; s0.key = "blk0.weight"; s0.dim = 16; s0.out_dim = 16; s0.rms = in_rms; s0.out_rms = zero_rms;
        OpPgoStats s1; s1.key = "blk1.weight"; s1.dim = 16; s1.out_dim = 16; s1.rms = in_rms;
        s1.out_rms = std::vector<double>(16, 0.25); s1.out_mean = mean_vec; s1.out_var = var_vec;
        pgo.stats["blk0.weight"] = s0;
        pgo.stats["blk1.weight"] = s1;

        IRModule mod; mod.version = 2; mod.weights = ws;
        mod.pgo = std::make_shared<PgoProfile>(std::move(pgo));
        IRFunction fn; fn.name = "main";
        TensorId x = add_f32_tensor(fn, "x", {1, 4, 16});
        TensorId b0 = add_f32_tensor(fn, "b0", {1, 4, 16});
        TensorId y0 = add_f32_tensor(fn, "y0", {1, 4, 16});
        TensorId b1 = add_f32_tensor(fn, "b1", {1, 4, 16});
        TensorId y1 = add_f32_tensor(fn, "y1", {1, 4, 16});
        fn.input_ids = {x}; fn.output_ids = {y1};
        OpNode l0; l0.op = "linear"; l0.inputs = {x}; l0.outputs = {b0}; l0.weights["weight"] = w_zero;
        OpNode a0; a0.op = "add"; a0.inputs = {x, b0}; a0.outputs = {y0};
        OpNode l1; l1.op = "linear"; l1.inputs = {y0}; l1.outputs = {b1}; l1.weights["weight"] = w_const;
        OpNode a1; a1.op = "add"; a1.inputs = {y0, b1}; a1.outputs = {y1};
        fn.append_op(l0); fn.append_op(a0); fn.append_op(l1); fn.append_op(a1);
        mod.functions = {fn};

        auto pipe = pass_reg.parse_pipeline("graph-block-bypass<max_ratio=0.05;allow_const=1>,O3");
        CHECK(pipe.has_value());
        auto rep = pipe->run(mod, tti, wl, true, op_reg);
        CHECK(rep.has_value() && rep->verified);
        // Both linear blocks must be gone (blk0 zero-bypassed, blk1 const-bypassed!)
        for (OpId oid : mod.functions[0].op_order) {
            CHECK(mod.functions[0].get_op(oid)->op != "linear");
        }
        auto xd = rand_vec(4 * 16, 335);
        std::vector<float> xf(xd.begin(), xd.end());
        std::vector<float> ref(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) ref[i] = xf[i] + 0.25f;
        uint64_t allocs = 999;
        auto out = run_session(mod, "x", xf, {1, 4, 16}, "y1", &allocs);
        CHECK(allocs == 0);
        CHECK(max_abs_diff(out, ref) < 1e-5f);
    }
}

// =========================================================================
// Test 13: Single-Cholesky Flip Identity, Shared-FWHT, ECVQ, Effort & Sibling Fusion
// =========================================================================

void test_fast_cholesky_obq_ecvq_shared_fwht_and_fuse_siblings() {
    auto op_reg = OpRegistry::make_default();
    auto target_reg = TargetRegistry::global();
    PatternRegistry pat_reg;
    PassRegistry pass_reg;
    register_builtin_passes(pass_reg, pat_reg);
    TargetTransformInfo tti(*target_reg.find("apple_m4_cpu"), op_reg);
    WorkloadSpec wl{4, OptObjective::Latency};

    // 1. Verify single-Cholesky flip identity: U upper triangular & (U^T U)(H + damp*I) == I
    {
        constexpr int K = 64;
        auto M = rand_vec(K * K, 701);
        std::vector<double> H(K * K, 0.0);
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j < K; ++j) {
                double s = 0.0;
                for (int r = 0; r < K; ++r) s += M[r * K + i] * M[r * K + j];
                H[i * K + j] = s;
            }
        }
        double mean_diag = 0.0;
        for (int i = 0; i < K; ++i) mean_diag += H[i * K + i];
        mean_diag /= K;
        double damp = 0.01 * mean_diag;
        std::vector<double> H_d = H;
        for (int i = 0; i < K; ++i) H_d[i * K + i] += damp;

        std::vector<double> U;
        CHECK(quant_detail::compute_gptq_hinv_upper(H, K, 0.01, U));
        double max_lower = 0.0;
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j < i; ++j) max_lower = std::max(max_lower, std::abs(U[i * K + j]));
        }
        CHECK(max_lower < 1e-12);

        // Compute Hinv = U^T U and check max |Hinv * H_d - I|
        std::vector<double> Hinv(K * K, 0.0);
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j < K; ++j) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += U[k * K + i] * U[k * K + j];
                Hinv[i * K + j] = s;
            }
        }
        double max_id_err = 0.0;
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j < K; ++j) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += Hinv[i * K + k] * H_d[k * K + j];
                double expected = (i == j) ? 1.0 : 0.0;
                max_id_err = std::max(max_id_err, std::abs(s - expected));
            }
        }
        CHECK(max_id_err < 1e-8);
    }

    // 2. Shared-input FWHT coordination causes SharedFwhtPass to hoist 1 shared_fwht across Q/K/V
    auto make_qkv_mod = [&](int D) {
        WeightStore ws;
        std::string wq = add_f32_weight(ws, "attn.q.weight", rand_vec(D * D, 710), {D, D});
        std::string wk = add_f32_weight(ws, "attn.k.weight", rand_vec(D * D, 711), {D, D});
        std::string wv = add_f32_weight(ws, "attn.v.weight", rand_vec(D * D, 712), {D, D});
        IRModule mod; mod.version = 2; mod.weights = ws;
        IRFunction fn; fn.name = "main";
        TensorId x = add_f32_tensor(fn, "x", {1, 4, D});
        TensorId q = add_f32_tensor(fn, "q", {1, 4, D});
        TensorId k = add_f32_tensor(fn, "k", {1, 4, D});
        TensorId v = add_f32_tensor(fn, "v", {1, 4, D});
        TensorId qk = add_f32_tensor(fn, "qk", {1, 4, D});
        TensorId y = add_f32_tensor(fn, "y", {1, 4, D});
        fn.input_ids = {x}; fn.output_ids = {y};
        OpNode oq; oq.op = "linear"; oq.inputs = {x}; oq.outputs = {q}; oq.weights["weight"] = wq;
        OpNode ok; ok.op = "linear"; ok.inputs = {x}; ok.outputs = {k}; ok.weights["weight"] = wk;
        OpNode ov; ov.op = "linear"; ov.inputs = {x}; ov.outputs = {v}; ov.weights["weight"] = wv;
        OpNode a1; a1.op = "add"; a1.inputs = {q, k}; a1.outputs = {qk};
        OpNode a2; a2.op = "add"; a2.inputs = {qk, v}; a2.outputs = {y};
        fn.append_op(oq); fn.append_op(ok); fn.append_op(ov); fn.append_op(a1); fn.append_op(a2);
        mod.functions = {fn};
        return mod;
    };
    {
        IRModule mod = make_qkv_mod(64);
        auto pipe = pass_reg.parse_pipeline("graph-quantize<mode=2bit;group_size=64;fwht_block_size=64;shared_fwht=1;min_elements=64>,O3");
        CHECK(pipe.has_value());
        auto rep = pipe->run(mod, tti, wl, true, op_reg);
        CHECK(rep.has_value() && rep->verified);

        int n_shared = 0, n_pre_rot = 0;
        for (OpId oid : mod.functions[0].op_order) {
            const auto* op = mod.functions[0].get_op(oid);
            if (op->op == "shared_fwht") ++n_shared;
            if (op->op == "e8_linear" && op->attrs.get_bool("pre_rotated", false)) ++n_pre_rot;
        }
        CHECK(n_shared == 1 && n_pre_rot == 3);

        auto xd = rand_vec(4 * 64, 720);
        std::vector<float> xf(xd.begin(), xd.end());
        uint64_t allocs = 999;
        auto out = run_session(mod, "x", xf, {1, 4, 64}, "y", &allocs);
        CHECK(allocs == 0 && out.size() == 4 * 64);
        for (float fv : out) CHECK(std::isfinite(fv));
    }

    // 2b. SharedFwhtPass also hoists shared_fwht across sibling trellis_linear ops,
    //     while skipping any trellis_linear with CSR sparse outliers (sp_row_ptr / sp_vals).
    {
        WeightStore ws;
        const int D = 64;
        std::vector<uint8_t> codes(128, 0);
        std::vector<uint8_t> scales(D, 128);
        std::vector<uint16_t> srow(D, 0x3C00);
        std::vector<int8_t> signs(D, 1);
        std::vector<int32_t> sp_rp(D + 1, 0);
        std::vector<uint16_t> sp_ci = {0};
        std::vector<uint16_t> sp_v = {0x3C00};
        auto make_wt = [](KiriDType dt, std::vector<int64_t> sh, const void* ptr, size_t nbytes) {
            WeightTensor wt;
            wt.dtype = dt;
            wt.shape = std::move(sh);
            wt.data.resize(nbytes);
            std::memcpy(wt.data.data(), ptr, nbytes);
            return wt;
        };
        std::string s_key = ws.add_unique("shared.signs", make_wt(KIRI_DTYPE_I8, {D}, signs.data(), signs.size()));
        auto add_trellis = [&](const std::string& pfx, bool sparse) {
            OpNode op;
            op.op = "trellis_linear";
            op.weights["codes"] = ws.add_unique(pfx + ".codes", make_wt(KIRI_DTYPE_U8, {128}, codes.data(), codes.size()));
            op.weights["scales"] = ws.add_unique(pfx + ".scales", make_wt(KIRI_DTYPE_U8, {D, 1}, scales.data(), scales.size()));
            op.weights["scale_row"] = ws.add_unique(pfx + ".scale_row", make_wt(KIRI_DTYPE_F16, {D}, srow.data(), srow.size() * 2));
            op.weights["fwht_signs"] = s_key;
            if (sparse) {
                op.weights["sp_row_ptr"] = ws.add_unique(pfx + ".sp_rp", make_wt(KIRI_DTYPE_I32, {D + 1}, sp_rp.data(), sp_rp.size() * 4));
                op.weights["sp_col_idx"] = ws.add_unique(pfx + ".sp_ci", make_wt(KIRI_DTYPE_U16, {1}, sp_ci.data(), sp_ci.size() * 2));
                op.weights["sp_vals"] = ws.add_unique(pfx + ".sp_v", make_wt(KIRI_DTYPE_F16, {1}, sp_v.data(), sp_v.size() * 2));
            }
            json_set(op.attrs, "L", make_json_int(12));
            json_set(op.attrs, "V", make_json_int(2));
            json_set(op.attrs, "k_bits", make_json_int(3));
            json_set(op.attrs, "tile_n", make_json_int(256));
            json_set(op.attrs, "group_size", make_json_int(64));
            json_set(op.attrs, "codebook_mode", make_json_string("ih4"));
            json_set(op.attrs, "fwht_block_size", make_json_int(D));
            json_set(op.attrs, "pre_rotated", make_json_bool(false));
            return op;
        };
        IRModule mod; mod.version = 2; mod.weights = ws;
        IRFunction fn; fn.name = "main";
        TensorId x = add_f32_tensor(fn, "x", {1, 4, D});
        TensorId o1 = add_f32_tensor(fn, "o1", {1, 4, D});
        TensorId o2 = add_f32_tensor(fn, "o2", {1, 4, D});
        TensorId o3 = add_f32_tensor(fn, "o3", {1, 4, D});
        TensorId o12 = add_f32_tensor(fn, "o12", {1, 4, D});
        TensorId y = add_f32_tensor(fn, "y", {1, 4, D});
        fn.input_ids = {x}; fn.output_ids = {y};
        OpNode t1 = add_trellis("t1", false); t1.inputs = {x}; t1.outputs = {o1};
        OpNode t2 = add_trellis("t2", false); t2.inputs = {x}; t2.outputs = {o2};
        OpNode t3 = add_trellis("t3", true);  t3.inputs = {x}; t3.outputs = {o3};
        mod.weights = ws;
        OpNode a1; a1.op = "add"; a1.inputs = {o1, o2}; a1.outputs = {o12};
        OpNode a2; a2.op = "add"; a2.inputs = {o12, o3}; a2.outputs = {y};
        fn.append_op(t1); fn.append_op(t2); fn.append_op(t3); fn.append_op(a1); fn.append_op(a2);
        mod.functions = {fn};

        auto pipe = pass_reg.parse_pipeline("shared-fwht");
        CHECK(pipe.has_value());
        auto rep = pipe->run(mod, tti, wl, false, op_reg);
        if (!rep.has_value()) { std::cerr << "2b error: " << rep.error() << "\n"; }
        CHECK(rep.has_value());
        int n_shared = 0, n_pre_rot = 0, n_sparse_untouched = 0;
        for (OpId oid : mod.functions[0].op_order) {
            const auto* op = mod.functions[0].get_op(oid);
            if (op->op == "shared_fwht") ++n_shared;
            if (op->op == "trellis_linear") {
                if (op->attrs.get_bool("pre_rotated", false)) ++n_pre_rot;
                else if (op->weights.contains("sp_row_ptr")) ++n_sparse_untouched;
            }
        }
        CHECK(n_shared == 1 && n_pre_rot == 2 && n_sparse_untouched == 1);
    }

    // 3. Pre-quantization horizontal-linear-fuse preserves pgo_key for OBQ + ECVQ + effort=fast
    {
        IRModule mod = make_qkv_mod(64);
        PgoProfile pgo;
        OpPgoStats st;
        st.key = "attn.q.weight";
        st.dim = 64;
        st.gram.assign(64 * 64, 0.0);
        for (int i = 0; i < 64; ++i) st.gram[i * 64 + i] = 1.0 + 0.01 * i;
        pgo.stats["attn.q.weight"] = st;
        mod.pgo = std::make_shared<PgoProfile>(std::move(pgo));

        auto pipe = pass_reg.parse_pipeline(
            "horizontal-linear-fuse<force=1>,"
            "graph-quantize<mode=2.5bit;group_size=64;ecvq_lambda=0.015;effort=fast;min_elements=64>,O3"
        );
        CHECK(pipe.has_value());
        auto rep = pipe->run(mod, tti, wl, true, op_reg);
        CHECK(rep.has_value() && rep->verified);

        int n_e8 = 0;
        bool saw_obq = false;
        for (OpId oid : mod.functions[0].op_order) {
            const auto* op = mod.functions[0].get_op(oid);
            if (op->op == "e8_linear") {
                ++n_e8;
                CHECK(op->attrs.get_string("pgo_key", "") == "attn.q.weight");
            }
        }
        CHECK(n_e8 == 1);
        for (const auto& rm : rep->remarks) {
            if (rm.pass_name == "graph-quantize" && rm.message.find("(OBQ)") != std::string::npos) {
                saw_obq = true;
            }
        }
        CHECK(saw_obq);

        auto xd = rand_vec(4 * 64, 725);
        std::vector<float> xf(xd.begin(), xd.end());
        uint64_t allocs = 999;
        auto out = run_session(mod, "x", xf, {1, 4, 64}, "y", &allocs);
        CHECK(allocs == 0 && out.size() == 4 * 64);
        for (float fv : out) CHECK(std::isfinite(fv));
    }

    // 4. mode=auto with budget_ratio=0.30 compresses weights within budget using PreparedLayer reuse
    {
        IRModule mod = make_qkv_mod(64);
        const size_t fp16_total = 3 * 64 * 64 * 2;
        auto pipe = pass_reg.parse_pipeline("graph-quantize<mode=auto;budget_ratio=0.30;group_size=64;effort=fast;min_elements=64>,weight-dedup,O3");
        CHECK(pipe.has_value());
        auto rep = pipe->run(mod, tti, wl, true, op_reg);
        CHECK(rep.has_value() && rep->verified);
        CHECK(mod.weights->total_bytes() <= static_cast<size_t>(fp16_total * 0.45));
    }
}

// =========================================================================
// Test 14: Scale Bias Preservation in identity-elim, algebraic-simplify, linear-scale-fold
// =========================================================================

void test_scale_bias_preservation() {
    auto op_reg = OpRegistry::make_default();
    auto target_reg = TargetRegistry::global();
    PatternRegistry pat_reg;
    PassRegistry pass_reg;
    register_builtin_passes(pass_reg, pat_reg);
    TargetTransformInfo tti(*target_reg.find("apple_m4_cpu"), op_reg);
    WorkloadSpec wl{4, OptObjective::Latency};

    WeightStore ws;
    std::string wk = add_f32_weight(ws, "lin.weight", rand_vec(16 * 16, 801), {16, 16});

    IRModule mod;
    mod.version = 2;
    mod.weights = ws;
    IRFunction fn;
    fn.name = "main";
    TensorId x = add_f32_tensor(fn, "x", {1, 4, 16});
    TensorId h0 = add_f32_tensor(fn, "h0", {1, 4, 16});
    TensorId h1 = add_f32_tensor(fn, "h1", {1, 4, 16});
    TensorId y = add_f32_tensor(fn, "y", {1, 4, 16});
    fn.input_ids = {x};
    fn.output_ids = {y};

    // x -> scale(1.0, -4.0) -> scale(0.5, 1.5) -> linear -> scale(1.0, 2.0)
    OpNode s1; s1.op = "scale"; s1.inputs = {x}; s1.outputs = {h0};
    json_set(s1.attrs, "alpha", make_json_double(1.0));
    json_set(s1.attrs, "bias", make_json_double(-4.0));
    OpNode s2; s2.op = "scale"; s2.inputs = {h0}; s2.outputs = {h1};
    json_set(s2.attrs, "alpha", make_json_double(0.5));
    json_set(s2.attrs, "bias", make_json_double(1.5));
    TensorId h2 = add_f32_tensor(fn, "h2", {1, 4, 16});
    OpNode lin; lin.op = "linear"; lin.inputs = {h1}; lin.outputs = {h2};
    lin.weights["weight"] = wk;
    OpNode s3; s3.op = "scale"; s3.inputs = {h2}; s3.outputs = {y};
    json_set(s3.attrs, "alpha", make_json_double(1.0));
    json_set(s3.attrs, "bias", make_json_double(2.0));
    fn.append_op(s1);
    fn.append_op(s2);
    fn.append_op(lin);
    fn.append_op(s3);
    mod.functions = {fn};

    auto xd = rand_vec(4 * 16, 802);
    std::vector<float> xf(xd.begin(), xd.end());
    auto ref = run_session(mod, "x", xf, {1, 4, 16}, "y");

    auto pipe = pass_reg.parse_pipeline("O3");
    CHECK(pipe.has_value());
    auto rep = pipe->run(mod, tti, wl, true, op_reg);
    CHECK(rep.has_value() && rep->verified);

    uint64_t allocs = 999;
    auto got = run_session(mod, "x", xf, {1, 4, 16}, "y", &allocs);
    CHECK(allocs == 0);
    CHECK(max_abs_diff(got, ref) < 1e-4f);
}

void test_fused_name_preservation_u8_scales_and_embed_rules() {
    auto op_reg = OpRegistry::make_default();
    auto target_reg = TargetRegistry::global();
    PatternRegistry pat_reg;
    PassRegistry pass_reg;
    register_builtin_passes(pass_reg, pat_reg);

    TargetTransformInfo tti(*target_reg.find("apple_m4_cpu"), op_reg);
    WorkloadSpec wl{4, OptObjective::Latency};

    WeightStore ws;
    std::string e_txt = add_f32_weight(ws, "text_encode.tok_embeddings.weight", rand_vec(32 * 128, 901), {32, 128});
    std::string e_cap = add_f32_weight(ws, "voice_encode.tok_embeddings.weight", rand_vec(32 * 128, 902), {32, 128});
    std::string w1 = add_f32_weight(ws, "dit_velocity_step.blocks.2.w1.weight", rand_vec(64 * 128, 903), {64, 128});
    std::string w3 = add_f32_weight(ws, "dit_velocity_step.blocks.2.w3.weight", rand_vec(64 * 128, 904), {64, 128});

    IRModule mod;
    mod.version = 2;
    mod.name = "fused_u8_test";
    mod.weights = ws;

    IRFunction fn_t; fn_t.name = "text_encode";
    TensorNode tn_t; tn_t.name = "ids"; tn_t.dtype = KIRI_DTYPE_I64; tn_t.shape = {1, 4}; tn_t.recompute_bytes();
    TensorId tid = fn_t.add_tensor(tn_t);
    TensorId tout = add_f32_tensor(fn_t, "t_out", {1, 4, 128});
    fn_t.input_ids = {tid}; fn_t.output_ids = {tout};
    OpNode ot; ot.op = "embedding"; ot.inputs = {tid}; ot.outputs = {tout}; ot.weights["weight"] = e_txt;
    fn_t.append_op(ot);

    IRFunction fn_v; fn_v.name = "voice_encode";
    TensorNode tn_v; tn_v.name = "vids"; tn_v.dtype = KIRI_DTYPE_I64; tn_v.shape = {1, 4}; tn_v.recompute_bytes();
    TensorId vid = fn_v.add_tensor(tn_v);
    TensorId vout = add_f32_tensor(fn_v, "v_out", {1, 4, 128});
    fn_v.input_ids = {vid}; fn_v.output_ids = {vout};
    OpNode ov; ov.op = "embedding"; ov.inputs = {vid}; ov.outputs = {vout}; ov.weights["weight"] = e_cap;
    fn_v.append_op(ov);

    IRFunction fn_d; fn_d.name = "dit_velocity_step";
    TensorId x = add_f32_tensor(fn_d, "x", {1, 4, 128});
    TensorId y1 = add_f32_tensor(fn_d, "y1", {1, 4, 64});
    TensorId y3 = add_f32_tensor(fn_d, "y3", {1, 4, 64});
    TensorId y = add_f32_tensor(fn_d, "y", {1, 4, 64});
    fn_d.input_ids = {x}; fn_d.output_ids = {y};
    OpNode o1; o1.op = "linear"; o1.inputs = {x}; o1.outputs = {y1}; o1.weights["weight"] = w1;
    OpNode o3; o3.op = "linear"; o3.inputs = {x}; o3.outputs = {y3}; o3.weights["weight"] = w3;
    OpNode oa; oa.op = "add"; oa.inputs = {y1, y3}; oa.outputs = {y};
    fn_d.append_op(o1); fn_d.append_op(o3); fn_d.append_op(oa);
    mod.functions = {fn_t, fn_v, fn_d};

    const std::string dsl =
        "horizontal-linear-fuse<force=1;rules=*dit_velocity_step*w1*:1.5bit|*dit_velocity_step*w3*:1.5bit>,"
        "graph-quantize-embed<mode=2bit;group_size=64;min_elements=64;effort=fast;scale_quant=uint8_row;rules=*voice_encode*:1.5bit>,"
        "graph-quantize<mode=2.5bit;group_size=64;min_elements=64;effort=fast;scale_quant=uint8_row;rules=*dit_velocity_step*w1*:1.5bit|*dit_velocity_step*w3*:1.5bit>,"
        "O3";
    auto pipe = pass_reg.parse_pipeline(dsl);
    CHECK(pipe.has_value());
    auto rep = pipe->run(mod, tti, wl, true, op_reg);
    CHECK(rep.has_value() && rep->verified);

    // 1. Embeddings got distinct k_level (text=2bit/k=4, voice=1.5bit/k=3) and U8 scales + scale_row!
    const OpNode* et = mod.functions[0].get_op(0);
    const OpNode* ev = mod.functions[1].get_op(0);
    CHECK(et->op == "e8_embedding" && ev->op == "e8_embedding");
    CHECK(et->attrs.get_int("k_level", 0) == 4);
    CHECK(ev->attrs.get_int("k_level", 0) == 3);
    CHECK(et->weights.contains("scale_row") && ev->weights.contains("scale_row"));
    CHECK(mod.weights->find(et->weights.at("scales"))->dtype == KIRI_DTYPE_U8);
    CHECK(mod.weights->find(ev->weights.at("scales"))->dtype == KIRI_DTYPE_U8);

    // 2. Horizontally fused w1+w3 kept prefix & leaf names and matched 1.5bit (k_level=3) + U8 scales!
    int n_e8 = 0;
    for (OpId oid : mod.functions[2].op_order) {
        const OpNode* op = mod.functions[2].get_op(oid);
        if (op && op->op == "e8_linear") {
            ++n_e8;
            CHECK(op->weights.at("codes").find("dit_velocity_step.blocks.2.hfused_w1_w3") != std::string::npos);
            CHECK(op->attrs.get_int("k_level", 0) == 3);
            CHECK(op->weights.contains("scale_row"));
            CHECK(mod.weights->find(op->weights.at("scales"))->dtype == KIRI_DTYPE_U8);
        }
    }
    CHECK(n_e8 == 1);
}

void test_loop_align_graph_loop_fold_and_solver_swap() {
    // 1. Exact Hungarian O(N^3) on non-greedy 4x4 assignment matrix
    const double score[16] = {
        10.0, 9.0, 1.0, 1.0,
        9.0,  1.0, 1.0, 1.0,
        1.0,  1.0, 8.0, 7.0,
        1.0,  1.0, 7.0, 1.0,
    };
    auto perm = hungarian_max_assign_f64(score, 4);
    CHECK(perm.size() == 4);
    CHECK(perm[0] == 1 && perm[1] == 0 && perm[2] == 3 && perm[3] == 2);

    // C ABI wrapper check
    int32_t c_perm[4] = {-1, -1, -1, -1};
    CHECK(kiri_opt_hungarian_max_assign_f64(score, 4, c_perm) == 0);
    for (int i = 0; i < 4; ++i) CHECK(c_perm[i] == perm[i]);

    // 2. Data-free gated MLP exact gauge recovery (random permutation + signed scaling)
    constexpr int D_FF = 24, D_MODEL = 12;
    auto fa_d = rand_vec(D_FF * D_MODEL, 1001);
    auto fg_d = rand_vec(D_FF * D_MODEL, 1002);
    auto fo_d = rand_vec(D_MODEL * D_FF, 1003);
    std::vector<float> wa_b(fa_d.begin(), fa_d.end());
    std::vector<float> wg_b(fg_d.begin(), fg_d.end());
    std::vector<float> wo_b(fo_d.begin(), fo_d.end());

    // Create target = permuted + signed-scaled version of base
    std::vector<int> p_inv(D_FF);
    for (int i = 0; i < D_FF; ++i) p_inv[i] = (i * 7 + 5) % D_FF;
    std::vector<float> wa_t(D_FF * D_MODEL), wg_t(D_FF * D_MODEL), wo_t(D_MODEL * D_FF);
    for (int i = 0; i < D_FF; ++i) {
        int j = p_inv[i];
        float s = ((i % 2) == 0 ? 1.0f : -1.0f) * (0.4f + 0.1f * (i % 5));
        for (int c = 0; c < D_MODEL; ++c) {
            wa_t[static_cast<size_t>(j) * D_MODEL + c] = wa_b[static_cast<size_t>(i) * D_MODEL + c];
            wg_t[static_cast<size_t>(j) * D_MODEL + c] = wg_b[static_cast<size_t>(i) * D_MODEL + c] * s;
            wo_t[static_cast<size_t>(c) * D_FF + j] = wo_b[static_cast<size_t>(c) * D_FF + i] / s;
        }
    }
    auto al = align_gated_mlp_f32(
        wa_b.data(), wg_b.data(), wo_b.data(),
        wa_t.data(), wg_t.data(), wo_t.data(),
        D_FF, D_MODEL, true, 0.1f, 10.0f
    );
    CHECK(al.w_cos_before < 0.35);
    CHECK(al.w_cos_after > 0.9999);
    for (int i = 0; i < D_FF; ++i) CHECK(al.perm[i] == p_inv[i]);

    // C ABI gated MLP alignment wrapper check
    std::vector<int32_t> c_mperm(D_FF);
    std::vector<float> c_gg(D_FF), c_go(D_FF);
    double c_cb = 0.0, c_ca = 0.0;
    CHECK(kiri_opt_align_gated_mlp_f32(
        wa_b.data(), wg_b.data(), wo_b.data(),
        wa_t.data(), wg_t.data(), wo_t.data(),
        D_FF, D_MODEL, 1, 0.1f, 10.0f,
        c_mperm.data(), c_gg.data(), c_go.data(), &c_cb, &c_ca
    ) == 0);
    CHECK(c_ca > 0.9999);

    // 3. Offline GraphLoopFoldPass folds two isomorphic gated-MLP residual blocks
    //    with exact gauge-equivalent weights and preserves runtime output parity!
    auto op_reg = OpRegistry::make_default();
    auto target_reg = TargetRegistry::global();
    PatternRegistry pat_reg;
    PassRegistry pass_reg;
    register_builtin_passes(pass_reg, pat_reg);
    TargetTransformInfo tti(*target_reg.find("apple_m4_cpu"), op_reg);
    WorkloadSpec wl{4, OptObjective::Size};

    WeightStore ws;
    std::vector<double> wa_bd(wa_b.begin(), wa_b.end()), wg_bd(wg_b.begin(), wg_b.end()), wo_bd(wo_b.begin(), wo_b.end());
    std::vector<double> wa_td(wa_t.begin(), wa_t.end()), wg_td(wg_t.begin(), wg_t.end()), wo_td(wo_t.begin(), wo_t.end());
    std::string k_a0 = add_f32_weight(ws, "blk0.w_act.weight", wa_bd, {D_FF, D_MODEL});
    std::string k_g0 = add_f32_weight(ws, "blk0.w_gate.weight", wg_bd, {D_FF, D_MODEL});
    std::string k_o0 = add_f32_weight(ws, "blk0.wo.weight", wo_bd, {D_MODEL, D_FF});
    std::string k_a1 = add_f32_weight(ws, "blk1.w_act.weight", wa_td, {D_FF, D_MODEL});
    std::string k_g1 = add_f32_weight(ws, "blk1.w_gate.weight", wg_td, {D_FF, D_MODEL});
    std::string k_o1 = add_f32_weight(ws, "blk1.wo.weight", wo_td, {D_MODEL, D_FF});

    IRModule mod;
    mod.version = 2;
    mod.name = "loop_fold_graph_test";
    mod.default_function = "main";
    mod.weights = ws;

    IRFunction fn;
    fn.name = "main";
    TensorId x0 = add_f32_tensor(fn, "x0", {1, 4, D_MODEL});
    fn.input_ids = {x0};

    auto append_gated_res = [&](TensorId xin, const std::string& pfx, const std::string& ka, const std::string& kg, const std::string& ko) -> TensorId {
        TensorId a = add_f32_tensor(fn, pfx + "_a", {1, 4, D_FF});
        TensorId as = add_f32_tensor(fn, pfx + "_as", {1, 4, D_FF});
        TensorId g = add_f32_tensor(fn, pfx + "_g", {1, 4, D_FF});
        TensorId m = add_f32_tensor(fn, pfx + "_m", {1, 4, D_FF});
        TensorId o = add_f32_tensor(fn, pfx + "_o", {1, 4, D_MODEL});
        TensorId y = add_f32_tensor(fn, pfx + "_y", {1, 4, D_MODEL});
        OpNode oa; oa.op = "linear"; oa.inputs = {xin}; oa.outputs = {a}; oa.weights["weight"] = ka;
        OpNode osi; osi.op = "silu"; osi.inputs = {a}; osi.outputs = {as};
        OpNode og; og.op = "linear"; og.inputs = {xin}; og.outputs = {g}; og.weights["weight"] = kg;
        OpNode om; om.op = "mul"; om.inputs = {as, g}; om.outputs = {m};
        OpNode oo; oo.op = "linear"; oo.inputs = {m}; oo.outputs = {o}; oo.weights["weight"] = ko;
        OpNode orr; orr.op = "add"; orr.inputs = {xin, o}; orr.outputs = {y};
        fn.append_op(oa); fn.append_op(osi); fn.append_op(og); fn.append_op(om); fn.append_op(oo); fn.append_op(orr);
        return y;
    };
    TensorId x1 = append_gated_res(x0, "b0", k_a0, k_g0, k_o0);
    TensorId x2 = append_gated_res(x1, "b1", k_a1, k_g1, k_o1);
    fn.output_ids = {x2};
    mod.functions = {fn};

    auto xd = rand_vec(4 * D_MODEL, 1009);
    std::vector<float> xf(xd.begin(), xd.end());
    auto ref = run_session(mod, "x0", xf, {1, 4, D_MODEL}, "b1_y");

    auto pipe = pass_reg.parse_pipeline("graph-loop-fold<min_cosine=0.95>,weight-dedup");
    CHECK(pipe.has_value());
    auto rep = pipe->run(mod, tti, wl, true, op_reg);
    CHECK(rep.has_value() && rep->verified);
    CHECK(mod.weights->tensors.size() == 3); // 6 weights folded & deduplicated down to 3!

    auto got = run_session(mod, "x0", xf, {1, 4, D_MODEL}, "b1_y");
    CHECK(max_abs_diff(got, ref) < 1e-4f);

    // 4. Unified C++23 RD solver: 1-for-1 swap repair & exact duality lower bound
    SiteCandidates s0{"s0", 1.0, {
        {"0", "rd", 10.0, 10.0, 10.0, "{}"},
        {"1", "rd", 15.0, 15.0, 6.0, "{}"},
        {"2", "rd", 25.0, 25.0, 5.0, "{}"},
    }};
    SiteCandidates s1{"s1", 1.0, {
        {"0", "rd", 10.0, 10.0, 10.0, "{}"},
        {"1", "rd", 20.0, 20.0, 2.0, "{}"},
    }};
    SolverConfig scfg;
    scfg.objective = OptObjective::Size;
    scfg.budget_cost = 30.0;
    scfg.exact_int_cost = true;
    scfg.strict_zero_budget = true;
    auto sol = solve_global_rd({s0, s1}, scfg);
    CHECK(sol.has_value() && sol->feasible);
    CHECK(sol->total_cost <= 30.0);
    CHECK(sol->selected_option_ids.at("s0") == "0");
    CHECK(sol->selected_option_ids.at("s1") == "1");
    CHECK(std::abs(sol->total_distortion - 12.0) < 1e-9);
    CHECK(sol->lower_bound <= sol->total_distortion + 1e-9);
}

// =========================================================================
// Test 17: Native C++23 Col-Trellis (`graph-quantize<mode=trellis_2p0>`)
//          + Shared FWHT Hoisting + Runtime Parity (Zero Heap Allocs)
// =========================================================================
void test_graph_quantize_trellis_parity() {
    auto op_reg = OpRegistry::make_default();
    auto target_reg = TargetRegistry::global();
    PatternRegistry pat_reg;
    PassRegistry pass_reg;
    register_builtin_passes(pass_reg, pat_reg);
    TargetTransformInfo tti(*target_reg.find("apple_m4_cpu"), op_reg);
    WorkloadSpec wl{4, OptObjective::Size};

    constexpr int D = 64;
    WeightStore ws;
    auto w1_f64 = rand_vec(D * D, 401);
    auto w2_f64 = rand_vec(D * D, 402);
    auto b1_f64 = rand_vec(D, 403);
    auto b2_f64 = rand_vec(D, 404);
    for (auto& v : w1_f64) v *= 0.25;
    for (auto& v : w2_f64) v *= 0.25;
    for (auto& v : b1_f64) v *= 0.05;
    for (auto& v : b2_f64) v *= 0.05;
    add_f32_weight(ws, "w1.weight", w1_f64, {D, D});
    add_f32_weight(ws, "w1.bias",   b1_f64, {D});
    add_f32_weight(ws, "w2.weight", w2_f64, {D, D});
    add_f32_weight(ws, "w2.bias",   b2_f64, {D});

    // Attach synthetic SPD Gram PGO so Col-Trellis OBQ + act_order + Hessian scale refit run.
    auto x_f64 = rand_vec(16 * D, 405);
    std::vector<double> gram(D * D, 0.0);
    for (int m = 0; m < 16; ++m) {
        for (int i = 0; i < D; ++i) {
            for (int j = 0; j < D; ++j) {
                gram[static_cast<size_t>(i) * D + j] += x_f64[static_cast<size_t>(m) * D + i] * x_f64[static_cast<size_t>(m) * D + j] / 16.0;
            }
        }
    }
    auto pgo = std::make_shared<PgoProfile>();
    OpPgoStats st1;
    st1.key = "w1.weight";
    st1.dim = D;
    st1.gram = gram;
    OpPgoStats st2;
    st2.key = "w2.weight";
    st2.dim = D;
    st2.gram = gram;
    pgo->stats["w1.weight"] = std::move(st1);
    pgo->stats["w2.weight"] = std::move(st2);

    IRModule mod;
    mod.version = 2;
    mod.name = "trellis_native_test";
    mod.default_function = "main";
    mod.weights = std::move(ws);
    mod.pgo = pgo;

    IRFunction fn;
    fn.name = "main";
    TensorId x = add_f32_tensor(fn, "x", {4, D});
    TensorId y1 = add_f32_tensor(fn, "y1", {4, D});
    TensorId y2 = add_f32_tensor(fn, "y2", {4, D});
    TensorId out = add_f32_tensor(fn, "out", {4, D});
    fn.input_ids = {x};
    fn.output_ids = {out};
    OpNode l1; l1.op = "linear"; l1.inputs = {x}; l1.outputs = {y1};
    l1.weights["weight"] = "w1.weight"; l1.weights["bias"] = "w1.bias";
    OpNode l2; l2.op = "linear"; l2.inputs = {x}; l2.outputs = {y2};
    l2.weights["weight"] = "w2.weight"; l2.weights["bias"] = "w2.bias";
    OpNode add; add.op = "add"; add.inputs = {y1, y2}; add.outputs = {out};
    fn.append_op(std::move(l1));
    fn.append_op(std::move(l2));
    fn.append_op(std::move(add));
    mod.functions = {fn};

    std::vector<float> xf(4 * D);
    for (int i = 0; i < 4 * D; ++i) xf[i] = static_cast<float>(x_f64[i]);
    auto ref = run_session(mod, "x", xf, {4, D}, "out");

    auto pipe = pass_reg.parse_pipeline(
        "graph-quantize<mode=trellis_2p0;group_size=32;use_obq=1;use_fwht=1;fwht_block_size=64;shared_fwht=1;scale_quant=uint8_row;min_elements=64>,O3"
    );
    CHECK(pipe.has_value());
    auto rep = pipe->run(mod, tti, wl, true, op_reg);
    CHECK(rep.has_value() && rep->verified);

    int n_trellis = 0, n_pre_rot = 0, n_shared_fwht = 0;
    for (OpId oid : mod.functions[0].op_order) {
        const auto* op = mod.functions[0].get_op(oid);
        if (!op || !op->alive) continue;
        if (op->op == "shared_fwht") ++n_shared_fwht;
        if (op->op == "trellis_linear") {
            ++n_trellis;
            if (op->attrs.get_bool("pre_rotated", false)) ++n_pre_rot;
            CHECK(op->attrs.get_int("L", 0) == 12);
            CHECK(op->attrs.get_int("k_bits", 0) == 4);
            CHECK(op->attrs.get_string("codebook_mode", "") == "ih4");
            CHECK(op->weights.count("codes") == 1);
            CHECK(op->weights.count("scales") == 1);
            CHECK(op->weights.count("scale_row") == 1);
        }
    }
    CHECK(n_trellis == 2);
    CHECK(n_shared_fwht == 1);
    CHECK(n_pre_rot == 2);

    auto got = run_session(mod, "x", xf, {4, D}, "out");
    double dot = 0.0, nr = 0.0, ng = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        dot += double(ref[i]) * double(got[i]);
        nr += double(ref[i]) * double(ref[i]);
        ng += double(got[i]) * double(got[i]);
    }
    double cos_sim = dot / std::sqrt(std::max(nr * ng, 1e-30));
    CHECK(cos_sim > 0.96);
}

// =========================================================================
// Test 18: C++23 GQA Attention Gauge Alignment + Non-Adjacent K=3 Centroid
//          GraphLoopFoldPass + WeightDedupPass
// =========================================================================
void test_graph_loop_fold_cluster_non_adjacent_and_centroid() {
    // 1. C++23 2-level GQA Attention head alignment (8 Q heads, 2 KV heads, dh=8)
    constexpr int NQ = 8, NKV = 2, DH = 8, D_IN = 32, D_OUT = 32;
    auto wq_b = rand_vec(NQ * DH * D_IN, 501);
    auto wk_b = rand_vec(NKV * DH * D_IN, 502);
    auto wv_b = rand_vec(NKV * DH * D_IN, 503);
    auto wo_b = rand_vec(D_OUT * NQ * DH, 504);
    std::vector<float> qb(wq_b.begin(), wq_b.end()), kb(wk_b.begin(), wk_b.end()),
                       vb(wv_b.begin(), wv_b.end()), ob(wo_b.begin(), wo_b.end());

    const int kv_perm[2] = {1, 0};
    const int q_perm[8] = {6, 4, 7, 5, 3, 1, 0, 2};
    std::vector<float> qt(qb.size()), kt(kb.size()), vt(vb.size()), ot(ob.size());
    for (int h = 0; h < NQ; ++h) {
        std::copy_n(qb.data() + static_cast<size_t>(q_perm[h]) * DH * D_IN, DH * D_IN,
                    qt.data() + static_cast<size_t>(h) * DH * D_IN);
        for (int r = 0; r < D_OUT; ++r) {
            std::copy_n(ob.data() + static_cast<size_t>(r) * NQ * DH + static_cast<size_t>(q_perm[h]) * DH, DH,
                        ot.data() + static_cast<size_t>(r) * NQ * DH + static_cast<size_t>(h) * DH);
        }
    }
    for (int h = 0; h < NKV; ++h) {
        std::copy_n(kb.data() + static_cast<size_t>(kv_perm[h]) * DH * D_IN, DH * D_IN,
                    kt.data() + static_cast<size_t>(h) * DH * D_IN);
        std::copy_n(vb.data() + static_cast<size_t>(kv_perm[h]) * DH * D_IN, DH * D_IN,
                    vt.data() + static_cast<size_t>(h) * DH * D_IN);
    }
    auto gqa_al = align_attention_qkv_o_f32(
        qb.data(), kb.data(), vb.data(), ob.data(),
        qt.data(), kt.data(), vt.data(), ot.data(),
        NQ, NKV, DH, D_IN, D_OUT
    );
    CHECK(gqa_al.w_cos_before < 0.35);
    CHECK(gqa_al.w_cos_after > 0.9999);

    // 2. Non-adjacent K=3 cluster GraphLoopFoldPass with centroid merging across [A0, B, A1, B, A2]
    auto op_reg = OpRegistry::make_default();
    auto target_reg = TargetRegistry::global();
    PatternRegistry pat_reg;
    PassRegistry pass_reg;
    register_builtin_passes(pass_reg, pat_reg);
    TargetTransformInfo tti(*target_reg.find("apple_m4_cpu"), op_reg);
    WorkloadSpec wl{4, OptObjective::Size};

    constexpr int D_MODEL = 16, D_FF_A = 24, D_FF_B = 12;
    auto wu0 = rand_vec(D_FF_A * D_MODEL, 601);
    auto wd0 = rand_vec(D_MODEL * D_FF_A, 602);
    auto wu1 = wu0, wd1 = wd0;
    auto wu2 = wu0, wd2 = wd0;
    auto n1 = rand_vec(D_FF_A * D_MODEL, 603);
    auto n2 = rand_vec(D_MODEL * D_FF_A, 604);
    for (size_t i = 0; i < wu0.size(); ++i) {
        wu1[i] += 0.04 * n1[i];
        wu2[i] -= 0.04 * n1[i];
    }
    for (size_t i = 0; i < wd0.size(); ++i) {
        wd1[i] += 0.04 * n2[i];
        wd2[i] -= 0.04 * n2[i];
    }
    auto wb_u = rand_vec(D_FF_B * D_MODEL, 605);
    auto wb_d = rand_vec(D_MODEL * D_FF_B, 606);

    WeightStore ws;
    add_f32_weight(ws, "a0.up", wu0, {D_FF_A, D_MODEL});
    add_f32_weight(ws, "a0.dn", wd0, {D_MODEL, D_FF_A});
    add_f32_weight(ws, "b0.up", wb_u, {D_FF_B, D_MODEL});
    add_f32_weight(ws, "b0.dn", wb_d, {D_MODEL, D_FF_B});
    add_f32_weight(ws, "a1.up", wu1, {D_FF_A, D_MODEL});
    add_f32_weight(ws, "a1.dn", wd1, {D_MODEL, D_FF_A});
    add_f32_weight(ws, "b1.up", wb_u, {D_FF_B, D_MODEL});
    add_f32_weight(ws, "b1.dn", wb_d, {D_MODEL, D_FF_B});
    add_f32_weight(ws, "a2.up", wu2, {D_FF_A, D_MODEL});
    add_f32_weight(ws, "a2.dn", wd2, {D_MODEL, D_FF_A});

    IRModule mod;
    mod.version = 2;
    mod.name = "non_adj_cluster_centroid";
    mod.default_function = "main";
    mod.weights = ws;

    IRFunction fn;
    fn.name = "main";
    TensorId cur = add_f32_tensor(fn, "x0", {2, D_MODEL});
    fn.input_ids = {cur};
    auto add_ffn_res = [&](TensorId xin, const std::string& pfx, int dff, const std::string& ku, const std::string& kd) -> TensorId {
        TensorId h1 = add_f32_tensor(fn, pfx + "_h1", {2, dff});
        TensorId h2 = add_f32_tensor(fn, pfx + "_h2", {2, dff});
        TensorId h3 = add_f32_tensor(fn, pfx + "_h3", {2, D_MODEL});
        TensorId y = add_f32_tensor(fn, pfx + "_y", {2, D_MODEL});
        OpNode o1; o1.op = "linear"; o1.inputs = {xin}; o1.outputs = {h1}; o1.weights["weight"] = ku;
        OpNode o2; o2.op = "silu";   o2.inputs = {h1};  o2.outputs = {h2};
        OpNode o3; o3.op = "linear"; o3.inputs = {h2};  o3.outputs = {h3}; o3.weights["weight"] = kd;
        OpNode o4; o4.op = "add";    o4.inputs = {xin, h3}; o4.outputs = {y};
        fn.append_op(o1); fn.append_op(o2); fn.append_op(o3); fn.append_op(o4);
        return y;
    };
    cur = add_ffn_res(cur, "a0", D_FF_A, "a0.up", "a0.dn");
    cur = add_ffn_res(cur, "b0", D_FF_B, "b0.up", "b0.dn");
    cur = add_ffn_res(cur, "a1", D_FF_A, "a1.up", "a1.dn");
    cur = add_ffn_res(cur, "b1", D_FF_B, "b1.up", "b1.dn");
    cur = add_ffn_res(cur, "a2", D_FF_A, "a2.up", "a2.dn");
    fn.output_ids = {cur};
    mod.functions = {fn};

    auto xd = rand_vec(2 * D_MODEL, 609);
    std::vector<float> xf(xd.begin(), xd.end());
    auto ref = run_session(mod, "x0", xf, {2, D_MODEL}, "a2_y");

    auto pipe = pass_reg.parse_pipeline(
        "graph-loop-fold<min_cosine=0.90;max_cluster_size=3;max_distance=4;centroid=1>,weight-dedup"
    );
    CHECK(pipe.has_value());
    auto rep = pipe->run(mod, tti, wl, true, op_reg);
    CHECK(rep.has_value() && rep->verified);
    // 10 weights (3 A-blocks + 2 B-blocks) collapsed to 4 weights (1 shared A centroid + 1 shared B)!
    CHECK(mod.weights->tensors.size() == 4);

    auto got = run_session(mod, "x0", xf, {2, D_MODEL}, "a2_y");
    CHECK(max_abs_diff(got, ref) < 0.2f);
}

// =========================================================================
// Test 19: C++23 Zero-Distillation Intra-Layer Folding C ABI
//          (Smooth-SwiGLU, Anchored Ridge, KV-Head Procrustes Fold,
//           MLP Neuron Fold + Refit, Joint Gate+Up Gram-SVD)
// =========================================================================
void test_intra_layer_folding_c_abi() {
    // 1. Smooth-SwiGLU gauge smoothing
    {
        constexpr int D_OUT = 16, D_FF = 64;
        std::vector<float> rms(D_FF, 1.0f);
        rms[0] = 40.0f;
        rms[17] = 25.0f;
        std::vector<float> wd(D_OUT * D_FF, 0.1f);
        for (int i = 0; i < D_OUT; ++i) {
            wd[i * D_FF + 0] = 0.005f;
            wd[i * D_FF + 17] = 0.008f;
        }
        std::vector<float> scales(D_FF, 0.0f);
        double sb = 0.0, sa = 0.0;
        CHECK(kiri_opt_smooth_swiglu_gauge_f32(
            rms.data(), wd.data(), D_OUT, D_FF, 0.5f, 32, 0.125f, 8.0f,
            scales.data(), &sb, &sa
        ) == 0);
        CHECK(sb > 35.0);
        CHECK(sa < sb * 0.35);
        CHECK(scales[0] > 4.0f && scales[17] > 3.0f);
    }

    // 2. Tikhonov-anchored FP64 ridge solver (exact recovery on excited subspace + safe anchor on nullspace)
    {
        constexpr int N_IN = 8, N_OUT = 4, T = 32;
        auto x_d = rand_vec(T * N_IN, 701);
        auto w_true = rand_vec(N_OUT * N_IN, 702);
        std::vector<double> w_init(N_OUT * N_IN, 0.0);
        // Zero out column 7 of X so it's unexcited; anchor w_init[:, 7] = 1.25
        for (int t = 0; t < T; ++t) x_d[t * N_IN + 7] = 0.0;
        for (int o = 0; o < N_OUT; ++o) w_init[o * N_IN + 7] = 1.25;

        std::vector<double> xtx(N_IN * N_IN, 0.0), ytx(N_OUT * N_IN, 0.0), w_out(N_OUT * N_IN, 0.0);
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < N_IN; ++i) {
                for (int j = 0; j < N_IN; ++j) xtx[i * N_IN + j] += x_d[t * N_IN + i] * x_d[t * N_IN + j];
            }
            for (int o = 0; o < N_OUT; ++o) {
                double y = 0.0;
                for (int j = 0; j < N_IN; ++j) y += w_true[o * N_IN + j] * x_d[t * N_IN + j];
                for (int i = 0; i < N_IN; ++i) ytx[o * N_IN + i] += y * x_d[t * N_IN + i];
            }
        }
        CHECK(kiri_opt_anchored_ridge_solve_f64(
            xtx.data(), ytx.data(), w_init.data(), N_OUT, N_IN, 1e-6, w_out.data()
        ) == 0);
        for (int o = 0; o < N_OUT; ++o) {
            for (int i = 0; i < 7; ++i) {
                CHECK(std::abs(w_out[o * N_IN + i] - w_true[o * N_IN + i]) < 1e-3);
            }
            // Unexcited column must stay anchored at 1.25!
            CHECK(std::abs(w_out[o * N_IN + 7] - 1.25) < 1e-9);
        }
    }

    // 3. KV-head Procrustes folding: 4 KV -> 2 KV with orthogonal rotated twin heads (0,2) and (1,3)
    {
        constexpr int T = 48, NQ = 8, NKV = 4, KEEP_KV = 2, DH = 4, D_IN = 16, D_OUT = 16;
        auto x_d = rand_vec(T * D_IN, 710);
        auto wq_d = rand_vec(NQ * DH * D_IN, 711);
        auto wk_d = rand_vec(NKV * DH * D_IN, 712);
        auto wv_d = rand_vec(NKV * DH * D_IN, 713);
        auto wo_d = rand_vec(D_OUT * NQ * DH, 714);
        std::vector<float> wq(wq_d.begin(), wq_d.end()), wk(wk_d.begin(), wk_d.end()),
                           wv(wv_d.begin(), wv_d.end()), wo(wo_d.begin(), wo_d.end());

        // Construct exact 4x4 orthogonal rotation R (2x2 Givens blocks)
        double th1 = 0.7, th2 = -1.1;
        float R[16] = {
            float(std::cos(th1)), float(-std::sin(th1)), 0.0f, 0.0f,
            float(std::sin(th1)), float(std::cos(th1)),  0.0f, 0.0f,
            0.0f, 0.0f, float(std::cos(th2)), float(-std::sin(th2)),
            0.0f, 0.0f, float(std::sin(th2)), float(std::cos(th2)),
        };
        // Set head 2 = (K0, R @ V0), head 3 = (K1, R @ V1)
        const size_t hw = DH * D_IN;
        for (int src = 0; src < 2; ++src) {
            int dst = src + 2;
            std::copy_n(wk.data() + src * hw, hw, wk.data() + dst * hw);
            for (int r = 0; r < DH; ++r) {
                for (int c = 0; c < D_IN; ++c) {
                    float acc = 0.0f;
                    for (int k = 0; k < DH; ++k) acc += R[r * DH + k] * wv[src * hw + k * D_IN + c];
                    wv[dst * hw + r * D_IN + c] = acc;
                }
            }
        }
        // Compute K_act, V_act [T, NKV, DH]
        std::vector<float> k_act(T * NKV * DH, 0.0f), v_act(T * NKV * DH, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < NKV; ++h) {
                for (int r = 0; r < DH; ++r) {
                    double sk = 0.0, sv = 0.0;
                    for (int c = 0; c < D_IN; ++c) {
                        sk += wk[h * hw + r * D_IN + c] * x_d[t * D_IN + c];
                        sv += wv[h * hw + r * D_IN + c] * x_d[t * D_IN + c];
                    }
                    k_act[(t * NKV + h) * DH + r] = float(sk);
                    v_act[(t * NKV + h) * DH + r] = float(sv);
                }
            }
        }

        std::vector<float> owq(wq.size()), owk(KEEP_KV * hw), owv(KEEP_KV * hw), owo(wo.size());
        std::vector<int32_t> clusters(NKV, -1);
        double mean_sim = 0.0;
        CHECK(kiri_opt_fold_kv_heads_f32(
            k_act.data(), v_act.data(), T,
            wq.data(), nullptr, wk.data(), nullptr, wv.data(), nullptr, wo.data(),
            NQ, NKV, KEEP_KV, DH, D_IN, D_OUT, 0.5f, 0.5f, 1,
            owq.data(), nullptr, owk.data(), nullptr, owv.data(), nullptr, owo.data(),
            clusters.data(), &mean_sim
        ) == 0);
        CHECK(mean_sim > 0.9999);
        CHECK(clusters[0] == 0 && clusters[1] == 2 && clusters[2] == 1 && clusters[3] == 3);
        // Verify merged V head 0 equals original V head 0 (since R^T @ (R @ V0) = V0)!
        for (size_t i = 0; i < hw; ++i) {
            CHECK(std::abs(owv[i] - wv[i]) < 1e-4f);
            CHECK(std::abs(owk[i] - wk[i]) < 1e-4f);
        }
    }

    // 4. MLP neuron folding + anchored ridge refit beats plain pruning
    {
        constexpr int T = 64, D_IN = 16, D_FF = 32, D_OUT = 16, KEEP_K = 20;
        auto act_d = rand_vec(T * D_FF, 720);
        auto wg_d = rand_vec(D_FF * D_IN, 721);
        auto wu_d = rand_vec(D_FF * D_IN, 722);
        auto wd_d = rand_vec(D_OUT * D_FF, 723);
        std::vector<float> act(act_d.begin(), act_d.end()), wg(wg_d.begin(), wg_d.end()),
                           wu(wu_d.begin(), wu_d.end()), wd(wd_d.begin(), wd_d.end());
        // Make last 6 neurons correlated with first 6 neurons so folding recovers them!
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < 6; ++k) act[t * D_FF + (D_FF - 6 + k)] = 0.9f * act[t * D_FF + k];
        }

        std::vector<float> g1(KEEP_K * D_IN), u1(KEEP_K * D_IN), d1(D_OUT * KEEP_K);
        std::vector<float> g2(KEEP_K * D_IN), u2(KEEP_K * D_IN), d2(D_OUT * KEEP_K);
        std::vector<int32_t> k1(KEEP_K), k2(KEEP_K);
        int32_t m1 = 0, m2 = 0;
        CHECK(kiri_opt_fold_mlp_neurons_f32(
            act.data(), T, wg.data(), nullptr, wu.data(), nullptr, wd.data(),
            D_IN, D_FF, D_OUT, KEEP_K, 0, 0.25f, 0, 1e-2,
            g1.data(), nullptr, u1.data(), nullptr, d1.data(), k1.data(), &m1
        ) == 0);
        CHECK(kiri_opt_fold_mlp_neurons_f32(
            act.data(), T, wg.data(), nullptr, wu.data(), nullptr, wd.data(),
            D_IN, D_FF, D_OUT, KEEP_K, 1, 0.25f, 1, 1e-2,
            g2.data(), nullptr, u2.data(), nullptr, d2.data(), k2.data(), &m2
        ) == 0);
        CHECK(m2 >= 1);

        double mse_plain = 0.0, mse_fold = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int o = 0; o < D_OUT; ++o) {
                double y_ref = 0.0, y1 = 0.0, y2 = 0.0;
                for (int k = 0; k < D_FF; ++k) y_ref += wd[o * D_FF + k] * act[t * D_FF + k];
                for (int k = 0; k < KEEP_K; ++k) {
                    y1 += d1[o * KEEP_K + k] * act[t * D_FF + k1[k]];
                    y2 += d2[o * KEEP_K + k] * act[t * D_FF + k2[k]];
                }
                mse_plain += (y1 - y_ref) * (y1 - y_ref);
                mse_fold += (y2 - y_ref) * (y2 - y_ref);
            }
        }
        CHECK(mse_fold < mse_plain * 0.5);
    }

    // 5. Gram-weighted Joint `[W_gate; W_up]` SVD recovers exact low-rank product
    {
        constexpr int D_IN = 16, D_FF = 24, R = 6;
        auto v_true = rand_vec(R * D_IN, 730);
        auto ug_true = rand_vec(D_FF * R, 731);
        auto uu_true = rand_vec(D_FF * R, 732);
        std::vector<float> wg(D_FF * D_IN, 0.0f), wu(D_FF * D_IN, 0.0f);
        for (int i = 0; i < D_FF; ++i) {
            for (int j = 0; j < D_IN; ++j) {
                double sg = 0.0, su = 0.0;
                for (int r = 0; r < R; ++r) {
                    sg += ug_true[i * R + r] * v_true[r * D_IN + j];
                    su += uu_true[i * R + r] * v_true[r * D_IN + j];
                }
                wg[i * D_IN + j] = float(sg);
                wu[i * D_IN + j] = float(su);
            }
        }
        // Random SPD Gram matrix G = X^T X
        auto x_d = rand_vec(64 * D_IN, 733);
        std::vector<double> G(D_IN * D_IN, 0.0);
        for (int t = 0; t < 64; ++t) {
            for (int i = 0; i < D_IN; ++i) {
                for (int j = 0; j < D_IN; ++j) G[i * D_IN + j] += x_d[t * D_IN + i] * x_d[t * D_IN + j] / 64.0;
            }
        }
        std::vector<float> ov(R * D_IN), oug(D_FF * R), ouu(D_FF * R);
        CHECK(kiri_opt_factorize_joint_gated_mlp_f32(
            wg.data(), wu.data(), G.data(), D_FF, D_IN, R, 1e-4,
            ov.data(), oug.data(), ouu.data()
        ) == 0);
        float max_err = 0.0f;
        for (int i = 0; i < D_FF; ++i) {
            for (int j = 0; j < D_IN; ++j) {
                float rg = 0.0f, ru = 0.0f;
                for (int r = 0; r < R; ++r) {
                    rg += oug[i * R + r] * ov[r * D_IN + j];
                    ru += ouu[i * R + r] * ov[r * D_IN + j];
                }
                max_err = std::max(max_err, std::abs(rg - wg[i * D_IN + j]));
                max_err = std::max(max_err, std::abs(ru - wu[i * D_IN + j]));
            }
        }
        CHECK(max_err < 1e-4f);
    }
}

// =========================================================================
// Test 20: LLM Structural Acceleration Passes (Quantized Horizontal Fuse,
//          Unit RMSNorm Strip, Sub-Block Skip, CLA KV-Share, lm_head SVD,
//          Zero-Byte Multi-Function Self-Speculative Draft)
// =========================================================================
void test_llm_structural_accel_passes() {
    auto op_reg = OpRegistry::make_default();
    auto target_reg = TargetRegistry::global();
    PatternRegistry pat_reg;
    PassRegistry pass_reg;
    register_builtin_passes(pass_reg, pat_reg);
    TargetTransformInfo tti(*target_reg.find("apple_m4_cpu"), op_reg);
    WorkloadSpec wl{1, OptObjective::Latency};

    // 20a. Unit RMSNorm stripping + bit-exact W4 horizontal linear fusion + Runtime parity
    {
        constexpr int D = 32;
        WeightStore ws;
        add_f32_weight(ws, "norm.weight", std::vector<double>(D, 1.0), {D});
        add_f32_weight(ws, "blk.q_proj.weight", rand_vec(D * D, 801), {D, D});
        add_f32_weight(ws, "blk.k_proj.weight", rand_vec(D * D, 802), {D, D});
        add_f32_weight(ws, "blk.v_proj.weight", rand_vec(D * D, 803), {D, D});

        IRModule mod; mod.version = 2; mod.name = "w4_hfuse"; mod.default_function = "main"; mod.weights = ws;
        IRFunction fn; fn.name = "main";
        TensorId x = add_f32_tensor(fn, "x", {1, 2, D});
        TensorId xn = add_f32_tensor(fn, "xn", {1, 2, D});
        TensorId q = add_f32_tensor(fn, "q", {1, 2, D});
        TensorId k = add_f32_tensor(fn, "k", {1, 2, D});
        TensorId v = add_f32_tensor(fn, "v", {1, 2, D});
        TensorId qk = add_f32_tensor(fn, "qk", {1, 2, D});
        TensorId y = add_f32_tensor(fn, "y", {1, 2, D});
        fn.input_ids = {x}; fn.output_ids = {y};
        OpNode rn; rn.op = "rms_norm"; rn.inputs = {x}; rn.outputs = {xn}; rn.weights["weight"] = "norm.weight";
        json_set(rn.attrs, "eps", make_json_double(1e-5));
        OpNode oq; oq.op = "linear"; oq.inputs = {xn}; oq.outputs = {q}; oq.weights["weight"] = "blk.q_proj.weight";
        OpNode ok; ok.op = "linear"; ok.inputs = {xn}; ok.outputs = {k}; ok.weights["weight"] = "blk.k_proj.weight";
        OpNode ov; ov.op = "linear"; ov.inputs = {xn}; ov.outputs = {v}; ov.weights["weight"] = "blk.v_proj.weight";
        OpNode a1; a1.op = "add"; a1.inputs = {q, k}; a1.outputs = {qk};
        OpNode a2; a2.op = "add"; a2.inputs = {qk, v}; a2.outputs = {y};
        fn.append_op(rn); fn.append_op(oq); fn.append_op(ok); fn.append_op(ov); fn.append_op(a1); fn.append_op(a2);
        mod.functions = {fn};

        // Quantize to W4 FIRST (simulating PyTorch Recipe.quantize export), then run fuse-norm-linear + horizontal-linear-fuse!
        auto qpipe = pass_reg.parse_pipeline("graph-quantize<mode=4bit;group_size=32;min_elements=64>,arena-plan");
        CHECK(qpipe.has_value());
        CHECK(qpipe->run(mod, tti, wl, true, op_reg).has_value());

        auto xd = rand_vec(2 * D, 805);
        std::vector<float> xf(xd.begin(), xd.end());
        auto ref = run_session(mod, "x", xf, {1, 2, D}, "y");

        auto fpipe = pass_reg.parse_pipeline("fuse-norm-linear,horizontal-linear-fuse<force=1>,weight-dedup,arena-plan");
        CHECK(fpipe.has_value());
        auto frep = fpipe->run(mod, tti, wl, true, op_reg);
        CHECK(frep.has_value() && frep->verified);

        int n_w4 = 0;
        bool norm_stripped = false;
        for (OpId oid : mod.functions[0].op_order) {
            const auto* op = mod.functions[0].get_op(oid);
            if (!op || !op->alive) continue;
            if (op->op == "w4_linear") ++n_w4;
            if (op->op == "rms_norm" && !op->weights.contains("weight")) norm_stripped = true;
        }
        CHECK(n_w4 == 1); // 3 w4_linear siblings fused into 1!
        CHECK(norm_stripped);
        uint64_t allocs = 999;
        auto got = run_session(mod, "x", xf, {1, 2, D}, "y", &allocs);
        CHECK(allocs == 0);
        CHECK(max_abs_diff(ref, got) < 1e-5f);
    }

    // 20b. graph-lm-head-opt (exact rank-8 recovery + runtime parity)
    {
        constexpr int V = 64, D = 16, R = 8;
        auto v_t = rand_vec(R * D, 810);
        auto u_t = rand_vec(V * R, 811);
        std::vector<double> w_lm(V * D, 0.0);
        for (int i = 0; i < V; ++i)
            for (int j = 0; j < D; ++j)
                for (int r = 0; r < R; ++r)
                    w_lm[i * D + j] += u_t[i * R + r] * v_t[r * D + j];
        WeightStore ws;
        add_f32_weight(ws, "lm_head.weight", w_lm, {V, D});
        IRModule mod; mod.version = 2; mod.name = "lm_svd"; mod.default_function = "main"; mod.weights = ws;
        IRFunction fn; fn.name = "main";
        TensorId x = add_f32_tensor(fn, "x", {1, 2, D});
        TensorId y = add_f32_tensor(fn, "y", {1, 2, V});
        fn.input_ids = {x}; fn.output_ids = {y};
        OpNode o; o.op = "linear"; o.inputs = {x}; o.outputs = {y}; o.weights["weight"] = "lm_head.weight";
        fn.append_op(o);
        CHECK(fn.plan_arena(true).has_value());
        mod.functions = {fn};

        auto xd = rand_vec(2 * D, 812);
        std::vector<float> xf(xd.begin(), xd.end());
        auto ref = run_session(mod, "x", xf, {1, 2, D}, "y");

        auto pipe = pass_reg.parse_pipeline("graph-lm-head-opt<rank=8;min_vocab=32>,weight-dedup,arena-plan");
        CHECK(pipe.has_value());
        CHECK(pipe->run(mod, tti, wl, true, op_reg).has_value());
        CHECK(mod.functions[0].live_op_count() == 2); // proj_in + proj_out
        uint64_t allocs = 999;
        auto got = run_session(mod, "x", xf, {1, 2, D}, "y", &allocs);
        CHECK(allocs == 0);
        CHECK(max_abs_diff(ref, got) < 1e-4f);
    }

    // 20c. Sub-block skip (scope=attn) + CLA graph-kv-share + Zero-byte graph-gen-draft
    {
        constexpr int D = 16, H = 2, DH = 8, T = 2;
        WeightStore ws;
        IRModule mod; mod.version = 2; mod.name = "llm_accel"; mod.default_function = "decode";
        IRFunction fn; fn.name = "decode";
        TensorId cur = add_f32_tensor(fn, "x", {1, T, D});
        fn.input_ids = {cur};

        auto add_layer = [&](TensorId xin, int idx) -> TensorId {
            std::string p = "l" + std::to_string(idx);
            std::string wq = add_f32_weight(ws, p + ".q", rand_vec(D * D, 820 + idx * 10), {D, D});
            std::string wk = add_f32_weight(ws, p + ".k", rand_vec(D * D, 821 + idx * 10), {D, D});
            std::string wv = add_f32_weight(ws, p + ".v", rand_vec(D * D, 822 + idx * 10), {D, D});
            std::string wo = add_f32_weight(ws, p + ".o", rand_vec(D * D, 823 + idx * 10), {D, D});
            std::string wm1 = add_f32_weight(ws, p + ".m1", rand_vec(2 * D * D, 824 + idx * 10), {2 * D, D});
            std::string wm2 = add_f32_weight(ws, p + ".m2", rand_vec(D * 2 * D, 825 + idx * 10), {D, 2 * D});

            TensorId q = add_f32_tensor(fn, p + "_q", {1, T, D});
            TensorId k = add_f32_tensor(fn, p + "_k", {1, T, D});
            TensorId v = add_f32_tensor(fn, p + "_v", {1, T, D});
            TensorId q4 = add_f32_tensor(fn, p + "_q4", {1, H, T, DH});
            TensorId k4 = add_f32_tensor(fn, p + "_k4", {1, H, T, DH});
            TensorId v4 = add_f32_tensor(fn, p + "_v4", {1, H, T, DH});
            TensorId sd = add_f32_tensor(fn, p + "_sd", {1, H, T, DH});
            TensorId sd3 = add_f32_tensor(fn, p + "_sd3", {1, T, D});
            TensorId ao = add_f32_tensor(fn, p + "_ao", {1, T, D});
            TensorId h1 = add_f32_tensor(fn, p + "_h1", {1, T, D});

            OpNode oq; oq.op = "linear"; oq.inputs = {xin}; oq.outputs = {q}; oq.weights["weight"] = wq;
            OpNode ok; ok.op = "linear"; ok.inputs = {xin}; ok.outputs = {k}; ok.weights["weight"] = wk;
            OpNode ov; ov.op = "linear"; ov.inputs = {xin}; ov.outputs = {v}; ov.weights["weight"] = wv;
            OpNode rq; rq.op = "reshape"; rq.inputs = {q}; rq.outputs = {q4};
            OpNode rk; rk.op = "reshape"; rk.inputs = {k}; rk.outputs = {k4};
            OpNode rv; rv.op = "reshape"; rv.inputs = {v}; rv.outputs = {v4};
            OpNode sdp; sdp.op = "sdpa"; sdp.inputs = {q4, k4, v4}; sdp.outputs = {sd};
            json_set(sdp.attrs, "causal", make_json_bool(true));
            OpNode rs; rs.op = "reshape"; rs.inputs = {sd}; rs.outputs = {sd3};
            OpNode oo; oo.op = "linear"; oo.inputs = {sd3}; oo.outputs = {ao}; oo.weights["weight"] = wo;
            OpNode ra; ra.op = "add"; ra.inputs = {xin, ao}; ra.outputs = {h1};
            fn.append_op(oq); fn.append_op(ok); fn.append_op(ov);
            fn.append_op(rq); fn.append_op(rk); fn.append_op(rv);
            fn.append_op(sdp); fn.append_op(rs); fn.append_op(oo); fn.append_op(ra);

            TensorId u1 = add_f32_tensor(fn, p + "_u1", {1, T, 2 * D});
            TensorId u2 = add_f32_tensor(fn, p + "_u2", {1, T, 2 * D});
            TensorId u3 = add_f32_tensor(fn, p + "_u3", {1, T, D});
            TensorId y = add_f32_tensor(fn, p + "_y", {1, T, D});
            OpNode m1; m1.op = "linear"; m1.inputs = {h1}; m1.outputs = {u1}; m1.weights["weight"] = wm1;
            OpNode act; act.op = "silu"; act.inputs = {u1}; act.outputs = {u2};
            OpNode m2; m2.op = "linear"; m2.inputs = {u2}; m2.outputs = {u3}; m2.weights["weight"] = wm2;
            OpNode rm; rm.op = "add"; rm.inputs = {h1, u3}; rm.outputs = {y};
            fn.append_op(m1); fn.append_op(act); fn.append_op(m2); fn.append_op(rm);
            return y;
        };

        for (int i = 0; i < 4; ++i) cur = add_layer(cur, i);
        fn.output_ids = {cur};
        CHECK(fn.plan_arena(true).has_value());
        mod.functions = {fn};
        mod.weights = ws;

        // 1. Test CLA graph-kv-share<stride=2> on a copy: removes 2 layers' k_proj & v_proj!
        {
            IRModule m_kv = mod;
            size_t ops_before = m_kv.functions[0].live_op_count();
            auto p_kv = pass_reg.parse_pipeline("graph-kv-share<stride=2>,dce,weight-dedup,arena-plan");
            CHECK(p_kv.has_value());
            auto r_kv = p_kv->run(m_kv, tti, wl, true, op_reg);
            CHECK(r_kv.has_value() && r_kv->verified);
            CHECK(m_kv.functions[0].live_op_count() < ops_before);
            CHECK(m_kv.weights->tensors.size() == mod.weights->tensors.size() - 4); // 2 layers * (k + v) dropped!
        }

        // 2. Test scope=attn selective bypass: removes attention sub-blocks while keeping all 4 MLPs!
        {
            IRModule m_at = mod;
            auto p_at = pass_reg.parse_pipeline("graph-block-bypass<keep_ratio=0.5;scope=attn>,dce,arena-plan");
            CHECK(p_at.has_value());
            auto r_at = p_at->run(m_at, tti, wl, true, op_reg);
            CHECK(r_at.has_value() && r_at->verified);
            int n_sdpa = 0, n_silu = 0;
            for (OpId oid : m_at.functions[0].op_order) {
                const auto* op = m_at.functions[0].get_op(oid);
                if (!op || !op->alive) continue;
                if (op->op == "sdpa") ++n_sdpa;
                if (op->op == "silu") ++n_silu;
            }
            CHECK(n_sdpa == 2); // 2 of 4 attention sub-blocks skipped!
            CHECK(n_silu == 4); // All 4 MLPs kept untouched!
        }

        // 3. Test zero-extra-byte graph-gen-draft<keep_ratio=0.5;kv_share_stride=2>
        {
            IRModule m_dr = mod;
            const size_t bytes_before = m_dr.weights->total_bytes();
            const size_t ops_target = m_dr.functions[0].live_op_count();
            auto p_dr = pass_reg.parse_pipeline("graph-gen-draft<keep_ratio=0.5;scope=all;kv_share_stride=2>");
            CHECK(p_dr.has_value());
            auto r_dr = p_dr->run(m_dr, tti, wl, true, op_reg);
            CHECK(r_dr.has_value() && r_dr->verified);
            CHECK(m_dr.functions.size() == 2);
            const auto* dfn = m_dr.find_function("draft_decode");
            CHECK(dfn != nullptr);
            CHECK(dfn->live_op_count() < ops_target);
            CHECK(m_dr.weights->total_bytes() == bytes_before); // STRICTLY +0 EXTRA WEIGHT BYTES!
            CHECK(m_dr.pipeline.find("speculative") != nullptr);
            CHECK(m_dr.pipeline.find("speculative")->get_string("draft_function") == "draft_decode");
            CHECK(m_dr.pipeline.find("speculative")->get_int("extra_weight_bytes", -1) == 0);
        }
    }
}

} // namespace

int main() {
    RUN_TEST(test_ir_v1_v2_and_safetensors_roundtrip);
    RUN_TEST(test_verifier_diagnostics);
    RUN_TEST(test_e2e_o3_optimization_and_runtime_parity);
    RUN_TEST(test_specialized_passes);
    RUN_TEST(test_extensibility_and_bisect_and_solver);
    RUN_TEST(test_c_abi);
    RUN_TEST(test_vertical_orchestrator_analyses_and_fixpoint);
    RUN_TEST(test_vertical_guarded_rollback_and_bridge);
    RUN_TEST(test_pgo_roundtrip_and_native_quant_passes);
    RUN_TEST(test_e8_lrq_rules_and_multifn_v2_sharing);
    RUN_TEST(test_target_aliases_and_metal_preset);
    RUN_TEST(test_vertical_passes_embed_mixed_conv1d_bypass);
    RUN_TEST(test_fast_cholesky_obq_ecvq_shared_fwht_and_fuse_siblings);
    RUN_TEST(test_scale_bias_preservation);
    RUN_TEST(test_fused_name_preservation_u8_scales_and_embed_rules);
    RUN_TEST(test_loop_align_graph_loop_fold_and_solver_swap);
    RUN_TEST(test_graph_quantize_trellis_parity);
    RUN_TEST(test_graph_loop_fold_cluster_non_adjacent_and_centroid);
    RUN_TEST(test_intra_layer_folding_c_abi);
    RUN_TEST(test_llm_structural_accel_passes);
    std::cout << "\nALL " << g_passed << " KIRI C++23 OPTIMIZER TESTS PASSED!\n";
    return 0;
}
