#include "kiri_egraph.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <queue>
#include <sstream>

namespace kiri::compiler {

namespace {

std::string fmt_double_key(double v) {
    if (std::abs(v) < 1e-15) v = 0.0;
    std::ostringstream oss;
    oss << std::setprecision(15) << v;
    return oss.str();
}

std::string fmt_i64_vec(const std::vector<int64_t>& v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) out += ",";
        out += std::to_string(v[i]);
    }
    out += "]";
    return out;
}

std::string clamp_hint(std::string s, size_t max_len = 96) {
    if (s.size() > max_len) s.resize(max_len);
    return s;
}

std::vector<int64_t> get_perm_from_attrs(const kiri::json::Value& attrs, size_t rank) {
    kiri::Vec<int64_t> raw;
    if (attrs.get_int_array("perm", raw) || attrs.get_int_array("dims", raw)) {
        return std::vector<int64_t>(raw.begin(), raw.end());
    }
    if (rank == 2) return {1, 0};
    std::vector<int64_t> p(rank);
    for (size_t i = 0; i < rank; ++i) p[i] = static_cast<int64_t>(i);
    return p;
}

bool is_identity_perm(const std::vector<int64_t>& perm) {
    for (size_t i = 0; i < perm.size(); ++i) {
        if (perm[i] != static_cast<int64_t>(i)) return false;
    }
    return true;
}

bool is_valid_perm(const std::vector<int64_t>& perm, size_t rank) {
    if (perm.size() != rank) return false;
    std::vector<bool> seen(rank, false);
    for (int64_t p : perm) {
        if (p < 0 || static_cast<size_t>(p) >= rank) return false;
        if (seen[static_cast<size_t>(p)]) return false;
        seen[static_cast<size_t>(p)] = true;
    }
    return true;
}

std::vector<int64_t> invert_perm(const std::vector<int64_t>& perm) {
    std::vector<int64_t> inv(perm.size(), 0);
    for (size_t i = 0; i < perm.size(); ++i) {
        inv[static_cast<size_t>(perm[i])] = static_cast<int64_t>(i);
    }
    return inv;
}

std::vector<int64_t> compose_perm(const std::vector<int64_t>& p1, const std::vector<int64_t>& p2) {
    // Applies p1 first, then p2: out[i] = in[p1[p2[i]]]
    std::vector<int64_t> comp(p1.size());
    for (size_t i = 0; i < p1.size(); ++i) {
        comp[i] = p1[static_cast<size_t>(p2[i])];
    }
    return comp;
}

EClassMeta permute_meta(const EClassMeta& src, const std::vector<int64_t>& perm, std::string suffix = "_t") {
    EClassMeta out = src;
    out.shape.resize(perm.size());
    for (size_t i = 0; i < perm.size(); ++i) {
        out.shape[i] = src.shape[static_cast<size_t>(perm[i])];
    }
    if (src.sym_shape.size() == perm.size()) {
        out.sym_shape.resize(perm.size());
        for (size_t i = 0; i < perm.size(); ++i) {
            out.sym_shape[i] = src.sym_shape[static_cast<size_t>(perm[i])];
        }
    } else {
        out.sym_shape.clear();
    }
    out.name_hint = clamp_hint(src.name_hint + suffix, 80);
    out.recompute_bytes();
    return out;
}

bool is_unary_layout_transparent(std::string_view op) {
    return op == "silu" || op == "gelu" || op == "relu" || op == "tanh" ||
           op == "sigmoid" || op == "sin" || op == "cos" || op == "neg" ||
           op == "exp" || op == "log" || op == "sqrt" || op == "scale" ||
           op == "cast";
}

bool is_binary_layout_transparent(std::string_view op) {
    return op == "add" || op == "sub" || op == "mul" || op == "div" || op == "residual_add";
}

bool has_fused_epilogue(const kiri::json::Value& attrs) {
    std::string a = attrs.get_string("fused_act", "");
    if (!a.empty() && a != "none") return true;
    return attrs.get_bool("fused_residual", false);
}

bool has_fused_act_attr(const kiri::json::Value& attrs) {
    std::string a = attrs.get_string("fused_act", "");
    return !a.empty() && a != "none";
}

bool has_fused_res_attr(const kiri::json::Value& attrs) {
    return attrs.get_bool("fused_residual", false);
}

double scale_act_bytes_meta(const EClassMeta& meta, int64_t batch_tokens) {
    double b = static_cast<double>(meta.bytes);
    if (batch_tokens > 0 && meta.shape.size() >= 2 && meta.shape[meta.shape.size() - 2] > 0) {
        double cur_m = static_cast<double>(meta.shape[0]);
        if (meta.shape.size() >= 3) cur_m *= static_cast<double>(meta.shape[1]);
        if (cur_m > 0.0) {
            return b * (static_cast<double>(batch_tokens) / cur_m);
        }
    }
    return b;
}

double eval_unary_scalar(std::string_view op, double v) {
    if (op == "silu") return v / (1.0 + std::exp(-v));
    if (op == "gelu") return 0.5 * v * (1.0 + std::erf(v * 0.7071067811865475244));
    if (op == "gelu_tanh") {
        double c = 0.7978845608028654 * (v + 0.044715 * v * v * v);
        return 0.5 * v * (1.0 + std::tanh(c));
    }
    if (op == "relu") return v > 0.0 ? v : 0.0;
    if (op == "tanh") return std::tanh(v);
    if (op == "sigmoid") return 1.0 / (1.0 + std::exp(-v));
    if (op == "sin") return std::sin(v);
    if (op == "cos") return std::cos(v);
    if (op == "neg") return -v;
    if (op == "exp") return std::exp(v);
    if (op == "log") return std::log(v);
    if (op == "sqrt") return std::sqrt(v);
    return v;
}

bool is_const_foldable_unary(std::string_view op) {
    return op == "silu" || op == "gelu" || op == "relu" || op == "tanh" ||
           op == "sigmoid" || op == "sin" || op == "cos" || op == "neg" ||
           op == "exp" || op == "log" || op == "sqrt";
}

bool compute_broadcast_shape(
    const std::vector<int64_t>& a,
    const std::vector<int64_t>& b,
    std::vector<int64_t>& out
) {
    const size_t r = std::max(a.size(), b.size());
    out.resize(r, 1);
    for (size_t i = 0; i < r; ++i) {
        int64_t da = (i < r - a.size()) ? 1 : a[i - (r - a.size())];
        int64_t db = (i < r - b.size()) ? 1 : b[i - (r - b.size())];
        if (da != db && da != 1 && db != 1) return false;
        out[i] = std::max(da, db);
    }
    return true;
}

WExprId find_constant_wexpr(const ENode& n) {
    if (n.kind != ENodeKind::Op || n.op != "constant" || !n.inputs.empty()) return INVALID_WEXPR;
    if (auto it = n.weights.find("value"); it != n.weights.end()) return it->second;
    if (auto it = n.weights.find("weight"); it != n.weights.end()) return it->second;
    return INVALID_WEXPR;
}

bool is_trivial_layout_transpose(
    const EClassMeta& in_meta,
    const std::vector<int64_t>& perm
) {
    const size_t rank = in_meta.shape.size();
    if (!is_valid_perm(perm, rank)) return false;
    auto is_nontrivial_axis = [&](size_t d) -> bool {
        if (d < in_meta.sym_shape.size() && !in_meta.sym_shape[d].empty()) return true;
        return in_meta.shape[d] != 1;
    };
    std::vector<size_t> orig_order;
    std::vector<size_t> perm_order;
    for (size_t d = 0; d < rank; ++d) {
        if (is_nontrivial_axis(d)) orig_order.push_back(d);
    }
    for (size_t i = 0; i < rank; ++i) {
        size_t d = static_cast<size_t>(perm[i]);
        if (is_nontrivial_axis(d)) perm_order.push_back(d);
    }
    return orig_order == perm_order;
}

bool supports_mixed_float_io(std::string_view op) {
    return op == "rms_norm" || op == "layer_norm" ||
           op == "linear" || op == "w4_linear" || op == "w8_linear" ||
           op == "e8_linear" || op == "trellis_linear" ||
           op == "silu" || op == "gelu" || op == "relu" ||
           op == "tanh" || op == "sigmoid" || op == "scale";
}

bool is_zero_pad_mode(std::string_view mode) {
    return mode == "constant" || mode == "zero" || mode == "zeros";
}

int enode_effective_bits(const ENode& node, const WeightExprStore& ws) {
    if (node.op == "e8_linear") {
        int k = static_cast<int>(node.attrs.get_int("k_level", node.attrs.get_int("k", 4)));
        return std::clamp(k, 1, 4);
    }
    if (node.op == "trellis_linear") {
        int kb = static_cast<int>(node.attrs.get_int("k_bits", 3));
        return std::clamp((kb + 1) / 2, 1, 3);
    }
    if (node.op == "w4_linear") return 4;
    if (node.op == "w8_linear") return 8;
    if (auto it = node.weights.find("weight"); it != node.weights.end()) {
        if (const auto* we = ws.get(it->second)) {
            return static_cast<int>(dtype_nbytes(we->dtype) * 8);
        }
    }
    return 16;
}

} // namespace

// =========================================================================
// WeightExprStore Implementation
// =========================================================================

WExprId WeightExprStore::intern_expr(std::string key, WeightExpr expr) {
    if (auto it = intern_.find(key); it != intern_.end()) {
        return it->second;
    }
    WExprId id = static_cast<WExprId>(exprs_.size());
    exprs_.push_back(std::move(expr));
    intern_.emplace(std::move(key), id);
    return id;
}

WExprId WeightExprStore::make_raw(const std::string& key) {
    WeightExpr e;
    e.kind = WeightExprKind::Raw;
    e.raw_key = key;
    e.name_hint = key;
    if (base_) {
        if (const auto* wt = base_->find(key)) {
            e.dtype = wt->dtype;
            e.shape = wt->shape;
            e.nbytes = wt->nbytes();
        }
    }
    return intern_expr("raw|" + key, std::move(e));
}

WExprId WeightExprStore::make_scale(WExprId inner, double alpha) {
    const auto* w = get(inner);
    if (!w || !is_floating_dtype(w->dtype)) return INVALID_WEXPR;
    if (std::abs(alpha - 1.0) <= 1e-12) return inner;
    if (w->kind == WeightExprKind::Scale) {
        return make_scale(w->a, w->alpha * alpha);
    }
    WeightExpr e;
    e.kind = WeightExprKind::Scale;
    e.a = inner;
    e.alpha = alpha;
    e.dtype = w->dtype;
    e.shape = w->shape;
    e.nbytes = w->nbytes;
    e.name_hint = clamp_hint(w->name_hint + "_sc");
    return intern_expr("sc|" + std::to_string(inner) + "|" + fmt_double_key(alpha), std::move(e));
}

WExprId WeightExprStore::make_scale_add(WExprId inner, double alpha, double beta) {
    const auto* w = get(inner);
    if (!w || !is_floating_dtype(w->dtype)) return INVALID_WEXPR;
    if (std::abs(alpha - 1.0) <= 1e-12 && std::abs(beta) <= 1e-12) return inner;
    if (std::abs(beta) <= 1e-12) return make_scale(inner, alpha);
    if (w->kind == WeightExprKind::ScaleAdd) {
        return make_scale_add(w->a, w->alpha * alpha, w->beta * alpha + beta);
    }
    WeightExpr e;
    e.kind = WeightExprKind::ScaleAdd;
    e.a = inner;
    e.alpha = alpha;
    e.beta = beta;
    e.dtype = w->dtype;
    e.shape = w->shape;
    e.nbytes = w->nbytes;
    e.name_hint = clamp_hint(w->name_hint + "_sa");
    return intern_expr(
        "sa|" + std::to_string(inner) + "|" + fmt_double_key(alpha) + "|" + fmt_double_key(beta),
        std::move(e)
    );
}

WExprId WeightExprStore::make_broadcast(double value, int64_t size, KiriDType dtype, std::string name_hint) {
    if (size <= 0 || !is_floating_dtype(dtype)) return INVALID_WEXPR;
    WeightExpr e;
    e.kind = WeightExprKind::BroadcastScalar;
    e.alpha = value;
    e.dtype = dtype;
    e.shape = {size};
    e.nbytes = static_cast<size_t>(size) * dtype_nbytes(dtype);
    e.name_hint = clamp_hint(std::move(name_hint));
    return intern_expr(
        "bcast|" + fmt_double_key(value) + "|" + std::to_string(size) + "|" +
            std::to_string(static_cast<int>(dtype)),
        std::move(e)
    );
}

WExprId WeightExprStore::make_matmul(WExprId w2_id, WExprId w1_id) {
    const auto* w2 = get(w2_id);
    const auto* w1 = get(w1_id);
    if (!w2 || !w1) return INVALID_WEXPR;
    if (!is_floating_dtype(w2->dtype) || !is_floating_dtype(w1->dtype)) return INVALID_WEXPR;
    if (w2->dtype != w1->dtype) return INVALID_WEXPR; // Preserve explicit mixed-precision boundaries
    if (w2->shape.size() != 2 || w1->shape.size() != 2) return INVALID_WEXPR;
    if (w2->shape[1] != w1->shape[0]) return INVALID_WEXPR;
    const int64_t N = w2->shape[0];
    const int64_t K = w1->shape[1];
    if (N <= 0 || K <= 0) return INVALID_WEXPR;

    WeightExpr e;
    e.kind = WeightExprKind::MatMul;
    e.a = w2_id;
    e.b = w1_id;
    e.dtype = w2->dtype;
    e.shape = {N, K};
    e.nbytes = static_cast<size_t>(N * K) * dtype_nbytes(e.dtype);
    e.name_hint = clamp_hint(w2->name_hint + "_mm");
    return intern_expr("mm|" + std::to_string(w2_id) + "|" + std::to_string(w1_id), std::move(e));
}

WExprId WeightExprStore::make_matvec_add(WExprId w2_id, WExprId b1_id, WExprId b2_id) {
    const auto* w2 = get(w2_id);
    const auto* b1 = get(b1_id);
    if (!w2 || !b1) return INVALID_WEXPR;
    if (!is_floating_dtype(w2->dtype) || !is_floating_dtype(b1->dtype)) return INVALID_WEXPR;
    if (w2->shape.size() != 2 || b1->shape.size() != 1 || w2->shape[1] != b1->shape[0]) return INVALID_WEXPR;
    const int64_t N = w2->shape[0];
    KiriDType dt = b1->dtype;
    if (b2_id != INVALID_WEXPR) {
        const auto* b2 = get(b2_id);
        if (!b2 || !is_floating_dtype(b2->dtype) || b2->shape.size() != 1 || b2->shape[0] != N) {
            return INVALID_WEXPR;
        }
        dt = b2->dtype;
    }

    WeightExpr e;
    e.kind = WeightExprKind::MatVecAdd;
    e.a = w2_id;
    e.b = b1_id;
    e.c = b2_id;
    e.dtype = dt;
    e.shape = {N};
    e.nbytes = static_cast<size_t>(N) * dtype_nbytes(dt);
    e.name_hint = clamp_hint(w2->name_hint + "_mvb");
    return intern_expr(
        "mva|" + std::to_string(w2_id) + "|" + std::to_string(b1_id) + "|" + std::to_string(b2_id),
        std::move(e)
    );
}

WExprId WeightExprStore::make_add(WExprId a_id, WExprId b_id) {
    const auto* a = get(a_id);
    const auto* b = get(b_id);
    if (!a || !b) return INVALID_WEXPR;
    if (!is_floating_dtype(a->dtype) || !is_floating_dtype(b->dtype)) return INVALID_WEXPR;
    if (a->shape != b->shape || a->shape.empty()) return INVALID_WEXPR;
    if (a_id > b_id) {
        std::swap(a_id, b_id);
        std::swap(a, b);
    }

    WeightExpr e;
    e.kind = WeightExprKind::Add;
    e.a = a_id;
    e.b = b_id;
    e.dtype = a->dtype;
    e.shape = a->shape;
    e.nbytes = a->nbytes;
    e.name_hint = clamp_hint(a->name_hint + "_add");
    return intern_expr("add|" + std::to_string(a_id) + "|" + std::to_string(b_id), std::move(e));
}

WExprId WeightExprStore::make_mul_col(WExprId w_id, WExprId g_id) {
    const auto* w = get(w_id);
    const auto* g = get(g_id);
    if (!w || !g) return INVALID_WEXPR;
    if (!is_floating_dtype(w->dtype) || !is_floating_dtype(g->dtype)) return INVALID_WEXPR;
    if (w->shape.size() != 2 || !is_trailing_vector(g_id, w->shape[1])) return INVALID_WEXPR;

    WeightExpr e;
    e.kind = WeightExprKind::MulCol;
    e.a = w_id;
    e.b = g_id;
    e.dtype = w->dtype;
    e.shape = w->shape;
    e.nbytes = w->nbytes;
    e.name_hint = clamp_hint(w->name_hint + "_mc");
    return intern_expr("mc|" + std::to_string(w_id) + "|" + std::to_string(g_id), std::move(e));
}

WExprId WeightExprStore::make_mul_row(WExprId w_id, WExprId g_id) {
    const auto* w = get(w_id);
    const auto* g = get(g_id);
    if (!w || !g) return INVALID_WEXPR;
    if (!is_floating_dtype(w->dtype) || !is_floating_dtype(g->dtype)) return INVALID_WEXPR;
    if (w->shape.size() != 2 || !is_trailing_vector(g_id, w->shape[0])) return INVALID_WEXPR;

    WeightExpr e;
    e.kind = WeightExprKind::MulRow;
    e.a = w_id;
    e.b = g_id;
    e.dtype = w->dtype;
    e.shape = w->shape;
    e.nbytes = w->nbytes;
    e.name_hint = clamp_hint(w->name_hint + "_mr");
    return intern_expr("mr|" + std::to_string(w_id) + "|" + std::to_string(g_id), std::move(e));
}

WExprId WeightExprStore::make_mul_vec(WExprId a_id, WExprId b_id) {
    const auto* a = get(a_id);
    const auto* b = get(b_id);
    if (!a || !b) return INVALID_WEXPR;
    if (!is_floating_dtype(a->dtype) || !is_floating_dtype(b->dtype)) return INVALID_WEXPR;
    if (a->shape != b->shape || a->shape.empty()) return INVALID_WEXPR;
    if (a_id > b_id) {
        std::swap(a_id, b_id);
        std::swap(a, b);
    }

    WeightExpr e;
    e.kind = WeightExprKind::MulVec;
    e.a = a_id;
    e.b = b_id;
    e.dtype = a->dtype;
    e.shape = a->shape;
    e.nbytes = a->nbytes;
    e.name_hint = clamp_hint(a->name_hint + "_mv");
    return intern_expr("mv|" + std::to_string(a_id) + "|" + std::to_string(b_id), std::move(e));
}

WExprId WeightExprStore::make_transpose(WExprId inner_id, std::vector<int64_t> perm) {
    const auto* w = get(inner_id);
    if (!w || !is_floating_dtype(w->dtype)) return INVALID_WEXPR;
    if (!is_valid_perm(perm, w->shape.size())) return INVALID_WEXPR;
    if (is_identity_perm(perm)) return inner_id;
    if (w->kind == WeightExprKind::Transpose) {
        auto comp = compose_perm(w->perm, perm);
        return make_transpose(w->a, std::move(comp));
    }

    WeightExpr e;
    e.kind = WeightExprKind::Transpose;
    e.a = inner_id;
    e.perm = perm;
    e.dtype = w->dtype;
    e.shape.resize(perm.size());
    for (size_t i = 0; i < perm.size(); ++i) {
        e.shape[i] = w->shape[static_cast<size_t>(perm[i])];
    }
    e.nbytes = w->nbytes;
    e.name_hint = clamp_hint(w->name_hint + "_tr");
    return intern_expr("tr|" + std::to_string(inner_id) + "|" + fmt_i64_vec(perm), std::move(e));
}

WExprId WeightExprStore::make_reshape(WExprId inner_id, std::vector<int64_t> new_shape) {
    const auto* w = get(inner_id);
    if (!w || !is_floating_dtype(w->dtype) || new_shape.empty()) return INVALID_WEXPR;
    int64_t n_old = 1, n_new = 1;
    for (int64_t d : w->shape) n_old *= d;
    for (int64_t d : new_shape) {
        if (d <= 0) return INVALID_WEXPR;
        n_new *= d;
    }
    if (n_old != n_new) return INVALID_WEXPR;
    if (w->shape == new_shape) return inner_id;
    if (w->kind == WeightExprKind::Reshape) {
        return make_reshape(w->a, std::move(new_shape));
    }

    WeightExpr e;
    e.kind = WeightExprKind::Reshape;
    e.a = inner_id;
    e.dtype = w->dtype;
    e.shape = std::move(new_shape);
    e.nbytes = w->nbytes;
    e.name_hint = clamp_hint(w->name_hint + "_rs");
    return intern_expr("rs|" + std::to_string(inner_id) + "|" + fmt_i64_vec(e.shape), std::move(e));
}

WExprId WeightExprStore::make_cast(WExprId inner_id, KiriDType dst_dtype) {
    const auto* w = get(inner_id);
    if (!w || !is_floating_dtype(w->dtype) || !is_floating_dtype(dst_dtype)) return INVALID_WEXPR;
    if (w->dtype == dst_dtype) return inner_id;

    int64_t nel = 1;
    for (int64_t d : w->shape) nel *= d;
    WeightExpr e;
    e.kind = WeightExprKind::Cast;
    e.a = inner_id;
    e.dtype = dst_dtype;
    e.shape = w->shape;
    e.nbytes = static_cast<size_t>(std::max<int64_t>(0, nel)) * dtype_nbytes(dst_dtype);
    e.name_hint = clamp_hint(w->name_hint + "_cast");
    return intern_expr(
        "cast|" + std::to_string(inner_id) + "|" + std::to_string(static_cast<int>(dst_dtype)),
        std::move(e)
    );
}

WExprId WeightExprStore::make_slice(WExprId inner_id, int64_t axis, int64_t start, int64_t end) {
    const auto* w = get(inner_id);
    if (!w || !is_floating_dtype(w->dtype) || w->shape.empty()) return INVALID_WEXPR;
    const int64_t rank = static_cast<int64_t>(w->shape.size());
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) return INVALID_WEXPR;
    const int64_t dim = w->shape[static_cast<size_t>(axis)];
    start = std::clamp<int64_t>(start, 0, dim);
    end = std::clamp<int64_t>(end, start, dim);
    if (start == 0 && end == dim) return inner_id;
    if (end <= start) return INVALID_WEXPR;

    WeightExpr e;
    e.kind = WeightExprKind::Slice;
    e.a = inner_id;
    e.axis = axis;
    e.slice_start = start;
    e.slice_end = end;
    e.dtype = w->dtype;
    e.shape = w->shape;
    e.shape[static_cast<size_t>(axis)] = end - start;
    int64_t nel = 1;
    for (int64_t d : e.shape) nel *= d;
    e.nbytes = static_cast<size_t>(nel) * dtype_nbytes(e.dtype);
    e.name_hint = clamp_hint(w->name_hint + "_sl");
    return intern_expr(
        "sl|" + std::to_string(inner_id) + "|" + std::to_string(axis) + "|" +
            std::to_string(start) + "|" + std::to_string(end),
        std::move(e)
    );
}

WExprId WeightExprStore::make_unary(WExprId inner_id, std::string op_name) {
    const auto* w = get(inner_id);
    if (!w || !is_floating_dtype(w->dtype)) return INVALID_WEXPR;
    if (op_name == "neg" && w->kind == WeightExprKind::UnaryOp && w->op_name == "neg") {
        return w->a;
    }

    WeightExpr e;
    e.kind = WeightExprKind::UnaryOp;
    e.op_name = std::move(op_name);
    e.a = inner_id;
    e.dtype = w->dtype;
    e.shape = w->shape;
    e.nbytes = w->nbytes;
    e.name_hint = clamp_hint(w->name_hint + "_" + e.op_name);
    return intern_expr("un|" + e.op_name + "|" + std::to_string(inner_id), std::move(e));
}

WExprId WeightExprStore::make_binary(WExprId a_id, WExprId b_id, std::string op_name, double alpha) {
    const auto* a = get(a_id);
    const auto* b = get(b_id);
    if (!a || !b) return INVALID_WEXPR;
    if (!is_floating_dtype(a->dtype) || !is_floating_dtype(b->dtype)) return INVALID_WEXPR;
    std::vector<int64_t> out_shape;
    if (!compute_broadcast_shape(a->shape, b->shape, out_shape)) return INVALID_WEXPR;
    if ((op_name == "add" || op_name == "mul") && a_id > b_id) {
        std::swap(a_id, b_id);
        std::swap(a, b);
    }

    int64_t nel = 1;
    for (int64_t d : out_shape) nel *= d;
    WeightExpr e;
    e.kind = WeightExprKind::BinaryOp;
    e.op_name = std::move(op_name);
    e.a = a_id;
    e.b = b_id;
    e.alpha = alpha;
    e.dtype = a->dtype;
    e.shape = std::move(out_shape);
    e.nbytes = static_cast<size_t>(std::max<int64_t>(0, nel)) * dtype_nbytes(e.dtype);
    e.name_hint = clamp_hint(a->name_hint + "_" + e.op_name);
    return intern_expr(
        "bin|" + e.op_name + "|" + std::to_string(a_id) + "|" + std::to_string(b_id) + "|" + fmt_double_key(alpha),
        std::move(e)
    );
}

bool WeightExprStore::is_trailing_vector(WExprId id, int64_t dim) const {
    const auto* w = get(id);
    if (!w || dim <= 0 || w->shape.empty()) return false;
    if (w->shape.back() != dim) return false;
    for (size_t i = 0; i + 1 < w->shape.size(); ++i) {
        if (w->shape[i] != 1) return false;
    }
    return true;
}

bool WeightExprStore::try_get_uniform_scalar(WExprId id, double& out_val) const {
    if (auto it = uniform_cache_.find(id); it != uniform_cache_.end()) {
        if (it->second.has_value()) {
            out_val = *it->second;
            return true;
        }
        return false;
    }
    const auto* e = get(id);
    if (!e || !is_floating_dtype(e->dtype)) {
        uniform_cache_[id] = std::nullopt;
        return false;
    }

    auto cache_and_return = [&](std::optional<double> v) -> bool {
        uniform_cache_[id] = v;
        if (v.has_value()) {
            out_val = *v;
            return true;
        }
        return false;
    };

    switch (e->kind) {
        case WeightExprKind::BroadcastScalar:
            return cache_and_return(e->alpha);
        case WeightExprKind::Scale: {
            double inner = 0.0;
            if (try_get_uniform_scalar(e->a, inner)) return cache_and_return(inner * e->alpha);
            return cache_and_return(std::nullopt);
        }
        case WeightExprKind::ScaleAdd: {
            double inner = 0.0;
            if (try_get_uniform_scalar(e->a, inner)) return cache_and_return(inner * e->alpha + e->beta);
            return cache_and_return(std::nullopt);
        }
        case WeightExprKind::Reshape:
        case WeightExprKind::Transpose:
        case WeightExprKind::Cast:
        case WeightExprKind::Slice: {
            double inner = 0.0;
            if (try_get_uniform_scalar(e->a, inner)) return cache_and_return(inner);
            return cache_and_return(std::nullopt);
        }
        case WeightExprKind::UnaryOp: {
            double inner = 0.0;
            if (try_get_uniform_scalar(e->a, inner)) {
                double res = eval_unary_scalar(e->op_name, inner);
                if (std::isfinite(res)) return cache_and_return(res);
            }
            return cache_and_return(std::nullopt);
        }
        case WeightExprKind::BinaryOp: {
            double va = 0.0, vb = 0.0;
            if (try_get_uniform_scalar(e->a, va) && try_get_uniform_scalar(e->b, vb)) {
                double res = 0.0;
                if (e->op_name == "add") res = va + vb;
                else if (e->op_name == "sub") res = va - vb;
                else if (e->op_name == "mul") res = va * vb;
                else if (e->op_name == "div") res = (std::abs(vb) > 1e-18) ? (va / vb) : std::numeric_limits<double>::quiet_NaN();
                else if (e->op_name == "residual_add") res = va + e->alpha * vb;
                else return cache_and_return(std::nullopt);
                if (std::isfinite(res)) return cache_and_return(res);
            }
            return cache_and_return(std::nullopt);
        }
        case WeightExprKind::Raw: {
            if (!base_) return cache_and_return(std::nullopt);
            const WeightTensor* wt = base_->find(e->raw_key);
            if (!wt || wt->numel() <= 0 || wt->numel() > 4096) return cache_and_return(std::nullopt);
            auto vals = wt->to_f64();
            if (!vals || vals->empty()) return cache_and_return(std::nullopt);
            double v0 = (*vals)[0];
            if (!std::isfinite(v0)) return cache_and_return(std::nullopt);
            for (size_t i = 1; i < vals->size(); ++i) {
                if (std::abs((*vals)[i] - v0) > 1e-12) return cache_and_return(std::nullopt);
            }
            return cache_and_return(v0);
        }
        default:
            return cache_and_return(std::nullopt);
    }
}

std::expected<std::vector<double>, std::string> WeightExprStore::eval_f64(
    WExprId id,
    const WeightStore& ws,
    std::unordered_map<WExprId, std::vector<double>>& memo
) const {
    if (auto it = memo.find(id); it != memo.end()) return it->second;
    const WeightExpr* e = get(id);
    if (!e) return std::unexpected("invalid WExprId");

    std::vector<double> out;
    switch (e->kind) {
        case WeightExprKind::Raw: {
            const WeightTensor* wt = ws.find(e->raw_key);
            if (!wt) return std::unexpected("missing weight tensor '" + e->raw_key + "'");
            auto vals = wt->to_f64();
            if (!vals) return std::unexpected(vals.error());
            out = std::move(*vals);
            break;
        }
        case WeightExprKind::Scale: {
            auto inner = eval_f64(e->a, ws, memo);
            if (!inner) return std::unexpected(inner.error());
            out = std::move(*inner);
            for (double& v : out) v *= e->alpha;
            break;
        }
        case WeightExprKind::ScaleAdd: {
            auto inner = eval_f64(e->a, ws, memo);
            if (!inner) return std::unexpected(inner.error());
            out = std::move(*inner);
            for (double& v : out) v = v * e->alpha + e->beta;
            break;
        }
        case WeightExprKind::BroadcastScalar: {
            int64_t n = e->shape.empty() ? 0 : e->shape[0];
            out.assign(static_cast<size_t>(std::max<int64_t>(0, n)), e->alpha);
            break;
        }
        case WeightExprKind::MatMul: {
            const WeightExpr* ew2 = get(e->a);
            const WeightExpr* ew1 = get(e->b);
            auto f2 = eval_f64(e->a, ws, memo);
            auto f1 = eval_f64(e->b, ws, memo);
            if (!f2) return std::unexpected(f2.error());
            if (!f1) return std::unexpected(f1.error());
            const int64_t N = ew2->shape[0];
            const int64_t R = ew2->shape[1];
            const int64_t K = ew1->shape[1];
            out.assign(static_cast<size_t>(N * K), 0.0);
            for (int64_t n = 0; n < N; ++n) {
                for (int64_t r = 0; r < R; ++r) {
                    const double a = (*f2)[static_cast<size_t>(n * R + r)];
                    for (int64_t k = 0; k < K; ++k) {
                        out[static_cast<size_t>(n * K + k)] += a * (*f1)[static_cast<size_t>(r * K + k)];
                    }
                }
            }
            break;
        }
        case WeightExprKind::MatVecAdd: {
            const WeightExpr* ew2 = get(e->a);
            auto f2 = eval_f64(e->a, ws, memo);
            auto fb1 = eval_f64(e->b, ws, memo);
            if (!f2) return std::unexpected(f2.error());
            if (!fb1) return std::unexpected(fb1.error());
            const int64_t N = ew2->shape[0];
            const int64_t R = ew2->shape[1];
            out.assign(static_cast<size_t>(N), 0.0);
            for (int64_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int64_t r = 0; r < R; ++r) {
                    acc += (*f2)[static_cast<size_t>(n * R + r)] * (*fb1)[static_cast<size_t>(r)];
                }
                out[static_cast<size_t>(n)] = acc;
            }
            if (e->c != INVALID_WEXPR) {
                auto fb2 = eval_f64(e->c, ws, memo);
                if (!fb2) return std::unexpected(fb2.error());
                for (int64_t n = 0; n < N; ++n) {
                    out[static_cast<size_t>(n)] += (*fb2)[static_cast<size_t>(n)];
                }
            }
            break;
        }
        case WeightExprKind::Add: {
            auto fa = eval_f64(e->a, ws, memo);
            auto fb = eval_f64(e->b, ws, memo);
            if (!fa) return std::unexpected(fa.error());
            if (!fb) return std::unexpected(fb.error());
            out = std::move(*fa);
            for (size_t i = 0; i < out.size(); ++i) out[i] += (*fb)[i];
            break;
        }
        case WeightExprKind::MulCol: {
            const WeightExpr* ew = get(e->a);
            auto fw = eval_f64(e->a, ws, memo);
            auto fg = eval_f64(e->b, ws, memo);
            if (!fw) return std::unexpected(fw.error());
            if (!fg) return std::unexpected(fg.error());
            const int64_t N = ew->shape[0];
            const int64_t K = ew->shape[1];
            out = std::move(*fw);
            for (int64_t n = 0; n < N; ++n) {
                for (int64_t k = 0; k < K; ++k) {
                    out[static_cast<size_t>(n * K + k)] *= (*fg)[static_cast<size_t>(k)];
                }
            }
            break;
        }
        case WeightExprKind::MulRow: {
            const WeightExpr* ew = get(e->a);
            auto fw = eval_f64(e->a, ws, memo);
            auto fg = eval_f64(e->b, ws, memo);
            if (!fw) return std::unexpected(fw.error());
            if (!fg) return std::unexpected(fg.error());
            const int64_t N = ew->shape[0];
            const int64_t K = ew->shape[1];
            out = std::move(*fw);
            for (int64_t n = 0; n < N; ++n) {
                const double g = (*fg)[static_cast<size_t>(n)];
                for (int64_t k = 0; k < K; ++k) {
                    out[static_cast<size_t>(n * K + k)] *= g;
                }
            }
            break;
        }
        case WeightExprKind::MulVec: {
            auto fa = eval_f64(e->a, ws, memo);
            auto fb = eval_f64(e->b, ws, memo);
            if (!fa) return std::unexpected(fa.error());
            if (!fb) return std::unexpected(fb.error());
            out = std::move(*fa);
            for (size_t i = 0; i < out.size(); ++i) out[i] *= (*fb)[i];
            break;
        }
        case WeightExprKind::Transpose: {
            const WeightExpr* ew = get(e->a);
            auto fi = eval_f64(e->a, ws, memo);
            if (!fi) return std::unexpected(fi.error());
            const size_t rank = ew->shape.size();
            size_t total = fi->size();
            std::vector<int64_t> in_strides(rank, 1);
            for (size_t d = rank; d-- > 1;) {
                in_strides[d - 1] = in_strides[d] * ew->shape[d];
            }
            out.resize(total);
            std::vector<int64_t> coord(rank, 0);
            for (size_t oi = 0; oi < total; ++oi) {
                int64_t rem = static_cast<int64_t>(oi);
                for (size_t d = rank; d-- > 0;) {
                    int64_t dim = e->shape[d];
                    coord[d] = rem % dim;
                    rem /= dim;
                }
                int64_t in_idx = 0;
                for (size_t d = 0; d < rank; ++d) {
                    in_idx += coord[d] * in_strides[static_cast<size_t>(e->perm[d])];
                }
                out[oi] = (*fi)[static_cast<size_t>(in_idx)];
            }
            break;
        }
        case WeightExprKind::Reshape:
        case WeightExprKind::Cast: {
            auto fi = eval_f64(e->a, ws, memo);
            if (!fi) return std::unexpected(fi.error());
            out = std::move(*fi);
            break;
        }
        case WeightExprKind::Slice: {
            const WeightExpr* ew = get(e->a);
            auto fi = eval_f64(e->a, ws, memo);
            if (!fi) return std::unexpected(fi.error());
            int64_t outer = 1, inner = 1;
            for (int64_t d = 0; d < e->axis; ++d) outer *= ew->shape[static_cast<size_t>(d)];
            for (size_t d = static_cast<size_t>(e->axis) + 1; d < ew->shape.size(); ++d) inner *= ew->shape[d];
            const int64_t in_ax = ew->shape[static_cast<size_t>(e->axis)];
            const int64_t out_ax = e->slice_end - e->slice_start;
            out.resize(static_cast<size_t>(outer * out_ax * inner));
            for (int64_t o = 0; o < outer; ++o) {
                for (int64_t s = 0; s < out_ax; ++s) {
                    const size_t src_off = static_cast<size_t>((o * in_ax + (e->slice_start + s)) * inner);
                    const size_t dst_off = static_cast<size_t>((o * out_ax + s) * inner);
                    for (int64_t i = 0; i < inner; ++i) {
                        out[dst_off + static_cast<size_t>(i)] = (*fi)[src_off + static_cast<size_t>(i)];
                    }
                }
            }
            break;
        }
        case WeightExprKind::UnaryOp: {
            auto fi = eval_f64(e->a, ws, memo);
            if (!fi) return std::unexpected(fi.error());
            out = std::move(*fi);
            for (double& v : out) v = eval_unary_scalar(e->op_name, v);
            break;
        }
        case WeightExprKind::BinaryOp: {
            const WeightExpr* ea = get(e->a);
            const WeightExpr* eb = get(e->b);
            auto fa = eval_f64(e->a, ws, memo);
            auto fb = eval_f64(e->b, ws, memo);
            if (!fa) return std::unexpected(fa.error());
            if (!fb) return std::unexpected(fb.error());

            const size_t rank = e->shape.size();
            size_t total = 1;
            for (int64_t d : e->shape) total *= static_cast<size_t>(d);

            auto make_bcast_strides = [&](const std::vector<int64_t>& sh) {
                std::vector<int64_t> st(rank, 0);
                int64_t stride = 1;
                for (size_t k = 0; k < sh.size(); ++k) {
                    size_t src_d = sh.size() - 1 - k;
                    size_t dst_d = rank - 1 - k;
                    st[dst_d] = (sh[src_d] == 1) ? 0 : stride;
                    stride *= sh[src_d];
                }
                return st;
            };
            auto sta = make_bcast_strides(ea->shape);
            auto stb = make_bcast_strides(eb->shape);

            out.resize(total);
            for (size_t oi = 0; oi < total; ++oi) {
                int64_t rem = static_cast<int64_t>(oi);
                int64_t ia = 0, ib = 0;
                for (size_t d = rank; d-- > 0;) {
                    int64_t c = rem % e->shape[d];
                    rem /= e->shape[d];
                    ia += c * sta[d];
                    ib += c * stb[d];
                }
                const double va = (*fa)[static_cast<size_t>(ia)];
                const double vb = (*fb)[static_cast<size_t>(ib)];
                if (e->op_name == "add") out[oi] = va + vb;
                else if (e->op_name == "sub") out[oi] = va - vb;
                else if (e->op_name == "mul") out[oi] = va * vb;
                else if (e->op_name == "div") out[oi] = va / vb;
                else if (e->op_name == "residual_add") out[oi] = va + e->alpha * vb;
                else out[oi] = va;
            }
            break;
        }
    }

    memo.emplace(id, out);
    return out;
}

std::expected<std::string, std::string> WeightExprStore::materialize(WExprId id, WeightStore& dst) {
    if (auto it = materialized_.find(id); it != materialized_.end()) {
        return it->second;
    }
    const WeightExpr* e = get(id);
    if (!e) return std::unexpected("invalid WExprId during materialization");
    if (e->kind == WeightExprKind::Raw) {
        materialized_[id] = e->raw_key;
        return e->raw_key;
    }

    std::unordered_map<WExprId, std::vector<double>> memo;
    auto vals = eval_f64(id, dst, memo);
    if (!vals) return std::unexpected(vals.error());

    auto wt = WeightTensor::from_f64(*vals, e->shape, e->dtype);
    if (!wt) return std::unexpected(wt.error());

    std::string key = dst.add_unique(e->name_hint.empty() ? "eg_w" : e->name_hint, std::move(*wt));
    materialized_[id] = key;
    return key;
}

// =========================================================================
// ENode & EGraph Core Implementation
// =========================================================================

std::string ENode::canonical_key() const {
    if (kind == ENodeKind::GraphInput) {
        return "in|" + std::to_string(orig_tid);
    }
    std::string k;
    k.reserve(64);
    if (kind == ENodeKind::Barrier) {
        k += "bar|" + std::to_string(barrier_seq) + "|";
    }
    k += op;
    k += "|i:";
    for (EClassId c : inputs) {
        k += std::to_string(c);
        k.push_back(',');
    }
    if (!weights.empty()) {
        k += "|w:";
        for (const auto& [slot, wid] : weights) {
            k += slot;
            k.push_back('=');
            k += std::to_string(wid);
            k.push_back(',');
        }
    }
    k += "|dt:";
    k += std::to_string(static_cast<int>(out_dtype));
    k += "|a:";
    k += attrs_canon;
    return k;
}

EClassId EGraph::find(EClassId id) const {
    if (id < 0 || static_cast<size_t>(id) >= parent_.size()) return INVALID_ECLASS;
    EClassId r = id;
    while (parent_[static_cast<size_t>(r)] != r) {
        r = parent_[static_cast<size_t>(r)];
    }
    EClassId cur = id;
    while (parent_[static_cast<size_t>(cur)] != r) {
        EClassId nxt = parent_[static_cast<size_t>(cur)];
        parent_[static_cast<size_t>(cur)] = r;
        cur = nxt;
    }
    return r;
}

void EGraph::canonicalize_node(ENode& node) const {
    for (EClassId& c : node.inputs) {
        c = find(c);
    }
    if (node.kind == ENodeKind::Op && op_reg_.has_trait(node.op, OpTraits::Commutative)) {
        std::sort(node.inputs.begin(), node.inputs.end());
    }
    if (node.attrs_canon.empty()) {
        node.attrs_canon = json_canonical_string(node.attrs);
    }
}

EClassId EGraph::add_node(ENode node, EClassMeta meta) {
    if (meta.bytes == 0) meta.recompute_bytes();
    node.out_dtype = meta.dtype;
    node.attrs_canon = json_canonical_string(node.attrs);
    canonicalize_node(node);
    std::string key = node.canonical_key();
    if (auto it = hashcons_.find(key); it != hashcons_.end()) {
        EClassId existing = find(it->second);
        // Preserve original marker if an original op collides via CSE
        if (node.is_original) {
            auto& cl = classes_[static_cast<size_t>(existing)];
            for (auto& en : cl.nodes) {
                if (en.canonical_key() == key) {
                    en.is_original = true;
                    break;
                }
            }
        }
        return existing;
    }

    EClassId cid = static_cast<EClassId>(classes_.size());
    parent_.push_back(cid);
    EClass cl;
    cl.id = cid;
    cl.meta = std::move(meta);
    cl.nodes.push_back(std::move(node));
    classes_.push_back(std::move(cl));
    hashcons_.emplace(std::move(key), cid);
    ++total_nodes_;
    return cid;
}

EClassId EGraph::add_input(TensorId orig_tid, EClassMeta meta) {
    ENode n;
    n.kind = ENodeKind::GraphInput;
    n.orig_tid = orig_tid;
    n.is_original = true;
    return add_node(std::move(n), std::move(meta));
}

EClassId EGraph::merge(EClassId a, EClassId b) {
    a = find(a);
    b = find(b);
    if (a == INVALID_ECLASS || b == INVALID_ECLASS) return a != INVALID_ECLASS ? a : b;
    if (a == b) return a;

    // Safety invariant: merged e-classes must represent identical tensor shape & dtype
    const auto& ma = classes_[static_cast<size_t>(a)].meta;
    const auto& mb = classes_[static_cast<size_t>(b)].meta;
    if (ma.dtype != mb.dtype || ma.shape != mb.shape) {
        return a;
    }

    // Keep smaller canonical ID as root for determinism
    if (a > b) std::swap(a, b);
    parent_[static_cast<size_t>(b)] = a;

    auto& dst = classes_[static_cast<size_t>(a)];
    auto& src = classes_[static_cast<size_t>(b)];
    if (dst.meta.name_hint.empty() && !src.meta.name_hint.empty()) {
        dst.meta.name_hint = src.meta.name_hint;
    }
    if (dst.meta.sym_shape.empty() && !src.meta.sym_shape.empty()) {
        dst.meta.sym_shape = src.meta.sym_shape;
    }
    dst.nodes.insert(
        dst.nodes.end(),
        std::make_move_iterator(src.nodes.begin()),
        std::make_move_iterator(src.nodes.end())
    );
    src.nodes.clear();
    pending_.push_back(a);
    return a;
}

size_t EGraph::rebuild() {
    size_t total_merges = 0;
    while (!pending_.empty()) {
        pending_.clear();
        hashcons_.clear();
        size_t new_total = 0;
        std::vector<std::pair<EClassId, EClassId>> to_merge;

        for (size_t i = 0; i < classes_.size(); ++i) {
            EClassId cid = static_cast<EClassId>(i);
            if (find(cid) != cid) continue;
            auto& cl = classes_[i];
            std::vector<ENode> deduped;
            deduped.reserve(cl.nodes.size());
            std::unordered_map<std::string, size_t> local_seen;

            for (auto& node : cl.nodes) {
                canonicalize_node(node);
                std::string key = node.canonical_key();
                if (auto lit = local_seen.find(key); lit != local_seen.end()) {
                    if (node.is_original) deduped[lit->second].is_original = true;
                    continue;
                }
                local_seen.emplace(key, deduped.size());
                if (auto hit = hashcons_.find(key); hit != hashcons_.end()) {
                    EClassId other = find(hit->second);
                    if (other != cid) {
                        to_merge.emplace_back(cid, other);
                    }
                } else {
                    hashcons_.emplace(key, cid);
                }
                deduped.push_back(std::move(node));
            }
            cl.nodes = std::move(deduped);
            new_total += cl.nodes.size();
        }
        total_nodes_ = new_total;

        for (auto [x, y] : to_merge) {
            EClassId rx = find(x);
            EClassId ry = find(y);
            if (rx != ry) {
                EClassId m = merge(rx, ry);
                if (m != INVALID_ECLASS && find(x) == find(y)) {
                    ++total_merges;
                }
            }
        }
    }
    return total_merges;
}

size_t EGraph::num_classes() const {
    size_t cnt = 0;
    for (size_t i = 0; i < classes_.size(); ++i) {
        if (find(static_cast<EClassId>(i)) == static_cast<EClassId>(i)) ++cnt;
    }
    return cnt;
}

const EClass* EGraph::get_class(EClassId id) const {
    EClassId r = find(id);
    if (r == INVALID_ECLASS) return nullptr;
    return &classes_[static_cast<size_t>(r)];
}

EClass* EGraph::get_class_mut(EClassId id) {
    EClassId r = find(id);
    if (r == INVALID_ECLASS) return nullptr;
    return &classes_[static_cast<size_t>(r)];
}

const EClassMeta& EGraph::meta_of(EClassId id) const {
    return classes_[static_cast<size_t>(find(id))].meta;
}

std::vector<EClassId> EGraph::canonical_class_ids() const {
    std::vector<EClassId> out;
    out.reserve(classes_.size());
    for (size_t i = 0; i < classes_.size(); ++i) {
        EClassId cid = static_cast<EClassId>(i);
        if (find(cid) == cid) out.push_back(cid);
    }
    return out;
}

EGraph::ImportMapping EGraph::import_function(const IRFunction& fn) {
    ImportMapping map;
    auto make_meta = [](const TensorNode& tn) -> EClassMeta {
        EClassMeta m;
        m.dtype = tn.dtype;
        m.shape = tn.shape;
        m.sym_shape = tn.sym_shape;
        m.name_hint = tn.name;
        m.bytes = tn.bytes;
        if (m.bytes == 0) m.recompute_bytes();
        return m;
    };

    for (TensorId tid : fn.input_ids) {
        const TensorNode* tn = fn.get_tensor(tid);
        if (!tn || !tn->alive) continue;
        map.tensor_to_eclass[tid] = add_input(tid, make_meta(*tn));
    }

    int32_t next_barrier_seq = 0;
    for (OpId oid : fn.op_order) {
        const OpNode* op = fn.get_op(oid);
        if (!op || !op->alive) continue;
        if (op->outputs.size() != 1) {
            map.has_unsupported_multi_output = true;
            return map;
        }
        const TensorNode* out_tn = fn.get_tensor(op->outputs[0]);
        if (!out_tn || !out_tn->alive) continue;

        ENode en;
        bool is_barrier = !op_reg_.has_trait(op->op, OpTraits::Pure) ||
                          op_reg_.has_trait(op->op, OpTraits::Stateful) ||
                          op_reg_.has_trait(op->op, OpTraits::NoReorder);
        en.kind = is_barrier ? ENodeKind::Barrier : ENodeKind::Op;
        en.orig_oid = oid;
        if (is_barrier) en.barrier_seq = next_barrier_seq++;
        en.op = op->op;
        en.attrs = op->attrs;
        en.is_original = true;

        for (TensorId in_tid : op->inputs) {
            auto it = map.tensor_to_eclass.find(in_tid);
            if (it == map.tensor_to_eclass.end()) {
                // Defensive fallback for any external tensor
                const TensorNode* itn = fn.get_tensor(in_tid);
                EClassMeta im = itn ? make_meta(*itn) : EClassMeta{};
                EClassId ic = add_input(in_tid, std::move(im));
                map.tensor_to_eclass[in_tid] = ic;
                en.inputs.push_back(ic);
            } else {
                en.inputs.push_back(find(it->second));
            }
        }

        for (const auto& [slot, wkey] : op->weights) {
            en.weights[slot] = wexprs_.make_raw(wkey);
        }

        EClassId oc = add_node(std::move(en), make_meta(*out_tn));
        map.tensor_to_eclass[op->outputs[0]] = oc;
        if (is_barrier) {
            map.barrier_eclasses.push_back(oc);
        }
    }

    for (TensorId otid : fn.output_ids) {
        auto it = map.tensor_to_eclass.find(otid);
        map.output_eclasses.push_back(it != map.tensor_to_eclass.end() ? find(it->second) : INVALID_ECLASS);
    }
    return map;
}

EGraphStats EGraph::saturate(
    const std::vector<std::shared_ptr<EGraphRule>>& rules,
    const TargetTransformInfo& tti,
    const WorkloadSpec& wl,
    const EGraphConfig& cfg
) {
    EGraphStats stats;
    auto t0 = std::chrono::steady_clock::now();

    for (int it = 0; it < std::max(1, cfg.max_iters); ++it) {
        if (total_nodes_ >= cfg.max_nodes) {
            stats.hit_node_limit = true;
            break;
        }
        double elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0
        ).count();
        if (cfg.max_time_ms > 0.0 && elapsed >= cfg.max_time_ms) {
            stats.hit_time_limit = true;
            break;
        }

        const size_t nodes_before = total_nodes_;
        const size_t classes_before = num_classes();
        const size_t applied_before = stats.rules_applied;

        EGraphRuleContext rctx{*this, tti, wl, op_reg_, cfg, stats.rules_applied};
        for (const auto& rule : rules) {
            if (total_nodes_ >= cfg.max_nodes) {
                stats.hit_node_limit = true;
                break;
            }
            rule->apply(rctx);
        }

        stats.merges += rebuild();
        ++stats.iterations;

        if (total_nodes_ == nodes_before && num_classes() == classes_before &&
            stats.rules_applied == applied_before) {
            stats.saturated = true;
            break;
        }
    }

    stats.num_eclasses = num_classes();
    stats.num_enodes = total_nodes_;
    stats.elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0
    ).count();
    return stats;
}

// =========================================================================
// TTI-Aligned E-Node Cost Estimator
// =========================================================================

ENodeCost EGraph::estimate_enode_cost(
    EClassId owner_cid,
    const ENode& node,
    const TargetTransformInfo& tti,
    const WorkloadSpec& wl
) const {
    ENodeCost cost;
    if (node.kind == ENodeKind::GraphInput) {
        return cost;
    }

    cost.op_count = 1;
    const TargetSpec& spec = tti.spec();
    const EClassMeta& out_meta = meta_of(owner_cid);

    for (const auto& [_, wid] : node.weights) {
        if (const auto* we = wexprs_.get(wid)) {
            cost.weight_bytes += we->nbytes;
        }
    }

    size_t act_in = 0;
    for (EClassId ic : node.inputs) {
        act_in += static_cast<size_t>(scale_act_bytes_meta(meta_of(ic), wl.batch_tokens));
    }
    size_t act_out = static_cast<size_t>(scale_act_bytes_meta(out_meta, wl.batch_tokens));
    size_t act_bytes = act_in + act_out;

    const int64_t M = std::max<int64_t>(1, wl.batch_tokens);

    if (op_reg_.has_trait(node.op, OpTraits::LinearLike)) {
        const EClassMeta* in0 = node.inputs.empty() ? nullptr : &meta_of(node.inputs[0]);
        double K = (in0 && !in0->shape.empty()) ? static_cast<double>(in0->shape.back()) : 0.0;
        double N = !out_meta.shape.empty() ? static_cast<double>(out_meta.shape.back()) : 0.0;
        int bits = enode_effective_bits(node, wexprs_);
        double w_bytes = static_cast<double>(cost.weight_bytes);
        if (w_bytes == 0.0 && K > 0.0 && N > 0.0) {
            w_bytes = K * N * (static_cast<double>(bits) / 8.0);
            cost.weight_bytes = static_cast<size_t>(w_bytes);
        }
        double flops = 2.0 * static_cast<double>(M) * K * N;
        double peak = (bits <= 8) ? spec.peak_flops_int8 : spec.peak_flops_fp16;
        double total_bytes = w_bytes + static_cast<double>(act_bytes);
        double t_mem = (total_bytes / std::max(1.0, spec.mem_bandwidth_bps)) * 1e6;
        double t_cmp = (flops / std::max(1.0, peak)) * 1e6;
        double deq = spec.dequant_factor(bits);
        cost.flops = flops;
        cost.latency_us = spec.launch_overhead_us + std::max(t_mem, t_cmp) * deq;

        if (has_fused_act_attr(node.attrs)) {
            double out_elems = static_cast<double>(out_meta.numel());
            cost.flops += out_elems * 4.0;
            cost.latency_us += (out_elems * 4.0 / std::max(1.0, spec.peak_flops_fp16)) * 1e6;
        }
        if (has_fused_res_attr(node.attrs)) {
            cost.flops += static_cast<double>(out_meta.numel());
        }
        return cost;
    }

    if (node.op == "conv1d" || node.op == "conv2d" || node.op == "conv_transpose1d") {
        double out_elems = static_cast<double>(out_meta.numel());
        double k_mul = 1.0;
        if (auto it = node.weights.find("weight"); it != node.weights.end()) {
            if (const auto* we = wexprs_.get(it->second); we && we->shape.size() >= 3) {
                k_mul = static_cast<double>(we->shape[1]);
                for (size_t d = 2; d < we->shape.size(); ++d) k_mul *= static_cast<double>(we->shape[d]);
            }
        }
        cost.flops = 2.0 * out_elems * k_mul;
        double t_mem = (static_cast<double>(cost.weight_bytes + act_bytes) / std::max(1.0, spec.mem_bandwidth_bps)) * 1e6;
        double t_cmp = (cost.flops / std::max(1.0, spec.peak_flops_fp16)) * 1e6;
        cost.latency_us = spec.launch_overhead_us + std::max(t_mem, t_cmp);
        return cost;
    }

    if (node.op == "reshape") {
        cost.latency_us = 0.05;
        return cost;
    }

    double t_mem = (static_cast<double>(cost.weight_bytes + act_bytes) / std::max(1.0, spec.mem_bandwidth_bps)) * 1e6;
    cost.latency_us = spec.launch_overhead_us + t_mem;
    return cost;
}

// =========================================================================
// Cycle-Free TTI DAG-Aware Extraction & IRFunction Reconstruction
// =========================================================================

std::expected<IRFunction, std::string> EGraph::extract_function(
    const IRFunction& orig_fn,
    const ImportMapping& mapping,
    WeightStore* dst_weights,
    const TargetTransformInfo& tti,
    const WorkloadSpec& wl,
    const EGraphConfig& cfg
) {
    rebuild();

    const size_t n_raw = classes_.size();
    auto canonical_ids = canonical_class_ids();

    // Baseline cost for balanced normalization
    const GraphCost base_cost = tti.estimate_function_cost(orig_fn, dst_weights, wl);
    const double norm_lat = std::max(1.0, base_cost.total_latency_us);
    const double norm_wbytes = std::max(1.0, static_cast<double>(base_cost.total_weight_bytes));

    auto node_scalar_cost = [&](const ENodeCost& c, bool is_original) -> double {
        double score = 0.0;
        switch (wl.objective) {
            case OptObjective::Latency:
                score = c.latency_us + static_cast<double>(c.op_count) * 1e-6;
                break;
            case OptObjective::Size:
                score = static_cast<double>(c.weight_bytes) + c.latency_us * 1e-3 +
                        static_cast<double>(c.op_count) * 1e-6;
                break;
            case OptObjective::Balanced:
                score = 0.6 * (c.latency_us / norm_lat) +
                        0.4 * (static_cast<double>(c.weight_bytes) / norm_wbytes) +
                        static_cast<double>(c.op_count) * 1e-7;
                break;
        }
        // Tiny deterministic tie-breaker preferring original nodes when costs are identical
        if (!is_original) score += 1e-9;
        return score;
    };

    // Precompute per-node costs for every canonical class
    std::vector<std::vector<ENodeCost>> costs(n_raw);
    std::vector<std::vector<double>> scalar_costs(n_raw);
    for (EClassId cid : canonical_ids) {
        const auto& cl = classes_[static_cast<size_t>(cid)];
        costs[static_cast<size_t>(cid)].resize(cl.nodes.size());
        scalar_costs[static_cast<size_t>(cid)].resize(cl.nodes.size());
        for (size_t ni = 0; ni < cl.nodes.size(); ++ni) {
            ENodeCost ec = estimate_enode_cost(cid, cl.nodes[ni], tti, wl);
            costs[static_cast<size_t>(cid)][ni] = ec;
            scalar_costs[static_cast<size_t>(cid)][ni] = node_scalar_cost(ec, cl.nodes[ni].is_original);
        }
    }

    // Collect roots (graph outputs + all barrier e-classes)
    std::vector<EClassId> roots;
    std::unordered_set<EClassId> barrier_set;
    for (EClassId bc : mapping.barrier_eclasses) {
        EClassId r = find(bc);
        if (r != INVALID_ECLASS) {
            barrier_set.insert(r);
            roots.push_back(r);
        }
    }
    for (EClassId oc : mapping.output_eclasses) {
        EClassId r = find(oc);
        if (r != INVALID_ECLASS) roots.push_back(r);
    }

    // ---------------------------------------------------------------------
    // Step A: Fixed-Point Bottom-Up Tree Cost DP (guaranteed cycle-free!)
    // ---------------------------------------------------------------------
    constexpr double INF = std::numeric_limits<double>::infinity();
    std::vector<double> best_tree_cost(n_raw, INF);
    std::vector<int> choice(n_raw, -1);

    for (int iter = 0; iter < static_cast<int>(canonical_ids.size()) + 4; ++iter) {
        bool changed = false;
        for (EClassId cid : canonical_ids) {
            const auto& cl = classes_[static_cast<size_t>(cid)];
            const bool must_be_barrier = barrier_set.contains(cid);
            for (size_t ni = 0; ni < cl.nodes.size(); ++ni) {
                const ENode& n = cl.nodes[ni];
                if (must_be_barrier && n.kind != ENodeKind::Barrier) continue;

                double sum = scalar_costs[static_cast<size_t>(cid)][ni];
                bool ok = true;
                for (EClassId child : n.inputs) {
                    EClassId rc = find(child);
                    if (rc == cid) { ok = false; break; }
                    double cc = best_tree_cost[static_cast<size_t>(rc)];
                    if (!std::isfinite(cc)) { ok = false; break; }
                    sum += cc;
                }
                if (!ok) continue;
                if (sum + 1e-12 < best_tree_cost[static_cast<size_t>(cid)]) {
                    best_tree_cost[static_cast<size_t>(cid)] = sum;
                    choice[static_cast<size_t>(cid)] = static_cast<int>(ni);
                    changed = true;
                }
            }
        }
        if (!changed) break;
    }

    for (EClassId r : roots) {
        if (choice[static_cast<size_t>(r)] < 0) {
            return std::unexpected("E-graph extraction failed to find acyclic plan for root class");
        }
    }

    // ---------------------------------------------------------------------
    // Step B: DAG-Aware Local Cost Refinement (exact shared-node accounting)
    // ---------------------------------------------------------------------
    auto collect_active_and_check_acyclic = [&](
        const std::vector<int>& cur_choice,
        std::vector<EClassId>& active_out,
        double& dag_cost_out
    ) -> bool {
        active_out.clear();
        dag_cost_out = 0.0;
        // 0 = unvisited, 1 = visiting (on stack), 2 = done
        std::unordered_map<EClassId, uint8_t> state;

        auto dfs = [&](auto&& self, EClassId cid) -> bool {
            cid = find(cid);
            uint8_t st = state[cid];
            if (st == 1) return false; // cycle!
            if (st == 2) return true;
            int ni = cur_choice[static_cast<size_t>(cid)];
            if (ni < 0) return false;
            state[cid] = 1;
            const ENode& n = classes_[static_cast<size_t>(cid)].nodes[static_cast<size_t>(ni)];
            for (EClassId ch : n.inputs) {
                if (!self(self, ch)) return false;
            }
            state[cid] = 2;
            active_out.push_back(cid);
            dag_cost_out += scalar_costs[static_cast<size_t>(cid)][static_cast<size_t>(ni)];
            return true;
        };

        for (EClassId r : roots) {
            if (!dfs(dfs, r)) return false;
        }
        return true;
    };

    std::vector<EClassId> active;
    double cur_dag_cost = INF;
    if (!collect_active_and_check_acyclic(choice, active, cur_dag_cost)) {
        return std::unexpected("E-graph initial extraction contained a cycle");
    }

    for (int pass = 0; pass < std::max(0, cfg.dag_refine_passes); ++pass) {
        bool improved = false;
        std::vector<EClassId> snapshot = active;
        for (EClassId cid : snapshot) {
            if (barrier_set.contains(cid)) continue;
            const auto& cl = classes_[static_cast<size_t>(cid)];
            if (cl.nodes.size() <= 1) continue;

            const int orig_ni = choice[static_cast<size_t>(cid)];
            int best_ni = orig_ni;
            double best_cost = cur_dag_cost;
            std::vector<EClassId> trial_active;

            for (size_t ni = 0; ni < cl.nodes.size(); ++ni) {
                if (static_cast<int>(ni) == orig_ni) continue;
                const ENode& cand = cl.nodes[ni];
                bool inputs_ready = true;
                for (EClassId ch : cand.inputs) {
                    if (choice[static_cast<size_t>(find(ch))] < 0) {
                        inputs_ready = false;
                        break;
                    }
                }
                if (!inputs_ready) continue;

                choice[static_cast<size_t>(cid)] = static_cast<int>(ni);
                double trial_cost = INF;
                if (collect_active_and_check_acyclic(choice, trial_active, trial_cost)) {
                    if (trial_cost + 1e-11 < best_cost) {
                        best_cost = trial_cost;
                        best_ni = static_cast<int>(ni);
                    }
                }
            }

            choice[static_cast<size_t>(cid)] = best_ni;
            if (best_ni != orig_ni) {
                cur_dag_cost = best_cost;
                collect_active_and_check_acyclic(choice, active, cur_dag_cost);
                improved = true;
            }
        }
        if (!improved) break;
    }

    // ---------------------------------------------------------------------
    // Step C: Rebuild IRFunction in Barrier-Respecting Topological Order
    // ---------------------------------------------------------------------
    IRFunction out_fn;
    out_fn.name = orig_fn.name;
    out_fn.max_dims = orig_fn.max_dims;
    out_fn.extra_fields = orig_fn.extra_fields;

    // 1. Recreate all original graph inputs verbatim (preserving order & names)
    std::unordered_map<TensorId, TensorId> orig_in_to_new;
    std::unordered_map<EClassId, TensorId> eclass_to_tid;
    for (TensorId orig_in_tid : orig_fn.input_ids) {
        const TensorNode* tn = orig_fn.get_tensor(orig_in_tid);
        if (!tn) continue;
        TensorNode ntn = *tn;
        ntn.id = INVALID_ID;
        ntn.arena_offset = -1;
        TensorId new_tid = out_fn.add_tensor(std::move(ntn));
        out_fn.input_ids.push_back(new_tid);
        orig_in_to_new[orig_in_tid] = new_tid;
        if (auto it = mapping.tensor_to_eclass.find(orig_in_tid); it != mapping.tensor_to_eclass.end()) {
            eclass_to_tid[find(it->second)] = new_tid;
        }
    }

    // 2. Order emission: emit barriers strictly in barrier_seq order, then final outputs
    std::vector<EClassId> ordered_barriers = mapping.barrier_eclasses;
    std::sort(ordered_barriers.begin(), ordered_barriers.end(), [&](EClassId a, EClassId b) {
        const ENode& na = classes_[static_cast<size_t>(find(a))].nodes[static_cast<size_t>(choice[static_cast<size_t>(find(a))])];
        const ENode& nb = classes_[static_cast<size_t>(find(b))].nodes[static_cast<size_t>(choice[static_cast<size_t>(find(b))])];
        return na.barrier_seq < nb.barrier_seq;
    });

    std::unordered_set<EClassId> emitted;
    for (const auto& [ec, _] : eclass_to_tid) {
        // Only mark GraphInput-selected classes as already emitted; if an input e-class
        // merged with something else, GraphInput has cost 0 so it will be selected.
        const ENode& chosen = classes_[static_cast<size_t>(ec)].nodes[static_cast<size_t>(choice[static_cast<size_t>(ec)])];
        if (chosen.kind == ENodeKind::GraphInput) {
            emitted.insert(ec);
        }
    }

    int tmp_counter = 0;
    std::string emit_err;

    auto emit_class = [&](auto&& self, EClassId raw_cid) -> TensorId {
        if (!emit_err.empty()) return INVALID_ID;
        EClassId cid = find(raw_cid);
        if (emitted.contains(cid)) {
            return eclass_to_tid.at(cid);
        }

        const int ni = choice[static_cast<size_t>(cid)];
        if (ni < 0) {
            emit_err = "missing extraction choice for e-class " + std::to_string(cid);
            return INVALID_ID;
        }
        const EClass& cl = classes_[static_cast<size_t>(cid)];
        const ENode& node = cl.nodes[static_cast<size_t>(ni)];

        if (node.kind == ENodeKind::GraphInput) {
            if (auto it = orig_in_to_new.find(node.orig_tid); it != orig_in_to_new.end()) {
                emitted.insert(cid);
                eclass_to_tid[cid] = it->second;
                return it->second;
            }
            // External leaf fallback
            TensorNode tn;
            tn.name = cl.meta.name_hint.empty() ? ("eg_in_" + std::to_string(tmp_counter++)) : cl.meta.name_hint;
            tn.dtype = cl.meta.dtype;
            tn.shape = cl.meta.shape;
            tn.sym_shape = cl.meta.sym_shape;
            tn.recompute_bytes();
            TensorId tid = out_fn.add_tensor(std::move(tn));
            emitted.insert(cid);
            eclass_to_tid[cid] = tid;
            return tid;
        }

        // Recursively emit all child inputs first (guarantees SSA dominance)
        std::vector<TensorId> in_tids;
        in_tids.reserve(node.inputs.size());
        for (EClassId ch : node.inputs) {
            TensorId itid = self(self, ch);
            if (!emit_err.empty()) return INVALID_ID;
            in_tids.push_back(itid);
        }

        // Create output tensor
        TensorNode out_tn;
        out_tn.name = cl.meta.name_hint.empty()
            ? ("eg_t" + std::to_string(tmp_counter++))
            : cl.meta.name_hint;
        out_tn.dtype = cl.meta.dtype;
        out_tn.shape = cl.meta.shape;
        out_tn.sym_shape = cl.meta.sym_shape;
        out_tn.recompute_bytes();
        TensorId out_tid = out_fn.add_tensor(std::move(out_tn));

        OpNode op;
        op.op = node.op;
        op.inputs = std::move(in_tids);
        op.outputs = {out_tid};
        op.attrs = node.attrs;

        for (const auto& [slot, wid] : node.weights) {
            if (!dst_weights) {
                const auto* we = wexprs_.get(wid);
                if (!we || we->kind != WeightExprKind::Raw) {
                    emit_err = "cannot materialize symbolic weight without WeightStore";
                    return INVALID_ID;
                }
                op.weights[slot] = we->raw_key;
            } else {
                auto wkey = wexprs_.materialize(wid, *dst_weights);
                if (!wkey) {
                    emit_err = wkey.error();
                    return INVALID_ID;
                }
                op.weights[slot] = std::move(*wkey);
            }
        }

        out_fn.append_op(std::move(op));
        emitted.insert(cid);
        eclass_to_tid[cid] = out_tid;
        return out_tid;
    };

    for (EClassId bc : ordered_barriers) {
        emit_class(emit_class, bc);
        if (!emit_err.empty()) return std::unexpected(emit_err);
    }

    // 3. Emit graph outputs and strictly preserve every original output tensor name
    std::unordered_set<TensorId> new_in_set(out_fn.input_ids.begin(), out_fn.input_ids.end());
    std::unordered_set<TensorId> claimed_out_tids;

    for (size_t k = 0; k < orig_fn.output_ids.size(); ++k) {
        const TensorNode* orig_out = orig_fn.get_tensor(orig_fn.output_ids[k]);
        EClassId oc = mapping.output_eclasses[k];
        TensorId tid = emit_class(emit_class, oc);
        if (!emit_err.empty()) return std::unexpected(emit_err);

        if (orig_out && !orig_out->name.empty()) {
            TensorNode* cur_tn = out_fn.get_tensor(tid);
            const bool name_differs = (cur_tn && cur_tn->name != orig_out->name);
            const bool alias_conflict = new_in_set.contains(tid) || claimed_out_tids.contains(tid);
            if (name_differs && alias_conflict) {
                // Insert a zero-copy alias reshape so runtime output lookup by name never breaks
                TensorNode alias_tn = *cur_tn;
                alias_tn.id = INVALID_ID;
                alias_tn.name = orig_out->name;
                alias_tn.arena_offset = -1;
                TensorId alias_tid = out_fn.add_tensor(std::move(alias_tn));
                OpNode id_op;
                id_op.op = "reshape";
                id_op.inputs = {tid};
                id_op.outputs = {alias_tid};
                out_fn.append_op(std::move(id_op));
                tid = alias_tid;
            } else if (cur_tn && name_differs) {
                cur_tn->name = orig_out->name;
            }
        }
        claimed_out_tids.insert(tid);
        out_fn.output_ids.push_back(tid);
    }

    return out_fn;
}

// =========================================================================
// Built-in E-Graph Rewrite Rules
// =========================================================================

namespace {

// 1. Identity & Algebraic Rules
class IdentityAndAlgebraicRule final : public EGraphRule {
public:
    std::string_view name() const override { return "identity_algebraic"; }

    void apply(EGraphRuleContext& ctx) const override {
        EGraph& eg = ctx.eg;
        auto cids = eg.canonical_class_ids();

        for (EClassId cid : cids) {
            if (eg.total_nodes() >= ctx.cfg.max_nodes) break;
            const EClass* cl = eg.get_class(cid);
            if (!cl) continue;
            const EClassMeta out_meta = cl->meta;
            const std::vector<ENode> nodes_snap = cl->nodes;

            for (const ENode& n : nodes_snap) {
                if (n.kind != ENodeKind::Op) continue;

                // nop_reshape
                if (n.op == "reshape" && n.inputs.size() == 1) {
                    EClassId in_c = eg.find(n.inputs[0]);
                    if (eg.meta_of(in_c).shape == out_meta.shape &&
                        eg.meta_of(in_c).dtype == out_meta.dtype) {
                        if (eg.find(cid) != in_c) {
                            eg.merge(cid, in_c);
                            ++ctx.rules_applied;
                        }
                    }
                    // collapse_reshape_reshape
                    if (const EClass* icl = eg.get_class(in_c)) {
                        auto inodes = icl->nodes;
                        for (const ENode& inner : inodes) {
                            if (inner.kind == ENodeKind::Op && inner.op == "reshape" && inner.inputs.size() == 1) {
                                ENode cand = n;
                                cand.inputs = {eg.find(inner.inputs[0])};
                                cand.is_original = false;
                                EClassId nc = eg.add_node(std::move(cand), out_meta);
                                if (eg.find(nc) != eg.find(cid)) {
                                    eg.merge(cid, nc);
                                    ++ctx.rules_applied;
                                }
                            }
                        }
                    }
                }

                // nop_transpose, trivial-axis transpose -> reshape, & compose_transpose_transpose
                if (n.op == "transpose" && n.inputs.size() == 1) {
                    EClassId in_c = eg.find(n.inputs[0]);
                    const auto& in_meta = eg.meta_of(in_c);
                    const size_t rank = in_meta.shape.size();
                    auto p2 = get_perm_from_attrs(n.attrs, rank);
                    if (is_valid_perm(p2, rank)) {
                        if (is_identity_perm(p2)) {
                            if (eg.find(cid) != in_c) {
                                eg.merge(cid, in_c);
                                ++ctx.rules_applied;
                            }
                        } else {
                            // If all non-unit (and symbolic) axes keep their exact relative order,
                            // the transpose is a bit-identical zero-copy reshape!
                            if (is_trivial_layout_transpose(in_meta, p2)) {
                                if (in_meta.shape == out_meta.shape) {
                                    if (eg.find(cid) != in_c) {
                                        eg.merge(cid, in_c);
                                        ++ctx.rules_applied;
                                    }
                                } else {
                                    ENode rs;
                                    rs.kind = ENodeKind::Op;
                                    rs.op = "reshape";
                                    rs.inputs = {in_c};
                                    rs.attrs = make_json_object();
                                    json_set(rs.attrs, "shape", make_json_int_array(out_meta.shape));
                                    EClassId nc = eg.add_node(std::move(rs), out_meta);
                                    if (eg.find(nc) != eg.find(cid)) {
                                        eg.merge(cid, nc);
                                        ++ctx.rules_applied;
                                    }
                                }
                            }
                            if (const EClass* icl = eg.get_class(in_c)) {
                                auto inodes = icl->nodes;
                                for (const ENode& inner : inodes) {
                                    if (inner.kind == ENodeKind::Op && inner.op == "transpose" && inner.inputs.size() == 1) {
                                        EClassId x_c = eg.find(inner.inputs[0]);
                                        auto p1 = get_perm_from_attrs(inner.attrs, rank);
                                        if (!is_valid_perm(p1, rank)) continue;
                                        auto comp = compose_perm(p1, p2);
                                        if (is_identity_perm(comp)) {
                                            if (eg.find(cid) != x_c) {
                                                eg.merge(cid, x_c);
                                                ++ctx.rules_applied;
                                            }
                                        } else {
                                            ENode cand;
                                            cand.kind = ENodeKind::Op;
                                            cand.op = "transpose";
                                            cand.inputs = {x_c};
                                            cand.attrs = make_json_object();
                                            json_set(cand.attrs, "perm", make_json_int_array(comp));
                                            EClassId nc = eg.add_node(std::move(cand), out_meta);
                                            if (eg.find(nc) != eg.find(cid)) {
                                                eg.merge(cid, nc);
                                                ++ctx.rules_applied;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Unit-axis reduce_sum / reduce_mean -> identity or zero-copy reshape
                if ((n.op == "reduce_sum" || n.op == "reduce_mean") && n.inputs.size() == 1) {
                    EClassId in_c = eg.find(n.inputs[0]);
                    const auto& in_meta = eg.meta_of(in_c);
                    if (!in_meta.shape.empty() && in_meta.dtype == out_meta.dtype &&
                        in_meta.numel() == out_meta.numel()) {
                        int64_t rank = static_cast<int64_t>(in_meta.shape.size());
                        int64_t ax = n.attrs.get_int("axis", -1);
                        if (ax < 0) ax += rank;
                        if (ax >= 0 && ax < rank) {
                            const size_t uax = static_cast<size_t>(ax);
                            bool is_sym = (uax < in_meta.sym_shape.size() && !in_meta.sym_shape[uax].empty());
                            if (!is_sym && in_meta.shape[uax] == 1) {
                                if (in_meta.shape == out_meta.shape) {
                                    if (eg.find(cid) != in_c) {
                                        eg.merge(cid, in_c);
                                        ++ctx.rules_applied;
                                    }
                                } else {
                                    ENode rs;
                                    rs.kind = ENodeKind::Op;
                                    rs.op = "reshape";
                                    rs.inputs = {in_c};
                                    rs.attrs = make_json_object();
                                    json_set(rs.attrs, "shape", make_json_int_array(out_meta.shape));
                                    EClassId nc = eg.add_node(std::move(rs), out_meta);
                                    if (eg.find(nc) != eg.find(cid)) {
                                        eg.merge(cid, nc);
                                        ++ctx.rules_applied;
                                    }
                                }
                            }
                        }
                    }
                }

                // nop_cast & widening cast roundtrip
                if (n.op == "cast" && n.inputs.size() == 1) {
                    EClassId in_c = eg.find(n.inputs[0]);
                    const auto& in_meta = eg.meta_of(in_c);
                    if (in_meta.dtype == out_meta.dtype) {
                        if (eg.find(cid) != in_c) {
                            eg.merge(cid, in_c);
                            ++ctx.rules_applied;
                        }
                    } else if (const EClass* icl = eg.get_class(in_c)) {
                        auto inodes = icl->nodes;
                        for (const ENode& inner : inodes) {
                            if (inner.kind == ENodeKind::Op && inner.op == "cast" && inner.inputs.size() == 1) {
                                EClassId x_c = eg.find(inner.inputs[0]);
                                const auto& xm = eg.meta_of(x_c);
                                if (xm.dtype == out_meta.dtype &&
                                    dtype_nbytes(in_meta.dtype) >= dtype_nbytes(xm.dtype)) {
                                    if (eg.find(cid) != x_c) {
                                        eg.merge(cid, x_c);
                                        ++ctx.rules_applied;
                                    }
                                }
                            }
                        }
                    }
                }

                // nop_scale & combine_scale_scale
                if (n.op == "scale" && n.inputs.size() == 1) {
                    EClassId in_c = eg.find(n.inputs[0]);
                    double a2 = n.attrs.get_double("alpha", 1.0);
                    double b2 = n.attrs.get_double("bias", 0.0);
                    if (std::abs(a2 - 1.0) <= 1e-12 && std::abs(b2) <= 1e-12) {
                        if (eg.find(cid) != in_c) {
                            eg.merge(cid, in_c);
                            ++ctx.rules_applied;
                        }
                    } else if (const EClass* icl = eg.get_class(in_c)) {
                        auto inodes = icl->nodes;
                        for (const ENode& inner : inodes) {
                            if (inner.kind == ENodeKind::Op && inner.op == "scale" && inner.inputs.size() == 1) {
                                double a1 = inner.attrs.get_double("alpha", 1.0);
                                double b1 = inner.attrs.get_double("bias", 0.0);
                                double na = a1 * a2;
                                double nb = a2 * b1 + b2;
                                EClassId x_c = eg.find(inner.inputs[0]);
                                if (std::abs(na - 1.0) <= 1e-12 && std::abs(nb) <= 1e-12) {
                                    if (eg.find(cid) != x_c) {
                                        eg.merge(cid, x_c);
                                        ++ctx.rules_applied;
                                    }
                                } else {
                                    ENode cand;
                                    cand.kind = ENodeKind::Op;
                                    cand.op = "scale";
                                    cand.inputs = {x_c};
                                    cand.attrs = make_json_object();
                                    json_set(cand.attrs, "alpha", make_json_double(na));
                                    if (std::abs(nb) > 1e-12) {
                                        json_set(cand.attrs, "bias", make_json_double(nb));
                                    }
                                    EClassId nc = eg.add_node(std::move(cand), out_meta);
                                    if (eg.find(nc) != eg.find(cid)) {
                                        eg.merge(cid, nc);
                                        ++ctx.rules_applied;
                                    }
                                }
                            }
                        }
                    }
                }

                // nop_full_slice
                if (n.op == "slice" && n.inputs.size() == 1) {
                    EClassId in_c = eg.find(n.inputs[0]);
                    const auto& in_meta = eg.meta_of(in_c);
                    if (!in_meta.shape.empty()) {
                        int64_t ax = n.attrs.get_int("axis", -1);
                        if (ax < 0) ax += static_cast<int64_t>(in_meta.shape.size());
                        if (ax >= 0 && ax < static_cast<int64_t>(in_meta.shape.size())) {
                            int64_t dim = in_meta.shape[static_cast<size_t>(ax)];
                            int64_t st = n.attrs.get_int("start", 0);
                            const auto* ev = n.attrs.find("end");
                            int64_t en = (ev && !ev->is_null()) ? ev->as_int(dim) : dim;
                            if (st == 0 && en == dim && eg.find(cid) != in_c) {
                                eg.merge(cid, in_c);
                                ++ctx.rules_applied;
                            }
                        }
                    }
                }

                // neg(neg(x)) -> x
                if (n.op == "neg" && n.inputs.size() == 1) {
                    EClassId in_c = eg.find(n.inputs[0]);
                    if (const EClass* icl = eg.get_class(in_c)) {
                        for (const ENode& inner : icl->nodes) {
                            if (inner.kind == ENodeKind::Op && inner.op == "neg" && inner.inputs.size() == 1) {
                                EClassId x_c = eg.find(inner.inputs[0]);
                                if (eg.find(cid) != x_c) {
                                    eg.merge(cid, x_c);
                                    ++ctx.rules_applied;
                                }
                            }
                        }
                    }
                }

                // residual_add(x, y, alpha=0) -> x
                if (n.op == "residual_add" && n.inputs.size() == 2) {
                    double alpha = n.attrs.get_double("alpha", 1.0);
                    if (std::abs(alpha) <= 1e-12) {
                        EClassId x_c = eg.find(n.inputs[0]);
                        if (eg.find(cid) != x_c) {
                            eg.merge(cid, x_c);
                            ++ctx.rules_applied;
                        }
                    }
                }

                // nop_concat: single-input concat -> input
                if (n.op == "concat" && n.inputs.size() == 1) {
                    EClassId x_c = eg.find(n.inputs[0]);
                    if (eg.find(cid) != x_c) {
                        eg.merge(cid, x_c);
                        ++ctx.rules_applied;
                    }
                }

                // slice(concat(x_0, ..., x_{m-1}, axis=a), axis=a, st, en) -> x_i or slice(x_i)
                if (n.op == "slice" && n.inputs.size() == 1) {
                    EClassId in_c = eg.find(n.inputs[0]);
                    const auto& in_meta = eg.meta_of(in_c);
                    if (!in_meta.shape.empty()) {
                        const int64_t rank = static_cast<int64_t>(in_meta.shape.size());
                        int64_t sax = n.attrs.get_int("axis", -1);
                        if (sax < 0) sax += rank;
                        if (sax >= 0 && sax < rank) {
                            const int64_t dim = in_meta.shape[static_cast<size_t>(sax)];
                            const int64_t st = std::clamp<int64_t>(n.attrs.get_int("start", 0), 0, dim);
                            const auto* ev = n.attrs.find("end");
                            const int64_t en = std::clamp<int64_t>((ev && !ev->is_null()) ? ev->as_int(dim) : dim, st, dim);
                            if (const EClass* icl = eg.get_class(in_c)) {
                                auto inodes = icl->nodes;
                                for (const ENode& inner : inodes) {
                                    if (inner.kind != ENodeKind::Op || inner.op != "concat" || inner.inputs.empty()) continue;
                                    int64_t cax = inner.attrs.get_int("axis", -1);
                                    if (cax < 0) cax += rank;
                                    if (cax != sax) continue;
                                    int64_t offset = 0;
                                    for (EClassId ci : inner.inputs) {
                                        EClassId rci = eg.find(ci);
                                        const auto& cm = eg.meta_of(rci);
                                        if (static_cast<int64_t>(cm.shape.size()) != rank) { offset = -1; break; }
                                        int64_t cdim = cm.shape[static_cast<size_t>(cax)];
                                        if (st >= offset && en <= offset + cdim) {
                                            if (st == offset && en == offset + cdim) {
                                                if (eg.find(cid) != rci) {
                                                    eg.merge(cid, rci);
                                                    ++ctx.rules_applied;
                                                }
                                            } else {
                                                ENode sl;
                                                sl.kind = ENodeKind::Op;
                                                sl.op = "slice";
                                                sl.inputs = {rci};
                                                sl.attrs = make_json_object();
                                                json_set(sl.attrs, "axis", make_json_int(sax));
                                                json_set(sl.attrs, "start", make_json_int(st - offset));
                                                json_set(sl.attrs, "end", make_json_int(en - offset));
                                                EClassId nc = eg.add_node(std::move(sl), out_meta);
                                                if (eg.find(nc) != eg.find(cid)) {
                                                    eg.merge(cid, nc);
                                                    ++ctx.rules_applied;
                                                }
                                            }
                                            break;
                                        }
                                        offset += cdim;
                                    }
                                }
                            }
                        }
                    }
                }

                // nop_pad & combine_pad_pad (constant pads with identical value)
                if (n.op == "pad" && n.inputs.size() == 1) {
                    kiri::Vec<int64_t> pads2;
                    if (n.attrs.get_int_array("pads", pads2)) {
                        bool all_zero = true;
                        for (int64_t p : pads2) {
                            if (p != 0) { all_zero = false; break; }
                        }
                        EClassId in_c = eg.find(n.inputs[0]);
                        if (all_zero) {
                            if (eg.find(cid) != in_c) {
                                eg.merge(cid, in_c);
                                ++ctx.rules_applied;
                            }
                        } else if (is_zero_pad_mode(n.attrs.get_string("mode", "constant"))) {
                            double val2 = n.attrs.get_double("value", 0.0);
                            if (const EClass* icl = eg.get_class(in_c)) {
                                auto inodes = icl->nodes;
                                for (const ENode& inner : inodes) {
                                    if (inner.kind != ENodeKind::Op || inner.op != "pad" || inner.inputs.size() != 1) continue;
                                    if (!is_zero_pad_mode(inner.attrs.get_string("mode", "constant"))) continue;
                                    double val1 = inner.attrs.get_double("value", 0.0);
                                    if (std::abs(val1 - val2) > 1e-12) continue;
                                    kiri::Vec<int64_t> pads1;
                                    if (!inner.attrs.get_int_array("pads", pads1)) continue;
                                    size_t max_len = std::max(pads1.size(), pads2.size());
                                    std::vector<int64_t> combined(max_len, 0);
                                    for (size_t k = 0; k < pads1.size(); ++k) combined[k] += pads1[k];
                                    for (size_t k = 0; k < pads2.size(); ++k) combined[k] += pads2[k];
                                    ENode cand;
                                    cand.kind = ENodeKind::Op;
                                    cand.op = "pad";
                                    cand.inputs = {eg.find(inner.inputs[0])};
                                    cand.attrs = n.attrs;
                                    json_set(cand.attrs, "pads", make_json_int_array(combined));
                                    EClassId nc = eg.add_node(std::move(cand), out_meta);
                                    if (eg.find(nc) != eg.find(cid)) {
                                        eg.merge(cid, nc);
                                        ++ctx.rules_applied;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
};

// 1b. Compile-Time Constant Folding & Constant Propagation (SCCP / InstCombine)
class ConstantFoldingRule final : public EGraphRule {
public:
    std::string_view name() const override { return "constant_folding"; }

    void apply(EGraphRuleContext& ctx) const override {
        EGraph& eg = ctx.eg;
        auto& wes = eg.weight_exprs();
        auto cids = eg.canonical_class_ids();

        // Helper: find a constant WExprId inside an e-class, if any
        auto find_class_const = [&](EClassId c) -> WExprId {
            const EClass* cl = eg.get_class(c);
            if (!cl) return INVALID_WEXPR;
            for (const ENode& en : cl->nodes) {
                WExprId w = find_constant_wexpr(en);
                if (w != INVALID_WEXPR) return w;
            }
            return INVALID_WEXPR;
        };

        auto emit_const = [&](EClassId target_cid, const EClassMeta& out_meta, WExprId w) {
            if (w == INVALID_WEXPR) return;
            ENode cnode;
            cnode.kind = ENodeKind::Op;
            cnode.op = "constant";
            cnode.weights["value"] = w;
            EClassId nc = eg.add_node(std::move(cnode), out_meta);
            if (eg.find(nc) != eg.find(target_cid)) {
                eg.merge(target_cid, nc);
                ++ctx.rules_applied;
            }
        };

        auto emit_scale = [&](EClassId target_cid, const EClassMeta& out_meta, EClassId x_c, double alpha, double bias) {
            if (std::abs(alpha - 1.0) <= 1e-12 && std::abs(bias) <= 1e-12) {
                if (eg.find(target_cid) != eg.find(x_c)) {
                    eg.merge(target_cid, x_c);
                    ++ctx.rules_applied;
                }
                return;
            }
            ENode sc;
            sc.kind = ENodeKind::Op;
            sc.op = "scale";
            sc.inputs = {eg.find(x_c)};
            sc.attrs = make_json_object();
            json_set(sc.attrs, "alpha", make_json_double(alpha));
            if (std::abs(bias) > 1e-12) {
                json_set(sc.attrs, "bias", make_json_double(bias));
            }
            EClassId nc = eg.add_node(std::move(sc), out_meta);
            if (eg.find(nc) != eg.find(target_cid)) {
                eg.merge(target_cid, nc);
                ++ctx.rules_applied;
            }
        };

        for (EClassId cid : cids) {
            if (eg.total_nodes() >= ctx.cfg.max_nodes) break;
            const EClass* cl = eg.get_class(cid);
            if (!cl) continue;
            const EClassMeta out_meta = cl->meta;
            const std::vector<ENode> nodes_snap = cl->nodes;

            for (const ENode& n : nodes_snap) {
                if (eg.total_nodes() >= ctx.cfg.max_nodes) break;
                if (n.kind != ENodeKind::Op) continue;

                // Unary ops on constant input -> fold into single constant
                if (n.inputs.size() == 1) {
                    WExprId cw = find_class_const(n.inputs[0]);
                    if (cw != INVALID_WEXPR) {
                        const auto* we = wes.get(cw);
                        if (we && is_floating_dtype(we->dtype) && out_meta.numel() <= 1048576) {
                            if (n.op == "transpose") {
                                auto p = get_perm_from_attrs(n.attrs, we->shape.size());
                                emit_const(cid, out_meta, wes.make_transpose(cw, std::move(p)));
                            } else if (n.op == "reshape") {
                                emit_const(cid, out_meta, wes.make_reshape(cw, out_meta.shape));
                            } else if (n.op == "cast") {
                                emit_const(cid, out_meta, wes.make_cast(cw, out_meta.dtype));
                            } else if (n.op == "slice") {
                                int64_t ax = n.attrs.get_int("axis", -1);
                                if (ax < 0) ax += static_cast<int64_t>(we->shape.size());
                                if (ax >= 0 && ax < static_cast<int64_t>(we->shape.size())) {
                                    int64_t dim = we->shape[static_cast<size_t>(ax)];
                                    int64_t st = n.attrs.get_int("start", 0);
                                    const auto* ev = n.attrs.find("end");
                                    int64_t en = (ev && !ev->is_null()) ? ev->as_int(dim) : dim;
                                    emit_const(cid, out_meta, wes.make_slice(cw, ax, st, en));
                                }
                            } else if (n.op == "scale") {
                                double a = n.attrs.get_double("alpha", 1.0);
                                double b = n.attrs.get_double("bias", 0.0);
                                emit_const(cid, out_meta, wes.make_scale_add(cw, a, b));
                            } else if (is_const_foldable_unary(n.op)) {
                                std::string op_tag = n.op;
                                if (n.op == "gelu" && n.attrs.get_string("approximate", "none") == "tanh") {
                                    op_tag = "gelu_tanh";
                                }
                                emit_const(cid, out_meta, wes.make_unary(cw, std::move(op_tag)));
                            }
                        }
                    }
                }

                // Binary ops: constant-constant folding AND scalar constant InstCombine!
                if (n.inputs.size() == 2 &&
                    (n.op == "add" || n.op == "sub" || n.op == "mul" || n.op == "div" || n.op == "residual_add")) {
                    EClassId c0 = eg.find(n.inputs[0]);
                    EClassId c1 = eg.find(n.inputs[1]);
                    WExprId w0 = find_class_const(c0);
                    WExprId w1 = find_class_const(c1);
                    double alpha = (n.op == "residual_add") ? n.attrs.get_double("alpha", 1.0) : 1.0;

                    // Both constant -> fold into single constant (guard against broadcast bloat)
                    if (w0 != INVALID_WEXPR && w1 != INVALID_WEXPR) {
                        int64_t max_in = std::max(eg.meta_of(c0).numel(), eg.meta_of(c1).numel());
                        if (out_meta.numel() <= std::max<int64_t>(4096, max_in) && out_meta.numel() <= 1048576) {
                            emit_const(cid, out_meta, wes.make_binary(w0, w1, n.op, alpha));
                        }
                        continue;
                    }

                    // Uniform scalar constant InstCombine -> identity elimination or strength reduction to `scale`
                    auto try_binary_scalar = [&](EClassId x_c, WExprId c_w, bool const_on_right) {
                        if (c_w == INVALID_WEXPR) return;
                        const auto& xm = eg.meta_of(x_c);
                        if (xm.shape != out_meta.shape || xm.dtype != out_meta.dtype) return;
                        double v = 0.0;
                        if (!wes.try_get_uniform_scalar(c_w, v)) return;

                        if (n.op == "add") {
                            emit_scale(cid, out_meta, x_c, 1.0, v);
                        } else if (n.op == "residual_add") {
                            if (const_on_right) {
                                emit_scale(cid, out_meta, x_c, 1.0, alpha * v);
                            } else {
                                emit_scale(cid, out_meta, x_c, alpha, v);
                            }
                        } else if (n.op == "sub") {
                            if (const_on_right) {
                                emit_scale(cid, out_meta, x_c, 1.0, -v);
                            } else if (std::abs(v) <= 1e-12) {
                                ENode ng;
                                ng.kind = ENodeKind::Op;
                                ng.op = "neg";
                                ng.inputs = {x_c};
                                EClassId nc = eg.add_node(std::move(ng), out_meta);
                                if (eg.find(nc) != eg.find(cid)) {
                                    eg.merge(cid, nc);
                                    ++ctx.rules_applied;
                                }
                            } else {
                                emit_scale(cid, out_meta, x_c, -1.0, v);
                            }
                        } else if (n.op == "mul") {
                            if (std::abs(v) <= 1e-12 && out_meta.numel() <= 4096) {
                                WExprId z = wes.make_broadcast(0.0, out_meta.numel(), out_meta.dtype, "const_zero");
                                emit_const(cid, out_meta, wes.make_reshape(z, out_meta.shape));
                            } else {
                                emit_scale(cid, out_meta, x_c, v, 0.0);
                            }
                        } else if (n.op == "div" && const_on_right && std::abs(v) > 1e-12) {
                            emit_scale(cid, out_meta, x_c, 1.0 / v, 0.0);
                        }
                    };

                    if (w1 != INVALID_WEXPR) try_binary_scalar(c0, w1, true);
                    if (w0 != INVALID_WEXPR) try_binary_scalar(c1, w0, false);
                }
            }
        }
    }
};

// 2. Bidirectional Transpose Propagation (Sinking & Hoisting across elementwise / softmax / slice)
class TransposePropagationRule final : public EGraphRule {
public:
    std::string_view name() const override { return "transpose_propagation"; }

    void apply(EGraphRuleContext& ctx) const override {
        EGraph& eg = ctx.eg;
        auto cids = eg.canonical_class_ids();

        for (EClassId cid : cids) {
            if (eg.total_nodes() >= ctx.cfg.max_nodes) break;
            const EClass* cl = eg.get_class(cid);
            if (!cl) continue;
            const EClassMeta out_meta = cl->meta;
            const std::vector<ENode> nodes_snap = cl->nodes;

            for (const ENode& n : nodes_snap) {
                if (eg.total_nodes() >= ctx.cfg.max_nodes) break;
                if (n.kind != ENodeKind::Op) continue;

                // Direction A (Sink): E(transpose(x, p)) -> transpose(E(x), p)
                if (is_unary_layout_transparent(n.op) && n.inputs.size() == 1) {
                    EClassId in_c = eg.find(n.inputs[0]);
                    if (const EClass* icl = eg.get_class(in_c)) {
                        auto inodes = icl->nodes;
                        for (const ENode& inner : inodes) {
                            if (inner.kind != ENodeKind::Op || inner.op != "transpose" || inner.inputs.size() != 1) {
                                continue;
                            }
                            EClassId x_c = eg.find(inner.inputs[0]);
                            const auto& xm = eg.meta_of(x_c);
                            auto p = get_perm_from_attrs(inner.attrs, xm.shape.size());
                            if (!is_valid_perm(p, xm.shape.size()) || is_identity_perm(p)) continue;

                            EClassMeta ex_meta = xm;
                            ex_meta.dtype = out_meta.dtype;
                            ex_meta.recompute_bytes();
                            ex_meta.name_hint = clamp_hint(xm.name_hint + "_" + n.op, 80);

                            ENode ex = n;
                            ex.inputs = {x_c};
                            ex.is_original = false;
                            EClassId ex_c = eg.add_node(std::move(ex), ex_meta);

                            ENode tr;
                            tr.kind = ENodeKind::Op;
                            tr.op = "transpose";
                            tr.inputs = {ex_c};
                            tr.attrs = make_json_object();
                            json_set(tr.attrs, "perm", make_json_int_array(p));
                            EClassId nc = eg.add_node(std::move(tr), out_meta);
                            if (eg.find(nc) != eg.find(cid)) {
                                eg.merge(cid, nc);
                                ++ctx.rules_applied;
                            }
                        }
                    }
                }

                // Direction A (Sink) for binary elementwise: B(transpose(x, p), transpose(y, p)) -> transpose(B(x, y), p)
                if (is_binary_layout_transparent(n.op) && n.inputs.size() == 2) {
                    EClassId c0 = eg.find(n.inputs[0]);
                    EClassId c1 = eg.find(n.inputs[1]);
                    const auto& m0 = eg.meta_of(c0);
                    const auto& m1 = eg.meta_of(c1);
                    if (m0.shape == m1.shape && m0.shape == out_meta.shape) {
                        const EClass* cl0 = eg.get_class(c0);
                        const EClass* cl1 = eg.get_class(c1);
                        if (cl0 && cl1) {
                            auto n0s = cl0->nodes;
                            auto n1s = cl1->nodes;
                            for (const ENode& t0 : n0s) {
                                if (t0.kind != ENodeKind::Op || t0.op != "transpose" || t0.inputs.size() != 1) continue;
                                auto p0 = get_perm_from_attrs(t0.attrs, m0.shape.size());
                                if (!is_valid_perm(p0, m0.shape.size()) || is_identity_perm(p0)) continue;
                                for (const ENode& t1 : n1s) {
                                    if (t1.kind != ENodeKind::Op || t1.op != "transpose" || t1.inputs.size() != 1) continue;
                                    auto p1 = get_perm_from_attrs(t1.attrs, m1.shape.size());
                                    if (p0 != p1) continue;
                                    EClassId x_c = eg.find(t0.inputs[0]);
                                    EClassId y_c = eg.find(t1.inputs[0]);
                                    if (eg.meta_of(x_c).shape != eg.meta_of(y_c).shape) continue;

                                    EClassMeta bxy_meta = eg.meta_of(x_c);
                                    bxy_meta.dtype = out_meta.dtype;
                                    bxy_meta.recompute_bytes();
                                    ENode bxy = n;
                                    bxy.inputs = {x_c, y_c};
                                    bxy.is_original = false;
                                    EClassId bxy_c = eg.add_node(std::move(bxy), bxy_meta);

                                    ENode tr;
                                    tr.kind = ENodeKind::Op;
                                    tr.op = "transpose";
                                    tr.inputs = {bxy_c};
                                    tr.attrs = make_json_object();
                                    json_set(tr.attrs, "perm", make_json_int_array(p0));
                                    EClassId nc = eg.add_node(std::move(tr), out_meta);
                                    if (eg.find(nc) != eg.find(cid)) {
                                        eg.merge(cid, nc);
                                        ++ctx.rules_applied;
                                    }
                                }
                            }
                        }
                    }
                }

                // Direction A (Sink) for softmax: softmax(transpose(x, p), axis=a) -> transpose(softmax(x, axis=p[a]), p)
                if ((n.op == "softmax" || n.op == "log_softmax") && n.inputs.size() == 1) {
                    EClassId in_c = eg.find(n.inputs[0]);
                    if (const EClass* icl = eg.get_class(in_c)) {
                        auto inodes = icl->nodes;
                        for (const ENode& inner : inodes) {
                            if (inner.kind != ENodeKind::Op || inner.op != "transpose" || inner.inputs.size() != 1) continue;
                            EClassId x_c = eg.find(inner.inputs[0]);
                            const auto& xm = eg.meta_of(x_c);
                            const size_t rank = xm.shape.size();
                            auto p = get_perm_from_attrs(inner.attrs, rank);
                            if (!is_valid_perm(p, rank) || is_identity_perm(p)) continue;
                            int64_t ax = n.attrs.get_int("axis", -1);
                            if (ax < 0) ax += static_cast<int64_t>(rank);
                            if (ax < 0 || static_cast<size_t>(ax) >= rank) continue;
                            int64_t orig_ax = p[static_cast<size_t>(ax)];

                            ENode sm = n;
                            sm.inputs = {x_c};
                            sm.is_original = false;
                            json_set(sm.attrs, "axis", make_json_int(orig_ax));
                            EClassId sm_c = eg.add_node(std::move(sm), xm);

                            ENode tr;
                            tr.kind = ENodeKind::Op;
                            tr.op = "transpose";
                            tr.inputs = {sm_c};
                            tr.attrs = make_json_object();
                            json_set(tr.attrs, "perm", make_json_int_array(p));
                            EClassId nc = eg.add_node(std::move(tr), out_meta);
                            if (eg.find(nc) != eg.find(cid)) {
                                eg.merge(cid, nc);
                                ++ctx.rules_applied;
                            }
                        }
                    }
                }

                // Direction A (Sink) for slice: slice(transpose(x, p), axis=a, st, en) -> transpose(slice(x, axis=p[a], st, en), p)
                if (n.op == "slice" && n.inputs.size() == 1) {
                    EClassId in_c = eg.find(n.inputs[0]);
                    if (const EClass* icl = eg.get_class(in_c)) {
                        auto inodes = icl->nodes;
                        for (const ENode& inner : inodes) {
                            if (inner.kind != ENodeKind::Op || inner.op != "transpose" || inner.inputs.size() != 1) continue;
                            EClassId x_c = eg.find(inner.inputs[0]);
                            const auto& xm = eg.meta_of(x_c);
                            const size_t rank = xm.shape.size();
                            auto p = get_perm_from_attrs(inner.attrs, rank);
                            if (!is_valid_perm(p, rank) || is_identity_perm(p)) continue;
                            int64_t ax = n.attrs.get_int("axis", -1);
                            if (ax < 0) ax += static_cast<int64_t>(rank);
                            if (ax < 0 || static_cast<size_t>(ax) >= rank) continue;
                            int64_t orig_ax = p[static_cast<size_t>(ax)];

                            EClassMeta sl_meta = xm;
                            sl_meta.shape[static_cast<size_t>(orig_ax)] = out_meta.shape[static_cast<size_t>(ax)];
                            if (sl_meta.sym_shape.size() == rank) {
                                sl_meta.sym_shape[static_cast<size_t>(orig_ax)].clear();
                            }
                            sl_meta.recompute_bytes();

                            ENode sl = n;
                            sl.inputs = {x_c};
                            sl.is_original = false;
                            json_set(sl.attrs, "axis", make_json_int(orig_ax));
                            EClassId sl_c = eg.add_node(std::move(sl), sl_meta);

                            ENode tr;
                            tr.kind = ENodeKind::Op;
                            tr.op = "transpose";
                            tr.inputs = {sl_c};
                            tr.attrs = make_json_object();
                            json_set(tr.attrs, "perm", make_json_int_array(p));
                            EClassId nc = eg.add_node(std::move(tr), out_meta);
                            if (eg.find(nc) != eg.find(cid)) {
                                eg.merge(cid, nc);
                                ++ctx.rules_applied;
                            }
                        }
                    }
                }

                // Direction B (Hoist): transpose(E(x), p) -> E(transpose(x, p))
                if (n.op == "transpose" && n.inputs.size() == 1) {
                    EClassId in_c = eg.find(n.inputs[0]);
                    const size_t rank = eg.meta_of(in_c).shape.size();
                    auto p = get_perm_from_attrs(n.attrs, rank);
                    if (!is_valid_perm(p, rank) || is_identity_perm(p)) continue;
                    if (const EClass* icl = eg.get_class(in_c)) {
                        auto inodes = icl->nodes;
                        for (const ENode& inner : inodes) {
                            if (inner.kind != ENodeKind::Op) continue;
                            if (is_unary_layout_transparent(inner.op) && inner.inputs.size() == 1) {
                                EClassId x_c = eg.find(inner.inputs[0]);
                                const auto& xm = eg.meta_of(x_c);
                                if (xm.shape.size() != rank) continue;

                                EClassMeta tx_meta = permute_meta(xm, p);
                                ENode tr;
                                tr.kind = ENodeKind::Op;
                                tr.op = "transpose";
                                tr.inputs = {x_c};
                                tr.attrs = make_json_object();
                                json_set(tr.attrs, "perm", make_json_int_array(p));
                                EClassId tx_c = eg.add_node(std::move(tr), tx_meta);

                                ENode ex = inner;
                                ex.inputs = {tx_c};
                                ex.is_original = false;
                                EClassId nc = eg.add_node(std::move(ex), out_meta);
                                if (eg.find(nc) != eg.find(cid)) {
                                    eg.merge(cid, nc);
                                    ++ctx.rules_applied;
                                }
                            } else if (is_binary_layout_transparent(inner.op) && inner.inputs.size() == 2) {
                                // Only hoist across binary op when both inputs have identical shape
                                EClassId x_c = eg.find(inner.inputs[0]);
                                EClassId y_c = eg.find(inner.inputs[1]);
                                const auto& xm = eg.meta_of(x_c);
                                const auto& ym = eg.meta_of(y_c);
                                if (xm.shape != ym.shape || xm.shape.size() != rank) continue;

                                ENode tx;
                                tx.kind = ENodeKind::Op;
                                tx.op = "transpose";
                                tx.inputs = {x_c};
                                tx.attrs = make_json_object();
                                json_set(tx.attrs, "perm", make_json_int_array(p));
                                EClassId tx_c = eg.add_node(std::move(tx), permute_meta(xm, p));

                                ENode ty;
                                ty.kind = ENodeKind::Op;
                                ty.op = "transpose";
                                ty.inputs = {y_c};
                                ty.attrs = make_json_object();
                                json_set(ty.attrs, "perm", make_json_int_array(p));
                                EClassId ty_c = eg.add_node(std::move(ty), permute_meta(ym, p));

                                ENode bxy = inner;
                                bxy.inputs = {tx_c, ty_c};
                                bxy.is_original = false;
                                EClassId nc = eg.add_node(std::move(bxy), out_meta);
                                if (eg.find(nc) != eg.find(cid)) {
                                    eg.merge(cid, nc);
                                    ++ctx.rules_applied;
                                }
                            } else if ((inner.op == "softmax" || inner.op == "log_softmax") && inner.inputs.size() == 1) {
                                EClassId x_c = eg.find(inner.inputs[0]);
                                const auto& xm = eg.meta_of(x_c);
                                if (xm.shape.size() != rank) continue;
                                auto inv = invert_perm(p);
                                int64_t ax = inner.attrs.get_int("axis", -1);
                                if (ax < 0) ax += static_cast<int64_t>(rank);
                                if (ax < 0 || static_cast<size_t>(ax) >= rank) continue;
                                int64_t new_ax = inv[static_cast<size_t>(ax)];

                                ENode tr;
                                tr.kind = ENodeKind::Op;
                                tr.op = "transpose";
                                tr.inputs = {x_c};
                                tr.attrs = make_json_object();
                                json_set(tr.attrs, "perm", make_json_int_array(p));
                                EClassId tx_c = eg.add_node(std::move(tr), permute_meta(xm, p));

                                ENode sm = inner;
                                sm.inputs = {tx_c};
                                sm.is_original = false;
                                json_set(sm.attrs, "axis", make_json_int(new_ax));
                                EClassId nc = eg.add_node(std::move(sm), out_meta);
                                if (eg.find(nc) != eg.find(cid)) {
                                    eg.merge(cid, nc);
                                    ++ctx.rules_applied;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
};

// 3. Data-Reducing Op Hoisting: slice(E(x)) -> E(slice(x)), slice(B(x,y)) -> B(slice(x), slice(y))
class SliceHoistRule final : public EGraphRule {
public:
    std::string_view name() const override { return "slice_hoist"; }

    void apply(EGraphRuleContext& ctx) const override {
        EGraph& eg = ctx.eg;
        auto cids = eg.canonical_class_ids();

        for (EClassId cid : cids) {
            if (eg.total_nodes() >= ctx.cfg.max_nodes) break;
            const EClass* cl = eg.get_class(cid);
            if (!cl) continue;
            const EClassMeta out_meta = cl->meta;
            const std::vector<ENode> nodes_snap = cl->nodes;

            for (const ENode& n : nodes_snap) {
                if (n.kind != ENodeKind::Op || n.op != "slice" || n.inputs.size() != 1) continue;
                EClassId in_c = eg.find(n.inputs[0]);
                const auto& in_meta = eg.meta_of(in_c);
                // Only beneficial when slice genuinely reduces element count
                if (out_meta.numel() >= in_meta.numel()) continue;

                if (const EClass* icl = eg.get_class(in_c)) {
                    auto inodes = icl->nodes;
                    for (const ENode& inner : inodes) {
                        if (inner.kind != ENodeKind::Op) continue;
                        if (is_unary_layout_transparent(inner.op) && inner.inputs.size() == 1) {
                            EClassId x_c = eg.find(inner.inputs[0]);
                            const auto& xm = eg.meta_of(x_c);
                            if (xm.shape != in_meta.shape) continue;

                            EClassMeta sx_meta = out_meta;
                            sx_meta.dtype = xm.dtype;
                            sx_meta.recompute_bytes();
                            sx_meta.name_hint = clamp_hint(xm.name_hint + "_sl", 80);

                            ENode sl = n;
                            sl.inputs = {x_c};
                            sl.is_original = false;
                            EClassId sx_c = eg.add_node(std::move(sl), sx_meta);

                            ENode ex = inner;
                            ex.inputs = {sx_c};
                            ex.is_original = false;
                            EClassId nc = eg.add_node(std::move(ex), out_meta);
                            if (eg.find(nc) != eg.find(cid)) {
                                eg.merge(cid, nc);
                                ++ctx.rules_applied;
                            }
                        } else if (is_binary_layout_transparent(inner.op) && inner.inputs.size() == 2) {
                            EClassId x_c = eg.find(inner.inputs[0]);
                            EClassId y_c = eg.find(inner.inputs[1]);
                            const auto& xm = eg.meta_of(x_c);
                            const auto& ym = eg.meta_of(y_c);
                            if (xm.shape != in_meta.shape || ym.shape != in_meta.shape) continue;

                            EClassMeta sx_meta = out_meta;
                            sx_meta.dtype = xm.dtype;
                            sx_meta.recompute_bytes();
                            ENode slx = n;
                            slx.inputs = {x_c};
                            slx.is_original = false;
                            EClassId sx_c = eg.add_node(std::move(slx), sx_meta);

                            EClassMeta sy_meta = out_meta;
                            sy_meta.dtype = ym.dtype;
                            sy_meta.recompute_bytes();
                            ENode sly = n;
                            sly.inputs = {y_c};
                            sly.is_original = false;
                            EClassId sy_c = eg.add_node(std::move(sly), sy_meta);

                            ENode bxy = inner;
                            bxy.inputs = {sx_c, sy_c};
                            bxy.is_original = false;
                            EClassId nc = eg.add_node(std::move(bxy), out_meta);
                            if (eg.find(nc) != eg.find(cid)) {
                                eg.merge(cid, nc);
                                ++ctx.rules_applied;
                            }
                        }
                    }
                }
            }
        }
    }
};

// 4. Symbolic Linear Algebra: post-scale, pre-scale, bias-aware sequential fusion, distributive factoring
class LinearAlgebraRule final : public EGraphRule {
public:
    std::string_view name() const override { return "linear_algebra"; }

    void apply(EGraphRuleContext& ctx) const override {
        EGraph& eg = ctx.eg;
        auto& wes = eg.weight_exprs();
        auto cids = eg.canonical_class_ids();

        for (EClassId cid : cids) {
            if (eg.total_nodes() >= ctx.cfg.max_nodes) break;
            const EClass* cl = eg.get_class(cid);
            if (!cl) continue;
            const EClassMeta out_meta = cl->meta;
            const std::vector<ENode> nodes_snap = cl->nodes;

            for (const ENode& n : nodes_snap) {
                if (eg.total_nodes() >= ctx.cfg.max_nodes) break;
                if (n.kind != ENodeKind::Op) continue;

                // 4a. Post-scale absorption: scale(linear(x, W, b?), a, s) -> linear(x, a*W, a*b + s)
                if (n.op == "scale" && n.inputs.size() == 1) {
                    double alpha = n.attrs.get_double("alpha", 1.0);
                    double s_bias = n.attrs.get_double("bias", 0.0);
                    EClassId in_c = eg.find(n.inputs[0]);
                    if (const EClass* icl = eg.get_class(in_c)) {
                        auto inodes = icl->nodes;
                        for (const ENode& lin : inodes) {
                            if (lin.kind != ENodeKind::Op || lin.op != "linear" || lin.inputs.size() != 1) continue;
                            if (has_fused_epilogue(lin.attrs)) continue;
                            auto wit = lin.weights.find("weight");
                            if (wit == lin.weights.end()) continue;
                            const WeightExpr* wexpr = wes.get(wit->second);
                            if (!wexpr || !is_floating_dtype(wexpr->dtype) || wexpr->shape.size() != 2) continue;

                            WExprId nw = wes.make_scale(wit->second, alpha);
                            if (nw == INVALID_WEXPR) continue;

                            ENode cand = lin;
                            cand.is_original = false;
                            cand.weights["weight"] = nw;
                            if (auto bit = lin.weights.find("bias"); bit != lin.weights.end()) {
                                WExprId nb = wes.make_scale_add(bit->second, alpha, s_bias);
                                if (nb == INVALID_WEXPR) continue;
                                cand.weights["bias"] = nb;
                            } else if (std::abs(s_bias) > 1e-12) {
                                WExprId nb = wes.make_broadcast(s_bias, wexpr->shape[0], wexpr->dtype, wexpr->name_hint + "_sb");
                                if (nb == INVALID_WEXPR) continue;
                                cand.weights["bias"] = nb;
                            }
                            EClassId nc = eg.add_node(std::move(cand), out_meta);
                            if (eg.find(nc) != eg.find(cid)) {
                                eg.merge(cid, nc);
                                ++ctx.rules_applied;
                            }
                        }
                    }
                }

                // 4b. Pre-scale absorption: linear(scale(x, a, 0), W, b?) -> linear(x, a*W, b?)
                // 4c. Bias-aware sequential linear fusion: linear(linear(x, W1, b1?), W2, b2?)
                if (n.op == "linear" && n.inputs.size() == 1 && !has_fused_epilogue(n.attrs)) {
                    auto w2_it = n.weights.find("weight");
                    if (w2_it == n.weights.end()) continue;
                    const WeightExpr* w2e = wes.get(w2_it->second);
                    if (!w2e || !is_floating_dtype(w2e->dtype) || w2e->shape.size() != 2) continue;

                    EClassId in_c = eg.find(n.inputs[0]);
                    if (const EClass* icl = eg.get_class(in_c)) {
                        auto inodes = icl->nodes;
                        for (const ENode& inner : inodes) {
                            if (inner.kind != ENodeKind::Op) continue;

                            // Pre-scale with zero bias
                            if (inner.op == "scale" && inner.inputs.size() == 1) {
                                double alpha = inner.attrs.get_double("alpha", 1.0);
                                double sbias = inner.attrs.get_double("bias", 0.0);
                                if (std::abs(sbias) > 1e-12) continue;
                                WExprId nw = wes.make_scale(w2_it->second, alpha);
                                if (nw == INVALID_WEXPR) continue;
                                ENode cand = n;
                                cand.is_original = false;
                                cand.inputs = {eg.find(inner.inputs[0])};
                                cand.weights["weight"] = nw;
                                EClassId nc = eg.add_node(std::move(cand), out_meta);
                                if (eg.find(nc) != eg.find(cid)) {
                                    eg.merge(cid, nc);
                                    ++ctx.rules_applied;
                                }
                            }

                            // Pre-channel-mul: linear(mul(x, const_vec[K]), W, b?) -> linear(x, MulCol(W, g), b?)
                            if (inner.op == "mul" && inner.inputs.size() == 2) {
                                auto try_pre_mul = [&](int x_idx, int g_idx) {
                                    EClassId x_c = eg.find(inner.inputs[static_cast<size_t>(x_idx)]);
                                    EClassId g_c = eg.find(inner.inputs[static_cast<size_t>(g_idx)]);
                                    if (eg.meta_of(x_c).shape != eg.meta_of(in_c).shape) return;
                                    const EClass* gcl = eg.get_class(g_c);
                                    if (!gcl) return;
                                    for (const ENode& gn : gcl->nodes) {
                                        WExprId gw = find_constant_wexpr(gn);
                                        if (gw == INVALID_WEXPR || !wes.is_trailing_vector(gw, w2e->shape[1])) continue;
                                        WExprId nw = wes.make_mul_col(w2_it->second, gw);
                                        if (nw == INVALID_WEXPR) continue;
                                        ENode cand = n;
                                        cand.is_original = false;
                                        cand.inputs = {x_c};
                                        cand.weights["weight"] = nw;
                                        EClassId nc = eg.add_node(std::move(cand), out_meta);
                                        if (eg.find(nc) != eg.find(cid)) {
                                            eg.merge(cid, nc);
                                            ++ctx.rules_applied;
                                        }
                                    }
                                };
                                try_pre_mul(0, 1);
                                try_pre_mul(1, 0);
                            }

                            // Sequential linear collapse (supporting bias on BOTH l1 and l2!)
                            if (inner.op == "linear" && inner.inputs.size() == 1 && !has_fused_epilogue(inner.attrs) &&
                                !inner.attrs.get_bool("preserve_bottleneck", false) &&
                                !n.attrs.get_bool("preserve_bottleneck", false)) {
                                auto w1_it = inner.weights.find("weight");
                                if (w1_it == inner.weights.end()) continue;
                                WExprId w_eff = wes.make_matmul(w2_it->second, w1_it->second);
                                if (w_eff == INVALID_WEXPR) continue;

                                ENode cand = n;
                                cand.is_original = false;
                                cand.inputs = {eg.find(inner.inputs[0])};
                                cand.weights["weight"] = w_eff;

                                auto b1_it = inner.weights.find("bias");
                                auto b2_it = n.weights.find("bias");
                                if (b1_it != inner.weights.end()) {
                                    WExprId b2_id = (b2_it != n.weights.end()) ? b2_it->second : INVALID_WEXPR;
                                    WExprId b_eff = wes.make_matvec_add(w2_it->second, b1_it->second, b2_id);
                                    if (b_eff == INVALID_WEXPR) continue;
                                    cand.weights["bias"] = b_eff;
                                }
                                EClassId nc = eg.add_node(std::move(cand), out_meta);
                                if (eg.find(nc) != eg.find(cid)) {
                                    eg.merge(cid, nc);
                                    ++ctx.rules_applied;
                                }
                            }
                        }
                    }
                }

                // 4d. Distributive factoring: add / residual_add of two linears sharing same input x
                //     linear(x, W1, b1?) + alpha * linear(x, W2, b2?) -> linear(x, W1 + alpha*W2, b1 + alpha*b2)
                if ((n.op == "add" || n.op == "residual_add") && n.inputs.size() == 2) {
                    double alpha = (n.op == "residual_add") ? n.attrs.get_double("alpha", 1.0) : 1.0;
                    EClassId c0 = eg.find(n.inputs[0]);
                    EClassId c1 = eg.find(n.inputs[1]);
                    const EClass* cl0 = eg.get_class(c0);
                    const EClass* cl1 = eg.get_class(c1);
                    if (!cl0 || !cl1) continue;
                    auto n0s = cl0->nodes;
                    auto n1s = cl1->nodes;
                    for (const ENode& l0 : n0s) {
                        if (l0.kind != ENodeKind::Op || l0.op != "linear" || l0.inputs.size() != 1) continue;
                        if (has_fused_epilogue(l0.attrs)) continue;
                        auto w0_it = l0.weights.find("weight");
                        if (w0_it == l0.weights.end()) continue;
                        for (const ENode& l1 : n1s) {
                            if (l1.kind != ENodeKind::Op || l1.op != "linear" || l1.inputs.size() != 1) continue;
                            if (has_fused_epilogue(l1.attrs)) continue;
                            if (eg.find(l0.inputs[0]) != eg.find(l1.inputs[0])) continue;
                            auto w1_it = l1.weights.find("weight");
                            if (w1_it == l1.weights.end()) continue;

                            WExprId w1_scaled = wes.make_scale(w1_it->second, alpha);
                            if (w1_scaled == INVALID_WEXPR) continue;
                            WExprId w_sum = wes.make_add(w0_it->second, w1_scaled);
                            if (w_sum == INVALID_WEXPR) continue;

                            ENode cand = l0;
                            cand.is_original = false;
                            cand.weights["weight"] = w_sum;

                            auto b0_it = l0.weights.find("bias");
                            auto b1_it = l1.weights.find("bias");
                            if (b0_it != l0.weights.end() && b1_it != l1.weights.end()) {
                                WExprId b1_sc = wes.make_scale(b1_it->second, alpha);
                                WExprId b_sum = (b1_sc != INVALID_WEXPR) ? wes.make_add(b0_it->second, b1_sc) : INVALID_WEXPR;
                                if (b_sum == INVALID_WEXPR) continue;
                                cand.weights["bias"] = b_sum;
                            } else if (b1_it != l1.weights.end()) {
                                WExprId b1_sc = wes.make_scale(b1_it->second, alpha);
                                if (b1_sc == INVALID_WEXPR) continue;
                                cand.weights["bias"] = b1_sc;
                            }

                            EClassId nc = eg.add_node(std::move(cand), out_meta);
                            if (eg.find(nc) != eg.find(cid)) {
                                eg.merge(cid, nc);
                                ++ctx.rules_applied;
                            }
                        }
                    }
                }

                // 4e. Post-channel-mul / Post-bias-add absorption into Linear:
                //     mul(linear(x, W, b?), const_vec[N]) -> linear(x, MulRow(W, g), MulVec(b, g))
                //     add/sub(linear(x, W, b?), const_vec[N]) -> linear(x, W, b +/- c)
                if ((n.op == "mul" || n.op == "add" || n.op == "sub") && n.inputs.size() == 2) {
                    auto try_post_vec = [&](int lin_idx, int vec_idx, double sign) {
                        EClassId lin_c = eg.find(n.inputs[static_cast<size_t>(lin_idx)]);
                        EClassId vec_c = eg.find(n.inputs[static_cast<size_t>(vec_idx)]);
                        if (eg.meta_of(lin_c).shape != out_meta.shape) return;
                        const EClass* lcl = eg.get_class(lin_c);
                        const EClass* vcl = eg.get_class(vec_c);
                        if (!lcl || !vcl) return;
                        auto lnodes = lcl->nodes;
                        auto vnodes = vcl->nodes;
                        for (const ENode& vn : vnodes) {
                            WExprId vw = find_constant_wexpr(vn);
                            if (vw == INVALID_WEXPR) continue;
                            for (const ENode& lin : lnodes) {
                                if (lin.kind != ENodeKind::Op || lin.op != "linear" || lin.inputs.size() != 1) continue;
                                if (has_fused_epilogue(lin.attrs)) continue;
                                auto wit = lin.weights.find("weight");
                                if (wit == lin.weights.end()) continue;
                                const WeightExpr* we = wes.get(wit->second);
                                if (!we || !is_floating_dtype(we->dtype) || we->shape.size() != 2) continue;
                                const int64_t N = we->shape[0];
                                if (!wes.is_trailing_vector(vw, N)) continue;
                                WExprId v1d = wes.make_reshape(vw, {N});
                                if (v1d == INVALID_WEXPR) continue;

                                ENode cand = lin;
                                cand.is_original = false;
                                if (n.op == "mul") {
                                    WExprId nw = wes.make_mul_row(wit->second, v1d);
                                    if (nw == INVALID_WEXPR) continue;
                                    cand.weights["weight"] = nw;
                                    if (auto bit = lin.weights.find("bias"); bit != lin.weights.end()) {
                                        WExprId nb = wes.make_mul_vec(bit->second, v1d);
                                        if (nb == INVALID_WEXPR) continue;
                                        cand.weights["bias"] = nb;
                                    }
                                } else {
                                    WExprId v_signed = (sign < 0.0) ? wes.make_scale(v1d, -1.0) : v1d;
                                    if (v_signed == INVALID_WEXPR) continue;
                                    if (auto bit = lin.weights.find("bias"); bit != lin.weights.end()) {
                                        WExprId nb = wes.make_add(bit->second, v_signed);
                                        if (nb == INVALID_WEXPR) continue;
                                        cand.weights["bias"] = nb;
                                    } else {
                                        cand.weights["bias"] = v_signed;
                                    }
                                }
                                EClassId nc = eg.add_node(std::move(cand), out_meta);
                                if (eg.find(nc) != eg.find(cid)) {
                                    eg.merge(cid, nc);
                                    ++ctx.rules_applied;
                                }
                            }
                        }
                    };

                    if (n.op == "sub") {
                        try_post_vec(0, 1, -1.0);
                    } else {
                        try_post_vec(0, 1, 1.0);
                        try_post_vec(1, 0, 1.0);
                    }
                }
            }
        }
    }
};

// 5. Target-Aware Epilogue Fusion (jointly explored with algebraic & linear rewrites)
class EpilogueFusionRule final : public EGraphRule {
public:
    std::string_view name() const override { return "epilogue_fusion"; }

    void apply(EGraphRuleContext& ctx) const override {
        EGraph& eg = ctx.eg;
        const bool can_act = ctx.tti.spec().supports_fused_act;
        const bool can_res = ctx.tti.spec().supports_fused_residual;
        if (!can_act && !can_res) return;

        auto cids = eg.canonical_class_ids();
        for (EClassId cid : cids) {
            if (eg.total_nodes() >= ctx.cfg.max_nodes) break;
            const EClass* cl = eg.get_class(cid);
            if (!cl) continue;
            const EClassMeta out_meta = cl->meta;
            const std::vector<ENode> nodes_snap = cl->nodes;

            for (const ENode& n : nodes_snap) {
                if (n.kind != ENodeKind::Op) continue;

                // 5a. act(linear_like(x)) -> linear_like(x, fused_act=act)
                if (can_act && n.inputs.size() == 1) {
                    std::string act_name;
                    if (n.op == "silu") act_name = "silu";
                    else if (n.op == "relu") act_name = "relu";
                    else if (n.op == "gelu") {
                        act_name = (n.attrs.get_string("approximate", "none") == "tanh") ? "gelu_tanh" : "gelu";
                    }
                    if (!act_name.empty()) {
                        EClassId in_c = eg.find(n.inputs[0]);
                        if (const EClass* icl = eg.get_class(in_c)) {
                            auto inodes = icl->nodes;
                            for (const ENode& lin : inodes) {
                                if (lin.kind != ENodeKind::Op) continue;
                                if (!ctx.op_reg.has_trait(lin.op, OpTraits::HasFusedEpilogue)) continue;
                                if (has_fused_epilogue(lin.attrs)) continue;

                                ENode cand = lin;
                                cand.is_original = false;
                                json_set(cand.attrs, "fused_act", make_json_string(act_name));
                                EClassId nc = eg.add_node(std::move(cand), out_meta);
                                if (eg.find(nc) != eg.find(cid)) {
                                    eg.merge(cid, nc);
                                    ++ctx.rules_applied;
                                }
                            }
                        }
                    }
                }

                // 5b. residual_add / add(r, linear_like(x)) -> linear_like(x, r, fused_residual=true)
                if (can_res && (n.op == "residual_add" || n.op == "add") && n.inputs.size() == 2) {
                    double alpha = (n.op == "residual_add") ? n.attrs.get_double("alpha", 1.0) : 1.0;
                    auto try_side = [&](int y_idx, int r_idx) {
                        if (n.op == "residual_add" && y_idx == 0 && std::abs(alpha - 1.0) > 1e-12) return;
                        EClassId y_c = eg.find(n.inputs[static_cast<size_t>(y_idx)]);
                        EClassId r_c = eg.find(n.inputs[static_cast<size_t>(r_idx)]);
                        if (y_c == r_c || r_c == eg.find(cid)) return;
                        if (eg.meta_of(y_c).shape != eg.meta_of(r_c).shape) return;
                        if (const EClass* ycl = eg.get_class(y_c)) {
                            auto ynodes = ycl->nodes;
                            for (const ENode& lin : ynodes) {
                                if (lin.kind != ENodeKind::Op || lin.inputs.size() != 1) continue;
                                if (!ctx.op_reg.has_trait(lin.op, OpTraits::HasFusedEpilogue)) continue;
                                if (has_fused_res_attr(lin.attrs)) continue;

                                ENode cand = lin;
                                cand.is_original = false;
                                cand.inputs.push_back(r_c);
                                json_set(cand.attrs, "fused_residual", make_json_bool(true));
                                if (std::abs(alpha - 1.0) > 1e-12) {
                                    json_set(cand.attrs, "fused_residual_alpha", make_json_double(alpha));
                                }
                                EClassId nc = eg.add_node(std::move(cand), out_meta);
                                if (eg.find(nc) != eg.find(cid)) {
                                    eg.merge(cid, nc);
                                    ++ctx.rules_applied;
                                }
                            }
                        }
                    };
                    try_side(1, 0);
                    try_side(0, 1);
                }
            }
        }
    }
};

// 6. Boundary Cast Absorption (Mixed-Precision Norm / Linear / Activation I/O)
//    - Output narrowing cast: cast(op(x) : f32, f16/bf16) -> op(x) : f16/bf16
//    - Input widening cast:   op(cast(x : f16/bf16, f32)) -> op(x)
//    Bit-identical because all kiri-runtime backends accumulate internally in F32/F64.
class CastAbsorptionRule final : public EGraphRule {
public:
    std::string_view name() const override { return "cast_absorption"; }

    void apply(EGraphRuleContext& ctx) const override {
        EGraph& eg = ctx.eg;
        auto cids = eg.canonical_class_ids();

        for (EClassId cid : cids) {
            if (eg.total_nodes() >= ctx.cfg.max_nodes) break;
            const EClass* cl = eg.get_class(cid);
            if (!cl) continue;
            const EClassMeta out_meta = cl->meta;
            const std::vector<ENode> nodes_snap = cl->nodes;

            for (const ENode& n : nodes_snap) {
                if (eg.total_nodes() >= ctx.cfg.max_nodes) break;
                if (n.kind != ENodeKind::Op || n.inputs.size() != 1) continue;

                // 6a. Output narrowing cast absorption: cast(op(x) : wider, narrower) -> op(x) : narrower
                if (n.op == "cast" && is_floating_dtype(out_meta.dtype)) {
                    EClassId in_c = eg.find(n.inputs[0]);
                    const auto& in_meta = eg.meta_of(in_c);
                    if (is_floating_dtype(in_meta.dtype) &&
                        dtype_nbytes(out_meta.dtype) < dtype_nbytes(in_meta.dtype)) {
                        if (const EClass* icl = eg.get_class(in_c)) {
                            auto inodes = icl->nodes;
                            for (const ENode& inner : inodes) {
                                if (inner.kind != ENodeKind::Op || inner.inputs.size() != 1) continue;
                                if (!supports_mixed_float_io(inner.op)) continue;
                                if (has_fused_res_attr(inner.attrs)) continue;

                                ENode cand = inner;
                                cand.is_original = false;
                                EClassId nc = eg.add_node(std::move(cand), out_meta);
                                if (eg.find(nc) != eg.find(cid)) {
                                    eg.merge(cid, nc);
                                    ++ctx.rules_applied;
                                }
                            }
                        }
                    }
                }

                // 6b. Input widening cast absorption: op(cast(x : narrower, wider)) -> op(x)
                if (supports_mixed_float_io(n.op) && !has_fused_res_attr(n.attrs)) {
                    if (n.op == "trellis_linear" && n.attrs.get_bool("pre_rotated", false)) continue;
                    EClassId in_c = eg.find(n.inputs[0]);
                    const auto& in_meta = eg.meta_of(in_c);
                    if (is_floating_dtype(in_meta.dtype)) {
                        if (const EClass* icl = eg.get_class(in_c)) {
                            auto inodes = icl->nodes;
                            for (const ENode& inner : inodes) {
                                if (inner.kind != ENodeKind::Op || inner.op != "cast" || inner.inputs.size() != 1) continue;
                                EClassId x_c = eg.find(inner.inputs[0]);
                                const auto& xm = eg.meta_of(x_c);
                                if (!is_floating_dtype(xm.dtype)) continue;
                                if (dtype_nbytes(in_meta.dtype) <= dtype_nbytes(xm.dtype)) continue;

                                ENode cand = n;
                                cand.inputs[0] = x_c;
                                cand.is_original = false;
                                EClassId nc = eg.add_node(std::move(cand), out_meta);
                                if (eg.find(nc) != eg.find(cid)) {
                                    eg.merge(cid, nc);
                                    ++ctx.rules_applied;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
};

} // namespace

std::vector<std::shared_ptr<EGraphRule>> make_default_egraph_rules(const EGraphConfig& cfg) {
    std::vector<std::shared_ptr<EGraphRule>> rules;
    if (cfg.enable_identities) rules.push_back(std::make_shared<IdentityAndAlgebraicRule>());
    if (cfg.enable_constant_fold) rules.push_back(std::make_shared<ConstantFoldingRule>());
    if (cfg.enable_transpose_sink) rules.push_back(std::make_shared<TransposePropagationRule>());
    if (cfg.enable_slice_hoist) rules.push_back(std::make_shared<SliceHoistRule>());
    if (cfg.enable_linear_algebra) rules.push_back(std::make_shared<LinearAlgebraRule>());
    if (cfg.enable_epilogue_fuse) rules.push_back(std::make_shared<EpilogueFusionRule>());
    if (cfg.enable_cast_absorption) rules.push_back(std::make_shared<CastAbsorptionRule>());
    return rules;
}

} // namespace kiri::compiler
