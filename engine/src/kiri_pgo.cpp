#include "kiri_pgo.hpp"

#include <cmath>

namespace kiri::compiler {

namespace {

bool strip_suffix(std::string_view s, std::string_view suffix, std::string& out_prefix) {
    if (s.size() <= suffix.size() || !s.ends_with(suffix)) return false;
    out_prefix.assign(s.substr(0, s.size() - suffix.size()));
    return true;
}

std::vector<std::string_view> split_key_tokens(std::string_view s) {
    if (auto pos = s.find(".weight"); pos != std::string_view::npos) {
        s = s.substr(0, pos);
    }
    std::vector<std::string_view> toks;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == '.' || s[i] == '_')) ++i;
        size_t start = i;
        while (i < s.size() && s[i] != '.' && s[i] != '_') ++i;
        if (i > start) toks.push_back(s.substr(start, i - start));
    }
    return toks;
}

bool is_ordered_subsequence(
    const std::vector<std::string_view>& sub,
    const std::vector<std::string_view>& full
) {
    if (sub.size() > full.size()) return false;
    if (sub.empty()) return false;
    if (sub.front() != full.front() || sub.back() != full.back()) return false;
    size_t si = 0;
    for (std::string_view tok : full) {
        if (tok == sub[si]) {
            ++si;
            if (si == sub.size()) return true;
        }
    }
    return false;
}

} // namespace

namespace {

std::expected<void, std::string> insert_pgo_tensor(
    PgoProfile& prof,
    const std::string& tname,
    const WeightTensor& wt,
    std::vector<double>&& vals
) {
    std::string prefix;
    if (strip_suffix(tname, ".__gram", prefix)) {
        if (wt.shape.size() != 2 || wt.shape[0] != wt.shape[1] || wt.shape[0] <= 0) {
            return std::unexpected("PGO tensor '" + tname + "' must be square 2D [K, K]");
        }
        auto& entry = prof.stats[prefix];
        entry.key = prefix;
        entry.dim = wt.shape[0];
        entry.gram = std::move(vals);
    } else if (strip_suffix(tname, ".__mean", prefix)) {
        if (wt.shape.size() != 1 || wt.shape[0] <= 0) {
            return std::unexpected("PGO tensor '" + tname + "' must be 1D [K]");
        }
        auto& entry = prof.stats[prefix];
        entry.key = prefix;
        entry.dim = wt.shape[0];
        entry.mean = std::move(vals);
    } else if (strip_suffix(tname, ".__var", prefix)) {
        if (wt.shape.size() != 1 || wt.shape[0] <= 0) {
            return std::unexpected("PGO tensor '" + tname + "' must be 1D [K]");
        }
        auto& entry = prof.stats[prefix];
        entry.key = prefix;
        entry.dim = wt.shape[0];
        entry.var = std::move(vals);
    } else if (strip_suffix(tname, ".__rms", prefix)) {
        if (wt.shape.size() != 1 || wt.shape[0] <= 0) {
            return std::unexpected("PGO tensor '" + tname + "' must be 1D [K]");
        }
        auto& entry = prof.stats[prefix];
        entry.key = prefix;
        entry.dim = wt.shape[0];
        entry.rms = std::move(vals);
    } else if (strip_suffix(tname, ".__out_mean", prefix)) {
        if (wt.shape.size() != 1 || wt.shape[0] <= 0) {
            return std::unexpected("PGO tensor '" + tname + "' must be 1D [N]");
        }
        auto& entry = prof.stats[prefix];
        entry.key = prefix;
        entry.out_dim = wt.shape[0];
        entry.out_mean = std::move(vals);
    } else if (strip_suffix(tname, ".__out_var", prefix)) {
        if (wt.shape.size() != 1 || wt.shape[0] <= 0) {
            return std::unexpected("PGO tensor '" + tname + "' must be 1D [N]");
        }
        auto& entry = prof.stats[prefix];
        entry.key = prefix;
        entry.out_dim = wt.shape[0];
        entry.out_var = std::move(vals);
    } else if (strip_suffix(tname, ".__out_rms", prefix)) {
        if (wt.shape.size() != 1 || wt.shape[0] <= 0) {
            return std::unexpected("PGO tensor '" + tname + "' must be 1D [N]");
        }
        auto& entry = prof.stats[prefix];
        entry.key = prefix;
        entry.out_dim = wt.shape[0];
        entry.out_rms = std::move(vals);
    } else if (strip_suffix(tname, ".__absmax", prefix)) {
        if (!vals.empty()) {
            auto& entry = prof.stats[prefix];
            entry.key = prefix;
            entry.in_absmax = std::max(entry.in_absmax, vals[0]);
        }
    } else if (strip_suffix(tname, ".__out_absmax", prefix)) {
        if (!vals.empty()) {
            auto& entry = prof.stats[prefix];
            entry.key = prefix;
            entry.out_absmax = std::max(entry.out_absmax, vals[0]);
        }
    } else if (strip_suffix(tname, ".__token_freq", prefix)) {
        if (wt.shape.size() != 1 || wt.shape[0] <= 0) {
            return std::unexpected("PGO tensor '" + tname + "' must be 1D [V]");
        }
        auto& entry = prof.stats[prefix];
        entry.key = prefix;
        entry.token_freq = std::move(vals);
    } else if (strip_suffix(tname, ".__res_ratio", prefix)) {
        if (!vals.empty()) {
            auto& entry = prof.stats[prefix];
            entry.key = prefix;
            entry.residual_ratio = vals[0];
        }
    } else if (strip_suffix(tname, ".__count", prefix)) {
        if (!vals.empty()) {
            auto& entry = prof.stats[prefix];
            entry.key = prefix;
            entry.num_samples = static_cast<int64_t>(std::llround(vals[0]));
        }
    }
    return {};
}

} // namespace

std::expected<PgoProfile, std::string> PgoProfile::from_weight_store(const WeightStore& ws) {
    PgoProfile prof;
    for (const auto& [tname, wt] : ws.tensors) {
        auto vals_res = wt.to_f64();
        if (!vals_res) {
            return std::unexpected("PGO tensor '" + tname + "': " + vals_res.error());
        }
        if (auto ok = insert_pgo_tensor(prof, tname, wt, std::move(*vals_res)); !ok) {
            return std::unexpected(ok.error());
        }
    }
    return prof;
}

std::expected<PgoProfile, std::string> PgoProfile::load_safetensors_file(
    const std::filesystem::path& path
) {
    auto ws = WeightStore::load_safetensors_file(path);
    if (!ws) return std::unexpected(ws.error());
    PgoProfile prof;
    for (auto& [tname, wt] : ws->tensors) {
        auto vals_res = wt.to_f64();
        // Release raw safetensors bytes immediately so raw and FP64 buffers never coexist.
        wt.data.clear();
        wt.data.shrink_to_fit();
        if (!vals_res) {
            return std::unexpected("PGO tensor '" + tname + "': " + vals_res.error());
        }
        if (auto ok = insert_pgo_tensor(prof, tname, wt, std::move(*vals_res)); !ok) {
            return std::unexpected(ok.error());
        }
    }
    return prof;
}

std::expected<PgoProfile, std::string> PgoProfile::load_safetensors_memory(
    std::span<const uint8_t> buf
) {
    auto ws = WeightStore::load_safetensors_memory(buf);
    if (!ws) return std::unexpected(ws.error());
    return from_weight_store(*ws);
}

WeightStore PgoProfile::to_weight_store(KiriDType dtype) const {
    WeightStore ws;
    auto put = [&](const std::string& name, const std::vector<double>& vals, std::vector<int64_t> shape) {
        if (vals.empty()) return;
        auto wt = WeightTensor::from_f64(vals, std::move(shape), dtype);
        if (wt) ws.tensors.emplace(name, std::move(*wt));
    };

    for (const auto& [prefix, st] : stats) {
        if (st.has_gram()) put(prefix + ".__gram", st.gram, {st.dim, st.dim});
        if (!st.mean.empty()) put(prefix + ".__mean", st.mean, {static_cast<int64_t>(st.mean.size())});
        if (!st.var.empty()) put(prefix + ".__var", st.var, {static_cast<int64_t>(st.var.size())});
        if (!st.rms.empty()) put(prefix + ".__rms", st.rms, {static_cast<int64_t>(st.rms.size())});
        if (!st.out_mean.empty()) put(prefix + ".__out_mean", st.out_mean, {static_cast<int64_t>(st.out_mean.size())});
        if (!st.out_var.empty()) put(prefix + ".__out_var", st.out_var, {static_cast<int64_t>(st.out_var.size())});
        if (!st.out_rms.empty()) put(prefix + ".__out_rms", st.out_rms, {static_cast<int64_t>(st.out_rms.size())});
        if (st.in_absmax > 0.0) put(prefix + ".__absmax", {st.in_absmax}, {1});
        if (st.out_absmax > 0.0) put(prefix + ".__out_absmax", {st.out_absmax}, {1});
        if (!st.token_freq.empty()) put(prefix + ".__token_freq", st.token_freq, {static_cast<int64_t>(st.token_freq.size())});
        if (st.residual_ratio >= 0.0) put(prefix + ".__res_ratio", {st.residual_ratio}, {1});
        if (st.num_samples > 0) {
            put(prefix + ".__count", {static_cast<double>(st.num_samples)}, {1});
        }
    }
    return ws;
}

std::expected<std::vector<uint8_t>, std::string> PgoProfile::serialize_safetensors(KiriDType dtype) const {
    return to_weight_store(dtype).serialize_safetensors();
}

std::expected<void, std::string> PgoProfile::save_safetensors_file(
    const std::filesystem::path& path,
    KiriDType dtype
) const {
    return to_weight_store(dtype).save_safetensors_file(path);
}

const OpPgoStats* PgoProfile::find_by_key(std::string_view key) const {
    auto it = stats.find(std::string(key));
    return (it == stats.end()) ? nullptr : &it->second;
}

const OpPgoStats* PgoProfile::find_for_op(const OpNode& op, const IRFunction* fn) const {
    auto try_key = [&](std::string_view k) -> const OpPgoStats* {
        if (k.empty()) return nullptr;
        if (const auto* hit = find_by_key(k)) return hit;
        std::string stripped;
        if (strip_suffix(k, ".weight", stripped)) {
            if (const auto* hit = find_by_key(stripped)) return hit;
        }
        return nullptr;
    };

    if (std::string pk = op.attrs.get_string("pgo_key", ""); !pk.empty()) {
        if (const auto* hit = try_key(pk)) return hit;
    }

    for (const char* wslot : {"weight", "qweight", "codes"}) {
        auto it = op.weights.find(wslot);
        if (it == op.weights.end()) continue;
        const std::string_view wkey = it->second;
        auto try_with_dedup_strip = [&](std::string_view k) -> const OpPgoStats* {
            if (const auto* hit = try_key(k)) return hit;
            if (auto pos = k.find(".weight"); pos != std::string_view::npos) {
                if (const auto* hit = try_key(k.substr(0, pos + 7))) return hit;
                if (const auto* hit = try_key(k.substr(0, pos))) return hit;
            }
            if (auto pos = k.find(".qweight"); pos != std::string_view::npos) {
                if (const auto* hit = try_key(k.substr(0, pos))) return hit;
                if (const auto* hit = try_key(std::string(k.substr(0, pos)) + ".weight")) return hit;
            }
            if (auto pos = k.find(".codes"); pos != std::string_view::npos) {
                if (const auto* hit = try_key(k.substr(0, pos))) return hit;
                if (const auto* hit = try_key(std::string(k.substr(0, pos)) + ".weight")) return hit;
            }
            return nullptr;
        };

        if (const auto* hit = try_with_dedup_strip(wkey)) return hit;

        std::string_view fn_stripped;
        bool has_fn_stripped = false;
        if (fn && !fn->name.empty() && wkey.size() > fn->name.size() + 1 &&
            wkey.starts_with(fn->name) && wkey[fn->name.size()] == '.') {
            fn_stripped = wkey.substr(fn->name.size() + 1);
            has_fn_stripped = true;
            if (const auto* hit = try_with_dedup_strip(fn_stripped)) return hit;
        }

        // Deterministic unique token-subsequence fallback for wrapper-flattened
        // multi-function v2 keys (e.g. `text_encoder.encoder.blocks.0.qkv.weight`
        // -> `encoder.blocks.0.attention.qkv.weight`). Returns match only when
        // exactly one PGO entry matches.
        auto match_unique = [&](std::string_view cand) -> const OpPgoStats* {
            auto q_toks = split_key_tokens(cand);
            if (q_toks.size() < 2) return nullptr;
            const OpPgoStats* matched = nullptr;
            for (const auto& [pkey, st] : stats) {
                auto p_toks = split_key_tokens(pkey);
                if (is_ordered_subsequence(q_toks, p_toks)) {
                    if (matched != nullptr) return nullptr; // ambiguous
                    matched = &st;
                }
            }
            return matched;
        };

        if (const auto* hit = match_unique(wkey)) return hit;
        if (has_fn_stripped) {
            if (const auto* hit = match_unique(fn_stripped)) return hit;
        }
    }
    if (fn && !op.outputs.empty()) {
        if (const auto* out_tn = fn->get_tensor(op.outputs[0]); out_tn && !out_tn->name.empty()) {
            if (const auto* hit = try_key(out_tn->name)) return hit;
            std::string stripped;
            if (strip_suffix(out_tn->name, ".out", stripped)) {
                if (const auto* hit = try_key(stripped)) return hit;
            }
        }
    }
    return nullptr;
}

} // namespace kiri::compiler
