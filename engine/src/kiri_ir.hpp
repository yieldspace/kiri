#pragma once

/*
 * kiri_ir.hpp — C++23 Mutable SSA Graph IR, Immutable-Key WeightStore,
 * and lossless v1/v2 JSON & Safetensors serialization.
 *
 * Single-source-shares `kiri::GraphIR`, `kiri::json::Value`, `kiri::plan_static_arena`,
 * and `kiri::SafetensorsFile` directly from `core/` (which remains C++20/WASM-safe).
 */

#include "kiri_graph_ir.hpp"
#include "kiri_safetensors.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace kiri::compiler {

using TensorId = int32_t;
using OpId = int32_t;
inline constexpr int32_t INVALID_ID = -1;

// =========================================================================
// JSON Utilities (Stringify / Canonical Key / Equality / Builders)
// =========================================================================

std::string json_escape(std::string_view s);
std::string json_stringify(const kiri::json::Value& v, bool pretty = false, int indent = 0);
std::string json_canonical_string(const kiri::json::Value& v);
bool json_equal(const kiri::json::Value& a, const kiri::json::Value& b);

kiri::json::Value make_json_object();
kiri::json::Value make_json_null();
kiri::json::Value make_json_bool(bool b);
kiri::json::Value make_json_int(int64_t i);
kiri::json::Value make_json_double(double d);
kiri::json::Value make_json_string(std::string s);
kiri::json::Value make_json_int_array(std::span<const int64_t> vals);

void json_set(kiri::json::Value& obj, std::string key, kiri::json::Value val);
void json_erase(kiri::json::Value& obj, std::string_view key);

// =========================================================================
// Dtype Conversion Helpers
// =========================================================================

std::string_view dtype_to_ir_name(KiriDType dt);
std::string_view dtype_to_safetensors_name(KiriDType dt);
bool is_floating_dtype(KiriDType dt);

float fp16_bits_to_f32(uint16_t h);
uint16_t f32_to_fp16_bits(float f);
float bf16_bits_to_f32(uint16_t b);
uint16_t f32_to_bf16_bits(float f);

// =========================================================================
// WeightTensor & Immutable-Key WeightStore
// =========================================================================

struct WeightTensor {
    KiriDType dtype = KIRI_DTYPE_F32;
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;

    int64_t numel() const;
    size_t nbytes() const { return data.size(); }

    std::expected<std::vector<double>, std::string> to_f64() const;
    static std::expected<WeightTensor, std::string> from_f64(
        std::span<const double> values,
        std::vector<int64_t> shape,
        KiriDType dtype
    );

    // Deterministic 128-bit content hash over (dtype, shape, raw bytes)
    std::string content_hash_hex() const;
    bool exact_equals(const WeightTensor& other) const;
};

class WeightStore {
public:
    std::map<std::string, WeightTensor> tensors;

    static std::expected<WeightStore, std::string> load_safetensors_file(
        const std::filesystem::path& path
    );
    static std::expected<WeightStore, std::string> load_safetensors_memory(
        std::span<const uint8_t> buf
    );

    std::expected<std::vector<uint8_t>, std::string> serialize_safetensors() const;
    std::expected<void, std::string> save_safetensors_file(
        const std::filesystem::path& path
    ) const;

    // Immutable-key SSA discipline: always returns a fresh key if base_key exists.
    std::string add_unique(std::string_view base_key, WeightTensor wt);

    const WeightTensor* find(std::string_view key) const;
    bool contains(std::string_view key) const { return find(key) != nullptr; }

    size_t gc_unreferenced(const std::unordered_set<std::string>& live_keys);
    size_t total_bytes() const;
};

// =========================================================================
// Mutable SSA Graph IR (Integer Handles + Flat Arena + Explicit op_order)
// =========================================================================

struct TensorNode {
    TensorId id = INVALID_ID;
    std::string name;
    KiriDType dtype = KIRI_DTYPE_F32;
    std::vector<int64_t> shape;
    std::vector<std::string> sym_shape;
    int64_t arena_offset = -1;
    size_t bytes = 0;
    bool alive = true;

    int64_t numel() const;
    size_t recompute_bytes();
};

struct OpNode {
    OpId id = INVALID_ID;
    std::string op;
    std::vector<TensorId> inputs;
    std::vector<TensorId> outputs;
    std::map<std::string, std::string> weights;
    kiri::json::Value attrs = make_json_object();
    bool alive = true;
};

class IRFunction {
public:
    std::string name = "main";
    std::map<std::string, int64_t> max_dims;
    std::vector<TensorNode> tensors;
    std::vector<OpNode> ops;
    std::vector<OpId> op_order;
    std::vector<TensorId> input_ids;
    std::vector<TensorId> output_ids;

    size_t arena_bytes = 0;
    size_t naive_bytes = 0;
    uint32_t num_slots = 0;
    kiri::json::Value extra_fields = make_json_object();

    TensorNode* get_tensor(TensorId id);
    const TensorNode* get_tensor(TensorId id) const;
    OpNode* get_op(OpId id);
    const OpNode* get_op(OpId id) const;

    TensorId add_tensor(TensorNode td);
    OpId append_op(OpNode op);
    OpId insert_op_before(OpId anchor, OpNode op);
    OpId insert_op_after(OpId anchor, OpNode op);
    void erase_op(OpId id);
    void erase_tensor(TensorId id);

    void replace_all_uses_with(TensorId old_tid, TensorId new_tid);
    void set_op_order(std::vector<OpId> new_order);
    size_t live_op_count() const { return op_order.size(); }

    std::unordered_set<std::string> referenced_weights() const;

    void compact_and_renumber();

    std::expected<kiri::GraphIR, std::string> to_runtime_graph_ir() const;
    std::expected<void, std::string> plan_arena(bool force = true);

    std::string dump_ir() const;

    static std::expected<IRFunction, std::string> from_json_value(
        const kiri::json::Value& obj,
        std::string_view fallback_name = "main"
    );
    kiri::json::Value to_json_value() const;
};

class PgoProfile;

class IRModule {
public:
    std::string format = "kiri_graph_ir";
    int version = 2;
    std::string name = "kiri_model";
    std::string default_function = "main";
    std::vector<IRFunction> functions;
    kiri::json::Value pipeline;
    kiri::json::Value metadata;
    std::optional<WeightStore> weights;
    std::shared_ptr<const PgoProfile> pgo;

    IRFunction* find_function(std::string_view fn_name);
    const IRFunction* find_function(std::string_view fn_name) const;
    std::unordered_set<std::string> referenced_weights() const;

    static std::expected<IRModule, std::string> from_json(std::string_view json_src);
    std::string to_json(bool pretty = false) const;

    static std::expected<IRModule, std::string> load_from_files(
        const std::filesystem::path& graph_json_path,
        const std::optional<std::filesystem::path>& weights_path = std::nullopt
    );
    std::expected<void, std::string> save_to_files(
        const std::filesystem::path& out_dir,
        bool pretty_json = true
    ) const;
};

} // namespace kiri::compiler
