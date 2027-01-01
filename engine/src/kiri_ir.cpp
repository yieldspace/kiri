#include "kiri_ir.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <unordered_map>

namespace kiri::compiler {

// =========================================================================
// JSON Utilities
// =========================================================================

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    static constexpr char hex[] = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(hex[(c >> 4) & 0xFu]);
                    out.push_back(hex[c & 0xFu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

namespace {

void stringify_impl(const kiri::json::Value& v, std::string& out, bool pretty, int indent, bool sort_keys) {
    auto nl_indent = [&](int lvl) {
        if (!pretty) return;
        out.push_back('\n');
        out.append(static_cast<size_t>(lvl * 2), ' ');
    };

    switch (v.type) {
        case kiri::json::Value::Type::Null:
            out += "null";
            break;
        case kiri::json::Value::Type::Bool:
            out += v.bool_val ? "true" : "false";
            break;
        case kiri::json::Value::Type::Int:
            out += std::to_string(v.int_val);
            break;
        case kiri::json::Value::Type::Double: {
            if (!std::isfinite(v.double_val)) {
                out += "null";
            } else {
                std::ostringstream oss;
                oss << std::setprecision(17) << v.double_val;
                out += oss.str();
            }
            break;
        }
        case kiri::json::Value::Type::String:
            out.push_back('"');
            out += json_escape(v.str_val);
            out.push_back('"');
            break;
        case kiri::json::Value::Type::Array: {
            out.push_back('[');
            if (!v.arr_val.empty()) {
                for (size_t i = 0; i < v.arr_val.size(); ++i) {
                    if (i > 0) out.push_back(',');
                    if (pretty && v.arr_val.size() > 16) nl_indent(indent + 1);
                    else if (pretty && i > 0) out.push_back(' ');
                    stringify_impl(v.arr_val[i], out, pretty, indent + 1, sort_keys);
                }
                if (pretty && v.arr_val.size() > 16) nl_indent(indent);
            }
            out.push_back(']');
            break;
        }
        case kiri::json::Value::Type::Object: {
            out.push_back('{');
            if (!v.obj_val.empty()) {
                std::vector<size_t> order(v.obj_val.size());
                for (size_t i = 0; i < order.size(); ++i) order[i] = i;
                if (sort_keys) {
                    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                        return v.obj_val[a].first < v.obj_val[b].first;
                    });
                }
                for (size_t idx = 0; idx < order.size(); ++idx) {
                    if (idx > 0) out.push_back(',');
                    nl_indent(indent + 1);
                    const auto& kv = v.obj_val[order[idx]];
                    out.push_back('"');
                    out += json_escape(kv.first);
                    out += pretty ? "\": " : "\":";
                    stringify_impl(kv.second, out, pretty, indent + 1, sort_keys);
                }
                nl_indent(indent);
            }
            out.push_back('}');
            break;
        }
    }
}

} // namespace

std::string json_stringify(const kiri::json::Value& v, bool pretty, int indent) {
    std::string out;
    stringify_impl(v, out, pretty, indent, false);
    return out;
}

std::string json_canonical_string(const kiri::json::Value& v) {
    std::string out;
    stringify_impl(v, out, false, 0, true);
    return out;
}

bool json_equal(const kiri::json::Value& a, const kiri::json::Value& b) {
    return json_canonical_string(a) == json_canonical_string(b);
}

kiri::json::Value make_json_object() {
    kiri::json::Value v;
    v.type = kiri::json::Value::Type::Object;
    return v;
}

kiri::json::Value make_json_null() {
    kiri::json::Value v;
    v.type = kiri::json::Value::Type::Null;
    return v;
}

kiri::json::Value make_json_bool(bool b) {
    kiri::json::Value v;
    v.type = kiri::json::Value::Type::Bool;
    v.bool_val = b;
    return v;
}

kiri::json::Value make_json_int(int64_t i) {
    kiri::json::Value v;
    v.type = kiri::json::Value::Type::Int;
    v.int_val = i;
    v.double_val = static_cast<double>(i);
    return v;
}

kiri::json::Value make_json_double(double d) {
    kiri::json::Value v;
    v.type = kiri::json::Value::Type::Double;
    v.double_val = d;
    return v;
}

kiri::json::Value make_json_string(std::string s) {
    kiri::json::Value v;
    v.type = kiri::json::Value::Type::String;
    v.str_val = std::move(s);
    return v;
}

kiri::json::Value make_json_int_array(std::span<const int64_t> vals) {
    kiri::json::Value v;
    v.type = kiri::json::Value::Type::Array;
    v.arr_val.reserve(vals.size());
    for (int64_t x : vals) v.arr_val.push_back(make_json_int(x));
    return v;
}

void json_set(kiri::json::Value& obj, std::string key, kiri::json::Value val) {
    if (obj.type != kiri::json::Value::Type::Object) {
        obj.type = kiri::json::Value::Type::Object;
        obj.obj_val.clear();
    }
    for (auto& kv : obj.obj_val) {
        if (kv.first == key) {
            kv.second = std::move(val);
            return;
        }
    }
    obj.obj_val.emplace_back(std::move(key), std::move(val));
}

void json_erase(kiri::json::Value& obj, std::string_view key) {
    if (obj.type != kiri::json::Value::Type::Object) return;
    std::erase_if(obj.obj_val, [&](const auto& kv) { return kv.first == key; });
}

// =========================================================================
// Dtype & Half/BF16 Conversions
// =========================================================================

std::string_view dtype_to_ir_name(KiriDType dt) {
    switch (dt) {
        case KIRI_DTYPE_F32:  return "f32";
        case KIRI_DTYPE_F16:  return "f16";
        case KIRI_DTYPE_BF16: return "bf16";
        case KIRI_DTYPE_I8:   return "i8";
        case KIRI_DTYPE_U8:   return "u8";
        case KIRI_DTYPE_I32:  return "i32";
        case KIRI_DTYPE_I64:  return "i64";
        default:              return "f32";
    }
}

std::string_view dtype_to_safetensors_name(KiriDType dt) {
    switch (dt) {
        case KIRI_DTYPE_F32:  return "F32";
        case KIRI_DTYPE_F16:  return "F16";
        case KIRI_DTYPE_BF16: return "BF16";
        case KIRI_DTYPE_I8:   return "I8";
        case KIRI_DTYPE_U8:   return "U8";
        case KIRI_DTYPE_I32:  return "I32";
        case KIRI_DTYPE_I64:  return "I64";
        default:              return "F32";
    }
}

bool is_floating_dtype(KiriDType dt) {
    return dt == KIRI_DTYPE_F32 || dt == KIRI_DTYPE_F16 || dt == KIRI_DTYPE_BF16;
}

float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(out);
}

uint16_t f32_to_fp16_bits(float f) {
    uint32_t x = std::bit_cast<uint32_t>(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp  = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp == 255) {
        if (mant != 0) return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - new_exp);
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t sticky = (mant & (round_bit - 1)) != 0 ? 1u : 0u;
        uint32_t h_mant = mant >> shift;
        if ((mant & round_bit) && (sticky || (h_mant & 1u))) ++h_mant;
        return static_cast<uint16_t>(sign | h_mant);
    }
    uint32_t h_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        ++h_mant;
        if (h_mant == 0x0400u) {
            h_mant = 0;
            ++new_exp;
            if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | h_mant);
}

float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return std::bit_cast<float>(u);
}

uint16_t f32_to_bf16_bits(float f) {
    uint32_t x = std::bit_cast<uint32_t>(f);
    if (((x >> 23) & 0xFFu) == 255u && (x & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((x >> 16) | 0x0040u);
    }
    uint32_t rounding = 0x7FFFu + ((x >> 16) & 1u);
    return static_cast<uint16_t>((x + rounding) >> 16);
}

// =========================================================================
// WeightTensor & WeightStore
// =========================================================================

int64_t WeightTensor::numel() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
}

std::expected<std::vector<double>, std::string> WeightTensor::to_f64() const {
    const int64_t n = numel();
    if (n < 0) return std::unexpected("negative weight numel");
    const size_t need = static_cast<size_t>(n) * dtype_nbytes(dtype);
    if (data.size() < need) return std::unexpected("weight buffer truncated");
    std::vector<double> out(static_cast<size_t>(n));
    switch (dtype) {
        case KIRI_DTYPE_F32: {
            for (int64_t i = 0; i < n; ++i) {
                float v = 0.0f;
                std::memcpy(&v, data.data() + static_cast<size_t>(i) * 4, 4);
                out[static_cast<size_t>(i)] = static_cast<double>(v);
            }
            break;
        }
        case KIRI_DTYPE_F16: {
            for (int64_t i = 0; i < n; ++i) {
                uint16_t h = 0;
                std::memcpy(&h, data.data() + static_cast<size_t>(i) * 2, 2);
                out[static_cast<size_t>(i)] = static_cast<double>(fp16_bits_to_f32(h));
            }
            break;
        }
        case KIRI_DTYPE_BF16: {
            for (int64_t i = 0; i < n; ++i) {
                uint16_t b = 0;
                std::memcpy(&b, data.data() + static_cast<size_t>(i) * 2, 2);
                out[static_cast<size_t>(i)] = static_cast<double>(bf16_bits_to_f32(b));
            }
            break;
        }
        case KIRI_DTYPE_I8: {
            for (int64_t i = 0; i < n; ++i) {
                out[static_cast<size_t>(i)] = static_cast<double>(static_cast<int8_t>(data[static_cast<size_t>(i)]));
            }
            break;
        }
        case KIRI_DTYPE_U8: {
            for (int64_t i = 0; i < n; ++i) {
                out[static_cast<size_t>(i)] = static_cast<double>(data[static_cast<size_t>(i)]);
            }
            break;
        }
        case KIRI_DTYPE_I32: {
            for (int64_t i = 0; i < n; ++i) {
                int32_t v = 0;
                std::memcpy(&v, data.data() + static_cast<size_t>(i) * 4, 4);
                out[static_cast<size_t>(i)] = static_cast<double>(v);
            }
            break;
        }
        case KIRI_DTYPE_I64: {
            for (int64_t i = 0; i < n; ++i) {
                int64_t v = 0;
                std::memcpy(&v, data.data() + static_cast<size_t>(i) * 8, 8);
                out[static_cast<size_t>(i)] = static_cast<double>(v);
            }
            break;
        }
        default:
            return std::unexpected("unsupported weight dtype");
    }
    return out;
}

std::expected<WeightTensor, std::string> WeightTensor::from_f64(
    std::span<const double> values,
    std::vector<int64_t> shape,
    KiriDType dtype
) {
    int64_t n = 1;
    for (int64_t d : shape) {
        if (d < 0) return std::unexpected("negative weight shape dim");
        n *= d;
    }
    if (static_cast<size_t>(n) != values.size()) {
        return std::unexpected("values size does not match weight shape");
    }
    WeightTensor wt;
    wt.dtype = dtype;
    wt.shape = std::move(shape);
    const size_t esz = dtype_nbytes(dtype);
    wt.data.resize(values.size() * esz);
    switch (dtype) {
        case KIRI_DTYPE_F32: {
            for (size_t i = 0; i < values.size(); ++i) {
                float v = static_cast<float>(values[i]);
                std::memcpy(wt.data.data() + i * 4, &v, 4);
            }
            break;
        }
        case KIRI_DTYPE_F16: {
            for (size_t i = 0; i < values.size(); ++i) {
                uint16_t h = f32_to_fp16_bits(static_cast<float>(values[i]));
                std::memcpy(wt.data.data() + i * 2, &h, 2);
            }
            break;
        }
        case KIRI_DTYPE_BF16: {
            for (size_t i = 0; i < values.size(); ++i) {
                uint16_t b = f32_to_bf16_bits(static_cast<float>(values[i]));
                std::memcpy(wt.data.data() + i * 2, &b, 2);
            }
            break;
        }
        case KIRI_DTYPE_I8: {
            for (size_t i = 0; i < values.size(); ++i) {
                int8_t v = static_cast<int8_t>(std::clamp<double>(std::llround(values[i]), -128, 127));
                wt.data[i] = static_cast<uint8_t>(v);
            }
            break;
        }
        case KIRI_DTYPE_U8: {
            for (size_t i = 0; i < values.size(); ++i) {
                uint8_t v = static_cast<uint8_t>(std::clamp<double>(std::llround(values[i]), 0, 255));
                wt.data[i] = v;
            }
            break;
        }
        case KIRI_DTYPE_I32: {
            for (size_t i = 0; i < values.size(); ++i) {
                int32_t v = static_cast<int32_t>(std::llround(values[i]));
                std::memcpy(wt.data.data() + i * 4, &v, 4);
            }
            break;
        }
        case KIRI_DTYPE_I64: {
            for (size_t i = 0; i < values.size(); ++i) {
                int64_t v = static_cast<int64_t>(std::llround(values[i]));
                std::memcpy(wt.data.data() + i * 8, &v, 8);
            }
            break;
        }
        default:
            return std::unexpected("unsupported weight dtype for from_f64");
    }
    return wt;
}

std::string WeightTensor::content_hash_hex() const {
    // 8-byte-stride dual-lane hash -> 128-bit hex key (followed by exact_equals in dedup).
    auto hash_bytes = [](uint64_t& h1, uint64_t& h2, const void* ptr, size_t n) {
        const auto* bytes = static_cast<const uint8_t*>(ptr);
        const uint64_t p1 = 1099511628211ULL;
        const uint64_t p2 = 0xbf58476d1ce4e5b9ULL;
        size_t i = 0;
        while (i + 8 <= n) {
            uint64_t w = 0;
            std::memcpy(&w, bytes + i, 8);
            h1 ^= w;
            h1 *= p1;
            h2 ^= w + 0x9e3779b97f4a7c15ULL + (h2 << 6) + (h2 >> 2);
            h2 *= p2;
            i += 8;
        }
        while (i < n) {
            h1 ^= bytes[i];
            h1 *= p1;
            h2 ^= bytes[i];
            h2 *= p2;
            ++i;
        }
    };
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 0x9e3779b97f4a7c15ULL;
    int dt = static_cast<int>(dtype);
    hash_bytes(h1, h2, &dt, sizeof(dt));
    size_t rank = shape.size();
    hash_bytes(h1, h2, &rank, sizeof(rank));
    if (!shape.empty()) {
        hash_bytes(h1, h2, shape.data(), shape.size() * sizeof(int64_t));
    }
    if (!data.empty()) {
        hash_bytes(h1, h2, data.data(), data.size());
    }
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << h1 << std::setw(16) << h2;
    return oss.str();
}

bool WeightTensor::exact_equals(const WeightTensor& other) const {
    return dtype == other.dtype && shape == other.shape && data == other.data;
}

namespace {

WeightStore copy_from_safetensors(const kiri::SafetensorsFile& sf) {
    WeightStore store;
    for (const auto& [name, tv] : sf.tensors()) {
        WeightTensor wt;
        wt.dtype = tv.dtype;
        wt.shape.assign(tv.shape.begin(), tv.shape.end());
        wt.data.resize(tv.nbytes);
        if (tv.nbytes > 0 && tv.ptr != nullptr) {
            std::memcpy(wt.data.data(), tv.ptr, tv.nbytes);
        }
        store.tensors.emplace(name, std::move(wt));
    }
    return store;
}

} // namespace

std::expected<WeightStore, std::string> WeightStore::load_safetensors_file(
    const std::filesystem::path& path
) {
    kiri::SafetensorsFile sf;
    kiri::Str err;
    if (!sf.open_file(path.string().c_str(), err)) {
        return std::unexpected(err);
    }
    return copy_from_safetensors(sf);
}

std::expected<WeightStore, std::string> WeightStore::load_safetensors_memory(
    std::span<const uint8_t> buf
) {
    kiri::SafetensorsFile sf;
    kiri::Str err;
    if (!sf.open_memory(buf.data(), buf.size(), false, err)) {
        return std::unexpected(err);
    }
    return copy_from_safetensors(sf);
}

std::expected<std::vector<uint8_t>, std::string> WeightStore::serialize_safetensors() const {
    kiri::json::Value header = make_json_object();
    size_t offset = 0;
    for (const auto& [name, wt] : tensors) {
        size_t n = wt.data.size();
        kiri::json::Value entry = make_json_object();
        json_set(entry, "dtype", make_json_string(std::string(dtype_to_safetensors_name(wt.dtype))));
        json_set(entry, "shape", make_json_int_array(wt.shape));
        int64_t offsets[2] = {static_cast<int64_t>(offset), static_cast<int64_t>(offset + n)};
        json_set(entry, "data_offsets", make_json_int_array(offsets));
        json_set(header, name, std::move(entry));
        offset += n;
    }

    std::string header_json = json_stringify(header, false);
    // Safetensors allows padding header with spaces to 8-byte alignment for zero-copy mmap.
    size_t pad = (8u - (header_json.size() % 8u)) % 8u;
    header_json.append(pad, ' ');

    const uint64_t header_len = static_cast<uint64_t>(header_json.size());
    std::vector<uint8_t> out(8u + header_json.size() + offset);
    for (int i = 0; i < 8; ++i) {
        out[static_cast<size_t>(i)] = static_cast<uint8_t>((header_len >> (i * 8)) & 0xFFu);
    }
    if (!header_json.empty()) {
        std::memcpy(out.data() + 8u, header_json.data(), header_json.size());
    }
    size_t cur = 8u + header_json.size();
    for (const auto& [name, wt] : tensors) {
        if (!wt.data.empty()) {
            std::memcpy(out.data() + cur, wt.data.data(), wt.data.size());
            cur += wt.data.size();
        }
    }
    return out;
}

std::expected<void, std::string> WeightStore::save_safetensors_file(
    const std::filesystem::path& path
) const {
    kiri::json::Value header = make_json_object();
    size_t offset = 0;
    for (const auto& [name, wt] : tensors) {
        size_t n = wt.data.size();
        kiri::json::Value entry = make_json_object();
        json_set(entry, "dtype", make_json_string(std::string(dtype_to_safetensors_name(wt.dtype))));
        json_set(entry, "shape", make_json_int_array(wt.shape));
        int64_t offsets[2] = {static_cast<int64_t>(offset), static_cast<int64_t>(offset + n)};
        json_set(entry, "data_offsets", make_json_int_array(offsets));
        json_set(header, name, std::move(entry));
        offset += n;
    }

    std::string header_json = json_stringify(header, false);
    size_t pad = (8u - (header_json.size() % 8u)) % 8u;
    header_json.append(pad, ' ');

    std::filesystem::create_directories(path.parent_path().empty() ? "." : path.parent_path());
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return std::unexpected("failed to open output safetensors: " + path.string());
    // Stream directly with a 1 MB buffer to avoid doubling peak RAM for large models.
    std::vector<char> io_buf(1u << 20);
    ofs.rdbuf()->pubsetbuf(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));

    uint64_t header_len = static_cast<uint64_t>(header_json.size());
    uint8_t len_bytes[8];
    for (int i = 0; i < 8; ++i) len_bytes[i] = static_cast<uint8_t>((header_len >> (i * 8)) & 0xFFu);
    ofs.write(reinterpret_cast<const char*>(len_bytes), 8);
    if (!header_json.empty()) {
        ofs.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));
    }
    for (const auto& [name, wt] : tensors) {
        if (!wt.data.empty()) {
            ofs.write(reinterpret_cast<const char*>(wt.data.data()), static_cast<std::streamsize>(wt.data.size()));
        }
    }
    ofs.flush();
    if (!ofs) return std::unexpected("failed to write output safetensors: " + path.string());
    return {};
}

std::string WeightStore::add_unique(std::string_view base_key, WeightTensor wt) {
    std::string key(base_key);
    if (!tensors.contains(key)) {
        tensors.emplace(key, std::move(wt));
        return key;
    }
    for (size_t i = 1;; ++i) {
        std::string cand = std::string(base_key) + "_" + std::to_string(i);
        if (!tensors.contains(cand)) {
            tensors.emplace(cand, std::move(wt));
            return cand;
        }
    }
}

const WeightTensor* WeightStore::find(std::string_view key) const {
    auto it = tensors.find(std::string(key));
    return (it == tensors.end()) ? nullptr : &it->second;
}

size_t WeightStore::gc_unreferenced(const std::unordered_set<std::string>& live_keys) {
    return std::erase_if(tensors, [&](const auto& kv) { return !live_keys.contains(kv.first); });
}

size_t WeightStore::total_bytes() const {
    size_t sum = 0;
    for (const auto& [_, wt] : tensors) sum += wt.data.size();
    return sum;
}

// =========================================================================
// TensorNode & IRFunction
// =========================================================================

int64_t TensorNode::numel() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
}

size_t TensorNode::recompute_bytes() {
    int64_t n = numel();
    if (n <= 0) {
        bytes = 0;
        return 0;
    }
    bytes = static_cast<size_t>(n) * dtype_nbytes(dtype);
    return bytes;
}

TensorNode* IRFunction::get_tensor(TensorId id) {
    if (id < 0 || static_cast<size_t>(id) >= tensors.size()) return nullptr;
    return &tensors[static_cast<size_t>(id)];
}

const TensorNode* IRFunction::get_tensor(TensorId id) const {
    if (id < 0 || static_cast<size_t>(id) >= tensors.size()) return nullptr;
    return &tensors[static_cast<size_t>(id)];
}

OpNode* IRFunction::get_op(OpId id) {
    if (id < 0 || static_cast<size_t>(id) >= ops.size()) return nullptr;
    return &ops[static_cast<size_t>(id)];
}

const OpNode* IRFunction::get_op(OpId id) const {
    if (id < 0 || static_cast<size_t>(id) >= ops.size()) return nullptr;
    return &ops[static_cast<size_t>(id)];
}

TensorId IRFunction::add_tensor(TensorNode td) {
    TensorId id = static_cast<TensorId>(tensors.size());
    td.id = id;
    td.alive = true;
    if (td.bytes == 0) td.recompute_bytes();
    tensors.push_back(std::move(td));
    return id;
}

OpId IRFunction::append_op(OpNode op) {
    OpId id = static_cast<OpId>(ops.size());
    op.id = id;
    op.alive = true;
    ops.push_back(std::move(op));
    op_order.push_back(id);
    return id;
}

OpId IRFunction::insert_op_before(OpId anchor, OpNode op) {
    OpId id = static_cast<OpId>(ops.size());
    op.id = id;
    op.alive = true;
    ops.push_back(std::move(op));
    auto it = std::find(op_order.begin(), op_order.end(), anchor);
    op_order.insert(it, id);
    return id;
}

OpId IRFunction::insert_op_after(OpId anchor, OpNode op) {
    OpId id = static_cast<OpId>(ops.size());
    op.id = id;
    op.alive = true;
    ops.push_back(std::move(op));
    auto it = std::find(op_order.begin(), op_order.end(), anchor);
    if (it != op_order.end()) ++it;
    op_order.insert(it, id);
    return id;
}

void IRFunction::erase_op(OpId id) {
    if (auto* op = get_op(id)) {
        op->alive = false;
    }
    std::erase(op_order, id);
}

void IRFunction::erase_tensor(TensorId id) {
    if (auto* tn = get_tensor(id)) {
        tn->alive = false;
    }
}

void IRFunction::replace_all_uses_with(TensorId old_tid, TensorId new_tid) {
    if (old_tid == new_tid) return;
    for (OpId oid : op_order) {
        OpNode* op = get_op(oid);
        if (!op || !op->alive) continue;
        for (TensorId& tid : op->inputs) {
            if (tid == old_tid) tid = new_tid;
        }
    }
    for (TensorId& tid : output_ids) {
        if (tid == old_tid) tid = new_tid;
    }
}

void IRFunction::set_op_order(std::vector<OpId> new_order) {
    op_order = std::move(new_order);
}

std::unordered_set<std::string> IRFunction::referenced_weights() const {
    std::unordered_set<std::string> out;
    for (OpId oid : op_order) {
        const OpNode* op = get_op(oid);
        if (!op || !op->alive) continue;
        for (const auto& [_, wkey] : op->weights) {
            out.insert(wkey);
        }
    }
    return out;
}

void IRFunction::compact_and_renumber() {
    std::unordered_set<TensorId> used_tids;
    for (TensorId tid : input_ids) used_tids.insert(tid);
    for (TensorId tid : output_ids) used_tids.insert(tid);
    for (OpId oid : op_order) {
        const OpNode* op = get_op(oid);
        if (!op || !op->alive) continue;
        for (TensorId tid : op->inputs) used_tids.insert(tid);
        for (TensorId tid : op->outputs) used_tids.insert(tid);
    }

    std::unordered_map<TensorId, TensorId> tmap;
    std::vector<TensorNode> new_tensors;
    new_tensors.reserve(used_tids.size());
    for (const auto& tn : tensors) {
        if (!tn.alive || !used_tids.contains(tn.id)) continue;
        TensorId nid = static_cast<TensorId>(new_tensors.size());
        tmap[tn.id] = nid;
        TensorNode copy = tn;
        copy.id = nid;
        new_tensors.push_back(std::move(copy));
    }

    std::vector<OpNode> new_ops;
    std::vector<OpId> new_order;
    new_ops.reserve(op_order.size());
    new_order.reserve(op_order.size());
    for (OpId oid : op_order) {
        const OpNode* op = get_op(oid);
        if (!op || !op->alive) continue;
        OpId noid = static_cast<OpId>(new_ops.size());
        OpNode copy = *op;
        copy.id = noid;
        for (TensorId& tid : copy.inputs) tid = tmap.at(tid);
        for (TensorId& tid : copy.outputs) tid = tmap.at(tid);
        new_ops.push_back(std::move(copy));
        new_order.push_back(noid);
    }

    for (TensorId& tid : input_ids) tid = tmap.at(tid);
    for (TensorId& tid : output_ids) tid = tmap.at(tid);

    tensors = std::move(new_tensors);
    ops = std::move(new_ops);
    op_order = std::move(new_order);
}

std::expected<kiri::GraphIR, std::string> IRFunction::to_runtime_graph_ir() const {
    kiri::GraphIR g;
    g.format = "kiri_graph_ir";
    g.version = 1;
    g.name = name;
    g.arena_bytes = arena_bytes;
    g.naive_bytes = naive_bytes;
    g.num_slots = num_slots;
    for (const auto& [k, v] : max_dims) g.max_dims[k] = v;

    for (const auto& tn : tensors) {
        if (!tn.alive) continue;
        kiri::TensorDesc td;
        td.id = tn.id;
        td.name = tn.name;
        td.dtype = tn.dtype;
        td.shape = tn.shape;
        td.max_shape = tn.shape;
        td.sym_shape = tn.sym_shape;
        td.arena_offset = tn.arena_offset;
        td.bytes = tn.bytes;
        g.id_to_index[td.id] = g.tensors.size();
        g.tensors.push_back(std::move(td));
    }

    g.input_ids = input_ids;
    g.output_ids = output_ids;

    g.ops.reserve(op_order.size());
    for (OpId oid : op_order) {
        const OpNode* op = get_op(oid);
        if (!op || !op->alive) continue;
        kiri::OpDesc od;
        od.op = op->op;
        od.inputs = op->inputs;
        od.outputs = op->outputs;
        for (const auto& [k, v] : op->weights) od.weights[k] = v;
        od.attrs = op->attrs;
        g.ops.push_back(std::move(od));
    }
    return g;
}

std::expected<void, std::string> IRFunction::plan_arena(bool force) {
    auto g = to_runtime_graph_ir();
    if (!g) return std::unexpected(g.error());
    kiri::Str err;
    if (!kiri::plan_static_arena(*g, force, &err)) {
        return std::unexpected(err);
    }
    for (const auto& td : g->tensors) {
        if (auto* tn = get_tensor(td.id)) {
            tn->arena_offset = td.arena_offset;
            tn->bytes = td.bytes;
        }
    }
    arena_bytes = g->arena_bytes;
    naive_bytes = g->naive_bytes;
    num_slots = g->num_slots;
    return {};
}

std::string IRFunction::dump_ir() const {
    std::ostringstream oss;
    oss << "func @" << name << "(";
    for (size_t i = 0; i < input_ids.size(); ++i) {
        if (i > 0) oss << ", ";
        const auto* tn = get_tensor(input_ids[i]);
        oss << "%" << input_ids[i] << ": " << dtype_to_ir_name(tn ? tn->dtype : KIRI_DTYPE_F32) << "[";
        if (tn) {
            for (size_t d = 0; d < tn->shape.size(); ++d) {
                if (d > 0) oss << ",";
                oss << tn->shape[d];
            }
        }
        oss << "]";
    }
    oss << ")  // arena=" << arena_bytes << " B, ops=" << op_order.size() << "\n";
    for (OpId oid : op_order) {
        const auto* op = get_op(oid);
        if (!op || !op->alive) continue;
        oss << "  ";
        for (size_t i = 0; i < op->outputs.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << "%" << op->outputs[i];
        }
        if (!op->outputs.empty()) oss << " = ";
        oss << op->op << "(";
        for (size_t i = 0; i < op->inputs.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << "%" << op->inputs[i];
        }
        oss << ")";
        if (!op->weights.empty() || (op->attrs.is_object() && !op->attrs.obj_val.empty())) {
            oss << " {";
            bool first = true;
            for (const auto& [k, v] : op->weights) {
                if (!first) oss << ", ";
                first = false;
                oss << k << "=@" << v;
            }
            if (op->attrs.is_object()) {
                for (const auto& [k, v] : op->attrs.obj_val) {
                    if (!first) oss << ", ";
                    first = false;
                    oss << k << "=" << json_stringify(v, false);
                }
            }
            oss << "}";
        }
        if (!op->outputs.empty()) {
            if (const auto* tn = get_tensor(op->outputs[0])) {
                oss << " : " << dtype_to_ir_name(tn->dtype) << "[";
                for (size_t d = 0; d < tn->shape.size(); ++d) {
                    if (d > 0) oss << ",";
                    oss << tn->shape[d];
                }
                oss << "]";
            }
        }
        oss << "\n";
    }
    oss << "  return ";
    for (size_t i = 0; i < output_ids.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << "%" << output_ids[i];
    }
    oss << "\n";
    return oss.str();
}

std::expected<IRFunction, std::string> IRFunction::from_json_value(
    const kiri::json::Value& obj,
    std::string_view fallback_name
) {
    if (!obj.is_object()) return std::unexpected("function IR must be a JSON object");
    IRFunction fn;
    fn.name = obj.get_string("name", fallback_name);
    int64_t ab = obj.get_int("arena_bytes", 0);
    int64_t nb = obj.get_int("naive_bytes", 0);
    fn.arena_bytes = ab > 0 ? static_cast<size_t>(ab) : 0;
    fn.naive_bytes = nb > 0 ? static_cast<size_t>(nb) : 0;
    int64_t ns = obj.get_int("num_slots", 0);
    fn.num_slots = ns > 0 ? static_cast<uint32_t>(ns) : 0;

    if (const auto* md = obj.find("max_dims"); md && md->is_object()) {
        for (const auto& [k, v] : md->obj_val) {
            if (v.is_number() && v.as_int() > 0) fn.max_dims[k] = v.as_int();
        }
    }

    // Preserve unknown metadata fields losslessly
    fn.extra_fields = make_json_object();
    static const std::unordered_set<std::string_view> known_keys = {
        "format", "version", "name", "arena_bytes", "naive_bytes", "num_slots",
        "max_dims", "tensors", "inputs", "outputs", "ops"
    };
    for (const auto& [k, v] : obj.obj_val) {
        if (!known_keys.contains(k)) json_set(fn.extra_fields, k, v);
    }

    // Remap arbitrary JSON tensor IDs into contiguous 0..N-1 internal IDs
    std::unordered_map<int32_t, TensorId> ext_to_int;
    auto parse_tensor = [&](const kiri::json::Value& tv) -> std::expected<TensorId, std::string> {
        if (!tv.is_object()) return std::unexpected("tensor entry must be an object");
        const auto* id_v = tv.find("id");
        if (!id_v || !id_v->is_number()) return std::unexpected("tensor missing integer 'id'");
        int32_t ext_id = static_cast<int32_t>(id_v->as_int());
        if (auto it = ext_to_int.find(ext_id); it != ext_to_int.end()) return it->second;

        TensorNode tn;
        tn.name = tv.get_string("name", "t" + std::to_string(ext_id));
        KiriDType dt = KIRI_DTYPE_F32;
        if (!kiri::parse_dtype(tv.get_string("dtype", "f32"), dt)) {
            return std::unexpected("unsupported dtype on tensor '" + tn.name + "'");
        }
        tn.dtype = dt;
        if (const auto* sv = tv.find("sym_shape"); sv && sv->is_array()) {
            for (const auto& e : sv->arr_val) {
                tn.sym_shape.push_back(e.is_string() ? e.str_val : std::string{});
            }
        }
        kiri::Vec<int64_t> sh;
        if (tv.get_int_array("shape", sh)) {
            tn.shape.assign(sh.begin(), sh.end());
        } else if (!tn.sym_shape.empty()) {
            const auto* sv = tv.find("sym_shape");
            for (size_t i = 0; i < tn.sym_shape.size(); ++i) {
                if (tn.sym_shape[i].empty()) {
                    tn.shape.push_back(sv->arr_val[i].as_int());
                } else if (auto it = fn.max_dims.find(tn.sym_shape[i]); it != fn.max_dims.end()) {
                    tn.shape.push_back(it->second);
                } else {
                    return std::unexpected("unknown symbolic dim '" + tn.sym_shape[i] + "'");
                }
            }
        } else {
            return std::unexpected("tensor '" + tn.name + "' missing valid shape");
        }
        tn.arena_offset = tv.get_int("arena_offset", -1);
        int64_t bytes_v = tv.get_int("bytes", 0);
        tn.bytes = bytes_v > 0 ? static_cast<size_t>(bytes_v) : 0;
        if (tn.bytes == 0) tn.recompute_bytes();

        TensorId tid = fn.add_tensor(std::move(tn));
        ext_to_int[ext_id] = tid;
        return tid;
    };

    if (const auto* tv = obj.find("tensors"); tv && tv->is_array()) {
        for (const auto& item : tv->arr_val) {
            auto tid = parse_tensor(item);
            if (!tid) return std::unexpected(tid.error());
        }
    }

    auto resolve_id = [&](const kiri::json::Value& x) -> std::expected<TensorId, std::string> {
        if (x.is_number()) {
            int32_t ext_id = static_cast<int32_t>(x.as_int());
            auto it = ext_to_int.find(ext_id);
            if (it == ext_to_int.end()) {
                return std::unexpected("unknown tensor ID " + std::to_string(ext_id));
            }
            return it->second;
        }
        return parse_tensor(x);
    };

    if (const auto* iv = obj.find("inputs"); iv && iv->is_array()) {
        for (const auto& item : iv->arr_val) {
            auto tid = resolve_id(item);
            if (!tid) return std::unexpected(tid.error());
            fn.input_ids.push_back(*tid);
        }
    }
    if (const auto* ov = obj.find("outputs"); ov && ov->is_array()) {
        for (const auto& item : ov->arr_val) {
            auto tid = resolve_id(item);
            if (!tid) return std::unexpected(tid.error());
            fn.output_ids.push_back(*tid);
        }
    }

    const auto* ops_v = obj.find("ops");
    if (!ops_v || !ops_v->is_array()) {
        return std::unexpected("function '" + fn.name + "' missing 'ops' array");
    }
    for (size_t i = 0; i < ops_v->arr_val.size(); ++i) {
        const auto& ov = ops_v->arr_val[i];
        if (!ov.is_object()) return std::unexpected("op #" + std::to_string(i) + " must be an object");
        OpNode op;
        op.op = ov.get_string("op", "");
        if (op.op.empty()) return std::unexpected("op #" + std::to_string(i) + " missing 'op' name");
        if (const auto* ins = ov.find("inputs"); ins && ins->is_array()) {
            for (const auto& x : ins->arr_val) {
                auto tid = resolve_id(x);
                if (!tid) return std::unexpected(tid.error());
                op.inputs.push_back(*tid);
            }
        }
        if (const auto* outs = ov.find("outputs"); outs && outs->is_array()) {
            for (const auto& x : outs->arr_val) {
                auto tid = resolve_id(x);
                if (!tid) return std::unexpected(tid.error());
                op.outputs.push_back(*tid);
            }
        }
        if (const auto* ws = ov.find("weights"); ws && ws->is_object()) {
            for (const auto& [k, v] : ws->obj_val) {
                if (v.is_string() && !v.str_val.empty()) op.weights[k] = v.str_val;
            }
        }
        if (const auto* as = ov.find("attrs"); as && as->is_object()) {
            op.attrs = *as;
        } else {
            op.attrs = make_json_object();
        }
        fn.append_op(std::move(op));
    }

    return fn;
}

kiri::json::Value IRFunction::to_json_value() const {
    kiri::json::Value obj = make_json_object();
    json_set(obj, "format", make_json_string("kiri_graph_ir"));
    json_set(obj, "version", make_json_int(1));
    json_set(obj, "name", make_json_string(name));
    json_set(obj, "arena_bytes", make_json_int(static_cast<int64_t>(arena_bytes)));
    json_set(obj, "naive_bytes", make_json_int(static_cast<int64_t>(naive_bytes)));
    json_set(obj, "num_slots", make_json_int(static_cast<int64_t>(num_slots)));

    if (!max_dims.empty()) {
        kiri::json::Value md = make_json_object();
        for (const auto& [k, v] : max_dims) json_set(md, k, make_json_int(v));
        json_set(obj, "max_dims", std::move(md));
    }

    kiri::json::Value ts;
    ts.type = kiri::json::Value::Type::Array;
    for (const auto& tn : tensors) {
        if (!tn.alive) continue;
        kiri::json::Value t = make_json_object();
        json_set(t, "id", make_json_int(tn.id));
        json_set(t, "name", make_json_string(tn.name));
        json_set(t, "dtype", make_json_string(std::string(dtype_to_ir_name(tn.dtype))));
        json_set(t, "shape", make_json_int_array(tn.shape));
        if (!tn.sym_shape.empty()) {
            kiri::json::Value ss;
            ss.type = kiri::json::Value::Type::Array;
            for (size_t d = 0; d < tn.sym_shape.size(); ++d) {
                if (!tn.sym_shape[d].empty()) {
                    ss.arr_val.push_back(make_json_string(tn.sym_shape[d]));
                } else {
                    ss.arr_val.push_back(make_json_int(d < tn.shape.size() ? tn.shape[d] : 0));
                }
            }
            json_set(t, "sym_shape", std::move(ss));
        }
        json_set(t, "arena_offset", make_json_int(tn.arena_offset));
        json_set(t, "bytes", make_json_int(static_cast<int64_t>(tn.bytes)));
        ts.arr_val.push_back(std::move(t));
    }
    json_set(obj, "tensors", std::move(ts));

    kiri::json::Value ins;
    ins.type = kiri::json::Value::Type::Array;
    for (TensorId id : input_ids) ins.arr_val.push_back(make_json_int(id));
    json_set(obj, "inputs", std::move(ins));

    kiri::json::Value outs;
    outs.type = kiri::json::Value::Type::Array;
    for (TensorId id : output_ids) outs.arr_val.push_back(make_json_int(id));
    json_set(obj, "outputs", std::move(outs));

    kiri::json::Value ops_arr;
    ops_arr.type = kiri::json::Value::Type::Array;
    for (OpId oid : op_order) {
        const auto* op = get_op(oid);
        if (!op || !op->alive) continue;
        kiri::json::Value o = make_json_object();
        json_set(o, "op", make_json_string(op->op));
        kiri::json::Value o_in;
        o_in.type = kiri::json::Value::Type::Array;
        for (TensorId id : op->inputs) o_in.arr_val.push_back(make_json_int(id));
        json_set(o, "inputs", std::move(o_in));
        kiri::json::Value o_out;
        o_out.type = kiri::json::Value::Type::Array;
        for (TensorId id : op->outputs) o_out.arr_val.push_back(make_json_int(id));
        json_set(o, "outputs", std::move(o_out));
        kiri::json::Value ws = make_json_object();
        for (const auto& [k, v] : op->weights) json_set(ws, k, make_json_string(v));
        json_set(o, "weights", std::move(ws));
        json_set(o, "attrs", op->attrs.is_object() ? op->attrs : make_json_object());
        ops_arr.arr_val.push_back(std::move(o));
    }
    json_set(obj, "ops", std::move(ops_arr));

    if (extra_fields.is_object()) {
        for (const auto& [k, v] : extra_fields.obj_val) {
            if (!obj.find(k)) json_set(obj, k, v);
        }
    }
    return obj;
}

// =========================================================================
// IRModule (v1 single-function & v2 multi-function bundle)
// =========================================================================

IRFunction* IRModule::find_function(std::string_view fn_name) {
    for (auto& fn : functions) {
        if (fn.name == fn_name) return &fn;
    }
    return nullptr;
}

const IRFunction* IRModule::find_function(std::string_view fn_name) const {
    for (const auto& fn : functions) {
        if (fn.name == fn_name) return &fn;
    }
    return nullptr;
}

std::unordered_set<std::string> IRModule::referenced_weights() const {
    std::unordered_set<std::string> out;
    for (const auto& fn : functions) {
        auto s = fn.referenced_weights();
        out.insert(s.begin(), s.end());
    }
    return out;
}

std::expected<IRModule, std::string> IRModule::from_json(std::string_view json_src) {
    kiri::json::Value root;
    kiri::Str err;
    if (!kiri::json::parse(json_src, root, err)) {
        return std::unexpected("JSON parse error: " + err);
    }
    if (!root.is_object()) {
        return std::unexpected("kiri_graph.json root must be an object");
    }

    IRModule mod;
    mod.format = root.get_string("format", "kiri_graph_ir");
    mod.version = static_cast<int>(root.get_int("version", 1));
    mod.name = root.get_string("name", "kiri_model");
    if (const auto* p = root.find("pipeline")) mod.pipeline = *p;
    if (const auto* m = root.find("metadata")) mod.metadata = *m;

    if (const auto* fns = root.find("functions"); mod.version == 2 || (fns && fns->is_object())) {
        if (!fns || !fns->is_object() || fns->obj_val.empty()) {
            return std::unexpected("Graph IR v2 bundle must contain a non-empty 'functions' object");
        }
        mod.version = 2;
        mod.default_function = root.get_string("default_function", fns->obj_val.front().first);
        for (const auto& [fname, fval] : fns->obj_val) {
            auto fn = IRFunction::from_json_value(fval, fname);
            if (!fn) return std::unexpected("function '" + fname + "': " + fn.error());
            fn->name = fname;
            mod.functions.push_back(std::move(*fn));
        }
    } else {
        auto fn = IRFunction::from_json_value(root, mod.name);
        if (!fn) return std::unexpected(fn.error());
        mod.default_function = fn->name;
        mod.functions.push_back(std::move(*fn));
    }
    return mod;
}

std::string IRModule::to_json(bool pretty) const {
    if (version == 2) {
        kiri::json::Value root = make_json_object();
        json_set(root, "format", make_json_string(format));
        json_set(root, "version", make_json_int(2));
        json_set(root, "name", make_json_string(name));
        json_set(root, "default_function", make_json_string(
            default_function.empty() && !functions.empty() ? functions.front().name : default_function
        ));
        kiri::json::Value fns = make_json_object();
        for (const auto& fn : functions) {
            json_set(fns, fn.name, fn.to_json_value());
        }
        json_set(root, "functions", std::move(fns));
        if (!pipeline.is_null()) json_set(root, "pipeline", pipeline);
        if (!metadata.is_null()) json_set(root, "metadata", metadata);
        return json_stringify(root, pretty);
    }

    if (functions.empty()) {
        kiri::json::Value root = make_json_object();
        json_set(root, "format", make_json_string(format));
        json_set(root, "version", make_json_int(1));
        json_set(root, "name", make_json_string(name));
        return json_stringify(root, pretty);
    }
    kiri::json::Value doc = functions.front().to_json_value();
    if (!metadata.is_null()) json_set(doc, "metadata", metadata);
    return json_stringify(doc, pretty);
}

std::expected<IRModule, std::string> IRModule::load_from_files(
    const std::filesystem::path& graph_json_path,
    const std::optional<std::filesystem::path>& weights_path
) {
    std::ifstream ifs(graph_json_path, std::ios::binary);
    if (!ifs) return std::unexpected("failed to open graph JSON: " + graph_json_path.string());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    auto mod = from_json(oss.str());
    if (!mod) return std::unexpected(mod.error());

    std::optional<std::filesystem::path> wp = weights_path;
    if (!wp) {
        auto candidate = graph_json_path.parent_path() / "model.safetensors";
        if (std::filesystem::is_regular_file(candidate)) wp = candidate;
    }
    if (wp) {
        auto ws = WeightStore::load_safetensors_file(*wp);
        if (!ws) return std::unexpected(ws.error());
        mod->weights = std::move(*ws);
    }
    return mod;
}

std::expected<void, std::string> IRModule::save_to_files(
    const std::filesystem::path& out_dir,
    bool pretty_json
) const {
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) return std::unexpected("failed to create output directory: " + out_dir.string());

    auto graph_path = out_dir / "kiri_graph.json";
    std::ofstream ofs(graph_path, std::ios::binary | std::ios::trunc);
    if (!ofs) return std::unexpected("failed to open output graph JSON: " + graph_path.string());
    std::string text = to_json(pretty_json);
    text.push_back('\n');
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!ofs) return std::unexpected("failed to write output graph JSON: " + graph_path.string());

    if (weights) {
        auto res = weights->save_safetensors_file(out_dir / "model.safetensors");
        if (!res) return std::unexpected(res.error());
    }
    return {};
}

} // namespace kiri::compiler
