// src/format/safetensors_meta.cpp — HF safetensors header index (pure in-memory; no file/OS access).
//
// Ordering contract: the 8-byte length prefix is validated against the cap AND the real file size
// BEFORE any allocation, so a corrupt/huge N can never trigger a large allocation.

#include "armature/format.hpp"

#include <simdjson.h>

#include <algorithm>
#include <limits>
#include <new>
#include <string>
#include <unordered_set>

namespace armature::format {

namespace {

Status st_error(const std::string& what) {
    return Status::Err(ErrorCode::FormatError, "safetensors: " + what);
}

} // namespace

const SafetensorsTensorInfo* SafetensorsInfo::find(std::string_view name) const noexcept {
    for (const auto& t : tensors) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

Status parse_safetensors_prefix(std::span<const uint8_t> bytes, uint64_t file_bytes, uint64_t* header_len) {
    if (header_len == nullptr) return Status::Err(ErrorCode::InvalidArgument, "safetensors: null header_len");
    if (file_bytes < sizeof(SafetensorsPrefix)) return st_error("file shorter than the 8-byte header length prefix");
    if (bytes.size() < sizeof(SafetensorsPrefix)) {
        return Status::Err(ErrorCode::InvalidArgument, "safetensors: buffer shorter than the 8-byte prefix");
    }
    const uint64_t n = read_le64(bytes.data());
    if (n == 0 || n > kSafetensorsMaxHeaderBytes) {
        return st_error("header length " + std::to_string(n) + " out of bounds");
    }
    if (n > file_bytes - sizeof(SafetensorsPrefix)) {
        return st_error("header length " + std::to_string(n) + " exceeds file size");
    }
    *header_len = n;
    return Status::Ok();
}

Status parse_safetensors(std::span<const uint8_t> bytes, uint64_t file_bytes, SafetensorsInfo* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "safetensors: null out");
    uint64_t n = 0;
    Status   st = parse_safetensors_prefix(bytes, file_bytes, &n);
    if (!st.ok()) return st;
    // n <= 100 MiB here, so these cannot overflow.
    if (bytes.size() - sizeof(SafetensorsPrefix) < n) {
        return Status::Err(ErrorCode::InvalidArgument, "safetensors: buffer does not hold the full header");
    }

    const uint64_t data_offset = sizeof(SafetensorsPrefix) + n;
    const uint64_t data_bytes  = file_bytes - data_offset;

    SafetensorsInfo info;
    info.file_bytes   = file_bytes;
    info.header_bytes = n;
    info.data_offset  = data_offset;

    try {
        const simdjson::padded_string json(reinterpret_cast<const char*>(bytes.data()) + sizeof(SafetensorsPrefix),
                                           static_cast<size_t>(n));
        simdjson::dom::parser  parser;
        simdjson::dom::element root;
        if (parser.parse(json).get(root) != simdjson::SUCCESS) return st_error("malformed JSON header");
        simdjson::dom::object obj;
        if (root.get_object().get(obj) != simdjson::SUCCESS) return st_error("header root is not an object");

        std::unordered_set<std::string> seen;
        bool                            saw_metadata = false;

        for (auto field : obj) {
            const std::string key(field.key);

            if (key == "__metadata__") {
                if (saw_metadata) return st_error("duplicate __metadata__");
                saw_metadata = true;
                simdjson::dom::object md;
                if (field.value.get_object().get(md) != simdjson::SUCCESS) {
                    return st_error("__metadata__ is not an object");
                }
                for (auto mf : md) {
                    std::string_view mv;
                    if (mf.value.get_string().get(mv) != simdjson::SUCCESS) {
                        return st_error("__metadata__ value for '" + std::string(mf.key) + "' is not a string");
                    }
                    info.metadata.emplace_back(std::string(mf.key), std::string(mv));
                }
                continue;
            }

            if (!seen.insert(key).second) return st_error("duplicate tensor name '" + key + "'");

            simdjson::dom::object t;
            if (field.value.get_object().get(t) != simdjson::SUCCESS) {
                return st_error("tensor '" + key + "' is not an object");
            }
            SafetensorsTensorInfo ti;
            ti.name = key;

            simdjson::dom::element el;
            std::string_view       dtype_sv;
            if (t["dtype"].get(el) != simdjson::SUCCESS || el.get_string().get(dtype_sv) != simdjson::SUCCESS) {
                return st_error("tensor '" + key + "' has a missing or non-string dtype");
            }
            ti.dtype = parse_safetensors_dtype(dtype_sv);
            if (ti.dtype == SafetensorsDType::Unknown) {
                return st_error("tensor '" + key + "' has unknown dtype '" + std::string(dtype_sv) + "'");
            }

            simdjson::dom::array shape;
            if (t["shape"].get(el) != simdjson::SUCCESS || el.get_array().get(shape) != simdjson::SUCCESS) {
                return st_error("tensor '" + key + "' has a missing or non-array shape");
            }
            for (auto d : shape) {
                uint64_t dim = 0;
                if (d.get_uint64().get(dim) != simdjson::SUCCESS) {
                    return st_error("tensor '" + key + "' has a non-unsigned-integer shape entry");
                }
                ti.shape.push_back(dim);
            }

            simdjson::dom::array offs;
            if (t["data_offsets"].get(el) != simdjson::SUCCESS || el.get_array().get(offs) != simdjson::SUCCESS) {
                return st_error("tensor '" + key + "' has missing or non-array data_offsets");
            }
            uint64_t ov[2] = {0, 0};
            size_t   oc    = 0;
            for (auto o : offs) {
                uint64_t v = 0;
                if (o.get_uint64().get(v) != simdjson::SUCCESS) {
                    return st_error("tensor '" + key + "' has a non-unsigned-integer data_offsets entry");
                }
                if (oc < 2) ov[oc] = v;
                ++oc;
            }
            if (oc != 2) return st_error("tensor '" + key + "' data_offsets must have exactly 2 entries");
            ti.data_begin = ov[0];
            ti.data_end   = ov[1];

            if (ti.data_end < ti.data_begin) return st_error("tensor '" + key + "' has data_offsets end < begin");
            if (ti.data_end > data_bytes) return st_error("tensor '" + key + "' data_offsets exceed the data section");

            uint64_t numel    = 1;
            bool     overflow = false;
            for (uint64_t dim : ti.shape) {
                if (dim != 0 && numel > std::numeric_limits<uint64_t>::max() / dim) {
                    overflow = true;
                    break;
                }
                numel *= dim;
            }
            const uint64_t esz = safetensors_dtype_size(ti.dtype);
            if (overflow || numel > std::numeric_limits<uint64_t>::max() / esz ||
                numel * esz != ti.data_end - ti.data_begin) {
                return st_error("tensor '" + key + "' data_offsets size != numel * dtype_size");
            }

            ti.file_offset = data_offset + ti.data_begin;
            info.tensors.push_back(std::move(ti));
        }
    } catch (const std::bad_alloc&) {
        return Status::Err(ErrorCode::OutOfMemory, "safetensors: out of memory parsing header");
    }

    std::sort(info.tensors.begin(), info.tensors.end(),
              [](const SafetensorsTensorInfo& a, const SafetensorsTensorInfo& b) {
                  if (a.data_begin != b.data_begin) return a.data_begin < b.data_begin;
                  if (a.data_end != b.data_end) return a.data_end < b.data_end;
                  return a.name < b.name;
              });
    uint64_t prev_end = 0;
    for (const auto& t : info.tensors) {
        if (t.data_begin < prev_end) return st_error("tensor '" + t.name + "' overlaps a previous tensor");
        prev_end = std::max(prev_end, t.data_end);
    }

    *out = std::move(info);
    return Status::Ok();
}

} // namespace armature::format
