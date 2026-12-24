#include "model/loading.h"

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <unistd.h>

#include "support/half.h"

namespace tfi::detail {

static void check_metadata(const SafeTensors& header) {
    if (header.metadata.contains("config") && header.metadata.contains("tfi_program"))
        throw std::invalid_argument("checkpoint has both a decoder config and a compiled program");
}

CheckpointSchema inspect_checkpoint(const std::string& path) {
    CheckpointSchema schema;
    const auto header = load_safetensors(path, {}, [&](const std::string& key, const RawTensor& raw) {
        if (!schema.weights.emplace(key, raw.shape).second) throw std::runtime_error("duplicate weight " + key);
        return true;
    });
    check_metadata(header);
    schema.integer_weights = !header.int_tensors.empty();
    if (header.metadata.contains("config")) schema.config = header.metadata.at("config");
    if (header.metadata.contains("tfi_program")) schema.program = header.metadata.at("tfi_program");
    return schema;
}

// One weight in `format`: with fp16, 2-D weights whose values fit become half precision.
Weight make_weight(Tensor t, WeightFormat format) {
    if (format == WeightFormat::fp16 && t.dim() == 2 && Weight::fits_fp16(t)) return Weight::fp16(t);
    return Weight(std::move(t));
}

namespace {
// A float tensor's values (F32, F16 or BF16) as float32, a block at a time:
// fn(first index, values, count).
void for_each_block(const RawTensor& t, const std::function<void(int64_t, const float*, int64_t)>& fn) {
    constexpr int64_t kBlock = int64_t(1) << 20;  // values per block: 4 MB as float32
    const int64_t n = shape_numel(t.shape);
    const bool f32 = t.dtype == "F32";
    std::vector<float> values(static_cast<size_t>(std::min(kBlock, n)));
    std::vector<uint16_t> bits(f32 ? 0 : values.size());
    for (int64_t i = 0; i < n; i += kBlock) {
        const int64_t m = std::min(kBlock, n - i);
        if (f32) {
            t.read(static_cast<uint64_t>(i) * 4, static_cast<uint64_t>(m) * 4, values.data());
        } else {
            t.read(static_cast<uint64_t>(i) * 2, static_cast<uint64_t>(m) * 2, bits.data());
            if (t.dtype == "F16") detail::halves_to_floats(bits.data(), values.data(), m);
            else
                for (int64_t j = 0; j < m; ++j)  // BF16: the top half of a float32
                    values[j] = std::bit_cast<float>(uint32_t(bits[j]) << 16);
        }
        fn(i, values.data(), m);
    }
}
}  // namespace

SafeTensors load_weights(const std::string& path, WeightFormat format, std::map<std::string, Weight>& weights) {
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    // Each 2-D tensor goes from the file straight into its weight's storage: read as it is when the file
    // holds the type kept in memory, otherwise converted a block at a time as it is read. A tensor of
    // that type starting on a page boundary of the memory-mapped file (as indranet_hf writes them) is
    // not even copied: the weight uses the mapping in place, and so does the GPU.
    const RawSink straight = [&](const std::string& name, const RawTensor& t) {
        if (weights.contains(name)) throw std::runtime_error("duplicate weight " + name);
        if (t.shape.size() != 2) return false;
        const int64_t n = shape_numel(t.shape);
        const bool to_fp16 = format == WeightFormat::fp16;
        auto read_all = [&](void* dst) { t.read(0, t.bytes, dst); };
        if (t.dtype == (to_fp16 ? "F16" : "F32") && t.mapped && t.bytes > 0 &&
            reinterpret_cast<uintptr_t>(t.mapped) % page == 0 &&
            (!to_fp16 || detail::all_finite_halves(static_cast<const uint16_t*>(t.mapped), n))) {
            const size_t capacity =
                (static_cast<size_t>(t.bytes) + page - 1) / page * page;  // within the mapping's last page
            weights.emplace(name, Weight::borrowed(t.shape, to_fp16, t.mapped, capacity, t.mapping));
            return true;
        }
        if (t.dtype == (to_fp16 ? "F16" : "F32")) {
            Weight w = Weight::filled(t.shape, to_fp16, read_all);
            if (!to_fp16 || detail::all_finite_halves(w.f16(), n)) {
                weights.emplace(name, std::move(w));
                return true;
            }  // an fp16 infinity or NaN: kept as float32, below
        } else if (to_fp16) {  // F32 or BF16 -> fp16, unless a value doesn't fit (then float32, below)
            int64_t bad = 0;
            Weight w = Weight::filled(t.shape, true, [&](void* dst) {
                for_each_block(t, [&](int64_t first, const float* v, int64_t count) {
                    bad += detail::floats_to_halves(v, static_cast<uint16_t*>(dst) + first, count);
                });
            });
            if (bad == 0) {
                weights.emplace(name, std::move(w));
                return true;
            }
        }
        weights.emplace(name, Weight::filled(t.shape, false, [&](void* dst) {  // -> float32
                            if (t.dtype == "F32") return read_all(dst);
                            for_each_block(t, [&](int64_t first, const float* v, int64_t count) {
                                std::copy_n(v, count, static_cast<float*>(dst) + first);
                            });
                        }));
        return true;
    };
    auto header = load_safetensors(
        path, [&](const std::string& name, Tensor&& t) { weights.emplace(name, make_weight(std::move(t), format)); },
        straight);
    check_metadata(header);
    return header;
}

}  // namespace tfi::detail
