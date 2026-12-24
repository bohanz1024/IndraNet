// Cross-block dataflow for matched MDL regions. Unlike the mutable prefix
// cache these values live only for one forward pass (all joined segments).
#include "model/transformer/execution.h"

#include <algorithm>
#include <cmath>
#include <numbers>

#include "model/transformer/binding.h"
#include "model/transformer/kv.h"

namespace tfi::detail {

void DecoderInputs::prepare(const TransformerModel& m, const RowBatch& rows, const Tensor& x,
                            std::span<const Segment> segments) {
    const auto& cfg = m.cfg();
    inputs = segments;
    if (x.shape != Shape{rows.rows(), cfg.d_model}) throw std::invalid_argument("invalid decoder input shape");
    if (Executable::get(m).shared_kv) {
        // Validate restarts before any block hook runs or a device replay
        // invalidates the cache. A residual can recompute its own producers.
        const auto stop = rows.stop < 0 ? cfg.n_layers : rows.stop;
        for (const auto& s : segments)
            if (s.layer > 0 && !s.baseline)
                for (int64_t l = s.layer; l < stop; ++l)
                    if (m.kv_source(l) < s.layer)
                        throw std::invalid_argument("missing baseline for skipped shared K/V producer");
        shared.resize(cfg.n_layers);
    }
    if (!m.has_per_layer_inputs()) return;
    int64_t n = 0;
    for (const auto& s : segments) {
        if (s.tokens) n += s.len;
        else if (!s.baseline)
            throw std::invalid_argument("per-layer inputs require tokens or a complete activation baseline");
    }
    if (!n) return;

    // The projected branch depends on hook_embed after interventions. The
    // second table is indexed directly, without materializing the full weight.
    const int64_t width = Executable::get(m).side, total = width * cfg.n_layers;
    Tensor subset;
    if (n != rows.rows()) subset = tfi::rows(x, 0, n);
    side = project(m, subset.empty() ? x : subset, "per_layer_model_projection.weight", "", &rows);
    const auto factor = static_cast<float>(1 / std::sqrt(double(cfg.d_model)));
    for (float& v : side.data) v *= factor;
    side.shape = {n, cfg.n_layers, width};
    side = m.norm("per_layer_projection_norm", cfg, side);
    side.shape = {n, total};
    const auto& table = m.weight("embed_tokens_per_layer.weight");
    const auto scale = static_cast<float>(std::sqrt(double(width)));
    std::vector<float> token(total);
    auto* dst = side.ptr();
    for (const auto& s : segments) {
        if (!s.tokens) break;
        for (auto id : *s.tokens) {
            table.read_rows(id, id + 1, token.data());
            for (int64_t i = 0; i < total; ++i)
                dst[i] = (dst[i] + token[i] * scale) * (std::numbers::sqrt2_v<float> / 2);
            dst += total;
        }
    }
}

// Restore only rows that joined after their producer. Baseline values
// are post-hook, heads first. Device scratch stores them rows first.
void DecoderInputs::restore(const TransformerModel& m, const RowBatch& rows, int64_t source, int64_t active,
                            int64_t total, float* keys, float* values, bool heads_first) const {
    if (active == total) return;
    const auto& b = block_program(m, source);
    const auto H = b.kv_heads, D = b.width;
    auto copy = [&](float* dst, const std::string& name) {
        for (size_t s = 0; s < rows.start.size() && rows.offset[s] < total; ++s) {
            if (rows.offset[s] < active) continue;
            const auto& input = inputs[s];
            if (!input.baseline) throw std::invalid_argument("missing baseline for skipped shared K/V producer");
            const Tensor& src = input.baseline->at(name);
            if (src.dim() != 3 || src.shape[0] != H || src.shape[2] != D)
                throw std::invalid_argument("invalid baseline K/V shape");
            const auto offset = rows.start[s] - input.baseline_start;
            if (offset < 0 || offset > src.shape[1] - rows.len[s])
                throw std::invalid_argument("baseline K/V does not cover the resumed positions");
            for (int64_t h = 0; h < H; ++h) {
                const float* from = src.ptr() + (h * src.shape[1] + offset) * D;
                if (heads_first) std::copy_n(from, rows.len[s] * D, dst + (h * total + rows.offset[s]) * D);
                else
                    for (int64_t r = 0; r < rows.len[s]; ++r)
                        std::copy_n(from + r * D, D, dst + ((rows.offset[s] + r) * H + h) * D);
            }
        }
        // Only the restored tail came from pre-rounding observations. The
        // producer may still be recording writes to the leading rows.
        if (rows.round_kv) {
            const auto groups = heads_first ? H : 1, stride = heads_first ? D : H * D;
            for (int64_t i = 0; i < groups; ++i)
                round_kv({dst + (i * total + active) * stride, static_cast<size_t>((total - active) * stride)});
        }
    };
    copy(keys, b.hooks[names::kHookK]);
    copy(values, b.hooks[names::kHookV]);
}

void DecoderInputs::extend(const TransformerModel& m, const RowBatch& rows, int64_t source) {
    auto& [k, v] = shared.at(source);
    const int64_t active = k.empty() ? 0 : k.shape[1], total = rows.rows();
    if (active == total) return;
    const auto& b = block_program(m, source);
    const auto H = b.kv_heads, D = b.width;
    for (Tensor* t : {&k, &v}) {
        Tensor next({H, total, D});
        for (int64_t h = 0; h < H && active; ++h)
            std::copy_n(t->ptr() + h * active * D, active * D, next.ptr() + h * total * D);
        *t = std::move(next);
    }
    restore(m, rows, source, active, total, k.ptr(), v.ptr(), true);
}

void DecoderInputs::gather(const TransformerModel& m, const RowBatch& rows, int64_t layer, int64_t count,
                           float* into) const {
    const auto& b = block_program(m, layer);
    const int64_t width = Executable::get(m).side;
    const int64_t tokens = side.empty() ? 0 : side.shape[0];
    const auto segments = rows.segments_at(layer);
    const int64_t active = rows.rows_at(layer);
    const bool keep = count != active;
    if (keep && count != static_cast<int64_t>(segments)) throw std::logic_error("unexpected per-layer input selection");
    int64_t r = 0;
    for (size_t s = 0; s < segments; ++s) {
        // Last-row pruning selects one predictor per segment after attention.
        const auto offset = keep ? rows.len[s] - 1 : 0;
        if (rows.offset[s] >= tokens) {
            const auto& saved = inputs[s].baseline->at(b.side_input);
            const auto start = rows.start[s] - inputs[s].baseline_start;
            if (saved.dim() != 2 || saved.shape[1] != width || start < 0 || start > saved.shape[0] - rows.len[s])
                throw std::invalid_argument("invalid per-layer input baseline");
            const auto n = rows.len[s] - offset;
            std::copy_n(saved.ptr() + (start + offset) * width, n * width, into + r * width);
            r += n;
            continue;
        }
        for (int64_t i = offset; i < rows.len[s]; ++i) {
            const int64_t id = rows.offset[s] + i;
            const float* src = side.ptr() + id * side.shape[1] + layer * width;
            std::copy_n(src, width, into + r++ * width);
        }
    }
}

void DecoderInputs::apply(const TransformerModel& m, const RowBatch& rows, int64_t layer, Tensor& x,
                          const Hooks* hooks) const {
    const auto& b = block_program(m, layer);
    Tensor input({x.shape[0], Executable::get(m).side});
    gather(m, rows, layer, x.shape[0], input.ptr());
    hook(hooks, b.side_input, input);
    const auto prefix = layer_prefix(layer);
    Tensor gate = project(m, x, prefix + "per_layer_input_gate.weight", "", &rows);
    activate_(gate, "gelu_tanh", &input);
    auto h = project(m, gate, prefix + "per_layer_projection.weight", "", &rows);
    h = m.norm(prefix + "post_per_layer_input_norm", b.config, h);
    hook(hooks, b.side_out, h);
    add_(x, h);
    if (b.output_scale != 1.f)
        for (float& value : x.data) value *= b.output_scale;
}

}  // namespace tfi::detail
