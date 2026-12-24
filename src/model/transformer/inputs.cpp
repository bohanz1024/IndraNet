// Cross-block dataflow for matched MDL regions. Unlike the mutable prefix
// cache these values live only for one forward pass (all joined segments).
#include "model/transformer/execution.h"

#include <algorithm>
#include <cmath>
#include <numbers>

#include "model/transformer/binding.h"

namespace tfi::detail {

void DecoderInputs::prepare(const TransformerModel& m, const RowBatch& rows, const Tensor& x,
                            std::span<const Segment> segments) {
    const auto& cfg = m.cfg();
    if (x.shape != Shape{rows.rows(), cfg.d_model}) throw std::invalid_argument("invalid decoder input shape");
    shared.resize(cfg.n_layers);
    int64_t n = 0;
    for (const auto& s : segments)
        if (s.tokens) n += s.len;
    if (n < rows.rows() && !baseline)
        throw std::invalid_argument("per-layer inputs require tokens or a complete activation baseline");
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

// A later segment may have joined after its KV producer. Append just
// those rows, preserving earlier interventions in the active portion.
void DecoderInputs::extend(const TransformerModel& m, const RowBatch& rows, int64_t source) {
    auto& [k, v] = shared.at(source);
    const int64_t active = k.empty() ? 0 : k.shape[1], total = rows.rows();
    if (active == total) return;
    if (!baseline) throw std::logic_error("missing shared KV producer");
    const auto& b = block_program(m, source);
    const auto H = b.kv_heads, D = b.width;
    auto append = [&](Tensor& dst, const Tensor& src) {
        if (src.dim() != 3 || src.shape[0] != H || src.shape[2] != D)
            throw std::invalid_argument("invalid baseline K/V shape");
        Tensor next({H, total, D});
        for (int64_t h = 0; h < H && active; ++h)
            std::copy_n(dst.ptr() + h * active * D, active * D, next.ptr() + h * total * D);
        for (size_t s = 0; s < rows.start.size(); ++s) {
            if (rows.offset[s] < active) continue;
            if (rows.start[s] > src.shape[1] - rows.len[s])
                throw std::invalid_argument("baseline K/V does not cover the resumed positions");
            for (int64_t h = 0; h < H; ++h)
                std::copy_n(src.ptr() + (h * src.shape[1] + rows.start[s]) * D, rows.len[s] * D,
                            next.ptr() + (h * total + rows.offset[s]) * D);
        }
        dst = std::move(next);
    };
    append(k, baseline->at(b.hooks[names::kHookK]));
    append(v, baseline->at(b.hooks[names::kHookV]));
}

void DecoderInputs::gather(const TransformerModel& m, const RowBatch& rows, int64_t layer, int64_t count,
                           float* into) const {
    const auto& b = block_program(m, layer);
    const int64_t width = Executable::get(m).side;
    const int64_t tokens = side.empty() ? 0 : side.shape[0];
    const bool keep = count != rows.rows();
    if (keep && count != std::ssize(rows.start)) throw std::logic_error("unexpected per-layer input selection");
    const Tensor* saved = rows.rows() > tokens ? &baseline->at(b.side_input) : nullptr;
    int64_t r = 0;
    for (size_t s = 0; s < rows.start.size(); ++s) {
        // Last-row pruning selects one predictor per segment after attention.
        const auto offset = keep ? rows.len[s] - 1 : 0;
        if (rows.offset[s] >= tokens &&
            (!saved || saved->dim() != 2 || saved->shape[1] != width || rows.start[s] > saved->shape[0] - rows.len[s]))
            throw std::invalid_argument("invalid per-layer input baseline");
        for (int64_t i = offset; i < rows.len[s]; ++i) {
            const int64_t id = rows.offset[s] + i;
            const float* src = id < tokens ? side.ptr() + id * side.shape[1] + layer * width
                                           : saved->ptr() + (rows.start[s] + i) * width;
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
