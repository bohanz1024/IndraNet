#include "model/program/program.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace tfi::detail {
namespace {

int64_t product(int64_t a, int64_t b) {
    if (a <= 0 || b <= 0 || a > std::numeric_limits<int64_t>::max() / b)
        throw std::invalid_argument("program: invalid tensor dimensions");
    return a * b;
}

int64_t mlp_width(const ModelConfig& c) {
    if (c.d_mlp && *c.d_mlp) return *c.d_mlp;
    if (c.plain_mlp()) return product(4, c.d_model);
    const int64_t base = product(8, c.d_model) / 3;
    return product((base - 1) / c.mlp_multiple_of + 1, c.mlp_multiple_of);
}

// Compare resolved numerical attributes independent of JSON field order, omitted
// defaults, training metadata and the spelling of layer overrides.
auto attributes(const ModelConfig& c) {
    const auto scale = static_cast<float>(c.attn_scale.value_or(1.0 / std::sqrt(double(c.head_dim()))));
    return std::tuple(c.vocab_size, c.d_model, c.n_layers, c.n_heads, c.kv_heads(), c.head_dim(),
                      c.has_mlp() ? mlp_width(c) : 0, c.max_seq_len, c.norm, c.norm_eps, c.norm_position, c.positional,
                      c.rope_theta, c.rope_fraction, c.rope_scaling, c.attention, c.plain_mlp(), c.mlp_activation(),
                      c.qk_norm, c.sliding_window, scale, c.attn_logit_softcap, c.parallel_residual, c.bias.parts,
                      c.tie_embeddings, c.embed_scale, c.final_logit_softcap);
}

// In verification mode compare each value as it is emitted. Never follow an
// unverified edge or materialize a second graph alongside the imported one.
DecoderProgram graph(const ModelConfig& cfg, bool separate_unembed, const DecoderLayout& layout,
                     const DecoderProgram* imported, const std::vector<BlockBody>& bodies = {}) {
    cfg.validate();
    DecoderProgram p;
    if ((imported || !layout.layers.empty()) && std::ssize(layout.layers) != cfg.n_layers)
        throw std::invalid_argument("TFI program: invalid layer count");
    if (layout.side < 0 || (layout.side && (cfg.embedding_positional() || !cfg.has_norm() || cfg.layernorm())))
        throw std::invalid_argument("TFI program: incompatible side inputs");
    if (!bodies.empty() && std::ssize(bodies) != cfg.n_layers)
        throw std::invalid_argument("TFI program: invalid block count");
    std::set<std::string> ports;
    p.layout.side = layout.side;
    const auto& values = imported ? imported->values : p.values;
    int64_t next = 0;
    const int64_t d = cfg.d_model, V = cfg.vocab_size;
    const Shape residual{-1, d};
    int64_t layer = -1;
    auto emit = [&](std::string op, std::string port, std::vector<int64_t> inputs, Shape shape,
                    std::vector<std::string> weights = {}, std::string dtype = "f32") {
        const int64_t id = next++;
        if (imported) {
            if (id >= std::ssize(values)) throw std::invalid_argument("TFI program: missing value");
            const auto& v = values[id];
            if (v.op != op || v.port != port || v.layer != layer || v.inputs != inputs || v.weights != weights ||
                v.shape != shape || v.dtype != dtype)
                throw std::invalid_argument(std::format("TFI program: invalid value {} ({})", id, port));
        } else {
            p.values.push_back({std::move(op),
                                std::move(port),
                                layer,
                                std::move(inputs),
                                std::move(weights),
                                std::move(shape),
                                std::move(dtype),
                                {}});
        }
        return id;
    };
    auto declare = [&](const std::string& key, const Shape& shape) {
        const auto [it, added] = p.weights.emplace(key, shape);
        if (!added && it->second != shape) throw std::invalid_argument("inconsistent shape for " + key);
    };
    auto parameter = [&](const std::string& name, Shape shape, bool bias = false) {
        if (shape.size() == 2) product(shape[0], shape[1]);
        declare(name + ".weight", shape);
        std::vector<std::string> refs{name + ".weight"};
        if (bias) {
            refs.push_back(name + ".bias");
            declare(refs.back(), {shape[0]});
        }
        return refs;
    };
    auto norm = [&](const ModelConfig& c, const std::string& port, int64_t src, const std::string& name,
                    bool qk = false) {
        const auto& shape = values[src].shape;
        if (!qk && (!c.has_norm() || name.empty())) return emit("identity", port, {src}, shape);
        return emit("normalize", port, {src}, shape,
                    parameter(name, {shape.back()}, c.layernorm() && c.bias.has("norm")));
    };
    const auto tokens = emit("tokens", "tokens", {}, {-1}, {}, "i64");
    const auto positions = emit("positions", "positions", {}, {-1}, {}, "i64");
    auto x =
        emit("embedding", cfg.embed_scale ? "lookup" : "embedding", {tokens}, residual, parameter("embed", {V, d}));
    if (cfg.embed_scale) x = emit("scale", "embedding", {x}, residual);
    if (cfg.embedding_positional()) {
        const auto pe = cfg.learned_positions() ? emit("learned", "position", {positions}, residual,
                                                       parameter("pos_embed", {cfg.max_seq_len, d}))
                                                : emit("sinusoidal", "position", {positions}, residual);
        x = emit("add", "input", {x, pe}, residual);
    }
    int64_t side_inputs = -1;
    if (layout.side) {
        const auto total = product(cfg.n_layers, layout.side);
        side_inputs = emit("side_inputs", "side_inputs", {x, tokens}, {-1, total},
                           {parameter("per_layer_model_projection", {total, d}).front(),
                            parameter("embed_tokens_per_layer", {V, total}).front(),
                            parameter("per_layer_projection_norm", {layout.side}).front()});
    }

    for (layer = 0; layer < cfg.n_layers; ++layer) {
        const ModelConfig c = cfg.layer_config(layer);
        const std::string b = std::format("blocks.{}.", layer);
        const int64_t H = c.n_heads, G = c.kv_heads(), D = c.head_dim();
        const auto spec = layout.layers.empty() ? LayerLayout{layer} : layout.layers[layer];
        if (spec.source < 0 || spec.source > layer ||
            (spec.source != layer && (layout.layers[spec.source].source != spec.source || spec.value_norm)))
            throw std::invalid_argument("TFI program: invalid K/V producer");
        if (spec.pairs && (!c.rope() || spec.pairs < 0 || spec.pairs >= int64_t(D * c.rope_fraction) / 2))
            throw std::invalid_argument("TFI program: invalid rotary pair count");
        if (layout.side && (!c.has_mlp() || c.post_norm() || !c.has_norm() || c.layernorm()))
            throw std::invalid_argument("TFI program: incompatible side branch");
        p.layout.layers.push_back(spec);
        const bool writer = spec.source == layer;
        auto linear = [&](const std::string& port, int64_t src, const std::string& name, int64_t out,
                          const std::string& part) {
            return emit("linear", port, {src}, {-1, out},
                        parameter(b + name, {out, values[src].shape.back()}, c.bias.has(part)));
        };
        const auto pre = emit("identity", "residual", {x}, residual);
        p.entries.push_back(pre);
        if (!bodies.empty() && !bodies[layer].values.empty()) {
            for (const auto& [key, shape] : bodies[layer].weights) declare(key, shape);
            for (auto v : bodies[layer].values) {
                v.layer = layer;
                for (auto& input : v.inputs) input += pre;
                p.values.push_back(std::move(v));
            }
        }
        if (next < std::ssize(values) && values[next].op == "tensor") {
            if (layout.side || spec != LayerLayout{layer})
                throw std::invalid_argument("TFI program: incompatible block layout");
            while (next < std::ssize(values) && values[next].op == "tensor") ++next;
            verify_body(p, imported ? *imported : p, c, next, ports);
            x = emit("identity", "output", {next - 1}, residual);
            continue;
        }
        const auto a = norm(c, "attention_in", pre, c.post_norm() ? "" : b + "ln1");
        const auto q = linear("q_proj", a, "attn.q_proj", product(H, D), "qkv");
        const auto k = writer ? linear("k_proj", a, "attn.k_proj", product(G, D), "qkv") : -1;
        const auto v = writer ? linear("v_proj", a, "attn.v_proj", product(G, D), "qkv") : -1;
        auto heads = [&](const std::string& port, int64_t src, int64_t n, const std::string& param) {
            const Shape shape{n, -1, D};
            auto id = emit("heads", c.qk_norm || c.rope() ? port + "_heads" : port, {src}, shape);
            if (c.qk_norm) id = norm(c, c.rope() ? port + "_norm" : port, id, b + param, true);
            if (c.rope()) id = emit("rope", port, {id, positions}, shape);
            return id;
        };
        const auto query = heads("query", q, H, "attn.q_norm");
        if (writer) {
            const auto key = heads("key", k, G, "attn.k_norm");
            auto value = emit("heads", spec.value_norm ? "value_heads" : "value", {v}, {G, -1, D});
            if (spec.value_norm) value = emit("value_norm", "value", {value}, {G, -1, D});
            p.state.emplace_back(key, value);
        } else {
            const auto owner = p.state[spec.source];
            if (owner.first < 0 || values[owner.first].op == "tensor" || values[owner.first].shape != Shape{G, -1, D})
                throw std::invalid_argument("TFI program: incompatible shared K/V dimensions");
            p.state.push_back(owner);
        }
        const auto [key, value] = p.state.back();
        const auto pattern = emit("causal", "probabilities", {query, key}, {H, -1, -2});
        const auto z = emit("mix", "context", {pattern, value}, {-1, H, D});
        const auto merged = emit("merge", "merged", {z}, {-1, H * D});
        auto attn = linear(c.sandwich_norm() ? "attention_raw" : "attention_out", merged, "attn.o_proj", d, "o");
        if (c.sandwich_norm()) attn = norm(c, "attention_out", attn, b + "ln1_post");
        x = emit("add", c.post_norm() ? "attention_sum" : "middle", {pre, attn}, residual);
        if (c.post_norm()) x = norm(c, "middle", x, b + "ln1");
        if (!c.has_mlp()) {
            x = emit("identity", "output", {x}, residual);
            continue;
        }

        const auto m = norm(c, "mlp_in", c.parallel_residual ? pre : x, c.post_norm() ? "" : b + "ln2");
        const int64_t width = mlp_width(c);
        const bool gated = !c.plain_mlp();
        const auto gate = linear("preactivation", m, gated ? "mlp.gate" : "mlp.up", width, "mlp");
        const auto up = gated ? linear("up", m, "mlp.up", width, "mlp") : -1;
        auto post = emit("activate", gated ? "activation" : "hidden", {gate}, {-1, width});
        if (gated) post = emit("multiply", "hidden", {post, up}, {-1, width});
        auto mlp = linear(c.sandwich_norm() ? "mlp_raw" : "mlp_out", post, "mlp.down", d, "mlp");
        if (c.sandwich_norm()) mlp = norm(c, "mlp_out", mlp, b + "ln2_post");
        x = emit("add", c.post_norm() || layout.side ? "mlp_sum" : "output", {x, mlp}, residual);
        if (c.post_norm()) x = norm(c, "output", x, b + "ln2");
        if (layout.side) {
            const int64_t S = layout.side;
            const auto input = emit("side_slice", "side_input", {side_inputs}, {-1, S});
            const auto side = emit("side_branch", "side_out", {x, input}, residual,
                                   {parameter(b + "per_layer_input_gate", {S, d}).front(),
                                    parameter(b + "per_layer_projection", {d, S}).front(),
                                    parameter(b + "post_per_layer_input_norm", {d}).front()});
            x = emit("add", "side_sum", {x, side}, residual);
            p.weights.emplace(b + "layer_scalar", Shape{1});
            x = emit("layer_scale", "output", {x}, residual, {b + "layer_scalar"});
        }
    }

    layer = -1;
    p.entries.push_back(x);
    x = norm(cfg, "final", x, cfg.post_norm() ? "" : "ln_final");
    x = emit("linear", cfg.final_logit_softcap ? "scores" : "logits", {x}, {-1, V},
             parameter(separate_unembed || !cfg.tie_embeddings ? "unembed" : "embed", {V, d}));
    if (cfg.final_logit_softcap) emit("softcap", "logits", {x}, {-1, V});
    if (imported && next != std::ssize(values)) throw std::invalid_argument("TFI program: extra values");
    return p;
}

}  // namespace

DecoderProgram decoder_graph(const ModelConfig& cfg, bool separate_unembed, const DecoderLayout& layout,
                             const std::vector<BlockBody>& bodies) {
    return graph(cfg, separate_unembed, layout, nullptr, bodies);
}

// Only the compiled program owns the equations. An explicit MDL program
// can change a block while keeping the checkpoint's input/output interface.
void DecoderProgram::check_config(const ModelConfig& cfg) const {
    const auto source = ModelConfig::from_json(config);
    cfg.validate();
    if (std::ranges::any_of(values, [](const auto& v) { return v.op == "tensor"; })) {
        if (source.vocab_size != cfg.vocab_size || source.d_model != cfg.d_model || source.n_layers != cfg.n_layers ||
            source.max_seq_len != cfg.max_seq_len)
            throw std::invalid_argument("TFI program: model configuration mismatch");
        return;
    }
    if (attributes(source) != attributes(cfg)) throw std::invalid_argument("TFI program: model configuration mismatch");
    if (!source.layer_overrides.empty() || !cfg.layer_overrides.empty())
        for (int64_t i = 0; i < cfg.n_layers; ++i)
            if (attributes(source.layer_config(i)) != attributes(cfg.layer_config(i)))
                throw std::invalid_argument("TFI program: layer configuration mismatch");
}

void verify_graph(const DecoderProgram& p, const ModelConfig& cfg, bool separate_unembed) {
    const auto signature = graph(cfg, separate_unembed, p.layout, &p);
    if (p.entries != signature.entries || p.state != signature.state)
        throw std::invalid_argument("TFI program: invalid entry or state");
    if (p.weights != signature.weights) throw std::invalid_argument("TFI program: invalid weight table");
}

}  // namespace tfi::detail
