// Emit the stable native ports from the actual MDL matches. Source values
// supply dimensions, operands and parameters. The exported config is only
// metadata here and is never interpreted to construct the program.
#include "mdl.h"

#include <algorithm>
#include <format>
#include <stdexcept>

namespace tfi::compiler {
namespace {

using Id = int64_t;

struct Emitter {
    const Graph& graph;
    detail::DecoderProgram p;
    Id layer = -1;
    Shape residual;

    Id emit(std::string op, std::string port, Shape inputs, Shape shape, std::vector<std::string> weights = {},
            std::string dtype = "f32") {
        p.values.push_back({std::move(op),
                            std::move(port),
                            layer,
                            std::move(inputs),
                            std::move(weights),
                            std::move(shape),
                            std::move(dtype),
                            {}});
        return std::ssize(p.values) - 1;
    }

    Id weighted(const std::string& op, const std::string& port, Id input, const std::string& key) {
        auto shape = p.values.at(input).shape;
        std::vector<std::string> params{key + ".weight"};
        if (p.weights.contains(key + ".bias")) params.push_back(key + ".bias");
        if (op == "linear") shape.back() = p.weights.at(params.front()).front();
        return emit(op, port, {input}, std::move(shape), std::move(params));
    }

    Id norm(const std::string& port, Id input, const std::string& key) {
        if (key.empty() || !p.weights.contains(key + ".weight"))
            return emit("identity", port, {input}, p.values.at(input).shape);
        return weighted("normalize", port, input, key);
    }

    Id tensors(BlockBody& body, Id pre) {
        auto& state = p.state.emplace_back(-1, -1);
        for (auto& v : body.values) {
            v.layer = layer;
            for (auto& input : v.inputs) input += pre;
            if (v.tensor.op == "history_k") state.first = v.inputs.at(0);
            if (v.tensor.op == "history_v") state.second = v.inputs.at(0);
            if (v.tensor.op == "attention") state = {v.inputs.at(1), v.inputs.at(2)};
            p.values.push_back(std::move(v));
        }
        return emit("identity", "output", {std::ssize(p.values) - 1}, residual);
    }

    Id block(const Ports& ports, Id pre, Id positions, Id side) {
        const auto prefix = std::format("blocks.{}.", layer);
        const auto& layout = p.layout.layers.at(layer);
        const auto& query = graph.values.at(ports.at("query"));
        const bool rotary = query.op == "rope" || query.op == "concat";
        const bool post = graph.values.at(ports.at("middle")).op != "add";
        const bool sandwich = graph.values.at(ports.at("attention_out")).op != "linear";
        auto linear = [&](const std::string& port, Id src, const std::string& key) {
            return weighted("linear", port, src, prefix + key);
        };
        auto heads = [&](const std::string& role, const std::string& key, Id src) {
            auto shape = graph.values.at(ports.at(role)).shape;
            shape[1] = -1;
            const auto name = prefix + "attn." + key + "_norm";
            const bool normalized = p.weights.contains(name + ".weight");
            Id id = emit("heads", normalized || rotary ? role + "_heads" : role, {src}, shape);
            if (normalized) id = norm(rotary ? role + "_norm" : role, id, name);
            return rotary ? emit("rope", role, {id, positions}, shape) : id;
        };

        // Keep sibling projections adjacent for the MLIR grouping pass.
        const auto a = norm("attention_in", pre, post ? "" : prefix + "ln1");
        const auto q = linear("q_proj", a, "attn.q_proj");
        const bool writer = layout.source == layer;
        const auto k = writer ? linear("k_proj", a, "attn.k_proj") : -1;
        const auto v = writer ? linear("v_proj", a, "attn.v_proj") : -1;
        const auto rotated = heads("query", "q", q);
        if (writer) {
            const auto key = heads("key", "k", k);
            auto shape = graph.values.at(ports.at("value")).shape;
            shape[1] = -1;
            auto value = emit("heads", layout.value_norm ? "value_heads" : "value", {v}, shape);
            if (layout.value_norm) value = emit("value_norm", "value", {value}, shape);
            p.state.emplace_back(key, value);
        } else p.state.push_back(p.state.at(layout.source));
        const auto [key, value] = p.state.back();
        const auto count = query.shape.front(), dim = query.shape.back();
        const auto pattern = emit("causal", "probabilities", {rotated, key}, {count, -1, -2});
        const auto z = emit("mix", "context", {pattern, value}, {-1, count, dim});
        const auto merged = emit("merge", "merged", {z}, {-1, count * dim});
        auto attn = linear(sandwich ? "attention_raw" : "attention_out", merged, "attn.o_proj");
        if (sandwich) attn = norm("attention_out", attn, prefix + "ln1_post");
        auto x = emit("add", post ? "attention_sum" : "middle", {pre, attn}, residual);
        if (post) x = norm("middle", x, prefix + "ln1");
        if (!ports.contains("mlp_in")) return emit("identity", "output", {x}, residual);

        const auto m = norm("mlp_in", ports.contains("parallel") ? pre : x, post ? "" : prefix + "ln2");
        const bool gated = ports.contains("up");
        const auto gate = linear("preactivation", m, gated ? "mlp.gate" : "mlp.up");
        const auto up = gated ? linear("up", m, "mlp.up") : -1;
        const auto hidden = p.values[gate].shape;
        auto h = emit("activate", gated ? "activation" : "hidden", {gate}, hidden);
        if (gated) h = emit("multiply", "hidden", {h, up}, hidden);
        auto mlp = linear(sandwich ? "mlp_raw" : "mlp_out", h, "mlp.down");
        if (sandwich) mlp = norm("mlp_out", mlp, prefix + "ln2_post");
        x = emit("add", post || side >= 0 ? "mlp_sum" : "output", {x, mlp}, residual);
        if (post) x = norm("output", x, prefix + "ln2");
        if (side >= 0) {
            const auto input = emit("side_slice", "side_input", {side}, {-1, p.layout.side});
            const auto branch = emit("side_branch", "side_out", {x, input}, residual,
                                     {prefix + "per_layer_input_gate.weight", prefix + "per_layer_projection.weight",
                                      prefix + "post_per_layer_input_norm.weight"});
            x = emit("add", "side_sum", {x, branch}, residual);
            x = emit("layer_scale", "output", {x}, residual, {prefix + "layer_scalar"});
        }
        return x;
    }

    void run(const Ports& ports, std::vector<BlockBody>& blocks) {
        residual = {-1, p.weights.at("embed.weight").back()};
        const auto tokens = emit("tokens", "tokens", {}, {-1}, {}, "i64");
        const auto positions = emit("positions", "positions", {}, {-1}, {}, "i64");
        const bool scale = graph.values.at(ports.at("embedding")).op == "scale";
        Id x = emit("embedding", scale ? "lookup" : "embedding", {tokens}, residual, {"embed.weight"});
        if (scale) x = emit("scale", "embedding", {x}, residual);
        if (ports.contains("position")) {
            const auto pe = graph.values.at(ports.at("position")).op == "embedding"
                                ? emit("learned", "position", {positions}, residual, {"pos_embed.weight"})
                                : emit("sinusoidal", "position", {positions}, residual);
            x = emit("add", "input", {x, pe}, residual);
        }
        Id side = -1;
        if (p.layout.side)
            side = emit("side_inputs", "side_inputs", {x, tokens},
                        {-1, p.weights.at("embed_tokens_per_layer.weight").back()},
                        {"per_layer_model_projection.weight", "embed_tokens_per_layer.weight",
                         "per_layer_projection_norm.weight"});
        for (layer = 0; layer < std::ssize(blocks); ++layer) {
            const auto pre = emit("identity", "residual", {x}, residual);
            p.entries.push_back(pre);
            auto& body = blocks[layer];
            x = body.values.empty() ? block(body.ports, pre, positions, side) : tensors(body, pre);
        }
        layer = -1;
        p.entries.push_back(x);
        x = norm("final", x, ports.contains("final") ? "ln_final" : "");
        auto logits = graph.outputs.at("logits");
        const bool capped = graph.values.at(logits).op == "softcap";
        if (capped) logits = graph.values.at(logits).inputs[0];
        const auto& readout = graph.values.at(graph.values.at(logits).inputs[1]);
        const bool tied = readout.name == graph.values.at(graph.values.at(ports.at("lookup")).inputs[1]).name;
        x = weighted("linear", capped ? "scores" : "logits", x, tied ? "embed" : "unembed");
        if (capped) emit("softcap", "logits", {x}, p.values[x].shape);
    }
};

}  // namespace

detail::DecoderProgram emit_program(const Graph& graph, const Ports& roles, const Ports& ports, std::string config,
                                    detail::DecoderLayout layout, std::vector<BlockBody> blocks) {
    Emitter emitter{graph, {}, -1, {}};
    auto& p = emitter.p;
    p.config = std::move(config);
    p.layout = std::move(layout);
    for (const auto& [role, id] : roles) {
        const auto& param = graph.values.at(id);
        if (param.op != "param") throw std::invalid_argument("MDL: expected parameter " + role);
        p.weights.emplace(role, param.shape);
        p.bindings.emplace(role, param.name);
    }
    if (std::ranges::all_of(p.bindings, [](const auto& kv) { return kv.first == kv.second; })) p.bindings.clear();
    emitter.run(ports, blocks);
    return std::move(p);
}

}  // namespace tfi::compiler
