// Lower the residual boundaries and state returns of a typed MDL definition.
// Within a block, preserve the SSA use-def graph, including fan-out and ties.
#include "mdl.h"

#include <algorithm>
#include <format>
#include <stdexcept>

namespace tfi::compiler {
namespace {

void require(bool ok, const std::string& message) {
    if (!ok) throw std::invalid_argument("MDL: " + message);
}

using Id = int64_t;

struct Composer {
    const Graph& graph;
    const std::vector<Value>& values;
    const Regions& regions;
    detail::DecoderLayout layout;
    Ports roles;
    std::map<Id, std::string> names;
    std::set<std::string> states;
    Id rows = 0, positions = -1;
    int64_t width = 0;

    Composer(const Graph& g, const Regions& r) : graph(g), values(g.values), regions(r) {}

    const Value& instruction(Id id) const {
        auto it = regions.find(id);
        return it == regions.end() ? values[id] : it->second;
    }

    // Native names identify the embedding and readout. Other parameters
    // retain their declared names, even when shared between blocks.
    std::string parameter(Id id, std::string role = {}) {
        const auto& v = values[id];
        require(v.op == "param", "expected a static parameter");
        if (role.empty()) role = names.contains(id) ? names.at(id) : v.name;
        const auto [it, fresh] = roles.emplace(role, id);
        require(it->second == id && names.emplace(id, role).first->second == role, "conflicting parameter " + role);
        return role;
    }

    // Locate one growing [heads, past, width] state. The prefix is implicit
    // in the executable and the writer is the newly computed value.
    Id history(const std::string& key) {
        require(graph.updates.contains(key), "missing state " + key);
        const auto id = graph.updates.at(key);
        const auto& v = values[id];
        require(v.op == "concat" && v.axis == 1 && v.inputs.size() == 2 && v.name.empty() &&
                    v.inputs[0] == graph.states.at(key) && v.shape.size() == 3,
                "expected append for " + key);
        const auto& past = values[v.inputs[0]].shape;
        require(past[0] > 0 && past[1] < 0 && past[1] != rows && past[2] > 0 &&
                    values[v.inputs[1]].shape == Shape{past[0], rows, past[2]},
                "invalid state shape " + key);
        states.insert(key);
        return id;
    }

    std::string block(Id layer, Id start, Id end, detail::BlockBody& body) {
        const auto prefix = std::format("blocks.{}.", layer);
        const auto attn = prefix + "attn.";
        const auto& result = values[end];
        require(result.shape == Shape{rows, width}, "block must return a residual");
        auto native = match_block(graph, layer, start, end);
        if (native && std::ranges::none_of(native->weights, [&](const auto& w) {
                return names.contains(w.second) || roles.contains(prefix + w.first);
            })) {
            for (const auto& [key, id] : native->weights) parameter(id, prefix + key);
            states.insert(attn + "k");
            states.insert(attn + "v");
            layout.layers.push_back(native->layout);
            return native->fields;
        }
        layout.layers.push_back({layer});
        Id k = -1, v = -1, keys = 0, heads = 1, kv = 1, dim = width, window = 0;
        double scale = 1;
        if (graph.updates.contains(attn + "k") || graph.updates.contains(attn + "v")) {
            k = history(attn + "k");
            v = history(attn + "v");
            const auto& shape = values[k].shape;
            require(values[v].shape == shape, "K/V dimensions disagree");
            kv = shape[0];
            keys = shape[1];
            dim = shape[2];
        }
        // Follow dependencies back to the previous residual. Parameter
        // references on projections and norms are bound directly to weights.
        std::set<Id> active;
        Shape work{end};
        Id fused = -1;
        std::map<Id, std::string> observations;
        auto observe = [&](Id id, const std::string& name) {
            require(values[id].name.empty() || values[id].name == name, "conflicting observation " + name);
            require(observations.emplace(id, name).second, "conflicting attention observations");
        };
        while (!work.empty()) {
            const Id id = work.back();
            work.pop_back();
            if (id == start || !active.insert(id).second) continue;
            const auto& x = instruction(id);
            require(id > start || x.op == "param", "block depends on an earlier intermediate");
            if (x.op == "linear" || x.op == "normalize" || x.op == "rope") {
                if (x.op == "rope") require(x.inputs[1] == positions, "RoPE needs absolute positions");
                work.push_back(x.inputs[0]);
            } else if (id == k || id == v) {
                work.push_back(x.inputs[1]);
            } else {
                require(x.op != "state" && x.op != "input" && x.op != "embedding", "unexpected block input");
                if (x.op == "attention") {
                    require(k >= 0 && fused < 0 && x.inputs[1] == values[k].inputs[1] &&
                                x.inputs[2] == values[v].inputs[1],
                            "attention must consume the declared KV pair");
                    fused = id;
                    heads = x.shape[1];
                    window = x.axis;
                    scale = x.number;
                    observe(x.inputs[0], attn + "hook_q");
                    observe(x.inputs[1], attn + "hook_k");
                    observe(x.inputs[2], attn + "hook_v");
                    observe(id, attn + "hook_z");
                }
                if (x.op == "causal_mask") {
                    require(x.shape.size() == 3, "expected head-major attention scores");
                    heads = x.shape[0];
                    window = static_cast<int64_t>(x.number);
                }
                if (x.op == "softmax" && x.axis == 2 && x.shape.size() == 3 && x.shape[2] == keys)
                    observe(id, attn + "hook_pattern");
                work.insert(work.end(), x.inputs.begin(), x.inputs.end());
            }
        }
        require(k < 0 || fused >= 0 || (active.contains(k) && active.contains(v)), "unused KV state");

        std::map<Id, Id> local{{start, 0}};
        for (auto id : active) {
            const auto& x = instruction(id);
            if (x.name == prefix + "hook_resid_pre") {
                require(x.op == "identity" && x.inputs.front() == start, "invalid block entry");
                local[id] = 0;
                continue;
            }
            if (id == k || id == v) {
                // K and V may be computed by the same producer. Give each
                // state edge an independent edit point before the append.
                Id src = local.at(x.inputs[1]);
                const auto port = attn + (id == k ? "hook_k" : "hook_v");
                if (values[x.inputs[1]].name != port) {
                    auto& edge = body.values.emplace_back();
                    edge.op = "tensor";
                    edge.tensor.op = "identity";
                    edge.port = port;
                    edge.inputs = {src};
                    edge.shape = {kv, -1, dim};
                    src = std::ssize(body.values);
                }
                auto& update = body.values.emplace_back();
                update.op = "tensor";
                update.tensor.op = id == k ? "history_k" : "history_v";
                update.inputs = {src};
                update.shape = {kv, -2, dim};
                local[id] = std::ssize(body.values);
                continue;
            }
            auto& out = body.values.emplace_back();
            out.op = "tensor";
            out.tensor = x;
            if (x.op != "param" && x.name != prefix + "hook_resid_post") out.port = x.name;
            if (observations.contains(id)) out.port = fused < 0 ? observations.at(id) : "";
            for (auto d : x.shape) {
                require(d > 0 || d == rows || d == keys, "unsupported dynamic extent");
                out.shape.push_back(d == rows ? -1 : d == keys ? -2 : d);
            }
            auto weight = [&](Id j) {
                auto name = parameter(j);
                body.weights.emplace(name, values[j].shape);
                out.weights.push_back(std::move(name));
            };
            if (x.op == "param") {
                out.tensor.op = "parameter";
                weight(id);
            } else if (x.op == "linear" || x.op == "normalize" || x.op == "rope") {
                out.inputs.push_back(local.at(x.inputs[0]));
                if (x.op != "rope")
                    for (size_t j = 1; j < x.inputs.size(); ++j) weight(x.inputs[j]);
            } else {
                for (auto j : x.inputs) out.inputs.push_back(local.at(j));
            }
            local[id] = std::ssize(body.values);
        }
        if (start == end) {
            auto& identity = body.values.emplace_back();
            identity.op = "tensor";
            identity.tensor.op = "identity";
            identity.inputs = {0};
            identity.shape = {-1, width};
        } else require(!body.values.empty() && local.at(end) == std::ssize(body.values), "empty residual block");
        return std::format(R"("n_heads":{},"n_kv_heads":{},"d_head":{},"attn_scale":{},"sliding_window":{})", heads, kv,
                           dim, scale, window ? std::to_string(window) : "null");
    }

    detail::DecoderProgram run(int64_t limit) {
        require(graph.outputs.size() == 1 && graph.outputs.contains("logits"), "expected one logits output");
        Id tokens = -1;
        for (auto i : graph.inputs) {
            const auto& x = values[i];
            require(x.integer && x.shape.size() == 1 && x.shape[0] < 0, "expected dynamic token or position input");
            require(!rows || x.shape[0] == rows, "inconsistent input lengths");
            rows = x.shape[0];
            if (x.name == "tokens") tokens = i;
            else if (x.name == "positions") positions = i;
            else throw std::invalid_argument("MDL: unknown input " + x.name);
        }
        Id x = -1;
        Shape ends;
        for (Id i = 0; i < std::ssize(values); ++i) {
            const auto& v = values[i];
            if (v.op == "embedding") {
                require(x < 0 && v.inputs[0] == tokens && (v.name.empty() || v.name == "hook_embed"),
                        "expected one token embedding");
                x = i;
            }
            if (v.name.ends_with(".hook_resid_post")) {
                require(v.name == std::format("blocks.{}.hook_resid_post", ends.size()),
                        "nonsequential block boundary");
                ends.push_back(i);
            }
        }
        require(x >= 0, "missing token embedding");
        const auto table = values[x].inputs[1];
        parameter(table, "embed.weight");
        const auto vocab = values[table].shape[0];
        width = values[table].shape[1];
        Id readout = graph.outputs.at("logits");
        std::string cap = "null";
        if (values[readout].op == "softcap") {
            require(values[readout].name.empty(), "unexpected softcap observation");
            cap = std::format("{}", values[readout].number);
            readout = values[readout].inputs[0];
        }
        const auto& out = values[readout];
        require(out.op == "linear" && out.inputs.size() == 2 && out.shape == Shape{rows, vocab} && out.name.empty(),
                "expected a vocabulary projection");
        const bool tied = out.inputs[1] == table;
        if (!tied) parameter(out.inputs[1], "unembed.weight");
        Id last = out.inputs[0];
        const auto& final = values[last];
        std::string norm = "none";
        double eps = 1e-5;
        bool bias = false;
        if (final.op == "normalize" && final.inputs.size() >= 2 && (final.name.empty() || final.name == "hook_final") &&
            (ends.empty() || ends.back() != last) && values[final.inputs[1]].op == "param") {
            norm = final.mode;
            eps = final.number;
            bias = final.inputs.size() == 3;
            parameter(final.inputs[1], "ln_final.weight");
            if (bias) parameter(final.inputs[2], "ln_final.bias");
            last = final.inputs[0];
        }
        if (ends.empty() || ends.back() != last) ends.push_back(last);
        std::vector<detail::BlockBody> bodies;
        std::string overrides;
        int64_t heads = 1, kv = 1, dim = width;
        for (auto end : ends) {
            const auto layer = std::ssize(bodies);
            const auto fields = block(layer, x, end, bodies.emplace_back());
            if (!layer) {
                const auto options = json::parse("{" + fields + "}");
                heads = options.at("n_heads").as_int();
                kv = options.at("n_kv_heads").as_int();
                dim = options.at("d_head").as_int();
            }
            if (!overrides.empty()) overrides += ',';
            overrides += std::format(R"("{}":{{{}}})", layer, fields);
            x = end;
        }
        require(states.size() == graph.states.size(), "unused or unrecognized state");
        require(graph.parameters.size() == names.size(), "unused parameters");
        auto text = std::format(
            R"({{"vocab_size":{},"d_model":{},"n_layers":{},"max_seq_len":{},"n_heads":{},"n_kv_heads":{},"d_head":{},)"
            R"("mlp":"none","positional":"none","norm":"{}","norm_eps":{},"bias":{},)"
            R"("tie_embeddings":{},"final_logit_softcap":{},"layer_overrides":{{{}}}}})",
            vocab, width, ends.size(), limit, heads, kv, dim, norm, eps, bias ? R"(["norm"])" : "false", tied, cap,
            overrides);
        auto program = detail::build_program(ModelConfig::from_json(text), !tied, layout, bodies);
        program.config = std::move(text);
        for (const auto& [role, id] : roles) {
            require(program.weights.at(role) == values[id].shape, "weight shape mismatch for " + role);
            program.bindings.emplace(role, values[id].name);
        }
        if (std::ranges::all_of(program.bindings, [](const auto& kv) { return kv.first == kv.second; }))
            program.bindings.clear();
        return program;
    }
};

}  // namespace

detail::DecoderProgram compose(const Graph& graph, const Regions& regions, int64_t max_seq_len) {
    return Composer(graph, regions).run(max_seq_len);
}

}  // namespace tfi::compiler
