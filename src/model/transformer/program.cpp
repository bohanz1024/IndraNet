#include "model/transformer/program.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>

#include "model/loading.h"
#include "model/program/program.h"
#include "tfi/json.h"
#include "tfi/transformer.h"

namespace tfi::detail {

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) throw std::invalid_argument("TFI program: " + what);
}

const auto& array(const json::Value& v) {
    require(v.is_array(), "expected array");
    return v.array;
}

void fields(const json::Value& v, size_t n) {
    require(v.is_object() && v.keys.size() == n && std::set(v.keys.begin(), v.keys.end()).size() == n,
            "unknown, duplicate or missing fields");
}

int64_t integer(const json::Value& v) {
    require(std::abs(v.as_number()) < 0x1p53, "integer out of range");
    return v.as_int();
}

std::vector<int64_t> integers(const json::Value& v) {
    std::vector<int64_t> out;
    for (const auto& x : array(v)) out.push_back(integer(x));
    return out;
}

std::string list(const auto& items, const auto& render) {
    std::string result = "[";
    for (const auto& x : items) {
        if (result.size() > 1) result += ',';
        result += render(x);
    }
    return result + ']';
}

std::string numbers(const Shape& shape) {
    return list(shape, [](int64_t n) { return std::to_string(n); });
}

// Compare resolved numerical attributes independent of JSON field order, omitted
// defaults, training metadata and the spelling of layer overrides.
auto attributes(const ModelConfig& c) {
    return std::tie(c.vocab_size, c.d_model, c.n_layers, c.n_heads, c.n_kv_heads, c.d_head, c.d_mlp, c.mlp_multiple_of,
                    c.max_seq_len, c.norm, c.norm_eps, c.norm_position, c.positional, c.rope_theta, c.rope_fraction,
                    c.rope_scaling, c.attention, c.mlp, c.activation, c.qk_norm, c.sliding_window, c.attn_scale,
                    c.attn_logit_softcap, c.parallel_residual, c.bias.parts, c.tie_embeddings, c.embed_scale,
                    c.final_logit_softcap);
}

}  // namespace

std::string program_json(const DecoderProgram& p) {
    std::string out = R"({"format":"tfi.program","version":1,"config":)" + json::quote(p.config) + R"(,"weights":{)";
    for (const auto& [name, shape] : p.weights) {
        if (out.back() != '{') out += ',';
        out += json::quote(name) + ':' + numbers(shape);
    }
    out += R"(},"entries":)" + numbers(p.entries);
    out += R"(,"state":)" + list(p.state, [](const auto& kv) { return numbers({kv.first, kv.second}); });
    out += R"(,"values":)" + list(p.values, [](const ProgramValue& v) {
               return std::format(R"({{"op":{},"port":{},"layer":{},"inputs":{},"weights":{},"shape":{},"dtype":{},)"
                                  R"("kernel":{},"group":{},"last_use":{}}})",
                                  json::quote(v.op), json::quote(v.port), v.layer, numbers(v.inputs),
                                  list(v.weights, json::quote), numbers(v.shape), json::quote(v.dtype),
                                  json::quote(v.kernel), v.group, v.last_use);
           });
    return out + '}';
}

DecoderProgram parse_program(const std::string& text) { return parse_program(json::parse(text)); }

DecoderProgram parse_program(const json::Value& root) {
    fields(root, 7);
    require(root.at("format").as_string() == "tfi.program" && integer(root.at("version")) == 1,
            "unsupported format or version");
    DecoderProgram p;
    p.config = root.at("config").as_string();
    const auto& weights = root.at("weights");
    require(weights.is_object(), "expected weight table");
    for (size_t i = 0; i < weights.keys.size(); ++i)
        require(p.weights.emplace(weights.keys[i], integers(weights.values[i])).second, "duplicate weight");
    p.entries = integers(root.at("entries"));
    for (const auto& kv : array(root.at("state"))) {
        const auto& pair = array(kv);
        require(pair.size() == 2, "expected key/value pair");
        p.state.emplace_back(integer(pair[0]), integer(pair[1]));
    }
    for (const auto& v : array(root.at("values"))) {
        fields(v, 10);
        ProgramValue& out = p.values.emplace_back();
        out.op = v.at("op").as_string();
        out.port = v.at("port").as_string();
        out.layer = integer(v.at("layer"));
        out.inputs = integers(v.at("inputs"));
        for (const auto& w : array(v.at("weights"))) out.weights.push_back(w.as_string());
        out.shape = integers(v.at("shape"));
        out.dtype = v.at("dtype").as_string();
        out.kernel = v.at("kernel").as_string();
        out.group = integer(v.at("group"));
        out.last_use = integer(v.at("last_use"));
    }
    return p;
}

namespace {

// Compute canonical scheduling choices on the native path. For exports, check
// the same legality rules while retaining the compiler's choice of schedule.
void schedule(const DecoderProgram& p, const ModelConfig& cfg, DecoderProgram* output) {
    const int64_t end = std::ssize(p.values);
    require(end > 0, "missing readout");
    std::vector<int64_t> last(end);
    std::iota(last.begin(), last.end(), int64_t{0});
    for (int64_t i = 0; i < end; ++i)
        for (auto src : p.values[i].inputs) last.at(src) = i;
    for (const auto& [k, v] : p.state) last.at(k) = last.at(v) = end;
    last.back() = end;

    ModelConfig c = cfg;
    int64_t first = 0;
    for (int64_t i = 0; i < end; ++i) {
        const auto& v = p.values[i];
        if (i && v.layer != p.values[i - 1].layer) c = v.layer < 0 ? cfg : cfg.layer_config(v.layer);
        std::string kernel = v.op;
        if (v.op == "normalize") kernel = c.layernorm() ? "layer_norm" : "rms_norm";
        else if (v.op == "activate") kernel = c.mlp_activation();
        else if (v.op == "causal") kernel = c.sliding_window ? "window_attention" : "full_attention";
        else if (v.op == "multiply") kernel = "glu";
        else if (v.op == "merge") kernel = "view";
        else if (v.op == "identity") kernel = "alias";

        auto sibling = [&](int64_t j) {
            return v.op == "linear" && p.values[j].op == v.op && p.values[j].inputs == v.inputs;
        };
        if (!i || !sibling(i - 1)) first = i;
        const auto group = first < i || (i + 1 < end && sibling(i + 1)) ? first : -1;
        if (output) {
            auto& out = output->values[i];
            out.kernel = std::move(kernel);
            out.group = group;
            out.last_use = last[i];
            continue;
        }
        const bool separate = v.kernel == v.op && (v.op == "multiply" || v.op == "merge" || v.op == "identity");
        require(v.kernel == kernel || separate, "illegal kernel for " + v.port);
        require(v.last_use == last[i], "invalid last use");
        // A whole projection group may also be scheduled as individual products.
        require(v.group == group || v.group == -1, "invalid projection group");
        if (group >= 0) require(v.group == p.values[group].group, "partial projection group");
    }
}

}  // namespace

void specialize_program(DecoderProgram& p, const ModelConfig& cfg) { schedule(p, cfg, &p); }

// The compiler inspects the header. The loader checks the actual bound tensors.
void verify_weights(const DecoderProgram& p, const std::function<const Shape*(const std::string&)>& lookup) {
    for (const auto& [name, shape] : p.weights) {
        const auto* actual = lookup(name);
        if (!actual) throw std::runtime_error(std::format("model file is missing tensor '{}'", name));
        if (*actual != shape)
            throw std::runtime_error(
                std::format("{} has shape {}, config says {}", name, shape_str(*actual), shape_str(shape)));
        if (name.ends_with(".weight") && (name.starts_with("blocks.") || name.starts_with("ln_final."))) {
            const auto bias = name.substr(0, name.size() - 7) + ".bias";
            if (!p.weights.contains(bias) && lookup(bias))
                throw std::runtime_error("model file has undeclared bias " + bias);
        }
    }
}

void verify_program(const DecoderProgram& p, const ModelConfig& cfg, bool separate_unembed) {
    if (cfg.d_mlp == 0) {
        auto normalized = cfg;
        normalized.d_mlp.reset();
        return verify_program(p, normalized, separate_unembed);
    }
    const auto source = ModelConfig::from_json(p.config);
    require(attributes(source) == attributes(cfg), "model configuration mismatch");
    if (!source.layer_overrides.empty() || !cfg.layer_overrides.empty())
        for (int64_t i = 0; i < cfg.n_layers; ++i)
            require(attributes(source.layer_config(i)) == attributes(cfg.layer_config(i)),
                    "layer configuration mismatch");

    // Establish the complete typed v1 decoder DAG, including operand
    // dominance, parameter roles, entry points and state, before scheduling.
    verify_graph(p, cfg, separate_unembed);
    schedule(p, cfg, nullptr);
}

DecoderProgram decoder_graph(const CheckpointSchema& schema, const ModelConfig& cfg, const std::string& source) {
    const bool unembed = schema.weights.contains("unembed.weight");
    DecoderProgram program;
    if (source.empty()) {
        program = build_program(cfg, unembed);
        program.config = schema.config;
    } else {
        program = parse_program(source);
        verify_program(program, cfg, unembed);
    }
    verify_weights(program, [&](const std::string& key) {
        const auto w = schema.weights.find(key);
        return w == schema.weights.end() ? nullptr : &w->second;
    });
    return program;
}

}  // namespace tfi::detail

std::string tfi::decoder_program(const std::string& checkpoint) {
    const auto schema = detail::inspect_checkpoint(checkpoint);
    if (!schema.graph.empty()) {
        detail::bind_ir(json::parse(schema.graph), &schema);
        return schema.graph;
    }
    if (schema.config.empty()) throw std::runtime_error(checkpoint + " has no IndraNet model config");
    const auto cfg = ModelConfig::from_json(schema.config);
    auto program = detail::decoder_graph(schema, cfg);
    detail::specialize_program(program, cfg);
    return detail::program_json(program);
}
