#include "model/program/program.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <set>
#include <stdexcept>

#include "tfi/json.h"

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

void verify_bindings(const DecoderProgram& p) {
    if (p.bindings.empty()) return;
    require(p.bindings.size() == p.weights.size(), "incomplete parameter bindings");
    std::set<std::string> mapped;
    for (const auto& [key, name] : p.bindings)
        require(p.weights.contains(key) && !name.empty() && name.find('\0') == std::string::npos &&
                    mapped.insert(name).second, "invalid parameter binding for " + key);
}

}  // namespace

std::string program_json(const DecoderProgram& p) {
    std::string out = R"({"format":"tfi.program","config":)" + json::quote(p.config) + R"(,"weights":{)";
    for (const auto& [name, shape] : p.weights) {
        if (out.back() != '{') out += ',';
        out += json::quote(name) + ':' + numbers(shape);
    }
    out += R"(},"bindings":{)";
    for (const auto& [name, key] : p.bindings) {
        if (out.back() != '{') out += ',';
        out += json::quote(name) + ':' + json::quote(key);
    }
    out += R"(},"layout":{"side":)" + std::to_string(p.layout.side);
    out += R"(,"layers":)" + list(p.layout.layers, [](const LayerLayout& b) {
        return std::format(R"({{"source":{},"pairs":{},"value_norm":{}}})", b.source, b.pairs, b.value_norm);
    });
    out += R"(},"entries":)" + numbers(p.entries);
    out += R"(,"state":)" + list(p.state, [](const auto& kv) { return numbers({kv.first, kv.second}); });
    out += R"(,"values":)" + list(p.values, [](const ProgramValue& v) {
               std::string attrs;
               if (v.op == "tensor") {
                   const auto& t = v.tensor;
                   attrs = std::format(R"(,"tensor":{{"op":{},"mode":{},"axes":{},"axis":{},"start":{},"stop":{},)"
                                       R"("number":{},"fraction":{}}})",
                                       json::quote(t.op), json::quote(t.mode), numbers(t.axes), t.axis, t.start, t.stop,
                                       t.number, t.fraction);
               }
               return std::format(R"({{"op":{},"port":{},"layer":{},"inputs":{},"weights":{},"shape":{},"dtype":{},)"
                                  R"("kernel":{},"group":{},"last_use":{}{}}})",
                                  json::quote(v.op), json::quote(v.port), v.layer, numbers(v.inputs),
                                  list(v.weights, json::quote), numbers(v.shape), json::quote(v.dtype),
                                  json::quote(v.kernel), v.group, v.last_use, attrs);
           });
    out += R"(,"reverse":{"last_use":)" + numbers(p.reverse.last_use);
    out += R"(,"steps":)" + list(p.reverse.steps, [](const Adjoint& step) {
        return std::format(R"({{"op":{},"id":{},"targets":{},"reads":{}}})",
                           json::quote(step.op), step.id, numbers(step.targets), numbers(step.reads));
    });
    return out + "}}";
}

DecoderProgram parse_program(const std::string& text) {
    const auto root = json::parse(text);
    fields(root, 9);
    require(root.at("format").as_string() == "tfi.program", "unsupported format");
    DecoderProgram p;
    p.config = root.at("config").as_string();
    const auto& weights = root.at("weights");
    require(weights.is_object(), "expected weight table");
    for (size_t i = 0; i < weights.keys.size(); ++i)
        require(p.weights.emplace(weights.keys[i], integers(weights.values[i])).second, "duplicate weight");
    const auto& bindings = root.at("bindings");
    require(bindings.is_object(), "expected parameter bindings");
    for (size_t i = 0; i < bindings.keys.size(); ++i)
        require(p.bindings.emplace(bindings.keys[i], bindings.values[i].as_string()).second, "duplicate binding");
    verify_bindings(p);
    const auto& layout = root.at("layout");
    fields(layout, 2);
    p.layout.side = integer(layout.at("side"));
    for (const auto& b : array(layout.at("layers"))) {
        fields(b, 3);
        p.layout.layers.push_back({integer(b.at("source")), integer(b.at("pairs")), b.at("value_norm").as_bool()});
    }
    p.entries = integers(root.at("entries"));
    for (const auto& kv : array(root.at("state"))) {
        const auto& pair = array(kv);
        require(pair.size() == 2, "expected key/value pair");
        p.state.emplace_back(integer(pair[0]), integer(pair[1]));
    }
    for (const auto& v : array(root.at("values"))) {
        ProgramValue& out = p.values.emplace_back();
        out.op = v.at("op").as_string();
        fields(v, out.op == "tensor" ? 11 : 10);
        if (out.op == "tensor") {
            const auto& t = v.at("tensor");
            fields(t, 8);
            out.tensor = {t.at("op").as_string(),     t.at("mode").as_string(),    integers(t.at("axes")),
                          integer(t.at("axis")),      integer(t.at("start")),      integer(t.at("stop")),
                          t.at("number").as_number(), t.at("fraction").as_number()};
        }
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
    const auto& reverse = root.at("reverse");
    fields(reverse, 2);
    p.reverse.last_use = integers(reverse.at("last_use"));
    for (const auto& step : array(reverse.at("steps"))) {
        fields(step, 4);
        p.reverse.steps.push_back({step.at("op").as_string(), integer(step.at("id")),
                                   integers(step.at("targets")), integers(step.at("reads"))});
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
    for (const auto& [k, v] : p.state)
        if (k >= 0) last.at(k) = last.at(v) = end;
    last.back() = end;

    ModelConfig c = cfg;
    int64_t first = 0;
    for (int64_t i = 0; i < end; ++i) {
        const auto& v = p.values[i];
        if (i && v.layer != p.values[i - 1].layer) c = v.layer < 0 ? cfg : cfg.layer_config(v.layer);
        std::string kernel = v.op == "tensor" ? v.tensor.op : v.op;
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

// Differentiate the verified SSA at the boundaries of the fused kernels.
// In checking mode the visitor compares each exported instruction in place.
// It never builds a second program or replaces a supplied schedule.
void reverse_schedule(const DecoderProgram& p, Reverse* output) {
    const auto& values = p.values;
    const auto n = std::ssize(values);
    require(n > 0, "missing readout");
    Shape last(n, -1);
    std::vector<bool> live(n);
    live.back() = true;
    int64_t index = 0;
    for (int64_t id = n; id-- > 0;) {
        if (!live[id]) continue;
        auto step = adjoint(p, id);
        if (step.op.empty()) continue;
        for (auto t : step.targets) live[t] = true;
        for (auto t : step.reads) last[t] = index;
        if (output) output->steps.push_back(std::move(step));
        else require(index < std::ssize(p.reverse.steps) && p.reverse.steps[index] == step,
                     "invalid reverse instruction at " + std::to_string(id));
        ++index;
    }
    if (output) output->last_use = std::move(last);
    else {
        require(index == std::ssize(p.reverse.steps), "extra reverse instructions");
        require(last == p.reverse.last_use, "invalid reverse lifetime");
    }
}

}  // namespace

Adjoint adjoint(const DecoderProgram& p, int64_t id) {
    const auto& values = p.values;
    const auto& v = values.at(id);
    const auto& a = v.inputs;
    Adjoint step;
    auto emit = [&](std::string op, Shape targets, Shape reads = {}) {
        step = {std::move(op), id, std::move(targets), std::move(reads)};
    };
    auto projection_input = [&](int64_t head) {
        while (values[head].op != "linear") head = values[head].inputs.front();
        return values[head].inputs.front();
    };
    if (v.op == "tensor") {
        if (a.empty()) return {};
        return {v.tensor.op + "_vjp", id, a, a};
    }
    if (v.port == "embedding" || v.port == "position") return {};  // activation boundaries
    if (v.op == "softcap") emit("softcap_vjp", a, {id});
    else if (v.op == "identity" || v.op == "add") emit(v.op + "_vjp", a);
    else if (v.port == "key" || v.port == "value") {
        const auto x = projection_input(id);
        emit(v.port + "_vjp", {x}, {x});
    } else if (v.op == "normalize") {
        // Recover pre-norm sums and sandwich projections from their
        // observed operands instead of saving another residual stream.
        const auto& x = values[a[0]];
        Shape reads = a;
        if (x.port == "attention_sum" || x.port == "mlp_sum") reads = x.inputs;
        else if (x.port == "attention_raw") reads = values[x.inputs.front()].inputs;
        else if (x.port == "mlp_raw") reads = x.inputs;
        emit("normalize_vjp", a, std::move(reads));
    } else if (v.layer < 0 && v.op == "linear") emit("readout_vjp", a);
    else if (v.op == "side_inputs") emit("side_inputs_vjp", {a[0]}, {a[0]});
    else if (v.op == "layer_scale") {
        const auto& sum = values[a[0]].inputs;
        const auto input = values[sum[1]].inputs[1];
        Shape reads = values[sum[0]].inputs;
        reads.push_back(input);
        emit("side_vjp", {sum[0], values[input].inputs[0]}, std::move(reads));
    } else if (v.port == "mlp_out" || v.port == "mlp_raw") {
        const auto& hidden = values[a[0]];
        const bool gated = hidden.op == "multiply";
        const auto pre = (gated ? values[hidden.inputs[0]] : hidden).inputs.front();
        emit("mlp_vjp", values[pre].inputs, gated ? Shape{pre, hidden.inputs[1]} : Shape{pre});
    } else if (v.port == "attention_out" || v.port == "attention_raw") {
        const auto& mix = values[values[a[0]].inputs.front()].inputs;
        const auto& qk = values[mix[0]].inputs;
        const auto x = projection_input(qk[0]);
        emit("attention_vjp", {x, qk[1], mix[1]}, {x, qk[0], qk[1], mix[1], mix[0]});
    } else throw std::logic_error("TFI program: missing adjoint for " + v.port);
    return step;
}

void specialize_program(DecoderProgram& p, const ModelConfig& cfg) {
    schedule(p, cfg, &p);
    p.reverse.steps.clear();
    reverse_schedule(p, &p.reverse);
}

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

ModelConfig DecoderProgram::execution_config(const ModelConfig& checkpoint) const {
    if (std::ranges::none_of(values, [](const auto& v) { return v.op == "tensor"; })) return checkpoint;
    // A checkpoint describes its original equations. An explicit definition
    // may change those equations, while retaining the same model interface.
    auto c = ModelConfig::from_json(config);
    require(c.vocab_size == checkpoint.vocab_size && c.d_model == checkpoint.d_model &&
                c.n_layers == checkpoint.n_layers && c.max_seq_len == checkpoint.max_seq_len,
            "model configuration mismatch");
    return c;
}

void DecoderProgram::check_layout(const DecoderProgram& embedded) const {
    require(layout == embedded.layout && bindings == embedded.bindings,
            "program does not match the embedded decoder layout or bindings");
}

void verify_program(const DecoderProgram& p, const ModelConfig& cfg, bool separate_unembed) {
    // Establish the complete typed decoder DAG, including operand
    // dominance, parameter roles, entry points and state, before scheduling.
    verify_bindings(p);
    verify_graph(p, cfg, separate_unembed);
    schedule(p, cfg, nullptr);
    reverse_schedule(p, nullptr);
}

}  // namespace tfi::detail
