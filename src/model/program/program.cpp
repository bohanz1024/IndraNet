#include "model/program/program.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <set>
#include <stdexcept>
#include <string_view>

#include "model/loading.h"
#include "model/transformer/recognition.h"
#include "tfi/program.h"

namespace tfi::detail {
namespace {

void require(bool test, const std::string& message) {
    if (!test) throw std::invalid_argument("TFI graph: " + message);
}

void object(const json::Value& value) {
    require(value.is_object() && std::set(value.keys.begin(), value.keys.end()).size() == value.keys.size(),
            "expected object without duplicate fields");
}

void fields(const json::Value& value, std::initializer_list<const char*> keys) {
    object(value);
    require(keys.size() == value.keys.size(), "unexpected or missing field");
    for (const auto* key : keys) require(value.find(key), std::string("missing field ") + key);
}

int64_t integer(const json::Value& value) {
    require(std::abs(value.as_number()) < 0x1p53, "integer out of range");
    return value.as_int();
}

double number(const json::Value& value) {
    const double n = value.as_number();
    require(std::isfinite(n) && std::abs(n) <= std::numeric_limits<float>::max(), "invalid float");
    return n;
}

Shape integers(const json::Value& array) {
    require(array.is_array(), "expected integer array");
    Shape result;
    for (const auto& item : array.array) result.push_back(integer(item));
    return result;
}

void check_name(const std::string& name) {
    require(name.find_first_not_of(" \n\r\t") != std::string::npos && name.find('\0') == std::string::npos,
            "invalid name");
}

// A symbolic volume is a static multiplier and a multiset of dynamic axes.
// A reshape must preserve both, even when the current sizes happen to agree.
auto volume(const Shape& shape) {
    Shape dims, symbols;
    for (auto d : shape) (d < 0 ? symbols : dims).push_back(d);
    std::ranges::sort(symbols);
    return std::pair(shape_numel(dims), symbols);
}

Shape broadcast(const Shape& x, const Shape& y) {
    Shape result(std::max(x.size(), y.size()), 1);
    for (const auto* arg : {&x, &y})
        for (size_t i = 0; i < arg->size(); ++i) {
            auto& d = result[result.size() - arg->size() + i];
            const auto other = (*arg)[i];
            require(d == other || d == 1 || other == 1, "incompatible broadcast dimensions");
            if (d == 1) d = other;
        }
    return result;
}

int64_t axis(int64_t n, const Shape& shape) {
    if (n < 0) n += std::ssize(shape);
    require(n >= 0 && n < std::ssize(shape), "axis out of range");
    return n;
}

// Concat is the only operation which introduces a new symbolic extent.
// Record its equation so K and V can share the same output length symbol.
using Symbols = std::map<int64_t, Shape>;

ProgramIR parse(const json::Value& root, int depth);

std::shared_ptr<const ProgramIR> region(const json::Value& root, int depth,
                                           const std::vector<const Instruction*>& args, const Shape& expected) {
    auto body = std::make_shared<ProgramIR>(parse(root, depth + 1));
    require(body->inputs.size() == args.size() && body->outputs.size() == 1, "region signature mismatch");
    for (size_t i = 0; i < args.size(); ++i) {
        const auto& formal = body->values[body->inputs[i]];
        require(formal.shape == args[i]->shape && formal.integer == args[i]->integer, "region argument mismatch");
    }
    require(body->values[body->outputs.begin()->second].shape == expected, "region output shape mismatch");
    // A local concat may have chosen a symbol ID which exists in the caller
    // with an unrelated definition. Only the formal arguments carry size
    // bindings across a region boundary.
    for (auto d : expected)
        if (d < 0)
            require(std::ranges::any_of(args, [d](const auto* arg) {
                        return std::ranges::find(arg->shape, d) != arg->shape.end();
                    }), "region result depends on a local dimension");
    return body;
}

// All operand IDs have already been checked for dominance. Infer the result
// from its operands and attributes independently of the declared result type.
Shape infer(Instruction& v, const json::Value& attrs, const ProgramIR& graph, Symbols& symbols, int depth) {
    const auto& op = v.op;
    const size_t n = v.inputs.size();
    auto arity = [&](size_t count) { require(n == count, "invalid operand count for " + op); };
    auto arg = [&](size_t i) -> const Instruction& { return graph.values[v.inputs.at(i)]; };
    auto shape = [&](size_t i) -> const Shape& { return arg(i).shape; };
    auto get_axis = [&] { v.axis = axis(integer(attrs.at("axis")), shape(0)); };
    if (op == "input" || op == "state" || op == "param") {
        fields(attrs, {});
        arity(0);
        check_name(v.name);
        require(!depth || op == "input", "region captures must be explicit operands");
        for (auto d : v.shape)
            if (d < 0) {
                require(op != "param", "dynamic parameter shape");
                require(symbols[d].empty(), "source uses a computed dimension");
            }
        return v.shape;
    }
    if (op == "constant") {
        fields(attrs, {"value"});
        arity(0);
        v.number = number(attrs.at("value"));
        return {};
    }
    for (size_t i = 0; i < n; ++i) {
        if (op == "cond" || (op == "scan" && i >= 2)) continue;
        const bool expected = ((op == "embedding" || op == "select") && i == 0) || (op == "rope" && i == 1);
        require(arg(i).integer == expected, "invalid operand dtype for " + op);
    }
    if (op == "identity" || op == "reshape") {
        fields(attrs, {});
        arity(1);
        if (op == "identity") return shape(0);
        require(volume(shape(0)) == volume(v.shape), "reshape changes element count");
        return v.shape;
    }
    if (op == "scale" || op == "softcap") {
        arity(1);
        const char* key = op == "scale" ? "factor" : "cap";
        fields(attrs, {key});
        v.number = number(attrs.at(key));
        if (op == "softcap") require(static_cast<float>(v.number) > 0, "invalid softcap");
        return shape(0);
    }
    if (op == "activate") {
        arity(1);
        fields(attrs, {"activation"});
        v.mode = attrs.at("activation").as_string();
        static const std::set<std::string> modes{"silu", "relu", "relu2", "gelu", "gelu_tanh", "tanh", "sigmoid"};
        require(modes.contains(v.mode), "unsupported activation");
        return shape(0);
    }
    if (op == "add" || op == "subtract" || op == "multiply" || op == "divide") {
        arity(2);
        fields(attrs, {});
        return broadcast(shape(0), shape(1));
    }
    if (op == "linear" || op == "normalize") {
        require((n == 2 || n == 3 || (op == "normalize" && n == 1)) && !shape(0).empty(),
                "invalid arguments to " + op);
        Shape result = shape(0);
        if (op == "linear") {
            fields(attrs, {});
            require(shape(1).size() == 2 && shape(1)[1] == result.back(), "invalid linear weight shape");
            result.back() = shape(1)[0];
        } else {
            fields(attrs, {"norm", "eps"});
            v.mode = attrs.at("norm").as_string();
            v.number = number(attrs.at("eps"));
            require(((v.mode == "layernorm" && n >= 2) || (v.mode == "rmsnorm" && n <= 2)) &&
                        static_cast<float>(v.number) > 0, "invalid normalization");
            if (n > 1) require(shape(1) == Shape{result.back()}, "invalid normalization scale");
        }
        if (n == 3) require(shape(2) == Shape{result.back()}, "invalid bias shape");
        return result;
    }
    if (op == "embedding") {
        fields(attrs, {});
        arity(2);
        require(shape(1).size() == 2, "embedding requires matrix");
        Shape result = shape(0);
        result.push_back(shape(1)[1]);
        return result;
    }
    if (op == "matmul") {
        arity(2);
        fields(attrs, {});
        Shape x = shape(0), y = shape(1);
        require(x.size() >= 2 && y.size() >= 2 && x.back() == y[y.size() - 2], "invalid matmul operands");
        const auto m = x[x.size() - 2], p = y.back();
        x.resize(x.size() - 2);
        y.resize(y.size() - 2);
        Shape result = broadcast(x, y);
        result.insert(result.end(), {m, p});
        return result;
    }
    if (op == "transpose") {
        arity(1);
        fields(attrs, {"axes"});
        Shape result;
        std::set<int64_t> used;
        for (auto a : integers(attrs.at("axes"))) {
            a = axis(a, shape(0));
            require(used.insert(a).second, "duplicate transpose axis");
            v.axes.push_back(a);
            result.push_back(shape(0)[a]);
        }
        require(result.size() == shape(0).size(), "incomplete transpose axes");
        return result;
    }
    if (op == "sum" || op == "mean" || op == "softmax") {
        arity(1);
        Shape result = shape(0);
        get_axis();
        if (op == "softmax") fields(attrs, {"axis"});
        else {
            fields(attrs, {"axis", "keepdims"});
            v.keepdims = attrs.at("keepdims").as_bool();
            if (v.keepdims) result[v.axis] = 1;
            else result.erase(result.begin() + v.axis);
        }
        return result;
    }
    if (op == "slice") {
        fields(attrs, {"axis", "start", "stop"});
        arity(1);
        get_axis();
        Shape result = shape(0);
        v.start = integer(attrs.at("start"));
        v.stop = integer(attrs.at("stop"));
        require(v.start >= 0 && v.stop > v.start && (result[v.axis] < 0 || v.stop <= result[v.axis]),
                "invalid slice bounds");
        result[v.axis] = v.stop - v.start;
        return result;
    }
    if (op == "concat") {
        fields(attrs, {"axis"});
        require(n >= 2 && v.shape.size() == shape(0).size(), "invalid concat operands");
        get_axis();
        Shape result = shape(0), terms;
        int64_t fixed = 0;
        for (size_t i = 0; i < n; ++i) {
            Shape other = shape(i);
            require(other.size() == result.size(), "concat rank mismatch");
            if (other[v.axis] < 0) terms.push_back(other[v.axis]);
            else fixed += other[v.axis];
            other[v.axis] = result[v.axis];
            require(other == result, "invalid concat operand");
        }
        if (terms.empty()) result[v.axis] = fixed;
        else {
            const auto symbol = v.shape[v.axis];
            require(symbol < 0, "dynamic concat requires a symbolic result");
            std::ranges::sort(terms);
            terms.push_back(fixed);
            const auto [it, fresh] = symbols.emplace(symbol, terms);
            require(fresh || it->second == terms, "conflicting concat dimension");
            result[v.axis] = symbol;
        }
        return result;
    }
    if (op == "causal_mask") {
        fields(attrs, {"window"});
        arity(1);
        v.number = integer(attrs.at("window"));
        const Shape& s = shape(0);
        require(v.number >= 0 && s.size() >= 2 && (s.back() < 0 || s[s.size() - 2] <= s.back()),
                "invalid causal mask");
        return s;
    }
    if (op == "rope") {
        arity(2);
        fields(attrs, {"theta", "fraction"});
        v.number = number(attrs.at("theta"));
        v.fraction = number(attrs.at("fraction"));
        require(shape(0).size() == 3 && shape(0).back() > 0 && shape(1) == Shape{shape(0)[1]},
                "invalid rotary operands");
        require(static_cast<float>(v.number) > 0 && v.fraction > 0 && v.fraction <= 1, "invalid RoPE settings");
        const auto rot = static_cast<int64_t>(shape(0).back() * v.fraction);
        require(rot > 0 && rot % 2 == 0, "invalid rotary width");
        return shape(0);
    }
    if (op == "select" || op == "cond") {
        require(n && arg(0).integer && shape(0).empty(), "expected scalar i64 predicate");
        if (op == "select") {
            arity(3);
            fields(attrs, {});
            require(shape(1) == shape(2), "select shape mismatch");
            return shape(1);
        }
        fields(attrs, {"then", "else"});
        std::vector<const Instruction*> args;
        for (size_t i = 1; i < n; ++i) args.push_back(&arg(i));
        v.body = region(attrs.at("then"), depth, args, v.shape);
        v.otherwise = region(attrs.at("else"), depth, args, v.shape);
        return v.shape;
    }
    if (op == "scan") {
        fields(attrs, {"body"});
        require(n >= 2 && !shape(0).empty(), "scan needs sequence and initial carry");
        Instruction item;
        item.shape.assign(shape(0).begin() + 1, shape(0).end());
        std::vector<const Instruction*> args{&item};
        for (size_t i = 1; i < n; ++i) args.push_back(&arg(i));
        v.body = region(attrs.at("body"), depth, args, shape(1));
        Shape result = shape(1);
        result.insert(result.begin(), shape(0).front());
        return result;
    }
    if (op == "last") {
        arity(1);
        fields(attrs, {});
        require(!shape(0).empty(), "last requires sequence");
        return Shape(shape(0).begin() + 1, shape(0).end());
    }
    throw std::invalid_argument("TFI graph: unknown operation " + op);
}

// Grouping and GLU are optional. A graph without a schedule gets the same
// legal choices. Explicit alternatives are checked, then retained verbatim.
void schedule(ProgramIR& p, const json::Value* saved) {
    const auto n = std::ssize(p.values);
    Shape groups, last;
    const json::Value* kernels = nullptr;
    if (saved) {
        fields(*saved, {"last_use", "groups", "kernels"});
        groups = integers(saved->at("groups"));
        last = integers(saved->at("last_use"));
        kernels = &saved->at("kernels");
        require(std::ssize(groups) == n && std::ssize(last) == n && kernels->is_array() &&
                    std::ssize(kernels->array) == n,
                "invalid schedule length");
    }
    auto eligible = [&](const Instruction& v) {
        return v.op == "linear" && p.values[v.inputs[1]].op == "param" &&
               (v.inputs.size() == 2 || p.values[v.inputs[2]].op == "param");
    };
    for (int64_t i = 0; i < n; ++i) {
        auto& v = p.values[i];
        if (saved) require(v.last_use == last[i], "invalid last use");
        const bool view = v.op == "identity" || v.op == "reshape";
        const bool glu = v.op == "multiply" && v.inputs[0] == i - 1 && p.values[i - 1].op == "activate" &&
                         p.values[i - 1].last_use == i && v.inputs[1] < i - 1 &&
                         p.values[i - 1].shape == p.values[v.inputs[1]].shape;
        if (saved) {
            const auto& kernel = kernels->array[i].as_string();
            require(kernel == v.op || (view && kernel == "view") || (glu && kernel == "glu"), "illegal kernel");
            v.view = kernel == "view";
            v.glu = kernel == "glu";
            v.group = groups[i];
            if (v.group == -1) continue;
            require(eligible(v) && v.group >= 0 && v.group <= i, "invalid projection group");
            if (v.group == i) require(i + 1 < n && groups[i + 1] == i, "singleton projection group");
            else
                require(groups[i - 1] == v.group && p.values[v.group].inputs[0] == v.inputs[0],
                        "incompatible projection group");
        } else {
            v.view = view;
            v.glu = glu;
            if (i && eligible(v) && eligible(p.values[i - 1]) && v.inputs[0] == p.values[i - 1].inputs[0]) {
                auto& prev = p.values[i - 1].group;
                if (prev < 0) prev = i - 1;
                v.group = prev;
            }
        }
    }
}

// A supplied tape must describe exactly the differentiation of this
// region. Validate even unexecuted branches and all release points.
Reverse read_reverse(const json::Value& src, const Reverse& expected) {
    fields(src, {"steps", "last_use"});
    const auto& steps = src.at("steps");
    require(steps.is_array() && steps.array.size() == expected.steps.size(), "invalid reverse step count");
    Reverse result;
    result.last_use = integers(src.at("last_use"));
    require(result.last_use == expected.last_use, "invalid reverse lifetime");
    for (size_t i = 0; i < steps.array.size(); ++i) {
        const auto& v = steps.array[i];
        fields(v, {"op", "id", "targets", "reads"});
        Adjoint step{v.at("op").as_string(), integer(v.at("id")), integers(v.at("targets")), integers(v.at("reads"))};
        const auto& rule = expected.steps[i];
        require(step.id == rule.id && step.op == rule.op && step.targets == rule.targets && step.reads == rule.reads,
                "invalid reverse instruction " + std::to_string(i));
        result.steps.push_back(std::move(step));
    }
    return result;
}

ProgramIR parse(const json::Value& root, int depth) {
    require(depth <= 32, "control flow nesting too deep");
    const auto version = integer(root.at("version"));
    require(root.at("format").as_string() == "tfi.program" && (version == 2 || version == 3),
            "unsupported format or version");
    const auto* choices = root.find("schedule");
    const bool decoder = !depth && root.find("transformer");
    if (version == 3) {
        if (decoder) fields(root, {"format", "version", "values", "outputs", "state", "schedule", "reverse", "transformer"});
        else fields(root, {"format", "version", "values", "outputs", "state", "schedule", "reverse"});
    } else if (choices && decoder)
        fields(root, {"format", "version", "values", "outputs", "state", "schedule", "transformer"});
    else if (choices) fields(root, {"format", "version", "values", "outputs", "state", "schedule"});
    else fields(root, {"format", "version", "values", "outputs", "state"});
    const auto& values = root.at("values");
    require(values.is_array() && !values.array.empty(), "missing values");
    ProgramIR p;
    Symbols symbols;
    std::set<std::string> names;
    for (const auto& value : values.array) {
        fields(value, {"op", "inputs", "shape", "dtype", "name", "attrs"});
        const auto id = std::ssize(p.values);
        Instruction v;
        v.op = value.at("op").as_string();
        v.name = value.at("name").as_string();
        if (!v.name.empty()) {
            check_name(v.name);
            require(names.insert(v.name).second, "duplicate value name " + v.name);
            require(!depth || v.op == "input", "name the region result in the outer graph");
        }
        v.inputs = integers(value.at("inputs"));
        v.last_use = id;
        for (auto i : v.inputs) {
            require(i >= 0 && i < id, "operand must refer to a preceding value");
            p.values[i].last_use = id;
        }
        v.shape = integers(value.at("shape"));
        require(v.shape.size() <= 32 && std::ranges::all_of(v.shape, [](auto d) {
                    return d != 0 && d <= std::numeric_limits<int>::max();
                }), "invalid shape");
        (void)volume(v.shape);
        const auto& dtype = value.at("dtype").as_string();
        v.integer = dtype == "i64";
        require(dtype == "f32" || (v.integer && v.op == "input"), "unsupported result dtype");
        const auto& attrs = value.at("attrs");
        if (version == 3 && (v.op == "cond" || v.op == "scan")) {
            auto check_region = [&](const char* key) {
                require(integer(attrs.at(key).at("version")) == version, "region is missing compiled instructions");
            };
            if (v.op == "scan") check_region("body");
            else {
                check_region("then");
                check_region("else");
            }
        }
        const Shape expected = infer(v, attrs, p, symbols, depth);
        require(expected == v.shape, std::format("value {} ({}) expects {}, got {}", id, v.op,
                                                shape_str(expected), shape_str(v.shape)));
        if (v.op == "input") p.inputs.push_back(id);
        if (v.op == "state") p.states.emplace(v.name, id);
        if (v.op == "param") p.parameters.emplace(v.name, id);
        p.values.push_back(std::move(v));
    }
    auto results = [&](const json::Value& values, auto& dest) {
        object(values);
        for (size_t i = 0; i < values.keys.size(); ++i) {
            check_name(values.keys[i]);
            const int64_t id = integer(values.values[i]);
            require(id >= 0 && id < std::ssize(p.values) && !p.values[id].integer, "invalid output reference");
            dest.emplace(values.keys[i], id);
            p.values[id].last_use = std::ssize(p.values);
        }
    };
    results(root.at("outputs"), p.outputs);
    results(root.at("state"), p.updates);
    require(!p.outputs.empty(), "missing output");
    require(p.states.size() == p.updates.size(), "expected one update per state");
    // State updates must remain compatible with each other on the next
    // call. For instance, keys and values sharing a history dimension
    // cannot grow by different lengths.
    Symbols next;
    for (const auto& [key, id] : p.states) {
        require(p.updates.contains(key), "missing state update " + key);
        const auto& update = p.values[p.updates.at(key)];
        const auto& shape = p.values[id].shape;
        if (shape != update.shape)
            require(update.op == "concat" && update.inputs.front() == id && shape[update.axis] < 0,
                    "incompatible state update " + key);
        for (size_t i = 0; i < shape.size(); ++i) {
            if (shape[i] > 0) continue;
            const auto& terms = symbols.at(update.shape[i]);
            const auto [it, fresh] = next.emplace(shape[i], terms);
            require(fresh || it->second == terms, "inconsistent state dimensions after update " + key);
        }
    }
    schedule(p, choices);
    p.reverse = version == 3 ? read_reverse(root.at("reverse"), differentiate(p)) : differentiate(p);
    return p;
}

}  // namespace

ProgramIR bind_ir(const json::Value& root, const CheckpointSchema* schema, bool promote) {
    auto graph = parse(root, 0);
    if (const auto* decoder = root.find("transformer")) {
        graph.transformer = recognize_decoder(graph);
        require(graph.transformer && can_bind_decoder(graph, *graph.transformer), "invalid transformer regions");
        const auto& plan = *graph.transformer;
        auto check_ports = [](const json::Value& value, const Ports& ports) {
            object(value);
            require(value.keys.size() == ports.size(), "invalid transformer region size");
            for (const auto& [name, id] : ports)
                require(integer(value.at(name)) == id, "invalid transformer binding for " + name);
        };
        fields(*decoder, {"ports", "layers"});
        check_ports(decoder->at("ports"), plan.ports);
        const auto& layers = decoder->at("layers");
        require(layers.is_array() && layers.array.size() == plan.layers.size(), "invalid transformer layer count");
        for (size_t i = 0; i < plan.layers.size(); ++i) check_ports(layers.array[i], plan.layers[i].ports);
    } else if (promote && integer(root.at("version")) == 2) {
        auto decoder = recognize_decoder(graph);
        if (decoder && can_bind_decoder(graph, *decoder)) graph.transformer = std::move(decoder);
    }
    if (schema) {
        for (const auto& [key, i] : graph.parameters) {
            const auto w = schema->weights.find(key);
            require(w != schema->weights.end(), "missing parameter " + key);
            require(w->second == graph.values[i].shape, "wrong shape for " + key);
        }
        require(!schema->integer_weights && schema->weights.size() == graph.parameters.size(),
                "unexpected parameter in graph checkpoint");
    }
    return graph;
}

void verify_program(const json::Value& root) { (void)bind_ir(root); }

}  // namespace tfi::detail

void tfi::verify_program(const std::string& text) { detail::verify_program(json::parse(text)); }
