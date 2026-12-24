#include "mdl.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <set>
#include <stdexcept>
#include <string_view>

namespace tfi::compiler {
namespace {

void require(bool test, const std::string& message) {
    if (!test) throw std::invalid_argument("MDL: " + message);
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

int64_t axis(int64_t n, const Shape& shape) {
    if (n < 0) n += std::ssize(shape);
    require(n >= 0 && n < std::ssize(shape), "axis out of range");
    return n;
}

using detail::Symbols;

// All operand IDs have already been checked for dominance. Infer the result
// from its operands and attributes independently of the declared result type.
Shape infer(Value& v, const json::Value& attrs, const Graph& graph, Symbols& symbols) {
    const auto& op = v.op;
    const size_t n = v.inputs.size();
    auto arity = [&](size_t count) { require(n == count, "invalid operand count for " + op); };
    auto arg = [&](size_t i) -> const Value& { return graph.values[v.inputs.at(i)]; };
    auto shape = [&](size_t i) -> const Shape& { return arg(i).shape; };
    auto get_axis = [&] { v.axis = axis(integer(attrs.at("axis")), shape(0)); };
    if (op == "input" || op == "state" || op == "param") {
        fields(attrs, {});
        arity(0);
        check_name(v.name);
        for (auto d : v.shape)
            if (d < 0) {
                require(op != "param", "dynamic parameter shape");
                require(symbols[d].empty(), "source uses a computed dimension");
            }
        return v.shape;
    }
    for (size_t i = 0; i < n; ++i) {
        const bool expected = ((op == "embedding" || op == "sinusoidal") && i == 0) || (op == "rope" && i == 1);
        require(arg(i).integer == expected, "invalid operand dtype for " + op);
    }
    if (op == "residual") {
        fields(attrs, {"parallel"});
        arity(1);
        require(shape(0).size() == 2 && v.name.ends_with(".hook_resid_pre"), "invalid residual entry");
        v.mode = attrs.at("parallel").as_bool() ? "parallel" : "sequential";
        return shape(0);
    }
    if (op == "sinusoidal") {
        fields(attrs, {"width"});
        arity(1);
        const auto width = integer(attrs.at("width"));
        require(shape(0).size() == 1 && width > 0, "invalid sinusoidal position vectors");
        return {shape(0)[0], width};
    }
    if (op == "alibi") {
        fields(attrs, {});
        arity(1);
        require(shape(0).size() == 3 && shape(0)[0] > 0, "ALiBi expects head-major scores");
        return shape(0);
    }
    if (op == "scale" || op == "softcap" || op == "causal_mask") {
        const char* key = op == "scale" ? "factor" : op == "softcap" ? "cap" : "window";
        fields(attrs, {key});
        v.number = op == "causal_mask" ? integer(attrs.at(key)) : number(attrs.at(key));
    } else if (op == "activate") {
        fields(attrs, {"activation"});
        v.mode = attrs.at("activation").as_string();
    } else if (op == "normalize") {
        fields(attrs, {"norm", "eps"});
        v.mode = attrs.at("norm").as_string();
        v.number = number(attrs.at("eps"));
    } else if (op == "transpose") {
        fields(attrs, {"axes"});
        for (auto a : integers(attrs.at("axes"))) v.axes.push_back(axis(a, shape(0)));
    } else if (op == "softmax" || op == "concat" || op == "sum" || op == "mean") {
        fields(attrs, {"axis"});
        get_axis();
    } else if (op == "slice") {
        fields(attrs, {"axis", "start", "stop"});
        get_axis();
        v.start = integer(attrs.at("start"));
        v.stop = integer(attrs.at("stop"));
    } else if (op == "rope") {
        if (const auto* scaling = attrs.find("scaling")) {
            fields(attrs, {"theta", "fraction", "scaling"});
            object(*scaling);
            v.scaling = RopeScaling::from_json(*scaling);
        } else fields(attrs, {"theta", "fraction"});
        v.number = number(attrs.at("theta"));
        v.fraction = number(attrs.at("fraction"));
    } else fields(attrs, {});
    std::vector<Shape> dims;
    for (size_t i = 0; i < n; ++i) dims.push_back(shape(i));
    return detail::tensor_shape(v, dims, v.shape, &symbols);
}

}  // namespace

Graph parse_mdl(const json::Value& root) {
    fields(root, {"format", "values", "outputs", "state"});
    require(root.at("format").as_string() == "tfi.mdl", "expected an MDL definition");
    const auto& values = root.at("values");
    require(values.is_array() && !values.array.empty(), "missing values");
    Graph p;
    Symbols symbols;
    std::set<std::string> names;
    for (const auto& value : values.array) {
        fields(value, {"op", "inputs", "shape", "dtype", "name", "attrs"});
        const auto id = std::ssize(p.values);
        Value v;
        v.op = value.at("op").as_string();
        v.name = value.at("name").as_string();
        if (!v.name.empty()) {
            check_name(v.name);
            require(names.insert(v.name).second, "duplicate value name " + v.name);
        }
        v.inputs = integers(value.at("inputs"));
        for (auto i : v.inputs) require(i >= 0 && i < id, "operand must refer to a preceding value");
        v.shape = integers(value.at("shape"));
        require(v.shape.size() <= 32 && std::ranges::all_of(v.shape, [](auto d) {
                    return d != 0 && d <= std::numeric_limits<int>::max();
                }), "invalid shape");
        detail::check_volume(v.shape);
        const auto& dtype = value.at("dtype").as_string();
        v.integer = dtype == "i64";
        require(dtype == "f32" || (v.integer && v.op == "input"), "unsupported result dtype");
        const Shape expected = infer(v, value.at("attrs"), p, symbols);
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
        }
    };
    results(root.at("outputs"), p.outputs);
    results(root.at("state"), p.updates);
    require(!p.outputs.empty(), "missing output");
    require(p.states.size() == p.updates.size(), "expected one update per state");
    // Avoid silently discarding a requested observation on a dead branch.
    std::vector<bool> live(p.values.size());
    for (const auto& [_, i] : p.outputs) live[i] = true;
    for (const auto& [_, i] : p.updates) live[i] = true;
    for (auto i = std::ssize(p.values); i-- > 0;) {
        const auto& v = p.values[i];
        if (live[i]) {
            for (auto j : v.inputs) live[j] = true;
        } else require(v.name.empty() || v.op == "input", "unused declaration " + v.name);
    }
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
    return p;
}

}  // namespace tfi::compiler
