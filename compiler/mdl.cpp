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
        const bool expected = (op == "embedding" && i == 0) || (op == "rope" && i == 1);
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
    if (op == "add" || op == "multiply") {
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
    if (op == "softmax") {
        arity(1);
        fields(attrs, {"axis"});
        get_axis();
        return shape(0);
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
    throw std::invalid_argument("MDL: unknown operation " + op);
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
        (void)volume(v.shape);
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
