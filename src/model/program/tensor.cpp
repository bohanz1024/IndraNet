// Tensor semantics shared by the MDL frontend and the native file verifier.
#include "model/program/tensor.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace tfi::detail {
namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::invalid_argument("tensor: " + message);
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

}  // namespace

void check_volume(const Shape& shape) { (void)volume(shape); }

Shape tensor_shape(const TensorOp& v, const std::vector<Shape>& args, const Shape& result, Symbols* symbols) {
    const auto& op = v.op;
    const auto n = args.size();
    auto arity = [&](size_t k) { require(n == k, "wrong operand count for " + op); };
    auto axis = [&] { require(v.axis >= 0 && v.axis < std::ssize(args.at(0)), "axis out of range"); };
    require(std::isfinite(v.number) && std::abs(v.number) <= std::numeric_limits<float>::max(), "invalid coefficient");
    require(op == "slice" || (!v.start && !v.stop), "unexpected slice bounds");
    if (op == "identity" || op == "scale" || op == "activate" || op == "softcap") {
        arity(1);
        if (op == "activate") {
            static const std::set<std::string> modes{"silu", "relu", "relu2", "gelu", "gelu_tanh", "tanh", "sigmoid"};
            require(modes.contains(v.mode), "unsupported activation");
        }
        if (op == "softcap") require(float(v.number) > 0, "invalid softcap");
        return args[0];
    }
    if (op == "reshape") {
        arity(1);
        require(volume(args[0]) == volume(result), "reshape changes element count");
        return result;
    }
    if (op == "add" || op == "multiply" || op == "subtract" || op == "divide") {
        arity(2);
        return broadcast(args[0], args[1]);
    }
    if (op == "linear" || op == "normalize") {
        require((n == 2 || n == 3 || (op == "normalize" && n == 1)) && !args[0].empty() && args[0].back() > 0,
                "invalid arguments to " + op);
        Shape out = args[0];
        if (op == "linear") {
            require(args[1].size() == 2 && args[1][1] == out.back(), "invalid linear weight shape");
            out.back() = args[1][0];
        } else {
            require(((v.mode == "layernorm" && n >= 2) || (v.mode == "rmsnorm" && n <= 2)) && float(v.number) > 0,
                    "invalid normalization");
            if (n > 1) require(args[1] == Shape{out.back()}, "invalid normalization scale");
        }
        if (n == 3) require(args[2] == Shape{out.back()}, "invalid bias shape");
        return out;
    }
    if (op == "embedding") {
        arity(2);
        require(args[1].size() == 2, "embedding requires a matrix");
        Shape out = args[0];
        out.push_back(args[1][1]);
        return out;
    }
    if (op == "matmul") {
        arity(2);
        auto x = args[0], y = args[1];
        require(x.size() >= 2 && y.size() >= 2 && x.back() == y[y.size() - 2], "invalid matmul operands");
        const auto m = x[x.size() - 2], p = y.back();
        x.resize(x.size() - 2);
        y.resize(y.size() - 2);
        Shape out = broadcast(x, y);
        out.insert(out.end(), {m, p});
        return out;
    }
    if (op == "transpose") {
        arity(1);
        Shape out;
        std::set<int64_t> used;
        for (auto a : v.axes) {
            require(a >= 0 && a < std::ssize(args[0]) && used.insert(a).second, "invalid transpose axis");
            out.push_back(args[0][a]);
        }
        require(out.size() == args[0].size(), "incomplete transpose axes");
        return out;
    }
    if (op == "softmax" || op == "sum" || op == "mean" || op == "slice") {
        arity(1);
        axis();
        auto out = args[0];
        if (op == "slice") {
            require(v.start >= 0 && v.stop > v.start && v.stop <= out[v.axis], "invalid slice bounds");
            out[v.axis] = v.stop - v.start;
        } else if (op != "softmax") out.erase(out.begin() + v.axis);
        return out;
    }
    if (op == "concat") {
        require(n >= 2 && result.size() == args[0].size(), "invalid concat operands");
        axis();
        Shape out = args[0], terms;
        int64_t fixed = 0;
        for (Shape other : args) {
            require(other.size() == out.size(), "concat rank mismatch");
            if (other[v.axis] < 0) terms.push_back(other[v.axis]);
            else fixed += other[v.axis];
            other[v.axis] = out[v.axis];
            require(other == out, "invalid concat operand");
        }
        if (terms.empty()) out[v.axis] = fixed;
        else {
            const auto symbol = result[v.axis];
            require(symbols && symbol < 0, "dynamic concat requires a state update");
            std::ranges::sort(terms);
            terms.push_back(fixed);
            const auto [it, fresh] = symbols->emplace(symbol, terms);
            require(fresh || it->second == terms, "conflicting concat dimension");
            out[v.axis] = symbol;
        }
        return out;
    }
    if (op == "causal_mask") {
        arity(1);
        require(v.number >= 0 && v.number < 0x1p53 && std::floor(v.number) == v.number && args[0].size() >= 2,
                "invalid causal mask");
        return args[0];
    }
    if (op == "rope") {
        arity(2);
        require(args[0].size() == 3 && args[0].back() > 0 && args[1] == Shape{args[0][1]}, "invalid rotary operands");
        require(float(v.number) > 0 && v.fraction > 0 && v.fraction <= 1, "invalid RoPE settings");
        const auto rot = static_cast<int64_t>(args[0].back() * v.fraction);
        require(rot > 0 && rot % 2 == 0, "invalid rotary width");
        return args[0];
    }
    throw std::invalid_argument("unknown tensor instruction " + op);
}

}  // namespace tfi::detail
