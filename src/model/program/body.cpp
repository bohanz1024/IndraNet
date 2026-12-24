// Verify open blocks from their operand types and effects. A block must be
// safe to run on packed rows, or on a suffix after reusing a cached prefix.
#include "model/program/program.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>

namespace tfi::detail {
namespace {

void require(bool ok, const std::string& message) {
    if (!ok) throw std::invalid_argument("TFI program: " + message);
}

void dimensions(const Shape& shape, bool parameter = false) {
    require(shape.size() <= 32 && std::ranges::all_of(shape,
                                                      [&](auto d) {
                                                          return (d > 0 && d <= std::numeric_limits<int>::max()) ||
                                                                 (!parameter && (d == -1 || d == -2));
                                                      }),
            "invalid tensor extent");
    require(std::ranges::count(shape, -1) <= 1 && std::ranges::count(shape, -2) <= 1, "duplicate dynamic axis");
    check_volume(shape);
}

// A reshape may split or merge feature axes, but may never mix two rows
// (or two keys). A volume check on its own does not establish that.
Shape boundaries(const Shape& shape) {
    Shape axes;
    int64_t stride = 1;
    for (auto d : shape) {
        if (d < 0) axes.insert(axes.end(), {d, stride});
        else stride *= d;
    }
    return axes;
}

}  // namespace

void verify_body(DecoderProgram& signature, const DecoderProgram& p, const ModelConfig& c, int64_t end,
                 std::set<std::string>& ports) {
    const int64_t pre = signature.entries.back(), layer = std::ssize(signature.entries) - 1;
    const auto& values = p.values;
    const auto prefix = std::format("blocks.{}.", layer);
    const auto attn = prefix + "attn.hook_";
    const Shape q{c.n_heads, -1, c.head_dim()}, kv{c.kv_heads(), -1, c.head_dim()};
    const Shape pattern{c.n_heads, -1, -2}, z{-1, c.n_heads, c.head_dim()};
    std::pair<int64_t, int64_t> state{-1, -1};
    Shape uses(end - pre);
    int64_t fused = -1;
    for (int64_t i = pre + 1; i < end; ++i) {
        const auto& v = values[i];
        const auto& t = v.tensor;
        const auto& op = t.op;
        require(v.layer == layer && v.dtype == "f32", "invalid tensor layer or type");
        dimensions(v.shape);
        require((op == "activate" || op == "normalize" || t.mode.empty()) && (op == "transpose" || t.axes.empty()) &&
                    (op == "slice" || (!t.start && !t.stop)) && (op == "rope" || t.fraction == 1) &&
                    (op == "attention" || op == "concat" || op == "softmax" || op == "slice" || op == "mean" ||
                     op == "sum" || !t.axis) &&
                    (op == "rope" || op == "attention" || op == "normalize" || op == "scale" || op == "causal_mask" ||
                     op == "softcap" || !t.number),
                "unexpected attribute on " + op);
        std::vector<Shape> args;
        for (auto j : v.inputs) {
            require(j >= pre && j < i, "invalid operand in block " + prefix);
            args.push_back(values[j].shape);
            ++uses[j - pre];
        }
        if (op == "linear" || op == "normalize" || op == "parameter") {
            require(op == "parameter" ? args.empty() && v.weights.size() == 1 : args.size() == 1,
                    "invalid parameter operands");
            for (const auto& w : v.weights) {
                require(!w.empty() && w.find('\0') == std::string::npos && p.weights.contains(w), "invalid parameter");
                const auto& s = p.weights.at(w);
                dimensions(s, true);
                const auto [it, added] = signature.weights.emplace(w, s);
                require(added || it->second == s, "conflicting parameter " + w);
                args.push_back(s);
            }
        } else require(v.weights.empty(), "unexpected parameter");
        Shape expected;
        if (op == "parameter") expected = args.front();
        else if (op == "attention") {
            require(args == std::vector<Shape>{q, kv, kv} && state.first < 0 && state.second < 0 &&
                        t.axis == c.sliding_window.value_or(0) && v.port.empty() && c.attn_scale &&
                        t.number == *c.attn_scale && std::isfinite(float(t.number)) && float(t.number) > 0,
                    "invalid attention region");
            for (const auto* key : {"q", "k", "v", "pattern", "z"})
                require(ports.insert(attn + key).second, "duplicate attention observation");
            state = {v.inputs[1], v.inputs[2]};
            fused = i;
            expected = z;
        } else if (op == "history_k" || op == "history_v") {
            const bool key = op == "history_k";
            auto& slot = key ? state.first : state.second;
            require(slot < 0 && args == std::vector<Shape>{kv} && values[v.inputs[0]].port == attn + (key ? "k" : "v"),
                    "invalid KV update");
            slot = v.inputs[0];
            expected = {c.kv_heads(), -2, c.head_dim()};
        } else {
            require(op != "embedding", "unexpected token lookup inside block");
            if (op == "rope") {
                require(args.size() == 1 && args[0].size() == 3 && args[0][1] == -1, "invalid rotary rows");
                args.push_back({-1});
            }
            expected = tensor_shape(t, args, v.shape);
            if (op == "reshape") require(boundaries(args[0]) == boundaries(expected), "reshape mixes token rows");
            if (op == "sum" || op == "mean" || op == "softmax") {
                if (args[0][t.axis] < 0)
                    require(op == "softmax" && args[0] == pattern && t.axis == 2 &&
                                values[v.inputs[0]].tensor.op == "causal_mask",
                            "unsafe reduction across tokens");
            }
            if (op == "causal_mask") require(expected == pattern, "invalid attention mask");
            if (op == "matmul" && args[0].back() < 0) {
                auto j = v.inputs[0];
                while (values[j].tensor.op == "reshape") j = values[j].inputs[0];
                require(args[0].back() == -2 && values[j].tensor.op == "softmax" && values[j].tensor.axis == 2 &&
                            values[j].shape == pattern,
                        "unmasked cross-token product");
            }
        }
        require(expected == v.shape, "invalid result shape for " + op);
        const auto& name = v.port;
        if (name.empty()) continue;
        require(name.find('\0') == std::string::npos && ports.insert(name).second &&
                    (!name.starts_with("blocks.") || name.starts_with(prefix)) && name != "hook_embed" &&
                    name != "hook_pos_embed" && name != "hook_final" && name != prefix + "hook_resid_pre" &&
                    name != prefix + "hook_resid_post",
                "invalid or duplicate observation " + name);
        if (name == attn + "q") require(expected == q, "invalid query");
        else if (name == attn + "k" || name == attn + "v") require(expected == kv, "invalid KV");
        else if (name == attn + "pattern")
            require(expected == pattern && op == "softmax" && t.axis == 2, "invalid attention probabilities");
        else if (name == attn + "z") require(expected == z, "invalid context");
        else
            require(!name.ends_with("attn.hook_q") && !name.ends_with("attn.hook_k") &&
                        !name.ends_with("attn.hook_v") && !name.ends_with("hook_pattern") && !expected.empty() &&
                        expected.front() == -1 && std::ranges::find(expected, -2) == expected.end(),
                    "observations need a leading row axis");
    }
    require((state.first < 0) == (state.second < 0), "incomplete KV pair");
    if (fused >= 0)
        for (auto j : values[fused].inputs) require(uses[j - pre] == 1, "attention fusion would hide a shared input");
    for (int64_t i = pre; i + 1 < end; ++i) require(uses[i - pre] > 0, "unused block operand");
    require(values[end - 1].shape == values[pre].shape, "block result must be a residual");
    signature.state.push_back(state);
}

}  // namespace tfi::detail
