// Execute the compiler's VJP schedule. A branch or loop owns the frames it
// actually ran, so callbacks and state updates are never repeated.
#include "model/program/execution.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "model/transformer/ops.h"

namespace tfi::detail::program {

Tensor& Frame::grad(int64_t id) {
    auto& dx = gradients[id];
    if (dx.empty() && dx.shape.empty()) dx = Tensor(shapes[id]);
    return dx;
}

void Frame::accumulate(int64_t id, Tensor gradient) {
    if (gradient.shape != shapes[id]) throw std::logic_error("TFI graph: inconsistent gradient shape");
    auto& dx = gradients[id];
    if (dx.empty()) dx = std::move(gradient);
    else add_(dx, gradient);
}

void Frame::reverse() {
    const auto& tape = graph.reverse;
    for (int64_t i = 0; i < std::ssize(tape.steps); ++i) {
        const auto& step = tape.steps[i];
        if (!gradients[step.id].empty()) backward(step);
        for (auto id : step.reads)
            if (tape.last_use[id] == i) slots[id].data = {};
        if (graph.values[step.id].name.empty()) gradients[step.id] = {};
        regions[step.id].clear();
    }
}

void Frame::backward(const Adjoint& step) {
    const auto id = step.id;
    const auto& v = graph.values[id];
    const auto& op = step.op;
    const auto& args = step.targets;
    const auto& dy = gradients[id];
    auto arg = [&](size_t j) -> const Tensor& { return slots[step.reads[j]].tensor(); };
    if (op == "identity_vjp" || op == "reshape_vjp") {
        accumulate(args[0], dy.reshape(shapes[args[0]]));
    } else if (op == "embedding_vjp") {
        const auto& ids = slots[step.reads[0]].ids->data;
        auto& dw = grad(args[0]);
        const auto width = dw.size(-1);
        for (size_t i = 0; i < ids.size(); ++i)
            for (int64_t j = 0; j < width; ++j) dw.data[ids[i] * width + j] += dy.data[i * width + j];
    } else if (op == "linear_vjp") {
        const auto& x = arg(0);
        const int64_t in = x.size(-1), out = dy.size(-1);
        const Tensor flat = dy.reshape({-1, out});
        const auto* w = slots[step.reads[1]].weight;
        auto dx = w ? matmul(flat, *w) : matmul(flat, arg(1));
        accumulate(args[0], std::move(dx).reshape(x.shape));
        accumulate(args[1], matmul(transpose2d(flat), x.reshape({-1, in})));
        if (args.size() == 3) {
            auto& db = grad(args[2]);
            for (int64_t i = 0; i < dy.numel(); ++i) db.data[i % out] += dy.data[i];
        }
    } else if (op == "matmul_vjp") {
        product_backward(arg(0), arg(1), dy, grad(args[0]), grad(args[1]));
    } else if (op == "add_vjp" || op == "subtract_vjp" || op == "multiply_vjp" || op == "divide_vjp") {
        const bool saved = !step.reads.empty();
        elementwise_backward(v, saved ? &arg(0) : nullptr, saved ? &arg(1) : nullptr, dy, grad(args[0]), grad(args[1]));
    } else if (op == "activate_vjp") {
        auto derivative = arg(0);
        activation_grad_(derivative, v.mode);
        accumulate(args[0], mul(derivative, dy));
    } else if (op == "normalize_vjp") {
        const bool layernorm = v.mode == "layernorm";
        const auto& x = arg(0);
        const int64_t width = x.size(-1);
        const Tensor unit({width}, 1.f);
        accumulate(args[0], norm_backward(x, dy, args.size() == 1 ? unit : arg(1), layernorm, v.number));
        if (args.size() == 1) return;
        const auto normalized = normalize(x, unit, nullptr, layernorm, v.number);
        auto& dw = grad(args[1]);
        Tensor* db = args.size() == 3 ? &grad(args[2]) : nullptr;
        for (int64_t i = 0; i < dy.numel(); ++i) {
            dw.data[i % width] += dy.data[i] * normalized.data[i];
            if (db) db->data[i % width] += dy.data[i];
        }
    } else if (op == "scale_vjp") {
        accumulate(args[0], scale(dy, v.number));
    } else if (op == "softcap_vjp") {
        const auto& x = arg(0);
        const float cap = v.number;
        Tensor dx = dy;
        for (int64_t i = 0; i < dx.numel(); ++i) {
            const float t = std::tanh(x.data[i] / cap);
            dx.data[i] *= 1.f - t * t;
        }
        accumulate(args[0], std::move(dx));
    } else if (op == "sum_vjp" || op == "mean_vjp" || op == "softmax_vjp") {
        accumulate(args[0], reduce_backward(v, shapes[args[0]], step.reads.empty() ? nullptr : &arg(0), dy));
    } else if (op == "transpose_vjp") {
        Shape inverse(v.axes.size());
        for (size_t i = 0; i < v.axes.size(); ++i) inverse[v.axes[i]] = i;
        accumulate(args[0], permute(dy, inverse));
    } else if (op == "slice_vjp") {
        Tensor dx(shapes[args[0]]);
        slice_copy(dx, dy, v.axis, v.start, true);
        accumulate(args[0], std::move(dx));
    } else if (op == "concat_vjp") {
        int64_t start = 0;
        for (auto src : args) {
            Tensor dx(shapes[src]);
            slice_copy(dx, dy, v.axis, start, false);
            start += dx.shape[v.axis];
            accumulate(src, std::move(dx));
        }
    } else if (op == "causal_mask_vjp" || op == "rope_vjp") {
        Tensor dx = dy;
        if (op == "causal_mask_vjp") mask(dx, v.number, 0.f);
        else rotate(dx, v, *slots[step.reads[0]].ids, true);
        accumulate(args[0], std::move(dx));
    } else if (op == "select_vjp") {
        accumulate(args[slots[step.reads[0]].ids->data[0] ? 0 : 1], dy);
    } else if (op == "last_vjp") {
        Tensor dx(shapes[args[0]]);
        std::ranges::copy(dy.data, dx.data.end() - dy.numel());
        accumulate(args[0], std::move(dx));
    } else if (op == "cond_vjp" || op == "scan_vjp") {
        const bool scan = op == "scan_vjp";
        Tensor carry, sequence;
        if (scan) {
            carry = Tensor(shapes[args[1]]);
            sequence = Tensor(shapes[args[0]]);
        }
        for (size_t t = regions[id].size(); t-- > 0;) {
            Frame& body = *regions[id][t];
            const auto result = body.graph.outputs.begin()->second;
            const auto& formals = body.graph.inputs;
            if (scan) {
                for (int64_t i = 0; i < carry.numel(); ++i) carry.data[i] += dy.data[t * carry.numel() + i];
                body.accumulate(result, std::move(carry));
            } else body.accumulate(result, dy);
            body.reverse();
            if (scan) {
                const auto& dx = body.grad(formals[0]);
                std::ranges::copy(dx.data, sequence.ptr() + t * dx.numel());
                carry = std::move(body.grad(formals[1]));
            }
            size_t next = scan ? 2 : 0;
            for (size_t j = next; j < formals.size(); ++j) {
                if (body.graph.values[formals[j]].integer) continue;
                accumulate(args[next++], std::move(body.grad(formals[j])));
            }
        }
        if (scan) {
            accumulate(args[0], std::move(sequence));
            accumulate(args[1], std::move(carry));
        }
    } else throw std::logic_error("TFI graph: missing adjoint for " + op);
}

}  // namespace tfi::detail::program
