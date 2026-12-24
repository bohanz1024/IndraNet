#include "model/transformer/gpu_tensor.h"

#include <algorithm>
#include <limits>

#include "model/transformer/kv.h"

namespace tfi::detail {

GpuAct gpu_act(const std::string& act) {
    if (act == "relu") return GpuAct::Relu;
    if (act == "gelu") return GpuAct::Gelu;
    if (act == "gelu_tanh") return GpuAct::GeluTanh;
    if (act == "silu") return GpuAct::Silu;
    if (act == "tanh") return GpuAct::Tanh;
    if (act == "relu2") return GpuAct::Relu2;
    throw std::runtime_error("unsupported activation " + act);
}

bool DeviceValue::supported() const {
    return shape.size() <= TensorKernel::max_rank && size() > 0 && size() <= std::numeric_limits<int32_t>::max();
}

Tensor DeviceValue::read(Gpu::Seq& seq) const {
    const auto* src = seq.data(slot);
    return Tensor(shape, std::vector<float>(src, src + size()));
}

int TensorRecorder::allocate(int64_t count) const {
    s.reserve(next, count);
    return next++;
}

void TensorRecorder::swap_axes(int x, int dst, int64_t a, int64_t b, int64_t d) const {
    s.reserve(dst, a * b * d);
    s.tensor({"transpose", {a, b, d}, {}, {b, a, d}, {1, 0, 2}}, x, -1, dst);
}

// Pack the readable prefix of each source and the post-intervention current
// values. Prefix reads never include the range written by kv_append, even when
// an overflow repeats the submission.
void TensorRecorder::history(const RowBatch& rows, int prefix, const DeviceValue& x, const DeviceValue& out) const {
    const auto& cache = rows.state.device;
    const auto H = x.shape[0], R = x.shape[1], D = x.shape[2], keys = out.shape[1];
    const bool append = cache && rows.state.update != StateUpdate::discard;
    const int current = append ? allocate(x.size()) : -1;
    if (append) swap_axes(x.slot, current, H, R, D);
    int64_t base = 0;
    for (size_t i = 0; i < rows.start.size(); ++i) {
        const auto past = rows.start[i], len = rows.len[i], off = rows.offset[i];
        const auto start = cache ? cache->base(rows.state.source(i)) : 0;
        for (int64_t h = 0; h < H; ++h) {
            const auto dst = (h * keys + base) * D;
            if (past) {
                const auto src = (h * cache->positions() + start) * D;
                if (cache->half) s.widen(prefix, out.slot, past * D, src, dst);
                else s.copy(prefix, out.slot, past * D, src, dst);
            }
            s.copy(x.slot, out.slot, len * D, (h * R + off) * D, dst + past * D);
        }
        if (append) s.kv_append(current, prefix, len, H, D, cache->positions(), start + past, off, cache->half);
        base += past + len;
    }
}

void TensorRecorder::record(const ProgramValue& v, std::span<const DeviceValue> values,
                            std::span<const int64_t> operands, const DeviceValue& out, const RowBatch& rows, int dst,
                            int dy, int arg) const {
    const auto& op = v.tensor;
    const bool reverse = dy >= 0;
    if (op.op == "parameter") {
        const Tensor w = m.weight(v.weights.front()).to_tensor();
        std::copy_n(w.ptr(), w.numel(), s.data(dst));
        return;
    }

    const auto& x = values[operands.front()];
    const auto n = x.size();
    if (op.op == "identity" || op.op == "reshape" || op.op == "history_k" || op.op == "history_v") {
        s.copy(reverse ? dy : x.slot, dst, n);
    } else if (op.op == "linear") {
        const auto& w = m.weight(v.weights.front());
        const auto count = n / x.shape.back();
        if (reverse) s.linear_t(dy, dst, count, w);
        else s.linear(x.slot, dst, count, w, v.weights.size() == 2 ? &m.weight(v.weights[1]) : nullptr);
    } else if (op.op == "normalize") {
        const auto& w = v.weights.empty() ? Executable::get(m).scales.at(x.shape.back()) : m.weight(v.weights[0]).f32();
        const auto* bias = v.weights.size() == 2 ? &m.weight(v.weights[1]).f32() : nullptr;
        const auto count = n / w.numel();
        const bool center = op.mode == "layernorm";
        if (reverse) s.norm_backward(x.slot, dy, dst, count, w, center, op.number);
        else s.norm(x.slot, dst, count, w, bias, center, op.number);
    } else if (op.op == "activate" && op.mode != "sigmoid") {
        if (reverse) s.act_backward(dy, x.slot, dst, n, gpu_act(op.mode));
        else {
            s.copy(x.slot, dst, n);
            s.activate(dst, n, gpu_act(op.mode));
        }
    } else if (op.op == "rope") {
        const auto H = x.shape[0], R = x.shape[1], D = x.shape[2];
        ModelConfig c;
        c.d_head = D;
        c.rope_theta = op.number;
        c.rope_fraction = op.fraction;
        const auto t = rope_table(c);
        const int freq = allocate(t.rot / 2), a = allocate(n), b = allocate(n);
        std::ranges::copy(t.inv_freq, s.data(freq));
        swap_axes(reverse ? dy : x.slot, a, H, R, D);
        s.rope(a, b, R, H, D, t.rot, freq, meta, reverse, t.factor);
        swap_axes(b, dst, R, H, D);
    } else if (op.op == "concat") {
        int64_t start = 0;
        for (int i = 0; i < std::ssize(operands); ++i) {
            const auto& val = values[operands[i]];
            if (!reverse) s.tensor({"insert", val.shape, {}, out.shape, {}, op.axis, start}, val.slot, -1, dst);
            else if (arg == i) {
                s.tensor({"slice", out.shape, {}, val.shape, {}, op.axis, start}, dy, -1, dst);
                break;
            }
            start += val.shape[op.axis];
        }
    } else {
        TensorKernel k{op.op, x.shape, {}, out.shape, op.axes, op.axis, op.start, static_cast<float>(op.number)};
        int y = -1;
        if (k.op == "activate") k.op = op.mode;
        if (operands.size() == 2) {
            const auto& second = values[operands[1]];
            k.y = second.shape;
            y = second.slot;
        } else if (k.op == "causal_mask") {
            const auto R = rows.rows(), window = static_cast<int64_t>(op.number);
            k.y = {R, 2};
            y = allocate(2 * R);
            auto* ranges = reinterpret_cast<uint32_t*>(s.data(y));
            int64_t base = 0;
            for (size_t i = 0; i < rows.start.size(); ++i) {
                for (int64_t r = 0; r < rows.len[i]; ++r) {
                    const auto end = base + rows.start[i] + r + 1;
                    *ranges++ = window ? std::max(base, end - window) : base;
                    *ranges++ = end;
                }
                base += rows.start[i] + rows.len[i];
            }
        }
        const bool output = reverse && (k.op == "sigmoid" || k.op == "softcap" || k.op == "softmax");
        s.tensor(k, output ? out.slot : x.slot, y, dst, dy, arg);
    }
}

}  // namespace tfi::detail
