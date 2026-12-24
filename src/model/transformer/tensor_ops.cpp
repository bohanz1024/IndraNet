#include "model/transformer/tensor_ops.h"

#include <algorithm>
#include <functional>
#include <limits>
#include <stdexcept>

#include "model/transformer/impl.h"
#include "model/transformer/ops.h"
#include "support/half.h"

namespace tfi::detail {
namespace {

// Map a flat result index to an operand. Zero strides broadcast dimensions.
// A permutation just reorders the input strides.
struct Index {
    const Shape& shape;
    Shape strides;

    Index(const Shape& result, const Shape& source, const Shape* axes = nullptr) : shape(result) {
        if (!axes && result == source) return;
        strides.resize(result.size());
        int64_t stride = 1;
        for (size_t i = source.size(); i-- > 0;) {
            if (source[i] != 1) strides[result.size() - source.size() + i] = stride;
            stride *= source[i];
        }
        if (axes) {
            const auto original = strides;
            for (size_t i = 0; i < axes->size(); ++i) strides[i] = original[(*axes)[i]];
        }
    }

    int64_t operator()(int64_t i) const {
        if (strides.empty()) return i;
        int64_t pos = 0;
        for (size_t j = shape.size(); j-- && i;) {
            pos += i % shape[j] * strides[j];
            i /= shape[j];
        }
        return pos;
    }
};

Tensor permute(const Tensor& x, const Shape& axes) {
    if (axes.size() == 2 && axes[0] == 1) return transpose2d(x);
    if (axes.size() == 3 && axes[0] == 1 && axes[1] == 0)
        return split_heads(x.ptr(), x.shape[0], x.shape[1], x.shape[2]);
    Shape shape;
    for (auto axis : axes) shape.push_back(x.shape[axis]);
    const Index src(shape, x.shape, &axes);
    Tensor out(shape);
    for (int64_t i = 0; i < out.numel(); ++i) out.data[i] = x.data[src(i)];
    return out;
}

template <class Function>
void each_matrix(const Tensor& a, const Tensor& b, const Shape& shape, Function fn) {
    if (a.empty() || b.empty()) return;
    const Shape batch(shape.begin(), shape.end() - 2);
    const Index ai(batch, Shape(a.shape.begin(), a.shape.end() - 2));
    const Index bi(batch, Shape(b.shape.begin(), b.shape.end() - 2));
    const auto m = a.size(-2), k = a.size(-1), n = b.size(-1);
    const int64_t count = shape_numel(batch);
    for (int64_t i = 0; i < count; ++i) fn(m, n, k, ai(i) * m * k, bi(i) * k * n, i * m * n);
}

Tensor binary(const std::string& op, const Tensor& a, const Tensor& b, const Shape& shape) {
    if (a.shape == b.shape) {
        if (op == "add") return add(a, b);
        if (op == "subtract") return sub(a, b);
        if (op == "multiply") return mul(a, b);
    }
    const Index ai(shape, a.shape), bi(shape, b.shape);
    Tensor out(shape);
    auto apply = [&](auto f) {
        for (int64_t i = 0; i < out.numel(); ++i) out.data[i] = f(a.data[ai(i)], b.data[bi(i)]);
    };
    if (op == "add") apply(std::plus<>());
    else if (op == "subtract") apply(std::minus<>());
    else if (op == "multiply") apply(std::multiplies<>());
    else if (op == "divide") apply(std::divides<>());
    else throw std::logic_error("unknown binary operation " + op);
    return out;
}

void binary_backward(const std::string& op, const Tensor& a, const Tensor& b, const Tensor& dy, Tensor& da,
                     Tensor& db) {
    const Index ai(dy.shape, a.shape), bi(dy.shape, b.shape);
    auto apply = [&](auto f) {
        for (int64_t i = 0; i < dy.numel(); ++i) {
            const auto x = ai(i), y = bi(i);
            const auto [dl, dr] = f(a.data[x], b.data[y], dy.data[i]);
            da.data[x] += dl;
            db.data[y] += dr;
        }
    };
    if (op == "add") apply([](float, float, float d) { return std::pair(d, d); });
    else if (op == "subtract") apply([](float, float, float d) { return std::pair(d, -d); });
    else if (op == "multiply") apply([](float x, float y, float d) { return std::pair(d * y, d * x); });
    else if (op == "divide") apply([](float x, float y, float d) { return std::pair(d / y, -d / y * (x / y)); });
    else throw std::logic_error("unknown binary operation " + op);
}

int64_t inner_size(const Shape& shape, int64_t axis) {
    return shape_numel(Shape(shape.begin() + axis + 1, shape.end()));
}

// Traverse the axis in rows, with a single scratch row for strided softmax.
// Reverse mode recomputes probabilities from the input, before any output edit.
Tensor reduce(const TensorOp& v, const Tensor& x, const Shape& shape, const Tensor* dy = nullptr) {
    const int64_t n = x.shape[v.axis], inner = inner_size(x.shape, v.axis);
    const bool softmax = v.op == "softmax", mean = v.op == "mean";
    Tensor out(shape);
    if (!n) {
        if (mean) std::ranges::fill(out.data, std::numeric_limits<float>::quiet_NaN());
        return out;
    }
    std::vector<float> scratch(softmax && inner != 1 ? n : 0);
    for (int64_t i = 0; i < x.numel() / n; ++i) {
        const auto begin = i / inner * n * inner + i % inner;
        if (softmax) {
            auto row = inner == 1 ? std::span<float>(out.ptr() + begin, n) : std::span<float>(scratch);
            for (int64_t j = 0; j < n; ++j) row[j] = x.data[begin + j * inner];
            softmax_(row);
            if (dy) {
                double dot = 0;
                for (int64_t j = 0; j < n; ++j) dot += double(row[j]) * dy->data[begin + j * inner];
                for (int64_t j = 0; j < n; ++j) row[j] *= dy->data[begin + j * inner] - dot;
            }
            if (inner != 1)
                for (int64_t j = 0; j < n; ++j) out.data[begin + j * inner] = row[j];
        } else if (dy) {
            const float d = mean ? dy->data[i] / n : dy->data[i];
            for (int64_t j = 0; j < n; ++j) out.data[begin + j * inner] = d;
        } else {
            double sum = 0;
            for (int64_t j = 0; j < n; ++j) sum += x.data[begin + j * inner];
            out.data[i] = static_cast<float>(mean ? sum / n : sum);
        }
    }
    return out;
}

// Copy a slice either into a larger tensor or out of it.
void slice_copy(Tensor& dst, const Tensor& src, int64_t axis, int64_t start, bool insert) {
    const auto width = insert ? src.shape[axis] : dst.shape[axis];
    const auto capacity = insert ? dst.shape[axis] : src.shape[axis];
    if (start < 0 || start > capacity - width) throw std::out_of_range("slice exceeds tensor dimension");
    if (dst.empty() || src.empty()) return;
    const auto inner = inner_size(src.shape, axis);
    const int64_t from = src.shape[axis] * inner, to = dst.shape[axis] * inner;
    for (int64_t i = 0; i < src.numel() / from; ++i)
        std::copy_n(src.ptr() + i * from + (insert ? 0 : start * inner), width * inner,
                    dst.ptr() + i * to + (insert ? start * inner : 0));
}

void mask(Tensor& x, int64_t window, float fill, const RowBatch* batch = nullptr) {
    const int64_t rows = x.size(-2), keys = x.size(-1);
    if (rows > keys) throw std::invalid_argument("causal mask requires at least one key per query position");
    if (x.empty()) return;
    if (batch && batch->start.size() <= 1) batch = nullptr;  // a single matrix determines its own prefix
    if (batch && (batch->rows() != rows || batch->keys() != keys))
        throw std::invalid_argument("causal mask shape does not match the packed history");
    int64_t base = 0;
    for (size_t s = 0; s < (batch ? batch->start.size() : 1); ++s) {
        const auto prefix = batch ? batch->start[s] : keys - rows;
        const auto len = batch ? batch->len[s] : rows, offset = batch ? batch->offset[s] : 0;
        for (int64_t h = 0; h < x.numel() / (rows * keys); ++h)
            for (int64_t r = 0; r < len; ++r) {
                const int64_t end = base + prefix + r + 1;
                float* row = x.ptr() + ((h * rows + offset + r) * keys);
                std::fill(row, row + (window ? std::max(base, end - window) : base), fill);
                std::fill(row + end, row + keys, fill);
            }
        base += prefix + len;
    }
}

void rotate(Tensor& x, const TensorOp& v, const RowBatch* batch, bool backward) {
    ModelConfig c;
    c.d_head = x.size(-1);
    c.rope_theta = v.number;
    c.rope_fraction = v.fraction;
    std::vector<int64_t> positions;
    if (batch) {
        if (batch->rows() != x.shape[1]) throw std::invalid_argument("RoPE position count mismatch");
        positions.reserve(batch->rows());
        for (size_t s = 0; s < batch->start.size(); ++s)
            for (int64_t r = 0; r < batch->len[s]; ++r) positions.push_back(batch->start[s] + r);
    }
    apply_rope_(x, c, backward, batch ? &positions : nullptr);
}

}  // namespace

Tensor history(const Tensor& current, const RowBatch& batch, int64_t layer, bool values) {
    const int64_t rows = batch.rows(), keys = batch.keys();
    if (current.dim() != 3 || current.shape[1] != rows) throw std::invalid_argument("K/V rows do not match the batch");
    if (rows == keys) return current;
    const auto heads = current.shape[0], width = current.shape[2];
    Tensor out({heads, keys, width});
    int64_t base = 0;
    for (size_t s = 0; s < batch.start.size(); ++s) {
        const auto prefix = batch.start[s], len = batch.len[s];
        KVRef past;
        if (prefix) {
            const auto& pair = batch.state.at(s, layer);
            past = values ? pair.v : pair.k;
            if (past.empty() || past.T < prefix || past.H != heads || past.D != width)
                throw std::invalid_argument("missing or incompatible K/V prefix");
        }
        for (int64_t h = 0; h < heads; ++h) {
            float* dst = out.ptr() + (h * keys + base) * width;
            const auto start = h * past.T * width;
            if (past.h) halves_to_floats(past.h + start, dst, prefix * width);
            else if (past.f) std::copy_n(past.f + start, prefix * width, dst);
            std::copy_n(current.ptr() + (h * rows + batch.offset[s]) * width, len * width, dst + prefix * width);
        }
        base += prefix + len;
    }
    return out;
}

void pattern(Tensor& probabilities, const std::string& name, const RowBatch& batch, const Hooks* hooks) {
    if (!hooks || hooks->empty()) return;
    const int64_t rows = batch.rows(), keys = batch.keys();
    if (probabilities.dim() != 3 || probabilities.shape[1] != rows || probabilities.shape[2] != keys)
        throw std::invalid_argument("attention pattern does not match the packed history");
    const auto heads = probabilities.shape[0];
    const auto observers = hooks->pattern_rows(name);
    const bool whole = (batch.whole || batch.cached) && hooks->matches_unmasked(name);
    int64_t base = 0;
    for (int64_t s = 0; s < std::ssize(batch.start); ++s) {
        const auto start = batch.start[s], len = batch.len[s], count = start + len;
        const auto masked = masked_keys(hooks, name, s, start, len, heads);
        auto row = [&](int64_t h, int64_t r) {
            return probabilities.ptr() + ((h * rows + batch.offset[s] + r) * keys + base);
        };
        // Row observers see the masks, independently of registration order,
        // but neither see nor modify other whole-pattern interventions.
        for (const auto& observer : observers) {
            if (observer.segment >= 0 && observer.segment != s) continue;
            Shape pick;
            for (auto pos : *observer.positions)
                if (pos >= start && pos < count) pick.push_back(pos - start);
            const auto n = std::ssize(pick);
            Tensor selected({heads, n, count});
            for (int64_t i = 0; i < n; ++i) {
                for (int64_t h = 0; h < heads; ++h)
                    std::copy_n(row(h, pick[i]), count, selected.ptr() + (h * n + i) * count);
                for (const auto& m : masked)
                    if (m.row == pick[i]) {
                        auto* dst = selected.ptr() + (m.head * n + i) * count;
                        std::fill(dst + m.k0, dst + m.k1, 0.f);
                    }
            }
            (*observer.fn)(name, selected);
        }
        if (!whole)
            for (const auto& m : masked) std::fill(row(m.head, m.row) + m.k0, row(m.head, m.row) + m.k1, 0.f);
        base += count;
    }
    if (whole) {
        hook(hooks, name, probabilities);  // ordered callbacks and masks on one sequence
        if (probabilities.shape != Shape{heads, rows, keys}) throw std::runtime_error(name + ": hook changed shape");
    }
}

Tensor evaluate(const TensorOp& v, std::span<const Tensor* const> args, const Shape& result, const TransformerModel& m,
                const std::vector<std::string>& weights, const RowBatch* batch) {
    const auto& op = v.op;
    if (op == "parameter") return m.weight(weights[0]).to_tensor();
    const auto& x = *args[0];
    if (op == "identity") return x;
    if (op == "reshape") return x.reshape(result);
    if (op == "transpose") return permute(x, v.axes);
    if (op == "linear") return project(m, x, weights[0], weights.size() == 2 ? weights[1] : "", batch);
    if (op == "normalize") {
        const auto* bias = weights.size() == 2 ? &m.weight(weights[1]).f32() : nullptr;
        if (weights.empty()) return normalize(x, Tensor({x.size(-1)}, 1.f), nullptr, v.mode == "layernorm", v.number);
        return normalize(x, m.weight(weights[0]).f32(), bias, v.mode == "layernorm", v.number);
    }
    if (op == "scale") return scale(x, v.number);
    if (op == "softmax" || op == "sum" || op == "mean") return reduce(v, x, result);
    if (op == "matmul") {
        const auto& b = *args[1];
        Tensor out(result);
        each_matrix(x, b, result, [&](auto m, auto n, auto k, auto i, auto j, auto z) {
            gemm(false, m, n, k, x.ptr() + i, k, b.ptr() + j, n, out.ptr() + z, n);
        });
        return out;
    }
    if (op == "slice" || op == "concat") {
        Tensor out(result);
        int64_t start = v.start;
        for (const auto* src : args) {
            slice_copy(out, *src, v.axis, start, op == "concat");
            start += src->shape[v.axis];
        }
        return out;
    }
    if (args.size() == 2) return binary(op, x, *args[1], result);
    Tensor out = x;
    if (op == "activate") activate_(out, v.mode);
    else if (op == "softcap") {
        const float cap = v.number;
        for (float& y : out.data) y = cap * vm::tanh(y / cap);
    } else if (op == "causal_mask") mask(out, v.number, -std::numeric_limits<float>::infinity(), batch);
    else if (op == "rope") rotate(out, v, batch, false);
    else throw std::logic_error("unknown tensor operation " + op);
    return out;
}

std::vector<Tensor> differentiate(const TensorOp& v, std::span<const Tensor* const> args, const Tensor& dy,
                                  const TransformerModel& m, const std::vector<std::string>& weights) {
    const auto& op = v.op;
    std::vector<Tensor> gradients;
    if (op == "parameter") return gradients;
    gradients.reserve(args.size());
    const auto& x = *args[0];
    if (op == "slice" || op == "concat") {
        int64_t start = v.start;
        for (const auto* arg : args) {
            auto& dx = gradients.emplace_back(arg->shape);
            slice_copy(dx, dy, v.axis, start, op == "slice");
            start += arg->shape[v.axis];
        }
    } else if (args.size() == 2) {
        const auto& b = *args[1];
        auto& dx = gradients.emplace_back(x.shape);
        auto& db = gradients.emplace_back(b.shape);
        if (op == "matmul") {
            // Accumulate any repeated batch dimensions on both operands.
            std::vector<float> transposed(x.size(-2) * x.size(-1));
            each_matrix(x, b, dy.shape, [&](auto m, auto n, auto k, auto i, auto j, auto z) {
                gemm(true, m, k, n, dy.ptr() + z, n, b.ptr() + j, n, dx.ptr() + i, k, true);
                for (int64_t r = 0; r < m; ++r)
                    for (int64_t c = 0; c < k; ++c) transposed[c * m + r] = x.data[i + r * k + c];
                gemm(false, k, n, m, transposed.data(), m, dy.ptr() + z, n, db.ptr() + j, n, true);
            });
        } else binary_backward(op, x, b, dy, dx, db);
    } else if (op == "identity" || op == "reshape") gradients.push_back(dy.reshape(x.shape));
    else if (op == "scale") gradients.push_back(scale(dy, v.number));
    else if (op == "transpose") {
        Shape inverse(v.axes.size());
        for (size_t i = 0; i < v.axes.size(); ++i) inverse[v.axes[i]] = i;
        gradients.push_back(permute(dy, inverse));
    } else if (op == "linear") {
        const auto& w = m.weight(weights[0]);
        if (dy.dim() == 2) gradients.push_back(matmul(dy, w));
        else gradients.push_back(matmul(dy.reshape({-1, dy.size(-1)}), w).reshape(x.shape));
    } else if (op == "normalize") {
        const bool layernorm = v.mode == "layernorm";
        if (weights.empty()) gradients.push_back(norm_backward(x, dy, Tensor({x.size(-1)}, 1.f), layernorm, v.number));
        else gradients.push_back(norm_backward(x, dy, m.weight(weights[0]).f32(), layernorm, v.number));
    } else if (op == "softmax" || op == "sum" || op == "mean") gradients.push_back(reduce(v, x, x.shape, &dy));
    else if (op == "activate") {
        auto& dx = gradients.emplace_back(x);
        activation_grad_(dx, v.mode);
        for (int64_t i = 0; i < dx.numel(); ++i) dx.data[i] *= dy.data[i];
    } else {
        auto& dx = gradients.emplace_back(dy);
        if (op == "softcap") {
            const float cap = v.number;
            for (int64_t i = 0; i < dx.numel(); ++i) {
                const float t = vm::tanh(x.data[i] / cap);
                dx.data[i] *= 1.f - t * t;
            }
        } else if (op == "causal_mask") mask(dx, v.number, 0.f);
        else if (op == "rope") rotate(dx, v, nullptr, true);
        else throw std::logic_error("unknown tensor pullback " + op);
    }
    return gradients;
}

}  // namespace tfi::detail
