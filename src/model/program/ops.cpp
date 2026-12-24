#include "model/program/execution.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "core/gemm.h"
#include "model/transformer/ops.h"

namespace tfi::detail::program {
namespace {

// Strides of a source aligned with its result. Stride zero broadcasts a
// dimension. A permutation uses the same map with its strides reordered.
struct Index {
    const Shape& shape;
    Shape strides;
    bool direct;

    Index(const Shape& output, const Shape& source, const Shape* axes = nullptr)
        : shape(output), strides(output.size()), direct(!axes && output == source) {
        int64_t stride = 1;
        for (size_t i = 0; i < source.size(); ++i) {
            const size_t d = source.size() - 1 - i;
            strides[output.size() - 1 - i] = source[d] == 1 ? 0 : stride;
            stride *= source[d];
        }
        if (axes) {
            const Shape original = strides;
            for (size_t d = 0; d < axes->size(); ++d) strides[d] = original[(*axes)[d]];
        }
    }

    int64_t operator()(int64_t i) const {
        if (direct) return i;
        int64_t result = 0;
        for (size_t j = shape.size(); j-- && i;) {
            result += i % shape[j] * strides[j];
            i /= shape[j];
        }
        return result;
    }
};

int64_t inner_size(const Shape& shape, int64_t axis) {
    return shape_numel(Shape(shape.begin() + axis + 1, shape.end()));
}

template <class Function>
void each_matrix(const Tensor& a, const Tensor& b, const Shape& shape, Function fn) {
    const Shape batch(shape.begin(), shape.end() - 2);
    const Index ai(batch, Shape(a.shape.begin(), a.shape.end() - 2));
    const Index bi(batch, Shape(b.shape.begin(), b.shape.end() - 2));
    const auto m = a.size(-2), k = a.size(-1), n = b.size(-1);
    const int64_t count = shape_numel(batch);
    for (int64_t i = 0; i < count; ++i) fn(m, n, k, ai(i) * m * k, bi(i) * k * n, i * m * n);
}

}  // namespace

Tensor product(const Tensor& a, const Tensor& b, const Shape& shape) {
    Tensor out(shape);
    each_matrix(a, b, shape, [&](auto m, auto n, auto k, auto x, auto y, auto z) {
        gemm(false, m, n, k, a.ptr() + x, k, b.ptr() + y, n, out.ptr() + z, n);
    });
    return out;
}

void product_backward(const Tensor& a, const Tensor& b, const Tensor& dy, Tensor& da, Tensor& db) {
    std::vector<float> transposed(a.size(-2) * a.size(-1));
    each_matrix(a, b, dy.shape, [&](auto m, auto n, auto k, auto x, auto y, auto z) {
        gemm(true, m, k, n, dy.ptr() + z, n, b.ptr() + y, n, da.ptr() + x, k, true);
        for (int64_t i = 0; i < m; ++i)
            for (int64_t j = 0; j < k; ++j) transposed[j * m + i] = a.data[x + i * k + j];
        gemm(false, k, n, m, transposed.data(), m, dy.ptr() + z, n, db.ptr() + y, n, true);
    });
}

Tensor permute(const Tensor& src, const Shape& axes) {
    Shape shape;
    for (auto axis : axes) shape.push_back(src.shape[axis]);
    Tensor out(shape);
    const Index idx(shape, src.shape, &axes);
    for (int64_t i = 0; i < out.numel(); ++i) out.data[i] = src.data[idx(i)];
    return out;
}

Tensor elementwise(const Instruction& v, const Tensor& a, const Tensor& b, const Shape& shape) {
    if (a.shape == b.shape) {
        if (v.op == "add") return add(a, b);
        if (v.op == "subtract") return sub(a, b);
        if (v.op == "multiply") return mul(a, b);
    }
    const Index ai(shape, a.shape), bi(shape, b.shape);
    Tensor out(shape);
    auto apply = [&](auto f) {
        for (int64_t i = 0; i < out.numel(); ++i) out.data[i] = f(a.data[ai(i)], b.data[bi(i)]);
    };
    if (v.op == "add") apply(std::plus<>());
    else if (v.op == "subtract") apply(std::minus<>());
    else if (v.op == "multiply") apply(std::multiplies<>());
    else apply(std::divides<>());
    return out;
}

void elementwise_backward(const Instruction& v, const Tensor* a, const Tensor* b, const Tensor& dy, Tensor& da,
                          Tensor& db) {
    const Index ai(dy.shape, da.shape), bi(dy.shape, db.shape);
    for (int64_t i = 0; i < dy.numel(); ++i) {
        const auto x = ai(i), y = bi(i);
        const float d = dy.data[i];
        if (v.op == "multiply") {
            da.data[x] += d * b->data[y];
            db.data[y] += d * a->data[x];
        } else if (v.op == "divide") {
            const float l = a->data[x], r = b->data[y];
            da.data[x] += d / r;
            db.data[y] -= d * l / (r * r);
        } else {
            da.data[x] += d;
            db.data[y] += v.op == "add" ? d : -d;
        }
    }
}

Tensor reduce(const Instruction& v, const Tensor& x, const Shape& shape) {
    const int64_t n = x.shape[v.axis], inner = inner_size(x.shape, v.axis);
    Tensor result(shape);
    std::vector<float> row(v.op == "softmax" ? n : 0);
    for (int64_t i = 0; i < x.numel() / n; ++i) {
        const auto begin = i / inner * n * inner + i % inner;
        if (v.op == "softmax") {
            for (int64_t j = 0; j < n; ++j) row[j] = x.data[begin + j * inner];
            softmax_(row);
            for (int64_t j = 0; j < n; ++j) result.data[begin + j * inner] = row[j];
        } else {
            double sum = 0;
            for (int64_t j = 0; j < n; ++j) sum += x.data[begin + j * inner];
            result.data[i] = static_cast<float>(v.op == "mean" ? sum / n : sum);
        }
    }
    return result;
}

Tensor reduce_backward(const Instruction& v, const Shape& shape, const Tensor* x, const Tensor& dy) {
    const int64_t n = shape[v.axis], inner = inner_size(shape, v.axis);
    Tensor dx(shape);
    // The derivative precedes any edit to the result.
    Tensor probabilities;
    if (v.op == "softmax") probabilities = reduce(v, *x, shape);
    for (int64_t i = 0; i < dx.numel() / n; ++i) {
        const auto begin = i / inner * n * inner + i % inner;
        if (v.op == "softmax") {
            double dot = 0;
            for (int64_t j = 0; j < n; ++j) {
                const auto pos = begin + j * inner;
                dot += double(probabilities.data[pos]) * dy.data[pos];
            }
            for (int64_t j = 0; j < n; ++j) {
                const auto pos = begin + j * inner;
                dx.data[pos] = static_cast<float>(probabilities.data[pos] * (dy.data[pos] - dot));
            }
        } else {
            const float d = v.op == "mean" ? dy.data[i] / n : dy.data[i];
            for (int64_t j = 0; j < n; ++j) dx.data[begin + j * inner] = d;
        }
    }
    return dx;
}

// Copy a contiguous span of the axis, choosing which argument contains
// the span. In reverse mode a separate temporary receives each contribution.
void slice_copy(Tensor& dst, const Tensor& src, int64_t axis, int64_t start, bool insert) {
    if (dst.empty() || src.empty()) return;
    const auto inner = inner_size(src.shape, axis);
    const int64_t from = src.shape[axis] * inner, to = dst.shape[axis] * inner;
    const int64_t count = insert ? from : to;
    for (int64_t i = 0; i < src.numel() / from; ++i)
        std::copy_n(src.ptr() + i * from + (insert ? 0 : start * inner), count,
                    dst.ptr() + i * to + (insert ? start * inner : 0));
}

void mask(Tensor& x, int64_t window, float fill) {
    const int64_t rows = x.size(-2), keys = x.size(-1);
    for (int64_t i = 0; i < x.numel() / keys; ++i) {
        const int64_t end = keys - rows + i % rows + 1;
        float* row = x.ptr() + i * keys;
        if (window && end > window) std::fill(row, row + end - window, fill);
        std::fill(row + end, row + keys, fill);
    }
}

void rotate(Tensor& x, const Instruction& v, const IntTensor& positions, bool backward) {
    ModelConfig c;
    c.d_head = x.size(-1);
    c.rope_theta = v.number;
    c.rope_fraction = v.fraction;
    for (int64_t p : positions.data)
        if (p < 0 || p >= std::numeric_limits<int64_t>::max()) throw std::out_of_range("invalid rotary position");
    apply_rope_(x, c, backward, &positions.data);
}

}  // namespace tfi::detail::program
