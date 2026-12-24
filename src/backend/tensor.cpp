// Resolve row-major indexing once per recording. The backend only sees concrete shapes.
#include "backend/backend.h"

#include <cmath>
#include <string_view>

namespace tfi::detail {
namespace {
using Step = Gpu::Seq::TensorStep;

void require(bool ok) {
    if (!ok) throw std::invalid_argument("Gpu::Seq: invalid tensor operands");
}

uint32_t elements(const Shape& shape) {
    require(shape.size() <= TensorKernel::max_rank);
    uint32_t n = 1;
    for (auto d : shape) {
        require(d > 0 && d <= INT32_MAX / n);
        n *= d;
    }
    return n;
}

Step::Code code(std::string_view op) {
    static constexpr std::string_view names[]{"add",         "subtract", "multiply",  "divide",  "scale",
                                              "softcap",     "sigmoid",  "transpose", "slice",   "insert",
                                              "causal_mask", "sum",      "mean",      "softmax", "matmul"};
    static_assert(std::size(names) == Step::Matmul + 1);
    const auto it = std::ranges::find(names, op);
    if (it == std::end(names)) throw std::invalid_argument("Gpu::Seq: unknown tensor operation " + std::string(op));
    return static_cast<Step::Code>(it - names);
}

// Zero strides identify broadcast axes. In reverse, each destination gathers all
// contributions from those axes, so no two threads write the same gradient.
void broadcast(Step::Layout& a, const TensorKernel& k) {
    const int tail = a.op == Step::Matmul ? 2 : 0;
    const int nx = int(k.x.size()) - tail, ny = int(k.y.size()) - tail;
    const int rank = std::max(nx, ny);
    require(nx >= 0 && ny >= 0 && std::ssize(k.out) == rank + tail);
    if (tail) {
        require(k.x.back() == k.y[ny] && k.out[rank] == k.x[nx] && k.out.back() == k.y.back());
        a.dims[rank] = k.out[rank];
        a.dims[rank + 1] = k.out.back();
        a.inner = k.x.back();
    }
    if (!tail && k.x == k.y) {
        require(k.out == k.x);
        return;
    }
    a.rank = rank;
    uint32_t sx = 1, sy = 1;
    for (int i = rank - 1; i >= 0; --i) {
        const auto x = i < rank - nx ? 1 : k.x[i - rank + nx];
        const auto y = i < rank - ny ? 1 : k.y[i - rank + ny];
        require((x == y || x == 1 || y == 1) && k.out[i] == std::max(x, y));
        a.dims[i] = k.out[i];
        a.xs[i] = x == 1 ? 0 : sx;
        a.ys[i] = y == 1 ? 0 : sy;
        sx *= x;
        sy *= y;
        if ((a.grad == 1 && x == 1) || (a.grad == 2 && y == 1)) a.repeats *= a.dims[i];
    }
}
}  // namespace

void Gpu::Seq::tensor(const TensorKernel& k, int x, int y, int dst, int dy, int arg) {
    Step s{{}, x, y, dst, dy, elements(k.x), elements(k.y), elements(k.out)};
    auto& a = s.layout;
    a.op = code(k.op);
    a.grad = dy < 0 ? 0 : 1 + unsigned(arg);
    a.repeats = 1;
    a.number = k.number;
    const bool binary = a.op <= Step::Div || a.op == Step::Matmul;
    require(x >= 0 && dst >= 0 && dst != x && dst != y && dst != dy && std::isfinite(k.number));
    require((y >= 0) == (binary || a.op == Step::Mask) && (y >= 0 || k.y.empty()));
    require(arg == 0 || (binary && dy >= 0 && arg == 1));
    if (binary) {
        broadcast(a, k);
        if (!a.rank && a.op == Step::Add && !a.grad) return add(x, y, dst, s.count);
    } else if (a.op == Step::Transpose) {
        require(k.x.size() == k.axes.size() && k.x.size() == k.out.size());
        a.rank = k.x.size();
        uint32_t stride = 1;
        for (int i = int(a.rank) - 1; i >= 0; --i) {
            const auto axis = k.axes[i];
            require(axis >= 0 && axis < a.rank && k.out[i] == k.x[axis] && !a.xs[axis]);
            a.xs[axis] = stride;
            a.dims[axis] = k.x[axis];
            stride *= k.out[i];
        }
    } else if (a.op == Step::Mask) {
        require(k.x == k.out && k.x.size() == 3 && k.y == Shape{k.x[1], 2});
        a.width = k.x[1];
        a.inner = k.x[2];
    } else if (a.op == Step::Slice || a.op == Step::Insert) {
        const bool insert = a.op == Step::Insert;
        require(!insert || !a.grad);
        const auto& small = insert ? k.x : k.out;
        const auto& large = insert ? k.out : k.x;
        require(small.size() == large.size() && k.axis >= 0 && k.axis < std::ssize(large));
        require(k.start >= 0 && k.start <= large[k.axis] - small[k.axis]);
        a.inner = 1;
        for (int i = int(large.size()) - 1; i >= 0; --i) {
            if (i != k.axis) require(small[i] == large[i]);
            if (i > k.axis) a.inner *= large[i];
        }
        a.start = k.start * a.inner;
        a.width = small[k.axis] * a.inner;
        a.inner *= large[k.axis];
    } else if (a.op == Step::Sum || a.op == Step::Mean || a.op == Step::Softmax) {
        require(k.axis >= 0 && k.axis < std::ssize(k.x));
        a.width = k.x[k.axis];
        a.inner = 1;
        for (size_t i = k.axis + 1; i < k.x.size(); ++i) a.inner *= k.x[i];
        auto shape = k.x;
        if (a.op != Step::Softmax) shape.erase(shape.begin() + k.axis);
        require(k.out == shape);
    } else require(k.x == k.out && (a.op != Step::Softcap || k.number > 0));
    ops_.emplace_back(s);
}

}  // namespace tfi::detail
