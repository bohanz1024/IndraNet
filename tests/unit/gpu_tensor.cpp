// Run the Metal instructions directly: a fallback to the host cannot satisfy this test.
#include "tests.h"

#include "model/transformer/tensor_ops.h"

void test_gpu_tensors() {
    auto gpu = detail::Gpu::create();
    if (!gpu) {
        std::printf("     (no GPU device: GPU path not tested)\n");
        return;
    }
    const auto m = random_model(tiny());
    detail::Gpu::Seq s(*gpu);
    auto input = [&](int slot, const Shape& shape) {
        Tensor t(shape);
        for (int64_t i = 0; i < t.numel(); ++i) t.data[i] = std::sin(i * 0.73f + slot) + (slot == 1 ? 1.5f : 0.f);
        std::ranges::copy(t.data, s.reserve(slot, t.numel()));
        return t;
    };
    auto compare = [&](int slot, const Tensor& expected) {
        for (int64_t i = 0; i < expected.numel(); ++i) {
            const auto v = expected.data[i];
            if (std::isinf(v)) CHECK(s.data(slot)[i] == v);
            else CHECK_NEAR(s.data(slot)[i], v, 4e-6f * std::max(1.f, std::abs(v)));
        }
    };
    auto run = [&](const detail::TensorKernel& k) {
        const bool mask = k.op == "causal_mask";
        detail::TensorOp op{k.op, "", k.axes, k.axis, k.start, 0, k.number};
        if (k.op == "sigmoid") {
            op.op = "activate";
            op.mode = k.op;
        }
        auto x = input(0, k.x), y = input(1, k.y), seed = input(2, k.out);
        std::vector<const Tensor*> args{&x};
        if (mask) {
            // Three cached keys, then four new rows, with a window of three.
            auto* spans = reinterpret_cast<uint32_t*>(s.data(1));
            for (uint32_t i = 0; i < 4; ++i) {
                spans[2 * i] = i + 1;
                spans[2 * i + 1] = i + 4;
            }
        } else if (k.op == "add" || k.op == "subtract" || k.op == "multiply" || k.op == "divide" || k.op == "matmul")
            args.push_back(&y);
        auto result = detail::evaluate(op, args, k.out, m, {}, nullptr);
        auto grads = detail::differentiate(op, args, seed, m, {});
        const bool save = k.op == "sigmoid" || k.op == "softmax" || k.op == "softcap";
        const int rhs = mask || args.size() == 2 ? 1 : -1;
        s.reserve(3, result.numel());
        s.tensor(k, 0, rhs, 3);
        for (int j = 0; j < std::ssize(grads); ++j) {
            std::fill_n(s.reserve(4 + j, grads[j].numel()), grads[j].numel(), 100.f);
            s.tensor(k, save ? 3 : 0, rhs, 4 + j, 2, j);
        }
        s.run(false);
        compare(3, result);
        for (int j = 0; j < std::ssize(grads); ++j) compare(4 + j, grads[j]);
    };
    for (auto op : {"add", "subtract", "multiply", "divide"}) {
        run({op, {2, 1, 5}, {3, 1}, {2, 3, 5}, {}});
        run({op, {}, {4, 3}, {4, 3}, {}});
        run({op, {4, 3}, {}, {4, 3}, {}});
    }
    for (auto op : {"scale", "sigmoid", "softcap"}) run({op, {51}, {}, {51}, {}, 0, 0, 0.7f});
    for (auto op : {"sum", "mean"}) run({op, {3, 65, 4}, {}, {3, 4}, {}, 1});
    run({"mean", {17}, {}, {}, {}});
    run({"softmax", {2, 71, 5}, {}, {2, 71, 5}, {}, 1});
    run({"softmax", {17, 9}, {}, {17, 9}, {}, 1});
    run({"transpose", {3, 4, 2}, {}, {2, 3, 4}, {2, 0, 1}});
    run({"slice", {3, 7, 5}, {}, {3, 4, 5}, {}, 1, 2});
    run({"causal_mask", {2, 4, 7}, {4, 2}, {2, 4, 7}, {}, 0, 0, 3.f});
    run({"matmul", {2, 3, 5}, {2, 5, 4}, {2, 3, 4}, {}});
    run({"matmul", {2, 1, 3, 5}, {3, 5, 4}, {2, 3, 3, 4}, {}});

    auto small = input(0, {2, 2}), large = input(1, {2, 5});
    s.tensor({"insert", small.shape, {}, large.shape, {}, 1, 2}, 0, -1, 1);
    for (int i = 0; i < 4; ++i) large.data[(i / 2) * 5 + 2 + i % 2] = small.data[i];
    auto* half = reinterpret_cast<uint16_t*>(s.reserve(2, 3));
    for (int i = 0; i < 6; ++i) half[i] = detail::float_to_half(i - 2.f);
    std::fill_n(s.reserve(3, 7), 7, 9.f);
    s.widen(2, 3, 5, 1, 2);
    s.run(false);
    compare(1, large);
    CHECK(s.data(3)[0] == 9.f && s.data(3)[1] == 9.f);
    for (int i = 0; i < 5; ++i) CHECK(s.data(3)[2 + i] == i - 1.f);
    CHECK_THROWS(s.tensor({"matmul", {5, 2}, {4, 3}, {5, 3}, {}}, 0, 1, 2));
    CHECK_THROWS(s.tensor({"transpose", {2, 2}, {}, {2, 2}, {1, 1}}, 0, -1, 2));
    CHECK_THROWS(s.tensor({"multiply", {2, 2}, {2}, {2, 2}, {}}, 0, 1, 0));
}
