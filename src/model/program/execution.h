// Per-call storage for a bound graph. Control flow creates a frame for the
// chosen branch or each executed iteration. Only reverse mode keeps them.
#pragma once

#include <mutex>

#include "backend/backend.h"
#include "model/program/program.h"
#include "tfi/program.h"

namespace tfi::detail::program {

struct DeviceContext {
    mutable std::mutex mutex;
    mutable bool checked = false;
    mutable std::unique_ptr<Gpu> gpu;

    Gpu* place(int64_t rows, double work, bool fp16) const;
};

// A matrix parameter stays in its original representation for linear and
// embedding. Other operators request a float tensor only when needed.
struct Slot {
    Tensor data;
    const IntTensor* ids = nullptr;
    const Weight* weight = nullptr;

    const Tensor& tensor();
    const Shape& shape() const;
};

struct Frame {
    const ProgramIR& graph;
    const DeviceContext& device;
    const bool record;
    std::vector<Slot> slots;
    std::vector<Shape> shapes;
    std::vector<std::vector<std::unique_ptr<Frame>>> regions;
    std::vector<Tensor> gradients;

    Frame(const ProgramIR& program, const DeviceContext& device, bool record);
    void run(const Hooks* hooks = nullptr, const ActivationCache* seeds = nullptr);
    void reverse();
    void accumulate(int64_t id, Tensor gradient);
    Tensor& grad(int64_t id);

  private:
    void layout();
    void project(int64_t id);
    Tensor evaluate(int64_t id);
    Tensor region(int64_t id, const ProgramIR& body, const std::vector<const Slot*>& args);
    void backward(const Adjoint& step);
};

// Helpers for the forward and adjoint of the same operation.
Tensor product(const Tensor& a, const Tensor& b, const Shape& shape);
void product_backward(const Tensor& a, const Tensor& b, const Tensor& dy, Tensor& da, Tensor& db);
Tensor permute(const Tensor& src, const Shape& axes);
Tensor elementwise(const Instruction& v, const Tensor& a, const Tensor& b, const Shape& shape);
void elementwise_backward(const Instruction& v, const Tensor* a, const Tensor* b, const Tensor& dy, Tensor& da,
                          Tensor& db);
Tensor reduce(const Instruction& v, const Tensor& x, const Shape& shape);
Tensor reduce_backward(const Instruction& v, const Shape& shape, const Tensor* x, const Tensor& dy);
void slice_copy(Tensor& dst, const Tensor& src, int64_t axis, int64_t start, bool insert);
void mask(Tensor& x, int64_t window, float fill);
void rotate(Tensor& x, const Instruction& v, const IntTensor& positions, bool backward);

}  // namespace tfi::detail::program
