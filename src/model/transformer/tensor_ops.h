// Kernels for verified tensor instructions. Operand order includes repeated
// uses. Only activation operands receive cotangents, in that same order.
#pragma once

#include <span>

#include "model/program/tensor.h"

namespace tfi {
class Hooks;
class TransformerModel;

namespace detail {
struct RowBatch;

Tensor evaluate(const TensorOp& v, std::span<const Tensor* const> args, const Shape& result, const TransformerModel& m,
                const std::vector<std::string>& weights, const RowBatch* batch);
std::vector<Tensor> differentiate(const TensorOp& v, std::span<const Tensor* const> args, const Tensor& dy,
                                  const TransformerModel& m, const std::vector<std::string>& weights);

// Keys are packed by segment, each segment's prefix followed by its live rows.
Tensor history(const Tensor& current, const RowBatch& batch, int64_t layer, bool values);
void pattern(Tensor& probabilities, const std::string& name, const RowBatch& batch, const Hooks* hooks);

}  // namespace detail
}  // namespace tfi
