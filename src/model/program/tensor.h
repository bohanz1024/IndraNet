// Attributes on a compiled tensor operation. The enclosing instruction owns
// the operand indices, result type and checkpoint references.
#pragma once

#include <map>
#include <string>

#include "tfi/tensor.h"

namespace tfi::detail {

struct TensorOp {
    std::string op, mode;
    Shape axes;
    int64_t axis = 0, start = 0, stop = 0;
    double number = 0, fraction = 1;
};

// A concat may create a symbolic length. Equal symbols must have equal sums.
using Symbols = std::map<int64_t, Shape>;
void check_volume(const Shape& shape);
Shape tensor_shape(const TensorOp& op, const std::vector<Shape>& args, const Shape& result, Symbols* symbols = nullptr);

}  // namespace tfi::detail
