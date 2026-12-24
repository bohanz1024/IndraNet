// Safetensors metadata and page-aligned weight loading.
#pragma once

#include "tfi/safetensors.h"
#include "tfi/weight.h"

namespace tfi::detail {

// Read the same metadata as load_weights, collecting shapes instead of float values.
SafeTensors inspect_checkpoint(const std::string& path, std::map<std::string, Shape>& shapes);
Weight make_weight(Tensor t, WeightFormat format);
SafeTensors load_weights(const std::string& path, WeightFormat format, std::map<std::string, Weight>& weights);

}  // namespace tfi::detail
