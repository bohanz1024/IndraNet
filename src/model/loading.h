// Safetensors metadata and page-aligned weight loading.
#pragma once

#include "tfi/safetensors.h"
#include "tfi/weight.h"

namespace tfi::detail {

// The offline compiler checks the weight schema without loading tensor data.
struct CheckpointSchema {
    std::map<std::string, Shape> weights;
    std::string config, program;
    bool integer_weights = false;
};

CheckpointSchema inspect_checkpoint(const std::string& path);
Weight make_weight(Tensor t, WeightFormat format);
SafeTensors load_weights(const std::string& path, WeightFormat format, std::map<std::string, Weight>& weights);

}  // namespace tfi::detail
