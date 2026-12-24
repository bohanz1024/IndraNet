// Decoder and general graph programs use the same matrix precision policy
// and page-aligned safetensors reader.
#pragma once

#include "tfi/safetensors.h"
#include "tfi/weight.h"

namespace tfi::detail {

// The compiler and decoder importer inspect weights without converting them.
struct CheckpointSchema {
    std::map<std::string, Shape> weights;
    std::string config, graph;
    bool integer_weights = false;
};

CheckpointSchema inspect_checkpoint(const std::string& path);
Weight make_weight(Tensor t, WeightFormat format);
SafeTensors load_weights(const std::string& path, WeightFormat format, std::map<std::string, Weight>& weights);

}  // namespace tfi::detail
