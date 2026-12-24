// Causal decoder regions over verified MDL SSA. Only the region boundaries
// are serialized. Shapes, attributes and parameter bindings come from SSA.
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "tfi/config.h"

namespace tfi::detail {

struct ProgramIR;
using Ports = std::map<std::string, int64_t>;

struct DecoderLayer {
    Ports ports;
    int64_t source = -1, pairs = 0;
    bool value_norm = false;
};

// Fused VJP of a block, including edges leaving its residual chain.
struct BlockVjp {
    int64_t layer, kv, side_offset;
};

struct DecoderPlan {
    ModelConfig config;
    Ports ports;
    std::vector<DecoderLayer> layers;
    std::vector<BlockVjp> reverse;
    std::map<std::string, std::string> weights;  // native parameter -> SSA parameter
    int64_t side = 0;
};

// Both the offline region pass and the native loader check exactly the
// same operand, shape and attribute constraints. No MLIR dependency here.
std::shared_ptr<const DecoderPlan> recognize_decoder(const ProgramIR& graph);
bool can_bind_decoder(const ProgramIR& graph, const DecoderPlan& plan);

}  // namespace tfi::detail
