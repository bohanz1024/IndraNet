// Verified v2 SSA and the options a native binder may use for each result.
// The offline compiler calls the same verifier before and after lowering.
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "tfi/json.h"
#include "tfi/tensor.h"

namespace tfi::detail {

void verify_graph_program(const json::Value& root);

struct GraphProgram;
struct DecoderPlan;

struct GraphValue {
    std::string op, name;
    Shape inputs, shape;
    bool integer = false;

    // Decoded once, after checking the permitted attributes for this operation.
    std::string mode;
    Shape axes;
    int64_t axis = 0, start = 0, stop = 0;
    bool keepdims = false;
    double number = 0, fraction = 1;
    std::shared_ptr<const GraphProgram> body, otherwise;

    int64_t last_use = 0, group = -1;
    bool view = false, glu = false;
};

struct GraphProgram {
    std::vector<GraphValue> values;
    std::vector<int64_t> inputs;
    std::map<std::string, int64_t> parameters, states, outputs, updates;
    std::shared_ptr<const DecoderPlan> transformer;
};

struct CheckpointSchema;
GraphProgram bind_graph(const json::Value& root, const CheckpointSchema* schema = nullptr);

}  // namespace tfi::detail
