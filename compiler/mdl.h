// Logical MDL values exist only while translating a definition to a decoder.
#pragma once

#include "model/program/program.h"

namespace tfi::compiler {

using Ports = std::map<std::string, int64_t>;

struct Value {
    std::string op, name, mode;
    Shape inputs, shape, axes;
    bool integer = false;
    int64_t axis = 0, start = 0, stop = 0;
    double number = 0, fraction = 1;
};

struct Graph {
    std::vector<Value> values;
    Shape inputs;
    Ports parameters, states, outputs, updates;
};

Graph parse_mdl(const json::Value& root);
detail::DecoderProgram recognize(const Graph& graph, int64_t max_seq_len);

}  // namespace tfi::compiler
