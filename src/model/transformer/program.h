// Portable transformer SSA. A value's index is its ID. Symbolic dimensions -1
// and -2 are query rows and visible keys. All other dimensions are static.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "tfi/config.h"
#include "tfi/tensor.h"

namespace tfi::detail {

struct ProgramValue {
    std::string op, port;
    int64_t layer = -1;
    std::vector<int64_t> inputs;
    std::vector<std::string> weights;
    Shape shape;
    std::string dtype = "f32", kernel;
    int64_t group = -1, last_use = -1;
};

struct Program {
    std::string config;
    std::map<std::string, Shape> weights;
    std::vector<ProgramValue> values;
    std::vector<int64_t> entries;                    // residual input to each block and the final readout
    std::vector<std::pair<int64_t, int64_t>> state;  // key and value per block
};

struct CheckpointSchema;
Program decoder_graph(const CheckpointSchema& schema, const ModelConfig& cfg, const std::string& source = {});

// The logical graph has no kernel, group or lifetime decisions. An exporter
// supplies the original configuration JSON along with the lowered values.
Program build_program(const ModelConfig& cfg, bool separate_unembed);
// Native loading supplies the same executable representation for models
// without an exported program. This also defines the canonical verifier rules.
void specialize_program(Program& program, const ModelConfig& cfg);
std::string program_json(const Program& program);
Program parse_program(const std::string& text);
Program parse_program(const json::Value& root);
void verify_weights(const Program& program, const std::function<const Shape*(const std::string&)>& lookup);
void verify_graph(const Program& program, const ModelConfig& cfg, bool separate_unembed);
void verify_program(const Program& program, const ModelConfig& cfg, bool separate_unembed);

}  // namespace tfi::detail
