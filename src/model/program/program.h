// Portable transformer SSA. A value's index is its ID. Symbolic dimensions -1
// and -2 are query rows and visible keys. All other dimensions are static.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "model/program/tensor.h"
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
    TensorOp tensor{};  // attributes of a primitive, empty for contracted regions
};

// Within a block, operand zero is the incoming residual. Each subsequent
// index names a tensor instruction. The last result is the outgoing residual.
struct BlockBody {
    std::vector<ProgramValue> values;
    std::map<std::string, Shape> weights;
};

struct LayerLayout {
    int64_t source = 0, pairs = 0;
    bool value_norm = false;
    bool operator==(const LayerLayout&) const = default;
};

struct DecoderLayout {
    int64_t side = 0;
    std::vector<LayerLayout> layers;
    bool operator==(const DecoderLayout&) const = default;
};

// Each instruction consumes the cotangent of id, reads saved forward values
// and contributes one cotangent to each target in order.
struct Adjoint {
    std::string op;
    int64_t id = -1;
    Shape targets, reads;
    bool operator==(const Adjoint&) const = default;
};

struct Reverse {
    std::vector<Adjoint> steps;
    Shape last_use;  // last reverse reader of each forward value, -1 if never saved
};

struct DecoderProgram {
    std::string config;
    DecoderLayout layout;
    std::map<std::string, Shape> weights;
    std::map<std::string, std::string> bindings;  // native name -> checkpoint name, empty for identity
    std::vector<ProgramValue> values;
    std::vector<int64_t> entries;                    // residual input to each block and the final readout
    std::vector<std::pair<int64_t, int64_t>> state;  // key and value per block
    Reverse reverse;

    ModelConfig execution_config(const ModelConfig& checkpoint) const;
    void check_layout(const DecoderProgram& embedded) const;
};

// The logical graph has no kernel, group or lifetime decisions. An exporter
// supplies the original configuration JSON along with the lowered values.
DecoderProgram build_program(const ModelConfig& cfg, bool separate_unembed, const DecoderLayout& layout = {},
                             const std::vector<BlockBody>& bodies = {});
Adjoint adjoint(const DecoderProgram& program, int64_t id);
// Native loading supplies the same executable representation for models
// without an exported program. This also defines the canonical verifier rules.
void specialize_program(DecoderProgram& program, const ModelConfig& cfg);
std::string program_json(const DecoderProgram& program);
DecoderProgram parse_program(const std::string& text);
void verify_weights(const DecoderProgram& program, const std::function<const Shape*(const std::string&)>& lookup);
// Verify an open block between two residual boundaries and derive its state
// and weight signature. No original definition is needed at load time.
void verify_body(DecoderProgram& signature, const DecoderProgram& program, const ModelConfig& config, int64_t end,
                 std::set<std::string>& ports);
void verify_graph(const DecoderProgram& program, const ModelConfig& cfg, bool separate_unembed);
void verify_program(const DecoderProgram& program, const ModelConfig& cfg, bool separate_unembed);

}  // namespace tfi::detail
