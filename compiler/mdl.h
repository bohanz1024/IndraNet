// The source graph and region matches live only in the offline compiler.
#pragma once

#include <optional>

#include "model/program/program.h"

namespace tfi::compiler {

using Ports = std::map<std::string, int64_t>;

struct Value : detail::TensorOp {
    std::string name;
    Shape inputs, shape;
    bool integer = false;
    std::optional<RopeScaling> scaling;
};

struct Graph {
    std::vector<Value> values;
    Shape inputs;
    Ports parameters, states, outputs, updates;
};

std::string rotary_scaling(const RopeScaling& scaling);
std::string layer_fields(const ModelConfig& c);
Graph parse_mdl(const json::Value& root);
struct Attention {
    int64_t context, query, key, value, window;
    double scale;
    Shape region;
};
// A block contraction is independent of its neighbors. The same block
// verifier and native scheduling passes are used for mixed definitions.
struct NativeBlock {
    detail::LayerLayout layout;
    Ports weights, ports;
    std::string fields;
};
// Uncontracted MDL instructions use block-local IDs. Operand zero
// denotes the incoming residual, with the remaining IDs in SSA order.
struct BlockBody {
    Ports ports;
    std::vector<detail::ProgramValue> values;
};
detail::DecoderProgram emit_program(const Graph& graph, const Ports& roles, const Ports& ports, std::string config,
                                    detail::DecoderLayout layout, std::vector<BlockBody> blocks);
using Regions = std::map<int64_t, Value>;
std::optional<NativeBlock> match_block(const Graph& graph, int64_t layer, int64_t start, int64_t end);
std::optional<Attention> match_attention(const Graph& graph, int64_t merged);
std::optional<detail::DecoderProgram> contract_decoder(const Graph& graph, int64_t max_seq_len);
detail::DecoderProgram compose(const Graph& graph, const Regions& regions, int64_t max_seq_len);
detail::DecoderProgram lower_mdl(Graph graph, int64_t max_seq_len, bool dump);

}  // namespace tfi::compiler
