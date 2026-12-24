// A verified program bound once to the transformer's native kernels. The CPU
// schedule and the GPU recorder share these regions and dynamic port names.
#pragma once

#include <array>
#include <set>

#include "model/program/program.h"
#include "model/transformer/impl.h"

namespace tfi::detail {

struct Step {
    enum Op { alias, copy, normalize, attention, mlp, add, side, tensor } op;
    int src, rhs, dst, parameter, point;
};

struct BlockProgram {
    ModelConfig config;
    int64_t heads = 0, kv_heads = 0, width = 0, hidden = 0, window = 0;
    bool post = false, sandwich = false, parallel = false, gated = false;
    bool grouped_qkv = false, grouped_up = false, glu = false, merge_view = false;
    bool rotary = false, qk_norm = false;
    int64_t layer = 0, source = 0, pairs = 0;
    bool shared = false;
    Tensor value_norm;  // fixed unit scale for unweighted RMSNorm of V
    std::string side_input, side_out;
    float output_scale = 1.f;
    std::string activation;
    std::array<std::string, names::kHookPoints> hooks;
    std::array<std::string, 2 * names::kParams> parameters;

    // Residual stream, branch input, branch output and one additional live
    // residual for a parallel block. The composite kernels own their temporaries.
    static constexpr size_t slots = 4;
    std::vector<Step> steps;
    // Only composed blocks need variable-arity operands. Number the incoming
    // residual zero and the remaining tensors in their block-local SSA order.
    std::vector<ProgramValue> tensors;
    // The boundary of a contracted attention operation, if present. A
    // primitive block with no such boundary records its steps in one range.
    size_t attention = 0, mlp_begin = 0, mlp_end = 0;
    bool has_attention() const { return attention < steps.size(); }
    int result = 0;
};

// Reverse registers index cotangents, not primal scratch. Contributions
// accumulate until the producing instruction consumes its register.
struct Pullback {
    enum Op { identity, add, normalize, attention, mlp, side, tensor } op;
    int src, dst, point;
    int rhs = -1, input = -1, parameter = -1;
};

struct BlockVjp {
    static constexpr int slots = 10;  // residual, four boundaries per branch, side
    int64_t layer = 0, kv = -1, side_offset = -1;
    std::vector<Pullback> steps;
    std::vector<Adjoint> tensors;  // local reads and destinations in reverse schedule order
    int residual = -1;
    size_t attention = 0;
};

struct Executable {
    std::vector<BlockProgram> blocks;
    std::vector<BlockVjp> reverse;
    std::map<int64_t, Tensor> scales;  // unit scales for unweighted tensor normalization
    std::set<std::string> saves;
    std::vector<std::string> hooks;
    std::string embedding, unembedding;
    int64_t side = 0;
    bool shared_kv = false;
    size_t tensor_layers = 0;  // number of variable-sized tapes needed in a recorded pass
    bool scale = false, position = false, learned = false, final_norm = false;
    static const Executable& get(const TransformerModel& m) { return *m.program_; }
};

inline const BlockProgram& block_program(const TransformerModel& m, int64_t layer) {
    return Executable::get(m).blocks[layer];
}

}  // namespace tfi::detail
