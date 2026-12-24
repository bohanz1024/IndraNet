// A verified program bound once to the transformer's native kernels. The CPU
// schedule and the GPU recorder share these regions and dynamic port names.
#pragma once

#include <array>

#include "model/transformer/impl.h"
#include "model/transformer/recognition.h"

namespace tfi::detail {

struct Step {
    enum Op { alias, copy, normalize, attention, mlp, add, side } op;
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
    size_t attention = 0, mlp_begin = 0, mlp_end = 0;
    int result = 0;
};

struct Executable {
    std::vector<BlockProgram> blocks;
    std::vector<BlockVjp> reverse;
    std::vector<std::string> hooks;
    std::string embedding, unembedding;
    int64_t side = 0;
    bool shared_kv = false, cpu_vjp = false;
    bool scale = false, position = false, learned = false, final_norm = false;
    static const Executable& get(const TransformerModel& m) { return *m.program_; }
};

inline const BlockProgram& block_program(const TransformerModel& m, int64_t layer) {
    return Executable::get(m).blocks[layer];
}

}  // namespace tfi::detail
