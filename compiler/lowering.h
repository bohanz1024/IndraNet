// Offline schedules contain one decision per logical result.
#pragma once

#include "model/graph/program.h"
#include "model/transformer/program.h"

namespace tfi::compiler {
void lower(detail::Program& program, const ModelConfig& config, bool dump);
struct Choice {
    std::string kernel;
    int64_t group = -1, last_use = -1;
};

struct Lowering {
    std::vector<Choice> choices;
    std::shared_ptr<const detail::DecoderPlan> transformer;
};
Lowering lower(const detail::GraphProgram& graph, bool dump);
}  // namespace tfi::compiler
