// Offline schedules contain one decision per logical result.
#pragma once

#include "model/program/program.h"
#include "model/transformer/program.h"

namespace tfi::compiler {
void lower(detail::DecoderProgram& program, const ModelConfig& config, bool dump);
void lower(detail::ProgramIR& graph, bool dump);
}  // namespace tfi::compiler
