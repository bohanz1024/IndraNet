// Compile one native forward and reverse program for TransformerModel.
#pragma once

#include "model/program/program.h"

namespace tfi::compiler {
void lower(detail::DecoderProgram& program, const ModelConfig& config, bool dump);
}  // namespace tfi::compiler
