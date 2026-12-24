// Portable SSA, reverse instructions and kernel choices. The offline
// compiler and the native binder use the same lowering and verification.
#pragma once

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "tfi/json.h"
#include "tfi/tensor.h"

namespace tfi::detail {

void verify_program(const json::Value& root);

struct ProgramIR;
struct DecoderPlan;

struct Instruction {
    std::string op, name;
    Shape inputs, shape;
    bool integer = false;

    // Decoded once, after checking the permitted attributes for this operation.
    std::string mode;
    Shape axes;
    int64_t axis = 0, start = 0, stop = 0;
    bool keepdims = false;
    double number = 0, fraction = 1;
    std::shared_ptr<const ProgramIR> body, otherwise;

    int64_t last_use = 0, group = -1;
    bool view = false, glu = false;
};

// A VJP consumes the cotangent at id and the primals in reads. Results
// accumulate into targets in operand order, including repeated edges.
struct Adjoint {
    std::string op;
    int64_t id;
    Shape targets, reads;
};

struct Reverse {
    std::vector<Adjoint> steps;
    Shape last_use;  // final reverse reader per primal, or -1 when never saved
};

struct ProgramIR {
    std::vector<Instruction> values;
    std::vector<int64_t> inputs;
    std::map<std::string, int64_t> parameters, states, outputs, updates;
    Reverse reverse;
    std::shared_ptr<const DecoderPlan> transformer;
};

struct CheckpointSchema;
// Source can opt into decoder specialization. Compiled programs always
// follow their declared regions after verification.
ProgramIR bind_ir(const json::Value& root, const CheckpointSchema* schema = nullptr, bool promote = false);
Reverse differentiate(const ProgramIR& graph);

// Lower one region at a time. A compiler may select implementations and
// specialize regions, never change the externally visible tensor program.
using Lowering = std::function<void(ProgramIR&)>;
std::string emit_program(const json::Value& root, ProgramIR graph, const Lowering& lower = {});

}  // namespace tfi::detail
