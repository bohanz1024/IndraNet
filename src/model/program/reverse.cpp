// Derive VJPs from SSA. Only values on a path from a seed get reverse
// instructions. Read sets describe mathematical operands, never observers.
#include "model/program/program.h"

namespace tfi::detail {

Reverse differentiate(const ProgramIR& graph) {
    Reverse reverse;
    reverse.last_use.resize(graph.values.size(), -1);
    std::vector<bool> live(graph.values.size());
    for (const auto& [_, id] : graph.outputs) live[id] = true;
    for (int64_t i = std::ssize(graph.values); i-- > 0;) {
        const auto& v = graph.values[i];
        const auto& args = v.inputs;
        if (!live[i] || args.empty()) continue;

        Adjoint step{v.op + "_vjp", i, {}, {}};
        for (auto id : args) {
            if (graph.values[id].integer) continue;
            step.targets.push_back(id);
            live[id] = true;
        }
        // Shape-only operations need no saved tensor. Nested programs
        // retain their own operands in the frames of the executed regions.
        const auto& op = v.op;
        if (op == "linear" || op == "matmul" || op == "multiply" || op == "divide")
            step.reads = {args[0], args[1]};
        else if (op == "normalize")
            step.reads = args.size() == 1 ? Shape{args[0]} : Shape{args[0], args[1]};
        else if (op == "activate" || op == "softcap" || op == "softmax" || op == "embedding" || op == "select")
            step.reads = {args[0]};
        else if (op == "rope")
            step.reads = {args[1]};
        for (auto id : step.reads) reverse.last_use[id] = std::ssize(reverse.steps);
        reverse.steps.push_back(std::move(step));
    }
    return reverse;
}

}  // namespace tfi::detail
