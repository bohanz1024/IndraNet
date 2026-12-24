// A typed, acyclic model program. The same immutable model can serve independent
// callers. State and edits belong to one call and never change the program.
#pragma once

#include <map>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "tfi/safetensors.h"
#include "tfi/transformer.h"

namespace tfi {

using GraphInputs = std::map<std::string, std::variant<Tensor, IntTensor>>;

struct GraphResult {
    ActivationCache outputs;
    ActivationCache state;  // pass to the next call to continue a sequence
};

// Check the logic and optional schedule without loading parameters.
void verify_graph_program(const std::string& text);

class GraphModel {
  public:
    static GraphModel from_json(const std::string& text, std::map<std::string, Tensor> weights = {},
                                WeightFormat format = WeightFormat::fp32);
    // With no external program, use the graph embedded in the checkpoint.
    static GraphModel load(const std::string& checkpoint, const std::string& program = {},
                           WeightFormat format = WeightFormat::fp32);

    // Zero state, with empty histories for dynamic dimensions.
    ActivationCache initial_state() const;
    // Every named float value except a parameter, in execution order.
    std::vector<std::string> hook_names() const;
    HalfCounts half_counts() const;
    GraphResult forward(const GraphInputs& inputs, const ActivationCache& state = {},
                        const Hooks* hooks = nullptr) const;

    // Vector-Jacobian product. Seeds use output names. Derivatives use value
    // names, including float inputs, incoming state and trainable parameters.
    // As in TransformerModel, edits replace activations without differentiating
    // the callback. A named gradient is measured at the edited value.
    ActivationCache gradients(const GraphInputs& inputs, const ActivationCache& seeds,
                              const ActivationCache& state = {}, const Hooks* hooks = nullptr) const;

  private:
    struct Impl;
    explicit GraphModel(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
    std::shared_ptr<const Impl> impl_;
};

}  // namespace tfi
