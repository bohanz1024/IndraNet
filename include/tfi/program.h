// A typed, acyclic model program. The same immutable model can serve independent
// callers. State and edits belong to one call and never change the program.
#pragma once

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "tfi/safetensors.h"
#include "tfi/transformer.h"

namespace tfi {

using ProgramInputs = std::map<std::string, std::variant<Tensor, IntTensor>>;

struct ProgramResult {
    ActivationCache outputs;
    ActivationCache state;  // pass to the next call to continue a sequence
};

// Accept MDL v2 source or a portable v3 program. The same lowering and
// verification rules apply with or without the offline MLIR compiler.
void verify_program(const std::string& text);
std::string lower_program(const std::string& text);

class Program {
  public:
    static Program from_json(const std::string& text, std::map<std::string, Tensor> weights = {},
                             WeightFormat format = WeightFormat::fp32);
    // With no external program, use the graph embedded in the checkpoint.
    static Program load(const std::string& checkpoint, const std::string& program = {},
                        WeightFormat format = WeightFormat::fp32);
    // Choose the interface once, before loading the weights. With no
    // supplied text, use the checkpoint's own program or decoder config.
    enum class Interface { automatic, decoder, tensors };
    static std::variant<TransformerModel, Program> bind(const std::string& checkpoint,
                                                        std::optional<std::string> text = std::nullopt,
                                                        WeightFormat format = WeightFormat::fp32,
                                                        Interface requested = Interface::automatic);

    // Zero state, with empty histories for dynamic dimensions.
    ActivationCache initial_state() const;
    // Every named float value except a parameter, in execution order.
    std::vector<std::string> hook_names() const;
    HalfCounts half_counts() const;
    ProgramResult forward(const ProgramInputs& inputs, const ActivationCache& state = {},
                          const Hooks* hooks = nullptr) const;

    // Vector-Jacobian product. Seeds use output names. Derivatives use value
    // names, including float inputs, incoming state and trainable parameters.
    // As in TransformerModel, edits replace activations without differentiating
    // the callback. A named gradient is measured at the edited value.
    ActivationCache gradients(const ProgramInputs& inputs, const ActivationCache& seeds,
                              const ActivationCache& state = {}, const Hooks* hooks = nullptr) const;

  private:
    struct Impl;
    explicit Program(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
    std::shared_ptr<const Impl> impl_;
};

}  // namespace tfi
