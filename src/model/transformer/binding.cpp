#include "model/transformer/binding.h"

#include <algorithm>
#include <stdexcept>
#include <string_view>

#include "model/transformer/program.h"
#include "support/settings.h"

namespace tfi {

namespace {
using namespace detail::names;
using detail::BlockProgram;
using detail::Program;
using detail::Step;

// Public names are a runtime policy. Slots for unnamed mathematical
// intermediates never become externally visible.
constexpr std::string_view kPorts[kHookPoints] = {"residual",      "attention_in", "attention_out", "mlp_in", "mlp_out",
                                                  "middle",        "output",       "query",         "key",    "value",
                                                  "probabilities", "context",      "preactivation", "up",     "hidden"};

void bind_block(detail::Executable& exe, const Program& p, int64_t layer) {
    auto& b = exe.blocks[layer];
    const auto& key = p.values[p.state[layer].first];
    b.kv_heads = key.shape[0];
    b.width = key.shape[2];
    const auto prefix = detail::layer_prefix(layer);
    for (int i = 0; i < kHookPoints; ++i) b.hooks[i] = prefix + kHookSuffix[i];

    const int64_t entry = p.entries[layer];
    const int64_t end = p.entries[layer + 1] + (layer + 1 == std::ssize(p.state) ? 1 : 0);
    std::array<int64_t, BlockProgram::slots> live;
    live.fill(-1);
    live[0] = entry;
    auto slot = [&](int64_t id) {
        const auto found = std::ranges::find(live, id);
        if (found == live.end()) throw std::logic_error("program: operand no longer live");
        return static_cast<int>(found - live.begin());
    };
    int64_t attention_in = -1, mlp_in = -1;
    for (int64_t id = entry; id < end; ++id) {
        const auto& v = p.values[id];
        const int point = static_cast<int>(std::ranges::find(kPorts, v.port) - kPorts);
        if (point != kHookPoints) exe.hooks.push_back(b.hooks[point]);
        int param = -1;
        if (!v.weights.empty()) {
            std::string_view role = v.weights.front();
            role.remove_prefix(prefix.size());
            role.remove_suffix(std::string_view(".weight").size());
            for (int i = 0; i < kParams; ++i) {
                if (role != kParamPrefix[i]) continue;
                param = i;
                b.parameters[2 * i] = v.weights.front();
                b.parameters[2 * i + 1] = prefix + kParamPrefix[i] + ".bias";
                break;
            }
            if (param < 0) throw std::logic_error("program: missing parameter role");
        }
        if (id == entry) continue;
        if (v.port == "attention_in") attention_in = id;
        if (v.port == "query") b.heads = v.shape[0];
        if (v.port == "attention_sum") b.post = true;
        if (v.port == "attention_raw") b.sandwich = true;
        if (v.port == "mlp_in") {
            mlp_in = id;
            b.parallel = v.inputs[0] == entry;
        }
        if (v.port == "q_proj") b.grouped_qkv = v.group >= 0;
        if (v.port == "up") b.grouped_up = v.group >= 0;
        if (v.port == "preactivation") b.hidden = v.shape[1];
        if (v.op == "activate") b.activation = v.kernel;
        if (v.op == "multiply") b.gated = true, b.glu = v.kernel == "glu";
        if (v.op == "merge") b.merge_view = v.kernel == "view";
        if (v.op == "rope") b.rotary = true;
        if (v.kernel == "window_attention") b.window = *b.config.sliding_window;
        if (param == kParamQNorm) b.qk_norm = true;

        // Contract the attention and feed-forward regions. Their kernels own
        // internal values (including externally observable ones), while the
        // residual graph retains all boundary operations in SSA order.
        Step::Op op;
        int64_t src = v.inputs.front();
        if (param == kParamO) op = Step::attention, src = attention_in;
        else if (param == kParamDown) op = Step::mlp, src = mlp_in;
        else if (v.op == "normalize" && v.shape.size() == 2) op = Step::normalize;
        else if (v.op == "add") op = Step::add;
        else if (v.op == "identity") op = v.kernel == "alias" ? Step::alias : Step::copy;
        else continue;

        const int a = slot(src), rhs = op == Step::add ? slot(v.inputs[1]) : -1;
        // Recycle a dying left operand. An addition cannot overwrite its right
        // operand until the sum has read it. Saved backward values live separately.
        int dst = a;
        if (p.values[src].last_use > id || op == Step::copy) {
            dst = 0;
            while (dst < static_cast<int>(live.size()) &&
                   (dst == a || dst == rhs || (live[dst] >= 0 && p.values[live[dst]].last_use >= id)))
                ++dst;
            if (dst == static_cast<int>(live.size())) throw std::logic_error("program: register overflow");
        }
        if (op == Step::attention) b.attention = b.steps.size();
        if (point == kHookMlpIn) b.mlp_begin = b.steps.size();
        if (point == kHookMlpOut) b.mlp_end = b.steps.size() + 1;
        b.steps.push_back({op, a, rhs, dst, param, point});
        live[dst] = id;
        b.result = dst;
    }
}

}  // namespace

void TransformerModel::bind_program(const detail::Program* external) {
    (void)detail::knob(detail::Knob::threads);
    if (cfg_.d_mlp == 0) cfg_.d_mlp.reset();
    const bool separate = w_.contains("unembed.weight");
    detail::Program native;
    if (external) detail::verify_program(*external, cfg_, separate);
    else {
        native = detail::build_program(cfg_, separate);
        detail::specialize_program(native, cfg_);
    }
    const auto& p = external ? *external : native;
    detail::verify_weights(p, [&](const std::string& name) {
        const auto* w = weight_or_null(name);
        return w ? &w->shape : nullptr;
    });
    for (const auto& [name, w] : w_)
        if (w.dim() == 2 && name.starts_with("blocks.")) block_weights_ += static_cast<double>(w.numel());

    auto exe = std::make_shared<detail::Executable>();
    exe->blocks.resize(p.state.size());
    exe->hooks.emplace_back("hook_embed");
    for (const auto& v : p.values) {
        if (v.layer >= 0) continue;
        if (v.op == "embedding") exe->embedding = v.weights.front();
        if (v.op == "scale") exe->scale = true;
        if (v.op == "linear") exe->unembedding = v.weights.front();
        if (v.port == "position") {
            exe->position = true;
            exe->learned = v.op == "learned";
            exe->hooks.emplace_back("hook_pos_embed");
        }
        if (v.port == "final") exe->final_norm = v.op == "normalize";
    }
    for (int64_t i = 0; i < std::ssize(p.state); ++i) {
        exe->blocks[i].config = cfg_.layer_config(i);
        bind_block(*exe, p, i);
    }
    exe->hooks.emplace_back("hook_final");
    program_ = std::move(exe);
}

}  // namespace tfi
