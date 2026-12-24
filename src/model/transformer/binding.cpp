#include "model/transformer/binding.h"

#include <algorithm>
#include <stdexcept>
#include <string_view>

#include "model/transformer/ops.h"
#include "support/settings.h"

namespace tfi {

namespace {
using namespace detail::names;
using detail::BlockProgram;
using detail::DecoderProgram;
using detail::Step;

// Public names are a runtime policy. Slots for unnamed mathematical
// intermediates never become externally visible.
int hook_point(const std::string& port) {
    return static_cast<int>(std::ranges::find(kPorts, port) - kPorts);
}

void bind_tensors(detail::Executable& exe, const DecoderProgram& p, BlockProgram& b, int64_t entry, int64_t end) {
    ++exe.tensor_layers;
    b.attention = end - entry - 1;
    b.heads = b.config.n_heads;
    b.window = b.config.sliding_window.value_or(0);
    exe.hooks.push_back(b.hooks[kHookResidPre]);
    b.tensors.assign(p.values.begin() + entry, p.values.begin() + end - 1);
    b.tensors.front().inputs.clear();
    for (int i = 0; i < std::ssize(b.tensors); ++i) {
        auto& v = b.tensors[i];
        v.last_use -= entry;
        if (!i) continue;
        for (auto& src : v.inputs) src -= entry;
        if (v.tensor.op == "normalize" && v.weights.empty())
            exe.scales.try_emplace(v.shape.back(), Shape{v.shape.back()}, 1.f);
        if (v.tensor.op == "attention") {
            b.attention = b.steps.size();
            // The contracted attention kernel owns these points, including
            // post-hook keys/values and the observed attention pattern.
            for (int point : {kHookQ, kHookK, kHookV, kHookPattern, kHookZ}) {
                exe.hooks.push_back(b.hooks[point]);
                if (point != kHookZ) exe.saves.insert(b.hooks[point]);
            }
        } else if (!v.port.empty()) exe.hooks.push_back(v.port);
        b.steps.push_back({Step::tensor, 0, -1, i, -1, kHookPoints});
    }
    b.result = static_cast<int>(b.tensors.size()) - 1;
    b.steps.push_back({Step::alias, b.result, -1, b.result, -1, kHookResidPost});
    exe.hooks.push_back(b.hooks[kHookResidPost]);
}

void bind_block(detail::Executable& exe, const DecoderProgram& p, int64_t layer) {
    auto& b = exe.blocks[layer];
    if (const auto key = p.state[layer].first; key >= 0) {
        b.kv_heads = p.values[key].shape[0];
        b.width = p.values[key].shape[2];
    }
    const auto prefix = detail::layer_prefix(layer);
    for (int i = 0; i < kHookPoints; ++i) b.hooks[i] = prefix + kHookSuffix[i];

    const int64_t entry = p.entries[layer];
    const int64_t end = p.entries[layer + 1] + (layer + 1 == std::ssize(p.state) ? 1 : 0);
    if (p.values[entry + 1].op == "tensor") return bind_tensors(exe, p, b, entry, end);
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
        const int point = hook_point(v.port);
        if (v.op == "side_slice") {
            b.side_input = prefix + "hook_per_layer_input";
            exe.hooks.push_back(b.side_input);
            continue;
        }
        if (v.op == "side_branch") {
            b.side_out = prefix + "hook_per_layer_out";
            exe.hooks.push_back(b.side_out);
            continue;
        }
        if (point != kHookPoints) exe.hooks.push_back(b.hooks[point]);
        if (v.port == "side_sum") continue;
        if (v.op == "layer_scale") {
            const int dst = slot(p.values[v.inputs[0]].inputs[0]);
            b.steps.push_back({Step::side, dst, -1, dst, -1, point});
            b.result = dst;
            continue;
        }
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

// Contract key/value pullbacks into their owner's attention kernel. A
// reader contributes to those same cotangents before the owner executes.
void bind_reverse(detail::Executable& exe, const DecoderProgram& p) {
    using detail::Pullback;
    std::vector<int> registers(p.values.size(), -1);
    int next = 0;
    auto slot = [&](int64_t id) {
        auto& r = registers[id];
        if (r < 0) r = next++;
        if (r >= detail::BlockVjp::slots) throw std::logic_error("program: gradient register overflow");
        return r;
    };
    for (const auto& rule : p.reverse.steps) {
        const auto& v = p.values[rule.id];
        if (v.op == "tensor") {
            // Localize both edge lists separately. Repeated destinations
            // are distinct contributions even when their operands alias.
            auto& block = exe.reverse.back();
            const auto entry = p.entries[v.layer];
            auto& local = block.tensors.emplace_back(rule);
            local.id -= entry;
            for (auto& id : local.reads) id -= entry;
            for (auto& id : local.targets) id -= entry;
            if (rule.op == "attention_vjp") block.attention = block.steps.size();
            block.steps.push_back({Pullback::tensor, static_cast<int>(local.id), -1, kHookPoints, -1,
                                   static_cast<int>(block.tensors.size() - 1)});
            continue;
        }
        if (v.layer < 0) {
            if (v.port == "final") exe.final_norm = rule.op == "normalize_vjp";
            if (rule.op == "readout_vjp") exe.unembedding = v.weights.front();
            continue;
        }
        if (rule.op == "key_vjp" || rule.op == "value_vjp") continue;
        if (v.port == "output") {
            exe.reverse.emplace_back().layer = v.layer;
            next = 0;
        }
        auto& block = exe.reverse.back();
        if (!exe.blocks[v.layer].tensors.empty()) {
            const auto entry = p.entries[v.layer];
            const int src = static_cast<int>(rule.id - entry);
            if (v.port == "residual") block.residual = src;
            else
                block.steps.push_back(
                    {Pullback::identity, src, static_cast<int>(rule.targets[0] - entry), kHookResidPost});
            continue;
        }
        if (v.port == "residual") {
            block.residual = slot(rule.id);
            continue;
        }
        Pullback step{Pullback::identity, slot(rule.id), slot(rule.targets[0]), hook_point(v.port)};
        if (rule.op == "add_vjp") {
            step.op = Pullback::add;
            step.rhs = slot(rule.targets[1]);
        } else if (rule.op == "normalize_vjp") {
            step.op = Pullback::normalize;
            step.input = hook_point(p.values[rule.reads[0]].port);
            if (rule.reads.size() == 2) step.rhs = hook_point(p.values[rule.reads[1]].port);
            const auto& names = exe.blocks[v.layer].parameters;
            const auto found = std::ranges::find(names, v.weights.front());
            if (found == names.end()) throw std::logic_error("program: missing adjoint parameter");
            step.parameter = static_cast<int>(found - names.begin()) / 2;
        } else if (rule.op == "side_vjp") {
            step.op = Pullback::side;
            const auto& slice = p.values[rule.reads.back()];
            block.side_offset = slice.layer * slice.shape.back();
        } else if (rule.op == "mlp_vjp") step.op = Pullback::mlp;
        else if (rule.op == "attention_vjp") {
            step.op = Pullback::attention;
            block.attention = block.steps.size();
            block.kv = p.values[rule.targets[1]].layer;
        } else if (rule.op != "identity_vjp") throw std::logic_error("program: unknown pullback");
        block.steps.push_back(step);
    }
    for (size_t i = 0; i < p.values.size(); ++i) {
        if (p.reverse.last_use[i] < 0) continue;
        const auto& v = p.values[i];
        if (v.op == "tensor") continue;
        if (v.port == "embedding") exe.saves.insert("hook_embed");
        if (v.layer < 0) continue;
        const auto& b = exe.blocks[v.layer];
        if (v.port == "residual" && !b.tensors.empty()) continue;  // retained in the tape
        if (v.port == "side_input") exe.saves.insert(b.side_input);
        else exe.saves.insert(b.hooks.at(hook_point(v.port)));
    }
}

}  // namespace

int64_t TransformerModel::kv_source(int64_t layer) const { return program_->blocks.at(layer).source; }
bool TransformerModel::has_per_layer_inputs() const { return program_->side != 0; }

bool detail::needs_resume_state(const TransformerModel& m) {
    const auto& exe = Executable::get(m);
    return exe.side || exe.shared_kv;
}

TransformerModel::TransformerModel(const detail::DecoderProgram& p, ModelConfig cfg,
                                   std::map<std::string, Weight> weights, WeightFormat format)
    : cfg_(std::move(cfg)), format_(format), w_(std::move(weights)) {
    (void)detail::knob(detail::Knob::threads);
    if (cfg_.d_mlp == 0) cfg_.d_mlp.reset();
    detail::verify_program(p, cfg_, w_.contains("unembed.weight"));
    detail::verify_weights(p, [&](const std::string& name) {
        const auto* w = weight_or_null(name);
        return w ? &w->shape : nullptr;
    });

    auto exe = std::make_shared<detail::Executable>();
    exe->side = p.layout.side;
    exe->blocks.resize(p.state.size());
    exe->hooks.emplace_back("hook_embed");
    for (const auto& v : p.values) {
        if (v.layer >= 0) continue;
        if (v.op == "embedding") exe->embedding = v.weights.front();
        if (v.op == "scale") exe->scale = true;
        if (v.port == "position") {
            exe->position = true;
            exe->learned = v.op == "learned";
            exe->hooks.emplace_back("hook_pos_embed");
        }
    }
    for (int64_t i = 0; i < std::ssize(p.state); ++i) {
        auto& b = exe->blocks[i];
        b.config = cfg_.layer_config(i);
        b.layer = i;
        const auto key = p.state[i].first;
        b.source = key < 0 ? i : p.values[key].layer;
        b.pairs = p.layout.layers[i].pairs;
        if (p.layout.layers[i].value_norm) b.value_norm = Tensor({b.config.head_dim()}, 1.f);
        if (b.source != i) exe->shared_kv = exe->blocks[b.source].shared = true;
        if (exe->side) b.output_scale = weight(detail::layer_prefix(i) + "layer_scalar").f32().data.front();
        bind_block(*exe, p, i);
    }
    bind_reverse(*exe, p);
    for (const auto& [name, w] : w_)
        if (w.dim() == 2 &&
            (name.starts_with("blocks.") || (exe->tensor_layers && name != exe->embedding && name != exe->unembedding)))
            block_weights_ += static_cast<double>(w.numel());
    exe->hooks.emplace_back("hook_final");
    program_ = std::move(exe);
}

}  // namespace tfi
