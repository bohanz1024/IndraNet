// Backward pass: gradients of a scalar function of the logits with respect to every hook point.
//
// The forward pass is TransformerModel::run_with_cache, so activations are exactly forward()'s. The backward
// pass reads them from the cache and recomputes the few intermediates that are not hook points
// (pre-norm values and pre-softcap scores). Only activation gradients are
// computed, no weight gradients, so it costs about as much as one forward pass.
#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <numbers>
#include <stdexcept>

#include "model/transformer/binding.h"
#include "model/transformer/execution.h"
#include "model/transformer/ops.h"
#include "model/transformer/placement.h"
#include "model/transformer/tensor_ops.h"
#include "support/parallel.h"
#include "support/vmath.h"
#include "tfi/transformer.h"

namespace tfi {

using detail::apply_rope_;
using detail::layer_prefix;
using detail::merge_heads;

namespace {

// dL/dx for y = x W^T (+ b), W (out, in): dy (..., out) -> (..., in).
Tensor linear_backward(const Tensor& dy, const Weight& W) {
    const int64_t out = W.shape[0], in = W.shape[1];
    Shape s = dy.shape;
    s.back() = in;
    Tensor dx = matmul(dy.reshape({-1, out}), W);
    return std::move(dx).reshape(s);
}

}  // namespace

namespace detail {

Tensor norm_backward(const TransformerModel& m, const std::string& prefix, const ModelConfig& c, const Tensor& x,
                     const Tensor& dy) {
    if (!c.has_norm()) return dy;
    const Tensor& w = m.weight(prefix + ".weight").f32();
    return norm_backward(x, dy, w, c.layernorm(), static_cast<float>(c.norm_eps));
}

Tensor norm_backward(const Tensor& x, const Tensor& dy, const Tensor& w, bool layernorm, float eps) {
    const int64_t d = x.size(-1), n = x.numel() / d;
    Tensor dx(x.shape);
    std::vector<float> g(d);
    for (int64_t r = 0; r < n; ++r) {
        const float* xi = x.ptr() + r * d;
        const float* dyi = dy.ptr() + r * d;
        float* dxi = dx.ptr() + r * d;
        for (int64_t j = 0; j < d; ++j) g[j] = dyi[j] * w.data[j];
        if (layernorm) {
            // y = xhat * w + b, xhat = (x - mean) * inv:  dx = inv * (g - mean(g) - xhat * mean(g * xhat))
            double mean = 0, var = 0;
            for (int64_t j = 0; j < d; ++j) mean += xi[j];
            mean /= d;
            for (int64_t j = 0; j < d; ++j) var += (xi[j] - mean) * (xi[j] - mean);
            var /= d;
            const float inv = 1.0f / std::sqrt(static_cast<float>(var) + eps);
            double gm = 0, gx = 0;
            for (int64_t j = 0; j < d; ++j) {
                const double xhat = (xi[j] - mean) * inv;
                gm += g[j];
                gx += g[j] * xhat;
            }
            gm /= d;
            gx /= d;
            for (int64_t j = 0; j < d; ++j) {
                const double xhat = (xi[j] - mean) * inv;
                dxi[j] = static_cast<float>(inv * (g[j] - gm - xhat * gx));
            }
        } else {  // rmsnorm: y = x * inv * w, inv = (mean(x^2) + eps)^-1/2:  dx = inv * g - x * inv^3 * mean(g * x)
            double ms = 0, gx = 0;
            for (int64_t j = 0; j < d; ++j) {
                ms += double(xi[j]) * xi[j];
                gx += double(g[j]) * xi[j];
            }
            const double inv = 1.0 / std::sqrt(static_cast<double>(static_cast<float>(ms / d) + eps));
            gx /= d;
            for (int64_t j = 0; j < d; ++j) dxi[j] = static_cast<float>(inv * g[j] - xi[j] * inv * inv * inv * gx);
        }
    }
    return dx;
}

// Add a (T, D) block into head g of an (Hg, T, D) tensor.
static void add_from(Tensor& dst, int64_t g, const Tensor& src) {
    float* d = dst.ptr() + g * src.numel();
    for (int64_t i = 0; i < src.numel(); ++i) d[i] += src.data[i];
}

AttentionGrads attention_backward(const TransformerModel& m, int64_t layer, const Tensor& dz, const Tensor& q,
                                  const Tensor& k, const Tensor& v, const Tensor& P, const Tensor* q0,
                                  const Tensor* k0, const Tensor* v0, KVGrads* shared) {
    const auto& code = detail::block_program(m, layer);
    const auto& c = code.config;
    const std::string p = layer_prefix(layer) + "attn.";
    const int64_t H = code.heads, Hkv = code.kv_heads, D = code.width, rep = H / Hkv, T = q.shape[1];
    const float scale = static_cast<float>(c.attn_scale ? *c.attn_scale : 1.0 / std::sqrt(double(D)));
    Tensor dq({H, T, D}), dk({Hkv, T, D}), dv({Hkv, T, D}), dP({H, T, T});
    for (int64_t h = 0; h < H; ++h) {
        const int64_t g = h / rep;
        Tensor dzh({T, D});
        for (int64_t t = 0; t < T; ++t)
            std::copy(dz.ptr() + t * H * D + h * D, dz.ptr() + t * H * D + (h + 1) * D, dzh.ptr() + t * D);
        Tensor qh({T, D}, std::vector<float>(q.data.begin() + h * T * D, q.data.begin() + (h + 1) * T * D));
        Tensor kh({T, D}, std::vector<float>(k.data.begin() + g * T * D, k.data.begin() + (g + 1) * T * D));
        Tensor vh({T, D}, std::vector<float>(v.data.begin() + g * T * D, v.data.begin() + (g + 1) * T * D));
        Tensor Ph({T, T}, std::vector<float>(P.data.begin() + h * T * T, P.data.begin() + (h + 1) * T * T));

        Tensor dPh = matmul(dzh, vh, /*transpose_b=*/true);  // dz_h v^T
        std::ranges::copy(dPh.data, dP.ptr() + h * T * T);
        add_from(dv, g, matmul(transpose2d(Ph), dzh));  // P^T dz_h

        // Softmax backward, then the softcap's tanh and the scale. Masked entries have P = 0.
        Tensor dS({T, T});
        Tensor raw;  // q k^T, needed only for the softcap derivative
        if (c.attn_logit_softcap) raw = matmul(qh, kh, true);
        for (int64_t i = 0; i < T; ++i) {
            const float* pr = Ph.ptr() + i * T;
            const float* dpr = dPh.ptr() + i * T;
            double s = 0;
            for (int64_t j = 0; j < T; ++j) s += double(pr[j]) * dpr[j];
            for (int64_t j = 0; j < T; ++j) {
                float ds = pr[j] * static_cast<float>(dpr[j] - s);
                if (c.attn_logit_softcap && pr[j] != 0.f) {
                    const float cap = static_cast<float>(*c.attn_logit_softcap);
                    const float th = vm::tanh(raw.data[i * T + j] * scale / cap);
                    ds *= 1.f - th * th;
                }
                dS.data[i * T + j] = ds * scale;
            }
        }
        Tensor dqh = matmul(dS, kh);               // dS k
        Tensor dkh = matmul(transpose2d(dS), qh);  // dS^T q
        std::ranges::copy(dqh.data, dq.ptr() + h * T * D);
        add_from(dk, g, dkh);
    }
    AttentionGrads r;
    r.pattern = std::move(dP);
    r.q = dq;
    const bool writer = code.source == layer;
    // The producer's edits, rotation and normalization precede *all*
    // readers. Accumulate their contributions before passing that boundary.
    if (!writer && !shared) throw std::logic_error("attention_backward: missing shared K/V gradients");
    if (shared && !shared->k.empty()) {
        add_(dk, shared->k);
        add_(dv, shared->v);
        *shared = {};
    }
    if (writer) {
        r.k = dk;
        r.v = dv;
    } else *shared = {std::move(dk), std::move(dv)};
    if (code.rotary) {
        apply_rope_(dq, c, true, nullptr, code.pairs);
        if (writer) apply_rope_(dk, c, true, nullptr, code.pairs);
    }
    if (code.qk_norm) {
        if (!q0 || (writer && !k0)) throw std::logic_error("attention_backward: missing Q/K projections");
        ModelConfig qc = c;
        if (!qc.has_norm()) qc.norm = "rmsnorm";
        dq = norm_backward(m, p + "q_norm", qc, *q0, dq);
        if (writer) dk = norm_backward(m, p + "k_norm", qc, *k0, dk);
    }
    r.q_proj = merge_heads(dq);
    if (!writer) return r;
    if (!code.value_norm.empty()) {
        if (!v0) throw std::logic_error("attention_backward: missing V projection");
        dv = norm_backward(*v0, dv, code.value_norm, false, c.norm_eps);
    }
    r.k_proj = merge_heads(dk);
    r.v_proj = merge_heads(dv);
    return r;
}

}  // namespace detail

using detail::norm_backward;

namespace {

struct Backward {
    const TransformerModel& m;
    const ActivationCache& a;
    ActivationCache& grads;
    const NameFilter& filter;
    const detail::TensorTape& tape;
    // Gradients of this many functions of the same forward pass at once, their rows stacked (copies * T, width):
    // the linear layers then multiply larger matrices. (pull_back; hook points inside attention are not reported.)
    int64_t copies = 1;
    std::map<int64_t, std::vector<detail::KVGrads>> pending{};
    Tensor side{};  // the slices' cotangents, only when propagating to hook_embed

    const Tensor& act(const std::string& name) const { return a.at(name); }
    void report(const std::string& name, const Tensor& g) const {
        if (!filter || filter(name)) grads[name] = g;
    }
    // A (T, width) value of the forward pass against the stacked gradients: each function's rows read the same.
    Tensor stacked(Tensor t) const {
        if (copies == 1) return t;
        Tensor out({copies * t.shape[0], t.shape[1]});
        for (int64_t c = 0; c < copies; ++c) std::ranges::copy(t.data, out.ptr() + c * t.numel());
        return out;
    }
    Tensor norm_bwd(const std::string& prefix, const ModelConfig& c, const Tensor& x, const Tensor& dy) const {
        if (!c.has_norm()) return dy;
        return copies == 1 ? norm_backward(m, prefix, c, x, dy) : norm_backward(m, prefix, c, stacked(x), dy);
    }

    // dL/d(attention input) from dL/d(attention output before any sandwich norm), (T, d_model).
    Tensor attention(const detail::BlockVjp& step, const Tensor& dout) {
        const auto layer = step.layer;
        const bool writer = step.kv == layer;
        const auto& code = detail::block_program(m, layer);
        const std::string p = layer_prefix(layer) + "attn.";
        const Tensor& q = act(p + "hook_q");  // (H, T, D)
        const int64_t H = code.heads, Hkv = code.kv_heads, D = code.width, T = q.shape[1];

        Tensor dz = linear_backward(dout, m.weight(p + "o_proj.weight"));  // (T, H*D)
        if (copies == 1) report(p + "hook_z", dz.reshape({T, H, D}));
        Tensor q0, k0, v0;  // the projections before the head norms
        const Tensor& x = act(layer_prefix(layer) + "hook_attn_in");
        if (code.qk_norm) {
            q0 = detail::split_heads(linear(x, m.weight(p + "q_proj.weight"), m.weight_or_null(p + "q_proj.bias")), H,
                                     D);
            if (writer)
                k0 = detail::split_heads(linear(x, m.weight(p + "k_proj.weight"), m.weight_or_null(p + "k_proj.bias")),
                                         Hkv, D);
        }
        if (!code.value_norm.empty())
            v0 = detail::split_heads(linear(x, m.weight(p + "v_proj.weight"), m.weight_or_null(p + "v_proj.bias")),
                                     Hkv, D);
        const auto& owner = detail::block_program(m, step.kv);
        const Tensor& k = act(owner.hooks[detail::names::kHookK]);
        const Tensor& v = act(owner.hooks[detail::names::kHookV]);
        const Tensor& P = act(p + "hook_pattern");
        detail::KVGrads* sums = nullptr;
        if (owner.shared) sums = pending.try_emplace(step.kv, copies).first->second.data();
        auto apply = [&](const Tensor& d, int64_t i) {
            return detail::attention_backward(m, layer, d, q, k, v, P, &q0, &k0, &v0, sums ? sums + i : nullptr);
        };
        detail::AttentionGrads g;
        if (copies == 1) {
            g = apply(dz, 0);
            report(p + "hook_pattern", g.pattern);
            report(p + "hook_q", g.q);
            if (writer) {
                report(p + "hook_k", g.k);
                report(p + "hook_v", g.v);
            }
        } else {
            g.q_proj = Tensor({copies * T, H * D});
            if (writer) {
                g.k_proj = Tensor({copies * T, Hkv * D});
                g.v_proj = Tensor({copies * T, Hkv * D});
            }
            detail::parallel_for(copies, [&](int64_t i) {
                const float* src = dz.ptr() + i * T * H * D;
                const Tensor dzi({T, H * D}, std::vector<float>(src, src + T * H * D));
                const detail::AttentionGrads gi = apply(dzi, i);
                std::ranges::copy(gi.q_proj.data, g.q_proj.ptr() + i * T * H * D);
                if (!writer) return;
                std::ranges::copy(gi.k_proj.data, g.k_proj.ptr() + i * T * Hkv * D);
                std::ranges::copy(gi.v_proj.data, g.v_proj.ptr() + i * T * Hkv * D);
            });
        }
        Tensor dx = linear_backward(g.q_proj, m.weight(p + "q_proj.weight"));
        if (!writer) return dx;
        add_(dx, linear_backward(g.k_proj, m.weight(p + "k_proj.weight")));
        add_(dx, linear_backward(g.v_proj, m.weight(p + "v_proj.weight")));
        return dx;
    }

    // dL/d(MLP input) from dL/d(MLP output before any sandwich norm).
    Tensor mlp(int64_t layer, const Tensor& dout) const {
        const auto& code = detail::block_program(m, layer);
        const std::string p = layer_prefix(layer) + "mlp.";
        const auto& fn = code.activation;
        Tensor dpost = linear_backward(dout, m.weight(p + "down.weight"));
        report(p + "hook_post", dpost);
        const Tensor& pre = act(p + "hook_pre");
        Tensor dact = pre;
        detail::activation_grad_(dact, fn);
        dact = stacked(std::move(dact));
        if (!code.gated) {
            Tensor dpre = mul(dpost, dact);
            report(p + "hook_pre", dpre);
            return linear_backward(dpre, m.weight(p + "up.weight"));
        }
        // post = act(gate(x)) * up(x)
        const Tensor& up = act(p + "hook_up");
        Tensor activated = pre;
        detail::activate_(activated, fn);
        activated = stacked(std::move(activated));
        Tensor dpre = mul(mul(dpost, stacked(up)), dact);
        report(p + "hook_pre", dpre);
        Tensor dx = linear_backward(dpre, m.weight(p + "gate.weight"));
        Tensor dup = mul(dpost, activated);
        report(p + "hook_up", dup);
        add_(dx, linear_backward(dup, m.weight(p + "up.weight")));
        return dx;
    }

    // The tape names the saved input of a norm, the operands of a
    // pre-norm sum, or the input to a projection we can recompute.
    Tensor normalize(const detail::BlockProgram& code, const detail::Pullback& step, const Tensor& g) const {
        using namespace detail::names;
        const auto p = layer_prefix(code.layer);
        const auto name = p + kParamPrefix[step.parameter];
        const auto& input = act(code.hooks[step.input]);
        if (step.rhs >= 0) return norm_bwd(name, code.config, add(input, act(code.hooks[step.rhs])), g);
        if (step.input == kHookZ || step.input == kHookPost) {
            const bool attention = step.input == kHookZ;
            const auto layer = p + (attention ? "attn.o_proj" : "mlp.down");
            const auto project = [&](const Tensor& x) {
                return linear(x, m.weight(layer + ".weight"), m.weight_or_null(layer + ".bias"));
            };
            Tensor raw = attention ? project(input.reshape({input.shape[0], -1})) : project(input);
            return norm_bwd(name, code.config, raw, g);
        }
        return norm_bwd(name, code.config, input, g);
    }

    // VJP of (x + norm(project(activation(gate(x)) * input))) * scale.
    // Reconstruct x from the two saved summands, including their edits.
    // Inverting the output scale would lose information at zero.
    void side_branch(const detail::BlockVjp& step, Tensor& g) {
        const auto& code = detail::block_program(m, step.layer);
        const auto p = layer_prefix(step.layer);
        const Tensor& input = act(code.side_input);
        const Weight& gate = m.weight(p + "per_layer_input_gate.weight");
        const Weight& projection = m.weight(p + "per_layer_projection.weight");
        Tensor pre = linear(add(act(p + "hook_resid_mid"), act(p + "hook_mlp_out")), gate);
        Tensor activated = pre;
        detail::activate_(activated, "gelu_tanh");
        Tensor raw = linear(mul(activated, input), projection);
        for (auto& x : g.data) x *= code.output_scale;
        report(code.side_out, g);
        Tensor dproduct = linear_backward(norm_bwd(p + "post_per_layer_input_norm", code.config, raw, g), projection);
        if (copies == 1) {
            Tensor dinput = mul(dproduct, activated);
            report(code.side_input, dinput);
            if (!side.empty()) {
                const auto width = input.shape[1];
                for (int64_t r = 0; r < input.shape[0]; ++r)
                    std::copy_n(dinput.ptr() + r * width, width, side.ptr() + r * side.shape[1] + step.side_offset);
            }
        }
        detail::activation_grad_(pre, "gelu_tanh");
        add_(g, linear_backward(mul(dproduct, stacked(mul(pre, input))), gate));
    }

    // Only the normalized projection of the side input depends on the
    // embedding. The table lookup depends directly on integer tokens.
    void embedding(Tensor& g) const {
        if (side.empty()) return;
        const auto& cfg = m.cfg();
        const auto& w = m.weight("per_layer_model_projection.weight");
        const auto factor = static_cast<float>(1 / std::sqrt(double(cfg.d_model)));
        Tensor x = linear(act("hook_embed"), w);
        for (auto& v : x.data) v *= factor;
        x.shape = {side.shape[0], cfg.n_layers, side.shape[1] / cfg.n_layers};
        Tensor dy = scale(side, std::numbers::sqrt2_v<float> / 2);
        dy.shape = x.shape;
        Tensor dx = norm_backward(m, "per_layer_projection_norm", cfg, x, dy);
        dx.shape = side.shape;
        for (auto& v : dx.data) v *= factor;
        add_(g, linear_backward(dx, w));
    }

    void tensor(const detail::BlockProgram& code, const detail::Adjoint& rule, Tensor* slots) const {
        const int id = rule.id;
        using namespace detail::names;
        const auto& v = code.tensors[id];
        Tensor dy = std::move(slots[id]);
        if (!v.port.empty()) report(v.port, dy);
        auto contribute = [&](size_t i, Tensor dx) {
            auto& dst = slots[rule.targets[i]];
            if (dst.empty()) dst = std::move(dx);
            else add_(dst, dx);
        };
        if (v.tensor.op == "history_k" || v.tensor.op == "history_v") {
            // Gradient passes have one sequence and no cached prefix.
            contribute(0, std::move(dy));
        } else if (v.tensor.op == "attention") {
            const auto& names = code.hooks;
            report(names[kHookZ], dy);
            dy.shape = {dy.shape[0], code.heads * code.width};
            auto g = detail::attention_backward(m, code.layer, dy, act(names[kHookQ]), act(names[kHookK]),
                                                act(names[kHookV]), act(names[kHookPattern]), nullptr, nullptr);
            report(names[kHookPattern], g.pattern);
            report(names[kHookQ], g.q);
            report(names[kHookK], g.k);
            report(names[kHookV], g.v);
            contribute(0, std::move(g.q));
            contribute(1, std::move(g.k));
            contribute(2, std::move(g.v));
        } else {
            std::vector<const Tensor*> args;
            for (auto src : rule.reads) args.push_back(&tape[code.layer][src]);
            auto dx = detail::differentiate(v.tensor, args, dy, m, v.weights);
            for (size_t i = 0; i < dx.size(); ++i) contribute(i, std::move(dx[i]));
        }
    }

    Tensor block(const detail::BlockVjp& block, Tensor seed) {
        using detail::Pullback;
        const auto& code = detail::block_program(m, block.layer);
        std::array<Tensor, detail::BlockVjp::slots> fixed;
        std::vector<Tensor> scratch;
        if (!code.tensors.empty()) scratch.resize(code.tensors.size() + 1);  // post-residual seed
        Tensor* slots = scratch.empty() ? fixed.data() : scratch.data();
        slots[block.steps.front().src] = std::move(seed);
        for (const auto& step : block.steps) {
            auto& g = slots[step.src];
            if (step.point != detail::names::kHookPoints) report(code.hooks[step.point], g);
            switch (step.op) {
                case Pullback::identity: break;
                case Pullback::add: slots[step.rhs] = g; break;  // sole residual consumer of the branch
                case Pullback::normalize: g = normalize(code, step, g); break;
                case Pullback::mlp: g = mlp(block.layer, g); break;
                case Pullback::attention: g = attention(block, g); break;
                case Pullback::side: side_branch(block, g); break;
                case Pullback::tensor: tensor(code, block.tensors[step.input], slots); continue;
            }
            auto& dst = slots[step.dst];
            if (dst.empty()) dst = std::move(g);
            else add_(dst, g);
        }
        auto& dx = slots[block.residual];
        report(code.hooks[detail::names::kHookResidPre], dx);
        return std::move(dx);
    }
};

}  // namespace

Tensor TransformerModel::run_with_gradients(const Tokens& tokens,
                                            const std::function<Tensor(const Tensor& logits)>& dlogits_fn,
                                            ActivationCache& grads, NameFilter filter, ActivationCache* acts,
                                            const Hooks* hooks) const {
    return detail::gradient_pass(*this, tokens, dlogits_fn, grads, filter, acts, hooks, false);
}

Tensor detail::gradient_pass(const TransformerModel& m, const Tokens& tokens,
                             const std::function<Tensor(const Tensor&)>& dlogits_fn, ActivationCache& grads,
                             const NameFilter& filter, ActivationCache* acts, const Hooks* hooks, bool last_only) {
    if (Tensor logits; gradients_on_gpu(m, tokens, dlogits_fn, grads, filter, acts, hooks, logits, last_only))
        return logits;
    ActivationCache cache;
    const auto& program = Executable::get(m);
    TensorTape tape(program.tensor_layers ? program.blocks.size() : 0);
    NameFilter save;
    if (!acts) save = [&](const std::string& name) { return program.saves.contains(name); };
    Tensor logits = single_pass(m, {.len = std::ssize(tokens), .tokens = &tokens, .captured = &cache}, hooks, last_only,
                                nullptr, std::move(save), &tape);
    Tensor dl = dlogits_fn(logits);
    const ModelConfig& cfg = m.cfg();
    final_softcap_grad_(cfg, logits, dl);
    grads.clear();
    Backward bw{m, cache, grads, filter, tape};
    Tensor g = matmul(dl, m.unembed());
    if (last_only && tokens.size() > 1) {
        // Only the last predictor seeds the backward pass. Earlier residuals can still
        // receive gradients through attention, so keep their rows in the block program.
        Tensor all({std::ssize(tokens), cfg.d_model}, 0.f);
        std::copy_n(g.ptr(), cfg.d_model, all.ptr() + (tokens.size() - 1) * cfg.d_model);
        g = std::move(all);
    }
    bw.report("hook_final", g);
    const int64_t L = cfg.n_layers;
    if (program.final_norm)
        g = norm_backward(m, "ln_final", cfg, cache.at(layer_prefix(L - 1) + "hook_resid_post"), g);
    if (program.side) bw.side = Tensor({std::ssize(tokens), L * program.side});
    for (const auto& step : program.reverse) g = bw.block(step, std::move(g));
    bw.embedding(g);
    bw.report("hook_embed", g);
    if (program.position) bw.report("hook_pos_embed", g);
    if (acts) *acts = std::move(cache);
    return logits;
}

void TransformerModel::pull_back(const Tokens& sequence, const Tensor& U, int64_t first, int64_t last,
                      const std::vector<int64_t>& layers, std::vector<Tensor>& into,
                      const detail::PullBackOptions& opt) const {
    const int64_t d = cfg_.d_model, N = U.dim() == 2 ? U.shape[0] : 0, L = cfg_.n_layers;
    if (U.dim() != 2 || U.shape[1] != d)
        throw std::invalid_argument("pull_back: directions must be (N, d_model), got " + shape_str(U.shape));
    if (first < 0 || last > std::ssize(sequence) || first >= last)
        throw std::invalid_argument(std::format("pull_back: positions [{}, {}) of {}", first, last, sequence.size()));
    if (into.size() != layers.size()) throw std::invalid_argument("pull_back: one result per layer");
    for (size_t i = 0; i < layers.size(); ++i) {
        if (layers[i] < 0 || layers[i] >= L) throw std::out_of_range("pull_back: layer out of range");
        if (into[i].shape != Shape{N, d}) throw std::invalid_argument("pull_back: results must be (N, d_model)");
    }
    if (N == 0 || layers.empty()) return;
    const Tokens tokens(sequence.begin(), sequence.begin() + last);  // causal: later positions change nothing
    const int64_t T = last;
    const int64_t bottom = *std::ranges::min_element(layers);  // blocks above it are all the backward pass crosses
    const float scale = opt.scale / static_cast<float>(last - first);
    if (detail::pull_back_on_gpu(*this, tokens, U, first, last, layers, scale, into, opt)) return;

    ActivationCache cache;
    auto capture = [&](const std::string& name) {
        if (!program_->saves.contains(name)) return false;
        const auto l = detail::hook_layer(name);
        if (l > bottom) return true;
        // A later attention block may read a producer below the cutoff.
        return l >= 0 && program_->blocks[l].shared && (name.ends_with("attn.hook_k") || name.ends_with("attn.hook_v"));
    };
    detail::Segment s{.len = T, .tokens = &tokens, .captured = &cache};
    s.pick.emplace();  // pull_back seeds the final residual directly, without logits
    detail::TensorTape tape(program_->tensor_layers ? L : 0);
    detail::single_pass(*this, std::move(s), nullptr, false, nullptr, capture, &tape);
    ActivationCache grads;
    const NameFilter none = [](const std::string&) { return false; };
    const int64_t per = program_->tensor_layers ? 1 : std::max<int64_t>(1, detail::kPullBackRows / T);
    for (int64_t n0 = 0; n0 < N; n0 += per) {
        const int64_t C = std::min(per, N - n0);
        Tensor g({C * T, d});
        for (int64_t c = 0; c < C; ++c)
            for (int64_t t = first; t < last; ++t)
                std::copy_n(U.ptr() + (n0 + c) * d, d, g.ptr() + (c * T + t) * d);
        Backward bw{*this, cache, grads, none, tape, C};
        for (const auto& step : program_->reverse) {
            const auto l = step.layer;
            for (size_t i = 0; i < layers.size(); ++i) {
                if (layers[i] != l) continue;
                for (int64_t c = 0; c < C; ++c) {
                    float* row = into[i].ptr() + (n0 + c) * d;
                    for (int64_t t = first; t < last; ++t) {
                        const float* src = g.ptr() + (c * T + t) * d;
                        for (int64_t j = 0; j < d; ++j) row[j] += scale * src[j];
                    }
                }
            }
            if (l == bottom) break;
            g = bw.block(step, std::move(g));
        }
    }
}

}  // namespace tfi
