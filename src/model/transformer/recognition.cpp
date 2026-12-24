#include "model/transformer/recognition.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <string_view>

#include "model/program/program.h"

namespace tfi::detail {
namespace {

struct NoMatch {};
void check(bool ok) {
    if (!ok) throw NoMatch{};
}

using Id = int64_t;

// Walk back from the readout through the residual chain. Never assume that
// independent projections were emitted in a particular topological order.
// The graph verifier has already established arities, dominance and types.
struct Matcher {
    const ProgramIR& g;
    DecoderPlan plan;
    std::vector<bool> seen;
    Ports* weights = nullptr;
    int64_t rows = 0, width = 0, past = 0, positions = -1, side_input = -1;

    explicit Matcher(const ProgramIR& graph) : g(graph), seen(g.values.size()) {}

    const Instruction& at(Id id) const {
        check(id >= 0 && id < std::ssize(g.values));
        return g.values[id];
    }
    const Instruction& op(Id id, std::string_view kind) {
        check(at(id).op == kind);
        seen[id] = true;
        return at(id);
    }
    Id unary(Id id, std::string_view kind) { return op(id, kind).inputs[0]; }
    Id reshape(Id id, const Shape& shape) {
        check(at(id).shape == shape);
        return unary(id, "reshape");
    }
    Id transpose(Id id, const Shape& axes) {
        check(at(id).axes == axes);
        return unary(id, "transpose");
    }
    Id scaled(Id id, double factor) {
        check(float(at(id).number) == float(factor));
        return unary(id, "scale");
    }
    void weight(Id id, const std::string& key) {
        op(id, "param");
        check(weights->emplace(key, id).second);
    }
    Id weighted(Id id, const char* kind, const std::string& key) {
        const auto& args = op(id, kind).inputs;
        check(args.size() == 2);
        weight(args[1], key + ".weight");
        return args[0];
    }
    Id norm(Id id, const std::string& key) {
        check(at(id).mode == "rmsnorm" && at(id).number == plan.config.norm_eps);
        return weighted(id, "normalize", key);
    }
    Id project(Id id, const std::string& key) { return weighted(id, "linear", key); }
    Id split(Id id, int64_t heads, int64_t dim, const std::string& key) {
        return project(reshape(transpose(id, {1, 0, 2}), {rows, heads, dim}), key);
    }
    Id slice(Id id, int64_t axis, int64_t start, int64_t stop) {
        const auto& v = op(id, "slice");
        check(v.axis == axis && v.start == start && v.stop == stop);
        return v.inputs[0];
    }

    // Proportional rotation pairs across the full head and leaves a tail of
    // each half intact. This differs from rotating a narrower prefix.
    Id rotation(Id id, ModelConfig& c, int64_t& pairs) {
        Id raw = -1;
        pairs = 0;
        if (at(id).op == "concat") {
            const auto& v = op(id, "concat");
            check(v.axis == 2 && v.inputs.size() == 4);
            const int64_t half = c.head_dim() / 2;
            pairs = at(v.inputs[0]).stop;
            check(pairs > 0 && pairs < half);
            id = slice(v.inputs[0], 2, 0, pairs);
            raw = slice(v.inputs[1], 2, pairs, half);
            check(slice(v.inputs[2], 2, half, half + pairs) == id);
            check(slice(v.inputs[3], 2, half + pairs, 2 * half) == raw);
        }
        const auto& v = op(id, "rope");
        if (raw >= 0) check(v.fraction == 1 && raw == v.inputs[0]);
        if (positions < 0) positions = v.inputs[1];
        check(positions == v.inputs[1]);
        c.rope_theta = v.number;
        c.rope_fraction = v.fraction;
        return v.inputs[0];
    }

    Id append(Id id, int64_t kv, int64_t dim) {
        const auto& v = op(id, "concat");
        check(v.axis == 1 && v.inputs.size() == 2);
        const auto& state = op(v.inputs[0], "state");
        const auto it = g.updates.find(state.name);
        check(it != g.updates.end() && it->second == id && state.shape.size() == 3);
        if (!past) past = state.shape[1];
        check(past < 0 && past != rows && state.shape == Shape{kv, past, dim});
        check(at(v.inputs[1]).shape == Shape{kv, rows, dim});
        return v.inputs[1];
    }

    // Match both ordinary attention and grouped-query attention expressed
    // with a broadcast group axis. Record the K/V pair as a single dependency.
    Id attention(Ports& p, Id merged, ModelConfig& c) {
        const Id z = p["context"] = unary(merged, "reshape");
        const auto& shape = at(z).shape;
        check(shape.size() == 3 && shape[0] == rows && shape[1] > 0 && shape[2] > 0);
        const int64_t heads = c.n_heads = shape[1], dim = shape[2];
        c.d_head = dim;
        check(at(merged).shape == Shape{rows, heads * dim});
        Id mix = transpose(z, {1, 0, 2});
        const bool grouped = at(mix).op == "reshape";
        if (grouped) mix = unary(mix, "reshape");
        const auto& mv = op(mix, "matmul").inputs;
        Id pattern = grouped ? unary(mv[0], "reshape") : mv[0];
        p["probabilities"] = pattern;
        const auto& sm = op(pattern, "softmax");
        check(sm.axis == 2 && sm.shape.size() == 3);
        const int64_t keys = sm.shape[2];
        check(keys < 0 && sm.shape == Shape{heads, rows, keys});
        const auto& mask = op(sm.inputs[0], "causal_mask");
        if (mask.number) c.sliding_window = static_cast<int64_t>(mask.number);
        Id score = mask.inputs[0];
        c.attn_scale = 1;
        if (at(score).op == "scale") {
            c.attn_scale = at(score).number;
            check(float(*c.attn_scale) > 0);
            score = unary(score, "scale");
        }
        const auto& qk = op(grouped ? unary(score, "reshape") : score, "matmul").inputs;
        Id q = qk[0], k = transpose(qk[1], grouped ? Shape{0, 1, 3, 2} : Shape{0, 2, 1}), v = mv[1];
        int64_t kv = heads;
        if (grouped) {
            check(at(q).shape.size() == 4);
            kv = at(q).shape[0];
            check(kv > 0 && heads % kv == 0);
            q = reshape(q, {kv, heads / kv, rows, dim});
            k = reshape(k, {kv, 1, keys, dim});
            v = reshape(v, {kv, 1, keys, dim});
            check(at(mv[0]).shape == Shape{kv, heads / kv, rows, keys});
        }
        check(at(q).shape == Shape{heads, rows, dim});
        check(at(k).shape == Shape{kv, keys, dim} && at(v).shape == at(k).shape);
        c.n_kv_heads = kv;
        p["query"] = q;
        p["keys"] = k;
        p["values"] = v;
        return q;
    }

    // Match a block's token-conditioned feed-forward branch and scale.
    Id side_branch(Ports& p, Id output) {
        const auto& scaled = op(output, "multiply").inputs;
        weight(scaled[1], "layer_scalar");
        check(at(scaled[1]).shape == Shape{1});
        const auto& add = op(scaled[0], "add").inputs;
        const Id h = p["side_out"] = add[1];
        const Id prod = project(norm(h, "post_per_layer_input_norm"), "per_layer_projection");
        const auto& args = op(prod, "multiply").inputs;
        const auto& part = op(args[0], "slice");
        p["side_input"] = args[0];
        if (side_input < 0) {
            side_input = part.inputs[0];
            plan.side = part.stop - part.start;
        }
        check(part.inputs[0] == side_input && part.axis == 1 && part.shape == Shape{rows, plan.side});
        check(at(args[1]).mode == "gelu_tanh" && at(args[1]).shape == part.shape);
        check(project(unary(args[1], "activate"), "per_layer_input_gate") == add[0]);
        check(at(add[0]).shape == Shape{rows, width} && at(h).shape == at(add[0]).shape);
        return add[0];
    }

    Id block(DecoderLayer& layer, ModelConfig& c, Id output) {
        Ports& p = layer.ports;
        p["output"] = output;
        if (at(output).op == "multiply") output = side_branch(p, output);
        const auto& add = op(output, "add").inputs;
        const Id mid = p["middle"] = add[0], mlp = p["mlp_out"] = add[1];
        const bool sandwich = at(mlp).op == "normalize";
        c.norm_position = sandwich ? "sandwich" : "pre";
        const Id hidden = p["hidden"] = project(sandwich ? norm(mlp, "ln2_post") : mlp, "mlp.down");
        const auto& prod = op(hidden, "multiply").inputs;
        const Id gate = p["preactivation"] = unary(prod[0], "activate");
        const Id up = p["up"] = prod[1];
        c.activation = at(prod[0]).mode;
        check(c.activation != "sigmoid");
        c.mlp = c.activation == "silu" ? "swiglu" : "glu";
        const Id input = p["mlp_in"] = project(gate, "mlp.gate");
        check(project(up, "mlp.up") == input && at(up).shape == at(gate).shape);
        check(norm(input, "ln2") == mid);
        c.d_mlp = at(gate).shape.back();
        const auto& residual = op(mid, "add").inputs;
        const Id x = residual[0], out = p["attention_out"] = residual[1];
        for (Id id : {x, out, mid, mlp}) check(at(id).shape == Shape{rows, width});
        const Id merged = project(sandwich ? norm(out, "ln1_post") : out, "attn.o_proj");
        Id q = attention(p, merged, c);
        q = rotation(q, c, layer.pairs);
        c.qk_norm = at(q).op == "normalize";
        if (c.qk_norm) q = norm(q, "attn.q_norm");
        const Id h = p["attention_in"] = split(q, c.n_heads, c.head_dim(), "attn.q_proj");
        check(norm(h, "ln1") == x);
        if (at(x).op != "identity") return x;
        p["residual"] = x;
        return unary(x, "identity");
    }

    void bind_weights(const Ports& bindings, const std::string& prefix) {
        for (const auto& [key, id] : bindings)
            check(plan.weights.emplace(prefix + key, at(id).name).second);
    }

    void key_value(DecoderLayer& layer, const ModelConfig& c) {
        Ports& p = layer.ports;
        const int64_t kv = c.kv_heads(), dim = c.head_dim();
        Id k = p["key"] = append(p.at("keys"), kv, dim);
        Id v = p["value"] = append(p.at("values"), kv, dim);
        ModelConfig key;
        key.d_head = dim;
        int64_t pairs;
        k = rotation(k, key, pairs);
        check(key.rope_theta == c.rope_theta && key.rope_fraction == c.rope_fraction && pairs == layer.pairs);
        if (c.qk_norm) k = norm(k, "attn.k_norm");
        if (at(v).op == "normalize") {
            const auto& n = op(v, "normalize");
            check(n.inputs.size() == 1 && n.mode == "rmsnorm" && n.number == plan.config.norm_eps);
            layer.value_norm = true;
            v = n.inputs[0];
        }
        check(split(k, kv, dim, "attn.k_proj") == p.at("attention_in"));
        check(split(v, kv, dim, "attn.v_proj") == p.at("attention_in"));
    }

    void side_inputs(Id x, Id tokens) {
        const auto& cfg = plan.config;
        const int64_t side = plan.side, layers = cfg.n_layers;
        const Id sum = scaled(side_input, std::sqrt(0.5));
        const auto& terms = op(sum, "add").inputs;
        const Shape shape{rows, layers * side};
        check(at(terms[1]).shape == shape);
        Id lookup = scaled(terms[1], std::sqrt(double(side)));
        check(weighted(lookup, "embedding", "embed_tokens_per_layer") == tokens);
        check(at(at(lookup).inputs[1]).shape == Shape{cfg.vocab_size, layers * side});
        Id h = norm(reshape(terms[0], shape), "per_layer_projection_norm");
        h = scaled(reshape(h, {rows, layers, side}), 1.0 / std::sqrt(double(width)));
        check(project(h, "per_layer_model_projection") == x);
        for (int64_t i = 0; i < layers; ++i) {
            const auto& p = plan.layers[i].ports;
            check(p.contains("side_input") && slice(p.at("side_input"), 1, i * side, (i + 1) * side) == side_input);
        }
    }

    void layers(std::vector<ModelConfig>& options, std::vector<Ports>& bindings) {
        std::ranges::reverse(plan.layers);
        std::ranges::reverse(options);
        std::ranges::reverse(bindings);
        auto& cfg = plan.config;
        const auto& first = options.front();
        cfg.n_layers = std::ssize(plan.layers);
        cfg.n_heads = first.n_heads;
        cfg.n_kv_heads = first.n_kv_heads;
        cfg.d_mlp = first.d_mlp;
        cfg.d_head = first.d_head;
        cfg.norm_position = first.norm_position;
        cfg.mlp = first.mlp;
        cfg.activation = first.activation;
        cfg.qk_norm = first.qk_norm;
        cfg.attn_scale = first.attn_scale;
        cfg.rope_theta = first.rope_theta;
        cfg.rope_fraction = first.rope_fraction;
        cfg.sliding_window = first.sliding_window;
        std::map<std::pair<Id, Id>, int64_t> owners;
        for (int64_t i = 0; i < cfg.n_layers; ++i) {
            const auto& c = options[i];
            check(c.n_heads == cfg.n_heads && c.n_kv_heads == cfg.n_kv_heads && c.d_mlp == cfg.d_mlp &&
                  c.norm_position == cfg.norm_position && c.activation == cfg.activation && c.qk_norm == cfg.qk_norm);
            if (c.d_head != cfg.d_head || c.rope_theta != cfg.rope_theta || c.sliding_window != cfg.sliding_window ||
                c.attn_scale != cfg.attn_scale || c.rope_fraction != cfg.rope_fraction) {
                cfg.layer_overrides[i] = json::parse(std::format(
                    R"({{"d_head":{},"rope_theta":{},"rope_fraction":{},"attn_scale":{},"sliding_window":{}}})",
                    c.head_dim(), c.rope_theta, c.rope_fraction, *c.attn_scale,
                    c.sliding_window ? std::to_string(*c.sliding_window) : "null"));
            }
            auto& b = plan.layers[i];
            const auto& p = b.ports;
            const auto [it, fresh] = owners.emplace(std::pair{p.at("keys"), p.at("values")}, i);
            b.source = it->second;
            weights = &bindings[i];
            if (fresh) key_value(b, c);
            bind_weights(bindings[i], std::format("blocks.{}.", i));
        }
        check(owners.size() * 2 == g.states.size());
    }

    // Contract the verified VJPs at the same boundaries as the forward
    // kernels. Follow concat's current-row adjoints to the producing block
    // and the slice adjoint to its offset in the embedding projection.
    void reverse() {
        std::vector<const Adjoint*> rules(g.values.size());
        std::map<Id, int64_t> blocks;
        std::map<std::pair<Id, Id>, int64_t> producers;
        for (int64_t i = 0; i < plan.config.n_layers; ++i) {
            const auto& p = plan.layers[i].ports;
            blocks.emplace(p.at("output"), i);
            if (p.contains("key")) producers.emplace(std::pair{p.at("key"), p.at("value")}, i);
        }
        for (const auto& step : g.reverse.steps) rules[step.id] = &step;
        for (const auto& step : g.reverse.steps) {
            const auto it = blocks.find(step.id);
            if (it == blocks.end()) continue;
            const auto i = it->second;
            const auto& p = plan.layers[i].ports;
            auto current = [&](Id id) {
                const auto* rule = rules[id];
                check(rule && rule->op == "concat_vjp" && rule->targets.size() == 2);
                return rule->targets.back();
            };
            const auto owner = producers.find({current(p.at("keys")), current(p.at("values"))});
            check(owner != producers.end() && owner->second == plan.layers[i].source);
            int64_t offset = -1;
            if (step.op == "multiply_vjp") {
                const auto* slice = rules[p.at("side_input")];
                check(slice && slice->op == "slice_vjp" && slice->targets.front() == side_input);
                offset = at(slice->id).start;
            }
            plan.reverse.push_back({i, owner->second, offset});
        }
        check(plan.reverse.size() == plan.layers.size());
    }

    void run() {
        check(g.inputs.size() == 2 && g.outputs.size() == 1 && g.outputs.contains("logits"));
        Ports global;
        weights = &global;
        auto& cfg = plan.config;
        Id logits = plan.ports["logits"] = g.outputs.at("logits");
        if (at(logits).op == "softcap") {
            cfg.final_logit_softcap = at(logits).number;
            logits = unary(logits, "softcap");
        }
        const auto& readout = op(logits, "linear").inputs;
        check(readout.size() == 2);
        const Id final = plan.ports["final"] = readout[0];
        cfg.norm_eps = at(final).number;
        Id x = norm(final, "ln_final");
        check(at(x).shape.size() == 2);
        rows = at(x).shape[0];
        width = cfg.d_model = at(x).shape[1];
        check(rows < 0 && width > 0);
        std::vector<ModelConfig> options;
        std::vector<Ports> bindings;
        while (at(x).op == "add" || at(x).op == "multiply") {
            weights = &bindings.emplace_back();
            x = block(plan.layers.emplace_back(), options.emplace_back(), x);
        }
        check(!plan.layers.empty());
        layers(options, bindings);
        weights = &global;
        plan.ports["embedding"] = x;
        cfg.embed_scale = at(x).op == "scale";
        const Id lookup = cfg.embed_scale ? scaled(x, std::sqrt(double(width))) : x;
        const auto& args = op(lookup, "embedding").inputs;
        weight(args[1], "embed.weight");
        cfg.tie_embeddings = args[1] == readout[1];
        if (!cfg.tie_embeddings) weight(readout[1], "unembed.weight");
        cfg.vocab_size = at(args[1]).shape[0];
        check(at(args[1]).shape == Shape{cfg.vocab_size, width} && at(readout[1]).shape == at(args[1]).shape);
        const Id tokens = plan.ports["tokens"] = args[0];
        plan.ports["positions"] = positions;
        check(tokens != positions && op(tokens, "input").shape == Shape{rows} &&
              op(positions, "input").shape == Shape{rows});
        if (plan.side) side_inputs(x, tokens);
        reverse();
        bind_weights(global, "");
        check(g.parameters.size() == plan.weights.size() && std::ranges::all_of(seen, [](bool s) { return s; }));
        try {
            cfg.validate();
        } catch (const std::runtime_error&) {
            throw NoMatch{};
        }
    }
};

}  // namespace

std::shared_ptr<const DecoderPlan> recognize_decoder(const ProgramIR& graph) {
    try {
        Matcher matcher(graph);
        matcher.run();
        return std::make_shared<DecoderPlan>(std::move(matcher.plan));
    } catch (NoMatch&) {
        return {};
    }
}

}  // namespace tfi::detail
