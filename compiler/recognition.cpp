#include "mdl.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>
#include <string_view>

#include "model/transformer/names.h"

namespace tfi::compiler {
// Serialize only properties of equations that were matched. The runtime
// consumes these attributes along with the emitted instructions.
static std::string optional_number(std::optional<double> n) { return n ? std::format("{}", *n) : "null"; }

std::string rotary_scaling(const RopeScaling& s) {
    std::string out = R"({"type":)" + json::quote(s.type);
    if (s.factor) out += ",\"factor\":" + optional_number(s.factor);
    if (s.type != "linear")
        out += std::format(R"(,"original_max_position_embeddings":{})", s.original_max_position_embeddings);
    if (s.type == "llama3")
        out += std::format(R"(,"low_freq_factor":{},"high_freq_factor":{})", s.low_freq_factor, s.high_freq_factor);
    if (s.type == "yarn")
        out +=
            std::format(R"(,"beta_fast":{},"beta_slow":{},"truncate":{},"mscale":{},"mscale_all_dim":{})", s.beta_fast,
                        s.beta_slow, s.truncate, optional_number(s.mscale), optional_number(s.mscale_all_dim));
    if (s.type == "longrope") {
        out += R"(,"short_factor":[)";
        for (auto f : s.short_factor) {
            if (out.back() != '[') out += ',';
            out += std::format("{}", f);
        }
        out += ']';
    }
    if (s.attention_factor) out += ",\"attention_factor\":" + optional_number(s.attention_factor);
    return out + '}';
}

std::string layer_fields(const ModelConfig& c) {
    std::string biases = "[";
    for (const auto& part : c.bias.parts) {
        if (biases.size() > 1) biases += ',';
        biases += json::quote(part);
    }
    return std::format(R"("n_heads":{},"n_kv_heads":{},"d_head":{},"d_mlp":{},"mlp_multiple_of":{},)"
                       R"("norm":"{}","norm_eps":{},"norm_position":"{}","mlp":"{}","activation":"{}","qk_norm":{},)"
                       R"("attn_scale":{},"positional":"{}","rope_theta":{},"rope_fraction":{},"rope_scaling":{},)"
                       R"("sliding_window":{},"attn_logit_softcap":{},"bias":{},"parallel_residual":{})",
                       c.n_heads, c.kv_heads(), c.head_dim(), c.d_mlp.value_or(0), c.mlp_multiple_of, c.norm,
                       c.norm_eps, c.norm_position, c.mlp, c.activation, c.qk_norm, optional_number(c.attn_scale),
                       c.positional, c.rope_theta, c.rope_fraction,
                       c.rope_scaling ? rotary_scaling(*c.rope_scaling) : "null",
                       c.sliding_window ? std::to_string(*c.sliding_window) : "null",
                       optional_number(c.attn_logit_softcap), biases + "]", c.parallel_residual);
}

namespace {

struct DecoderLayer : detail::LayerLayout {
    Ports ports;
};

struct DecoderPlan {
    ModelConfig config;
    std::string overrides;
    Ports ports;
    std::vector<DecoderLayer> layers;
    Ports weights;
    int64_t side = 0;
};

struct NoMatch {};
void check(bool ok) {
    if (!ok) throw NoMatch{};
}

using Id = int64_t;

// Walk back from the readout through the residual chain. Never assume that
// independent projections were emitted in a particular topological order.
// The graph verifier has already established arities, dominance and types.
struct Matcher {
    const Graph& g;
    DecoderPlan plan;
    std::vector<bool> seen;
    Ports* weights = nullptr;
    int64_t rows = 0, width = 0, past = 0, positions = -1, side_input = -1;

    explicit Matcher(const Graph& graph) : g(graph), seen(g.values.size()) {}

    const Value& at(Id id) const {
        check(id >= 0 && id < std::ssize(g.values));
        return g.values[id];
    }
    const Value& op(Id id, std::string_view kind) {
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
        check(args.size() == 2 || args.size() == 3);
        weight(args[1], key + ".weight");
        if (args.size() == 3) weight(args[2], key + ".bias");
        return args[0];
    }
    void biases(ModelConfig& c, const Ports& ports) {
        for (const auto& [key, _] : ports)
            if (key.ends_with(".bias")) {
                const auto* kind = key.starts_with("mlp.")       ? "mlp"
                                   : key == "attn.o_proj.bias"   ? "o"
                                   : key.ends_with("_proj.bias") ? "qkv"
                                                                 : "norm";
                c.bias.parts.insert(kind);
            }
    }
    Id norm(Id id, const std::string& key, const ModelConfig& c) {
        check(at(id).mode == (c.layernorm() ? "layernorm" : "rmsnorm") && at(id).number == c.norm_eps);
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
        c.rope_scaling = v.scaling;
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
        c.positional = "none";
        if (at(score).op == "alibi") {
            c.positional = "alibi";
            score = unary(score, "alibi");
        }
        if (at(score).op == "softcap") {
            c.attn_logit_softcap = at(score).number;
            score = unary(score, "softcap");
        }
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
        const Id prod = project(norm(h, "post_per_layer_input_norm", plan.config), "per_layer_projection");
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
        if (at(output).op == "multiply") {
            const auto& mul = op(output, "multiply").inputs;
            if (at(mul[0]).op == "add") plan.config.norm_eps = at(at(mul[0]).inputs[1]).number;
            output = side_branch(p, output);
        }

        // A plain MLP ends in an activation, a gated one in a product.
        // With neither, the final residual addition is attention itself.
        auto boundary = [&](Id id) { return at(id).op == "normalize" || at(id).op == "identity"; };
        const bool post = boundary(output);
        const Id sum = post ? at(output).inputs[0] : output;
        const auto& add = op(sum, "add").inputs;
        const bool sandwich = boundary(add[1]);
        check(!post || !sandwich);
        c.norm_position = post ? "post" : sandwich ? "sandwich" : "pre";
        const Id projection = sandwich ? at(add[1]).inputs[0] : add[1];
        const Id input = op(projection, "linear").inputs[0];
        const bool mlp = at(input).op == "multiply" || at(input).op == "activate";
        const Id mid = p["middle"] = mlp ? add[0] : output;
        if (post) check(at(mid).op == at(output).op);
        const Id attn_sum = post ? at(mid).inputs[0] : mid;
        const auto& residual = op(attn_sum, "add").inputs;
        const Id x = residual[0], out = p["attention_out"] = residual[1];
        for (Id id : {x, out, mid, output}) check(at(id).shape == Shape{rows, width});
        if (sandwich) check(at(out).op == at(add[1]).op);
        const Id merged = project(sandwich ? at(out).inputs[0] : out, "attn.o_proj");
        Id q = attention(p, merged, c);
        if (at(q).op == "rope" || at(q).op == "concat") {
            check(!c.alibi());
            c.positional = "rope";
            q = rotation(q, c, layer.pairs);
        }
        c.qk_norm = at(q).op == "normalize";
        const Id raw = c.qk_norm ? at(q).inputs[0] : q;
        const Id h = p["attention_in"] = split(raw, c.n_heads, c.head_dim(), "attn.q_proj");
        const Id n = post ? mid : h;
        if (at(n).op == "normalize" && (post || n != x)) {
            c.norm = at(n).mode;
            c.norm_eps = at(n).number;
            check(norm(n, "ln1", c) == (post ? attn_sum : x));
        } else {
            if (post) check(unary(n, "identity") == attn_sum);
            c.norm = "none";
            if (c.qk_norm) c.norm_eps = at(q).number;
        }
        if (p.contains("side_out")) check(c.norm_eps == plan.config.norm_eps && c.norm == "rmsnorm");
        if (post || !c.has_norm()) check(h == x);
        if (c.qk_norm) norm(q, "attn.q_norm", c);
        auto after = [&](Id id, const std::string& key) {
            return c.has_norm() ? norm(id, key, c) : unary(id, "identity");
        };
        if (sandwich) check(after(out, "ln1_post") == at(out).inputs[0]);

        c.mlp = "none";
        if (mlp) {
            if (post) check(after(output, "ln2") == sum);
            const Id branch = p["mlp_out"] = add[1];
            check(at(branch).shape == Shape{rows, width});
            const Id hidden = p["hidden"] = project(sandwich ? after(branch, "ln2_post") : branch, "mlp.down");
            const bool gated = at(hidden).op == "multiply";
            const Id act = gated ? op(hidden, "multiply").inputs[0] : hidden;
            const Id gate = p["preactivation"] = unary(act, "activate");
            c.activation = at(act).mode;
            check(c.activation != "sigmoid");
            c.mlp = gated ? (c.activation == "silu" ? "swiglu" : "glu") : "mlp";
            const Id in = p["mlp_in"] = project(gate, gated ? "mlp.gate" : "mlp.up");
            if (gated) {
                const auto up = p["up"] = at(hidden).inputs[1];
                check(project(up, "mlp.up") == in && at(up).shape == at(gate).shape);
            }
            const auto base = !post && c.has_norm() ? norm(in, "ln2", c) : in;
            c.parallel_residual = base == x;
            check(base == mid || (c.pre_norm() && c.parallel_residual));
            if (c.parallel_residual) p["parallel"] = base;
            c.d_mlp = at(gate).shape.back();
        }
        if (at(x).op == "residual") {
            const bool parallel = at(x).mode == "parallel";
            if ((mlp && parallel != c.parallel_residual) || (parallel && !c.pre_norm()))
                throw std::invalid_argument("MDL: residual declaration conflicts with the branch inputs");
            c.parallel_residual = parallel;
            p["residual"] = x;
            return unary(x, "residual");
        }
        if (at(x).op != "identity") return x;
        p["residual"] = x;
        return unary(x, "identity");
    }

    void bind_weights(const Ports& bindings, const std::string& prefix) {
        for (const auto& [key, id] : bindings) check(plan.weights.emplace(prefix + key, id).second);
    }

    void key_value(DecoderLayer& layer, const ModelConfig& c) {
        Ports& p = layer.ports;
        const int64_t kv = c.kv_heads(), dim = c.head_dim();
        Id k = p["key"] = append(p.at("keys"), kv, dim);
        Id v = p["value"] = append(p.at("values"), kv, dim);
        ModelConfig key;
        key.d_head = dim;
        if (c.rope()) {
            int64_t pairs;
            k = rotation(k, key, pairs);
            check(key.rope_theta == c.rope_theta && key.rope_fraction == c.rope_fraction &&
                  key.rope_scaling == c.rope_scaling && pairs == layer.pairs);
        }
        if (c.qk_norm) k = norm(k, "attn.k_norm", c);
        if (at(v).op == "normalize") {
            const auto& n = op(v, "normalize");
            check(n.inputs.size() == 1 && n.mode == "rmsnorm" && n.number == c.norm_eps);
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
        Id h = norm(reshape(terms[0], shape), "per_layer_projection_norm", cfg);
        h = scaled(reshape(h, {rows, layers, side}), 1.0 / std::sqrt(double(width)));
        check(project(h, "per_layer_model_projection") == x);
        for (int64_t i = 0; i < layers; ++i) {
            const auto& p = plan.layers[i].ports;
            check(p.contains("side_input") && slice(p.at("side_input"), 1, i * side, (i + 1) * side) == side_input);
        }
    }

    void layers(std::vector<ModelConfig>& options, std::vector<Ports>& bindings, const ModelConfig& readout) {
        std::ranges::reverse(plan.layers);
        std::ranges::reverse(options);
        std::ranges::reverse(bindings);
        std::map<std::pair<Id, Id>, int64_t> owners;
        for (int64_t i = 0; i < std::ssize(plan.layers); ++i) {
            auto& c = options[i];
            auto& b = plan.layers[i];
            const auto& p = b.ports;
            const auto [it, fresh] = owners.emplace(std::pair{p.at("keys"), p.at("values")}, i);
            b.source = it->second;
            weights = &bindings[i];
            if (fresh) key_value(b, c);
            biases(c, *weights);
            bind_weights(*weights, std::format("blocks.{}.", i));
        }
        check(owners.size() * 2 == g.states.size());
        auto& cfg = plan.config;
        cfg = options.front();
        cfg.d_model = width;
        cfg.n_layers = std::ssize(plan.layers);
        cfg.max_seq_len = readout.max_seq_len;
        cfg.final_logit_softcap = readout.final_logit_softcap;
        cfg.embed_scale = readout.embed_scale;
        cfg.tie_embeddings = readout.tie_embeddings;
        cfg.vocab_size = readout.vocab_size;
        if (readout.has_norm()) {
            cfg.norm = readout.norm;
            cfg.norm_eps = readout.norm_eps;
            if (cfg.post_norm()) cfg.norm_position = "pre";
            if (readout.bias.has("norm")) cfg.bias.parts.insert("norm");
            else cfg.bias.parts.erase("norm");
        } else if (!cfg.post_norm()) cfg.norm = "none";
        if (readout.embedding_positional()) cfg.positional = readout.positional;

        const auto common = layer_fields(cfg);
        for (int64_t i = 0; i < cfg.n_layers; ++i) {
            const auto& c = options[i];
            auto fields = layer_fields(c);
            if (fields == common) continue;
            if (!plan.overrides.empty()) plan.overrides += ',';
            plan.overrides += std::format(R"("{}":{{{}}})", i, fields);
        }
    }

    void run() {
        check(g.inputs.size() == 2 && g.outputs.size() == 1 && g.outputs.contains("logits"));
        Ports global;
        weights = &global;
        ModelConfig readout;
        readout.positional = "none";
        Id logits = plan.ports["logits"] = g.outputs.at("logits");
        if (at(logits).op == "softcap") {
            readout.final_logit_softcap = at(logits).number;
            logits = unary(logits, "softcap");
        }
        const auto& args = op(logits, "linear").inputs;
        check(args.size() == 2);
        const Id final = args[0];
        Id x = final;
        if (at(final).op == "normalize" && !at(final).name.ends_with(".hook_resid_post")) {
            plan.ports["final"] = final;
            readout.norm_eps = at(final).number;
            readout.norm = at(final).mode;
            x = norm(final, "ln_final", readout);
            biases(readout, global);
        } else readout.norm = "none";
        check(at(x).shape.size() == 2);
        rows = at(x).shape[0];
        width = at(x).shape[1];
        check(rows < 0 && width > 0);
        std::vector<ModelConfig> options;
        std::vector<Ports> bindings;
        for (auto id : g.inputs)
            if (at(id).name == "positions") positions = id;
        while (at(x).op == "add" || at(x).op == "multiply" || at(x).op == "normalize" || at(x).op == "identity") {
            if (at(x).op == "add") {
                const auto pe = at(x).inputs[1];
                if (at(pe).op == "embedding" || at(pe).op == "sinusoidal") break;
            }
            weights = &bindings.emplace_back();
            x = block(plan.layers.emplace_back(), options.emplace_back(), x);
        }
        check(!plan.layers.empty());
        weights = &global;
        if (at(x).op == "add") {
            const auto& add = op(x, "add").inputs;
            const auto pe = plan.ports["position"] = add[1];
            if (at(pe).op == "embedding") {
                check(weighted(pe, "embedding", "pos_embed") == positions);
                readout.positional = "learned";
            } else {
                check(unary(pe, "sinusoidal") == positions);
                readout.positional = "sinusoidal";
            }
            x = add[0];
        }
        plan.ports["embedding"] = x;
        readout.embed_scale = at(x).op == "scale";
        const Id lookup = readout.embed_scale ? scaled(x, std::sqrt(double(width))) : x;
        plan.ports["lookup"] = lookup;
        const auto& embed = op(lookup, "embedding").inputs;
        weight(embed[1], "embed.weight");
        readout.tie_embeddings = embed[1] == args[1];
        if (!readout.tie_embeddings) weight(args[1], "unembed.weight");
        readout.vocab_size = at(embed[1]).shape[0];
        check(at(embed[1]).shape == Shape{readout.vocab_size, width} && at(args[1]).shape == at(embed[1]).shape);
        const Id tokens = plan.ports["tokens"] = embed[0];
        plan.ports["positions"] = positions;
        check(tokens != positions && op(tokens, "input").shape == Shape{rows} &&
              op(positions, "input").shape == Shape{rows});
        layers(options, bindings, readout);
        weights = &global;
        if (plan.side) side_inputs(x, tokens);
        bind_weights(global, "");
        check(g.parameters.size() == plan.weights.size() && std::ranges::all_of(seen, [](bool s) { return s; }));
    }
};

// A contraction is legal only when it preserves every visible name.
bool valid_names(const Graph& graph, const DecoderPlan& plan) {
    using namespace detail::names;
    if (graph.values[plan.ports.at("tokens")].name != "tokens" ||
        graph.values[plan.ports.at("positions")].name != "positions")
        return false;
    std::map<int64_t, std::string> names{{plan.ports.at("embedding"), "hook_embed"}};
    if (plan.ports.contains("final")) names[plan.ports.at("final")] = "hook_final";
    for (int64_t i = 0; i < std::ssize(plan.layers); ++i) {
        const auto& p = plan.layers[i].ports;
        const auto prefix = detail::layer_prefix(i);
        if (plan.layers[i].source == i) {
            const auto key = graph.updates.find(prefix + "attn.k"), value = graph.updates.find(prefix + "attn.v");
            if (key == graph.updates.end() || key->second != p.at("keys") ||
                value == graph.updates.end() || value->second != p.at("values"))
                return false;
        }
        for (int j = 0; j < kHookPoints; ++j) {
            const auto it = p.find(std::string(kPorts[j]));
            if (it != p.end() && graph.values[it->second].name == prefix + kHookSuffix[j])
                names[it->second] = prefix + kHookSuffix[j];
        }
        if (plan.side) {
            names[p.at("side_input")] = prefix + "hook_per_layer_input";
            names[p.at("side_out")] = prefix + "hook_per_layer_out";
        }
    }
    for (int64_t i = 0; i < std::ssize(graph.values); ++i) {
        const auto& v = graph.values[i];
        if (v.name.empty() || v.op == "input" || v.op == "param" || v.op == "state") continue;
        if (!names.contains(i) || names.at(i) != v.name) return false;
    }
    return true;
}

// Only the parameters which describe these equations belong in the artifact.
// Training metadata and the original MDL operation list stay outside it.
std::string config_text(const DecoderPlan& plan, int64_t max_seq_len) {
    const auto& c = plan.config;
    return std::format(R"({{"vocab_size":{},"d_model":{},"n_layers":{},"max_seq_len":{},{},"tie_embeddings":{},)"
                       R"("embed_scale":{},"final_logit_softcap":{},"layer_overrides":{{{}}}}})",
                       c.vocab_size, c.d_model, c.n_layers, max_seq_len, layer_fields(c), c.tie_embeddings,
                       c.embed_scale, optional_number(c.final_logit_softcap), plan.overrides);
}

}  // namespace

// Recognize one independent decoder block. Checking its declared boundaries
// prevents a contraction from erasing another branch or an observation.
std::optional<NativeBlock> match_block(const Graph& graph, Id layer, Id start, Id end) {
    const auto& shape = graph.values[start].shape;
    if (shape.size() != 2 || end <= start || graph.values[end].op != "add") return {};
    Matcher m(graph);
    m.rows = shape[0];
    m.width = shape[1];
    try {
        ModelConfig c;
        DecoderLayer b;
        b.source = layer;
        NativeBlock out;
        m.weights = &out.weights;
        const auto input = m.block(b, c, end);
        check(input == start || (b.ports.contains("residual") && b.ports.at("residual") == start));
        m.key_value(b, c);
        const auto prefix = detail::layer_prefix(layer);
        for (auto [role, key] : {std::pair{"keys", "attn.k"}, {"values", "attn.v"}}) {
            const auto it = graph.updates.find(prefix + key);
            check(it != graph.updates.end() && it->second == b.ports.at(role));
        }
        using namespace detail::names;
        std::map<Id, std::string> names;
        for (int j = 0; j < kHookPoints; ++j)
            if (auto it = b.ports.find(std::string(kPorts[j]));
                it != b.ports.end() && graph.values[it->second].name == prefix + kHookSuffix[j])
                names[it->second] = prefix + kHookSuffix[j];
        std::set<Id> unique;
        for (const auto& [_, id] : out.weights) check(unique.insert(id).second);
        for (Id i = 0; i < std::ssize(m.seen); ++i) {
            const auto& v = graph.values[i];
            if (!m.seen[i] || i == start || v.op == "state" || v.op == "param") continue;
            check(i > start && (v.name.empty() || (names.contains(i) && names.at(i) == v.name)));
        }
        out.layout = b;
        out.ports = std::move(b.ports);
        m.biases(c, out.weights);
        out.fields = layer_fields(c);
        if (c.rope()) check(m.positions >= 0 && graph.values[m.positions].name == "positions");
        return out;
    } catch (NoMatch&) { return {}; }
}

// Match just the attention region. Its producers can be arbitrary equations.
// Keep observed or shared intermediate results as primitive instructions.
std::optional<Attention> match_attention(const Graph& g, int64_t merged) {
    const auto& shape = g.values[merged].shape;
    if (g.values[merged].op != "reshape" || shape.size() != 2 || shape[0] >= 0) return {};
    Matcher m(g);
    m.rows = shape[0];
    try {
        Ports p;
        ModelConfig c;
        const auto q = m.attention(p, merged, c);
        check(!c.alibi() && !c.attn_logit_softcap);
        const auto k = m.append(p.at("keys"), c.kv_heads(), c.head_dim());
        const auto v = m.append(p.at("values"), c.kv_heads(), c.head_dim());
        const auto& key = g.values[g.values[p.at("keys")].inputs[0]].name;
        check(key.ends_with("attn.k"));
        const auto prefix = key.substr(0, key.size() - 1);
        check(g.values[g.values[p.at("values")].inputs[0]].name == prefix + "v");
        auto visible = [&](Id id, const char* role) {
            const auto& name = g.values[id].name;
            check(name.empty() || name == prefix + "hook_" + role);
        };
        visible(q, "q");
        visible(k, "k");
        visible(v, "v");
        visible(p.at("context"), "z");
        visible(p.at("probabilities"), "pattern");
        Attention a{p.at("context"), q, k, v, c.sliding_window.value_or(0), *c.attn_scale, {}};
        for (Id i = 0; i < std::ssize(m.seen); ++i) {
            if (!m.seen[i] || i == merged || i == a.context || g.values[i].op == "state") continue;
            if (i != p.at("probabilities")) check(g.values[i].name.empty());
            a.region.push_back(i);
        }
        return a;
    } catch (NoMatch&) { return {}; }
}

std::optional<detail::DecoderProgram> contract_decoder(const Graph& graph, int64_t max_seq_len) {
    Matcher matcher(graph);
    try {
        matcher.run();
    } catch (NoMatch&) { return {}; }
    auto& plan = matcher.plan;
    if (!valid_names(graph, plan)) return {};
    detail::DecoderLayout layout;
    layout.side = plan.side;
    std::vector<BlockBody> blocks;
    for (auto& layer : plan.layers) {
        layout.layers.push_back(layer);
        blocks.push_back({std::move(layer.ports), {}});
    }
    return emit_program(graph, plan.weights, plan.ports, config_text(plan, max_seq_len), std::move(layout),
                        std::move(blocks));
}

}  // namespace tfi::compiler
