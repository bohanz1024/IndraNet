#include "mdl.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>
#include <string_view>

#include "model/transformer/names.h"

namespace tfi::compiler {
namespace {

struct DecoderLayer : detail::LayerLayout {
    Ports ports;
};

struct DecoderPlan {
    ModelConfig config;
    std::string overrides;
    Ports ports;
    std::vector<DecoderLayer> layers;
    std::map<std::string, std::string> weights;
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
                if (!plan.overrides.empty()) plan.overrides += ',';
                plan.overrides += std::format(
                    R"("{}":{{"d_head":{},"rope_theta":{},"rope_fraction":{},"attn_scale":{},"sliding_window":{}}})",
                    i, c.head_dim(), c.rope_theta, c.rope_fraction, *c.attn_scale,
                    c.sliding_window ? std::to_string(*c.sliding_window) : "null");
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
    std::map<int64_t, std::string> names{{plan.ports.at("embedding"), "hook_embed"},
                                        {plan.ports.at("final"), "hook_final"}};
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
            if (it != p.end()) names[it->second] = prefix + kHookSuffix[j];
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
    return std::format(
        R"({{"vocab_size":{},"d_model":{},"n_layers":{},"n_heads":{},"n_kv_heads":{},"d_head":{},"d_mlp":{},)"
        R"("max_seq_len":{},"norm_eps":{},"norm_position":"{}","mlp":"{}","activation":"{}","qk_norm":{},)"
        R"("attn_scale":{},"rope_theta":{},"rope_fraction":{},"sliding_window":{},"tie_embeddings":{},)"
        R"("embed_scale":{},"final_logit_softcap":{},"layer_overrides":{{{}}}}})",
        c.vocab_size, c.d_model, c.n_layers, c.n_heads, c.kv_heads(), c.head_dim(), *c.d_mlp,
        max_seq_len, c.norm_eps, c.norm_position, c.mlp, c.activation, c.qk_norm, *c.attn_scale, c.rope_theta,
        c.rope_fraction, c.sliding_window ? std::to_string(*c.sliding_window) : "null", c.tie_embeddings,
        c.embed_scale, c.final_logit_softcap ? std::format("{}", *c.final_logit_softcap) : "null", plan.overrides);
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
    // The norm on the attention input supplies the candidate epsilon.
    // Every norm in a native region must agree with it.
    for (Id i = start + 1; i < end; ++i)
        if (graph.values[i].op == "normalize") {
            m.plan.config.norm_eps = graph.values[i].number;
            break;
        }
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
            if (auto it = b.ports.find(std::string(kPorts[j])); it != b.ports.end())
                names[it->second] = prefix + kHookSuffix[j];
        std::set<Id> unique;
        for (const auto& [_, id] : out.weights) check(unique.insert(id).second);
        for (Id i = 0; i < std::ssize(m.seen); ++i) {
            const auto& v = graph.values[i];
            if (!m.seen[i] || i == start || v.op == "state" || v.op == "param") continue;
            check(i > start && (v.name.empty() || (names.contains(i) && names.at(i) == v.name)));
        }
        out.layout = b;
        out.fields = std::format(
            R"("n_heads":{},"n_kv_heads":{},"d_head":{},"attn_scale":{},"sliding_window":{},)"
            R"("mlp":"{}","d_mlp":{},"activation":"{}","norm":"rmsnorm","norm_position":"{}","norm_eps":{},)"
            R"("qk_norm":{},"positional":"rope","rope_theta":{},"rope_fraction":{},"bias":false)",
            c.n_heads, c.kv_heads(), c.head_dim(), *c.attn_scale,
            c.sliding_window ? std::to_string(*c.sliding_window) : "null", c.mlp, *c.d_mlp, c.activation,
            c.norm_position, m.plan.config.norm_eps, c.qk_norm, c.rope_theta, c.rope_fraction);
        check(m.positions >= 0 && graph.values[m.positions].name == "positions");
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
    for (const auto& layer : plan.layers) layout.layers.push_back(layer);
    auto config = config_text(plan, max_seq_len);
    auto program = detail::decoder_graph(ModelConfig::from_json(config), !plan.config.tie_embeddings, layout);
    program.config = std::move(config);
    if (program.weights.size() != plan.weights.size()) throw std::invalid_argument("MDL weight count mismatch");
    for (const auto& [key, shape] : program.weights) {
        const auto& parameter = plan.weights.at(key);
        if (graph.values[graph.parameters.at(parameter)].shape != shape)
            throw std::invalid_argument("MDL weight shape mismatch for " + key);
    }
    if (std::ranges::any_of(plan.weights, [](const auto& kv) { return kv.first != kv.second; }))
        program.bindings = std::move(plan.weights);
    return program;
}

}  // namespace tfi::compiler
