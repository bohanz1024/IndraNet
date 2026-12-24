// The runtime checks the schedules produced by the offline compiler.
#include "tests.h"

#include "model/program/program.h"
#include "model/transformer/binding.h"

namespace {

// Exercise portable tensor schedules in builds without the offline compiler.
// Both uses of h contribute to its derivative. Neither block owns a cache.
void test_tensor_program(const std::string& path) {
    const std::string text = R"({"vocab_size":50,"d_model":8,"n_layers":2,"n_heads":1,"positional":"none",)"
                             R"("mlp":"none","norm":"none","tie_embeddings":true})";
    const auto cfg = ModelConfig::from_json(text);
    std::vector<detail::BlockBody> bodies(2);
    for (int i = 0; i < 2; ++i) {
        auto emit = [&](std::string op, Shape inputs) -> detail::ProgramValue& {
            auto& v = bodies[i].values.emplace_back();
            v.op = "tensor";
            v.tensor.op = std::move(op);
            v.inputs = std::move(inputs);
            v.shape = {-1, 8};
            return v;
        };
        auto& h = emit("activate", {0});
        h.port = i ? "residual" : "output";  // custom names can coincide with native roles
        h.tensor.mode = "tanh";
        emit("multiply", {1, 1});
        emit("add", {0, 2});
    }
    auto p = detail::decoder_graph(cfg, false, {}, bodies);
    p.config = text;
    compiler::lower(p, cfg, false);
    const auto serialized = detail::program_json(p);
    CHECK(detail::program_json(detail::parse_program(serialized)) == serialized);
    Tensor table({50, 8});
    for (int i = 0; i < table.numel(); ++i) table.data[i] = 0.2f * std::sin(float(i));
    save_safetensors(path, {{"embed.weight", "F32", table.shape, table.ptr()}}, {{"tfi_program", serialized}});
    const auto model = TransformerModel::load(path);
    std::remove(path.c_str());
    test_gradients(model);
    const Tokens prompt{2, 8, 7, 1};
    const auto want = model.forward(prompt);
    KVCache cache;
    model.forward_cached({2, 8, 7}, cache);
    check_close(model.forward_cached({1}, cache), model.forward(prompt, nullptr, true));
    CHECK_THROWS(cache.keys(0));
    CHECK_THROWS(cache.values(1));
    cache.truncate(0);
    check_close(model.forward_cached(prompt, cache), want);
    p.values[p.entries[0] + 1].inputs.front()++;
    CHECK_THROWS(detail::verify_program(p, cfg, false));
}

void test_shared_program(const std::string& path) {
    const std::string text = R"({"vocab_size":50,"d_model":32,"n_layers":3,"n_heads":4,"n_kv_heads":2,)"
                             R"("qk_norm":true,"bias":["qkv"],"d_mlp":48,"norm_position":"sandwich","embed_scale":true})";
    const auto cfg = ModelConfig::from_json(text);
    const detail::DecoderLayout layout{4, {{0, 2, true}, {1, 0, true}, {0, 2, false}}};
    auto p = detail::decoder_graph(cfg, false, layout);
    p.config = text;
    compiler::lower(p, cfg, false);
    CHECK(p.state[2] == p.state[0]);
    CHECK(!p.weights.contains("blocks.2.attn.k_proj.weight"));
    CHECK(!p.weights.contains("blocks.2.attn.v_proj.weight"));
    CHECK(!p.weights.contains("blocks.2.attn.k_norm.weight"));
    const auto reader = std::ranges::find(p.reverse.steps, "attention_vjp", &detail::Adjoint::op);
    CHECK(reader != p.reverse.steps.end() && reader->targets.at(1) == p.state[0].first &&
          reader->targets.at(2) == p.state[0].second);
    auto reject = [&](auto edit) {
        auto invalid = p;
        edit(invalid);
        CHECK_THROWS(detail::verify_program(invalid, cfg, false));
    };
    reject([](auto& q) { q.layout.layers[2].value_norm = true; });
    reject([](auto& q) { q.layout.layers[1].source = 2; });
    reject([](auto& q) { q.layout.layers[2].source = 1; });
    reject([](auto& q) { q.layout.layers[0].pairs = 4; });
    reject([](auto& q) {
        auto it = std::ranges::find(q.reverse.steps, "attention_vjp", &detail::Adjoint::op);
        it->targets[1] = q.state[1].first;
    });

    std::mt19937_64 rng(67);
    std::normal_distribution<float> normal(0.f, 0.17f);
    std::vector<Tensor> storage;
    std::vector<TensorOut> weights;
    storage.reserve(p.weights.size());
    for (const auto& [name, shape] : p.weights) {
        auto& w = storage.emplace_back(shape, name.ends_with("layer_scalar") ? -0.75f : 1.f);
        if (shape.size() == 2)
            for (float& x : w.data) x = normal(rng);
        p.bindings[name] = "source." + name;
        weights.push_back({p.bindings.at(name), "F32", shape, w.ptr()});
    }
    reject([](auto& q) { q.bindings.erase("embed.weight"); });
    reject([](auto& q) { q.bindings["embed.weight"] = q.bindings.at("ln_final.weight"); });
    save_safetensors(path, weights, {{"tfi_program", detail::program_json(p)}});
    const auto model = TransformerModel::load(path);
    std::remove(path.c_str());
    CHECK(model.kv_source(2) == 0 && model.has_per_layer_inputs());
    test_gradients(model);
}

}  // namespace

void test_program() {
    const std::string text = R"({"vocab_size":41,"d_model":32,"n_layers":3,"n_heads":4,"n_kv_heads":2,)"
                             R"("qk_norm":true,"d_mlp":0,"layer_overrides":{"1":{"mlp":"none"},)"
                             R"("2":{"norm":"layernorm","positional":"none","parallel_residual":true}}})";
    const auto cfg = ModelConfig::from_json(text);
    auto program = detail::decoder_graph(cfg, false);
    program.config = text;
    CHECK_THROWS(detail::verify_program(program, cfg, false));
    compiler::lower(program, cfg, false);
    const auto serialized = detail::program_json(program);
    auto decoded = detail::parse_program(serialized);
    detail::verify_program(decoded, cfg, false);
    CHECK(detail::program_json(decoded) == serialized);
    CHECK(decoded.entries.size() == 4 && decoded.state.size() == 3);
    CHECK(decoded.values[decoded.state[0].first].last_use == std::ssize(decoded.values));

    auto reject = [&](auto edit) {
        auto invalid = decoded;
        edit(invalid);
        CHECK_THROWS(detail::verify_program(invalid, cfg, false));
    };
    reject([](auto& p) { p.entries[0] = -1; });
    reject([](auto& p) { p.state[0].second = p.state[1].second; });
    reject([](auto& p) { p.weights.erase("embed.weight"); });
    reject([](auto& p) { p.values[2].inputs = {999999}; });
    reject([](auto& p) { p.values.back().kernel = "unknown"; });
    reject([](auto& p) { p.values.back().dtype = "i8"; });
    reject([](auto& p) { p.values[2].shape[0] = -2; });
    reject([](auto& p) { p.values[p.state[0].first].last_use--; });
    reject([](auto& p) { p.layout.layers.pop_back(); });
    reject([](auto& p) { p.reverse.steps.pop_back(); });
    reject([](auto& p) { p.reverse.steps[0].op = "identity_vjp"; });
    reject([](auto& p) { p.reverse.steps[1].reads = {-1}; });
    reject([](auto& p) { p.reverse.last_use[p.state[0].first]--; });
    reject([](auto& p) {
        const auto group = std::ranges::find_if(p.values, [](const auto& v) { return v.group >= 0; });
        if (group != p.values.end()) group->group = -1;
    });
    auto other = cfg;
    other.d_head = cfg.head_dim();
    other.attn_scale = float(1. / std::sqrt(double(cfg.head_dim())));
    decoded.check_config(other);
    other.norm_eps *= 2;
    CHECK_THROWS(decoded.check_config(other));
    auto unknown = serialized;
    unknown.replace(unknown.find("tfi.program"), 11, "tfi.invalid");
    CHECK_THROWS(detail::parse_program(unknown));

    // Choose a legal, different schedule. A loader that rebuilds the default
    // instead of using the supplied choices would pass a logits-only test.
    const auto native = random_model(cfg, 91);
    std::vector<TensorOut> weights;
    for (const auto& [name, w] : native.weights())
        weights.push_back({name, "F32", w.shape, w.dim() == 2 ? w.data() : w.f32().ptr()});
    const auto path = std::format("/tmp/tfi_program_{}", ::getpid());
    save_safetensors(path, weights, {{"config", text}});
    CHECK_THROWS(TransformerModel::load(path));
    for (auto& v : decoded.values) {
        v.group = -1;
        if (v.op == "multiply" || v.op == "merge" || v.op == "identity") v.kernel = v.op;
    }
    std::ofstream(path + ".tfi") << detail::program_json(decoded);
    const auto loaded = TransformerModel::load_program(path, path + ".tfi");
    std::remove(path.c_str());
    std::remove((path + ".tfi").c_str());
    const auto& b = detail::block_program(loaded, 0);
    CHECK(!b.grouped_qkv && !b.grouped_up && !b.glu && !b.merge_view);
    CHECK(loaded.hook_names() == native.hook_names());
    const Tokens prompt{3, 6, 4, 7, 10, 2};
    const auto want = native.forward(prompt);
    check_close(loaded.forward(prompt), want);

    // Capture, edit, capture. The key used by attention is also the one stored.
    const std::string key = "blocks.0.attn.hook_k";
    const auto matches = [&](const std::string& name) { return name == key; };
    Hooks hooks;
    ActivationCache before, after;
    hooks.add_store(matches, before).add_intervention(key, Intervention::scale(0.5f)).add_store(matches, after);
    KVCache cache;
    auto edited = loaded.forward_cached(prompt, cache, &hooks);
    auto expected = before.at(key);
    for (float& x : expected.data) x *= 0.5f;
    check_close(after.at(key), expected);
    check_close(cache.keys(0), expected);
    Hooks edit;
    edit.add_intervention(key, Intervention::scale(0.5f));
    check_close(edited, native.forward(prompt, &edit));
    check_close(loaded.forward(prompt), want);
    test_shared_program(path);
    test_tensor_program(path);
}
