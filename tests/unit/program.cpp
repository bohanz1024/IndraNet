// The runtime accepts the same program with or without a compiler installation.
#include "tests.h"

#include "model/transformer/binding.h"
#include "model/transformer/program.h"

void test_program() {
    const std::string text = R"({"vocab_size":41,"d_model":32,"n_layers":3,"n_heads":4,"n_kv_heads":2,)"
                             R"("qk_norm":true,"d_mlp":0,"layer_overrides":{"1":{"mlp":"none"},)"
                             R"("2":{"norm":"layernorm","positional":"none","parallel_residual":true}}})";
    const auto cfg = ModelConfig::from_json(text);
    auto program = detail::build_program(cfg, false);
    program.config = text;
    detail::specialize_program(program, cfg);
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
    reject([](auto& p) {
        const auto group = std::ranges::find_if(p.values, [](const auto& v) { return v.group >= 0; });
        if (group != p.values.end()) group->group = -1;
    });
    auto other = cfg;
    other.norm_eps *= 2;
    CHECK_THROWS(detail::verify_program(decoded, other, false));
    auto unknown = serialized;
    unknown.replace(unknown.find("\"version\":1"), 11, "\"version\":2");
    CHECK_THROWS(detail::parse_program(unknown));

    // Choose a legal, different schedule. A loader that rebuilds the default
    // instead of using the supplied choices would pass a logits-only test.
    const auto native = random_model(cfg, 91);
    std::vector<TensorOut> weights;
    for (const auto& [name, w] : native.weights())
        weights.push_back({name, "F32", w.shape, w.dim() == 2 ? w.data() : w.f32().ptr()});
    const auto path = std::format("/tmp/tfi_program_{}", ::getpid());
    save_safetensors(path, weights, {{"config", text}});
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
}
