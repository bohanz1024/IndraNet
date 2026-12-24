// The tests vary weights and dimensions at runtime. Ask the same pure
// Python MDL frontend used for export once per distinct fixture.
#include "common.h"

#include <mutex>

#include "mdl.h"

namespace {
std::string quoted_arg(const std::string& value) {
    std::string out = "'";
    for (const char c : value) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    return out + "'";
}

std::string source(const std::string& arg) {
    const auto cmd = quoted_arg(TFI_TEST_PYTHON) + " -I -B " + quoted_arg(TFI_TEST_MDL) + " " + quoted_arg(arg);
    auto* pipe = popen(cmd.c_str(), "r");
    if (!pipe) throw std::runtime_error("cannot generate test MDL");
    std::string text;
    char block[8192];
    while (auto n = std::fread(block, 1, sizeof(block), pipe)) text.append(block, n);
    if (pclose(pipe) != 0) throw std::runtime_error("MDL fixture failed: " + arg);
    return text;
}
}  // namespace

detail::DecoderProgram fixture_program(const std::string& name, int64_t limit) {
    auto graph = compiler::parse_mdl(json::parse(source(name)));
    auto p = compiler::lower_mdl(std::move(graph), limit, false);
    compiler::lower(p, ModelConfig::from_json(p.config), false);
    return p;
}

detail::DecoderProgram fixture_program(const ModelConfig& cfg) {
    cfg.validate();
    std::string overrides;
    for (const auto& [layer, _] : cfg.layer_overrides) {
        if (!overrides.empty()) overrides += ',';
        overrides += std::format(R"("{}":{{{}}})", layer, compiler::layer_fields(cfg.layer_config(layer)));
    }
    const auto arg = std::format(
        R"({{"vocab_size":{},"d_model":{},"n_layers":{},"max_seq_len":{},{},"tie_embeddings":{},)"
        R"("embed_scale":{},"final_logit_softcap":{},"layer_overrides":{{{}}}}})",
        cfg.vocab_size, cfg.d_model, cfg.n_layers, cfg.max_seq_len, compiler::layer_fields(cfg), cfg.tie_embeddings,
        cfg.embed_scale, cfg.final_logit_softcap ? std::format("{}", *cfg.final_logit_softcap) : "null", overrides);
    static std::mutex mutex;
    static std::map<std::string, detail::DecoderProgram> programs;
    std::lock_guard lock(mutex);
    auto it = programs.find(arg);
    if (it == programs.end()) it = programs.emplace(arg, fixture_program(arg, cfg.max_seq_len)).first;
    return it->second;
}
