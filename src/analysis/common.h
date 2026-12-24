// Shared names, validation and prompt selections for the analysis tools. Internal.
#pragma once

#include <cstring>
#include <format>
#include <limits>
#include <set>
#include <span>
#include <stdexcept>

#include "tfi/analysis.h"

namespace tfi::detail {

inline constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

inline std::string head_label(int64_t layer, int64_t head) { return std::format("L{}H{}", layer, head); }

inline std::string lp(int64_t layer) { return std::format("blocks.{}.", layer); }

// A suffix reads every KV producer's earlier positions. A full-length pass
// starting partway through a decoder still needs any skipped shared producer.
inline void add_resume_state(const TransformerModel& m, std::set<std::string>& names, bool suffix) {
    for (int64_t i = 0; i < m.cfg().n_layers; ++i) {
        const int64_t source = m.kv_source(i);
        if (suffix || source != i)
            names.insert({lp(source) + "attn.hook_k", lp(source) + "attn.hook_v"});
        if (m.has_per_layer_inputs()) names.insert(lp(i) + "hook_per_layer_input");
    }
}

// A cache filter accepting exactly these hook names, so a tool copies only what it reads.
inline NameFilter only(std::set<std::string> names) {
    return [names = std::move(names)](const std::string& n) { return names.contains(n); };
}

inline void check_pos(const Tokens& tokens, int64_t pos) {
    if (pos < 0 || pos >= std::ssize(tokens))
        throw std::out_of_range(std::format("position {} is outside the sequence", pos));
}

inline void check_token(const TransformerModel& m, int64_t t, const char* what) {
    if (t < 0 || t >= m.cfg().vocab_size)
        throw std::out_of_range(std::string(what) + " token is outside the vocabulary");
}

inline bool same_floats(std::span<const float> a, const float* b) { return std::memcmp(a.data(), b, a.size_bytes()) == 0; }

void check_patch_inputs(const TransformerModel& m, const Tokens& clean, const Tokens& corrupt, int64_t pos,
                        int64_t target, int64_t other);
float patch_metric(const TransformerModel& m, const Tokens& prefix, ActivationCache& cache, NameFilter filter,
                   int64_t target, int64_t other);
void normalize_patch(PatchResult& r);

int64_t per_prompt(const std::vector<int64_t>& v, size_t i, size_t n, int64_t fill, const char* what);
std::vector<ActivationCache> rows_at(const TransformerModel& m, const std::vector<Tokens>& prompts,
                                     const std::vector<int64_t>& pos, const std::vector<std::string>& points,
                                     const char* what);

}  // namespace tfi::detail
