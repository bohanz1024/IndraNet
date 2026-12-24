#include "tfi/batch.h"

#include <algorithm>
#include <format>
#include <stdexcept>

#include "model/transformer/binding.h"
#include "model/transformer/execution.h"
#include "model/transformer/impl.h"
#include "model/transformer/planner.h"

namespace tfi {

namespace {

using detail::Forward;
using detail::Output;
using detail::Segment;
using detail::StateUpdate;

void check_hooks(const TransformerModel& m, const Hooks* shared, const std::vector<const Hooks*>* own) {
    if (shared && shared->has_positions())
        throw std::invalid_argument("forward_cached: interventions given positions go in each sequence's own hooks "
                                    "in a batched pass (whose sequences' positions differ)");
    auto check = [&](const Hooks* hooks) {
        for (int64_t l = 0; hooks && l < m.cfg().n_layers; ++l)
            if (detail::block_program(m, l).kv_heads &&
                hooks->matches_unmasked(detail::layer_prefix(l) + "attn.hook_pattern"))
                throw std::invalid_argument("forward_cached: hook_pattern takes only masks (Intervention::mask) in a "
                                            "batched pass (each sequence has its own)");
    };
    check(shared);
    if (own)
        for (const Hooks* hooks : *own) check(hooks);
}

void check_prefixes(const KVBatch& batch, const std::vector<int64_t>& sources, int64_t count) {
    if (std::ssize(sources) != count) throw std::invalid_argument("run_batch: expected one prefix per prompt");
    for (int64_t i : sources)
        if (i < 0 || i >= batch.size())
            throw std::invalid_argument(std::format("forward_after: prefix {} of a batch of {}", i, batch.size()));
}

// Bound a capture-only pass by its last observation. External hooks may observe later rows,
// reject an edit, or have side effects. Prefill and other writers never take this path.
int64_t capture_stop(const TransformerModel& m, const BatchOptions& opt, const NameFilter& capture) {
    if (opt.logits != BatchRows::none || !capture || (opt.hooks && !opt.hooks->empty()) ||
        std::ranges::any_of(opt.prompt_hooks, [](const Hooks* h) { return h && !h->empty(); }))
        return -1;
    int64_t stop = 0;
    for (const auto& name : m.hook_names()) {
        if (!capture(name)) continue;
        const auto layer = detail::hook_layer(name);
        // A user observation need not encode its layer in its name.
        if (layer < 0 && name != "hook_embed" && name != "hook_pos_embed") return -1;
        stop = std::max(stop, layer + 1);
    }
    return stop;
}

// Local rows, before the segment has a place in the stack.
std::optional<std::vector<int64_t>> kept(BatchRows mode, int64_t n, const std::vector<int64_t>* given) {
    if (mode == BatchRows::all) return std::nullopt;
    std::vector<int64_t> p;
    if (mode == BatchRows::last) p.push_back(n - 1);
    if (mode == BatchRows::positions)
        for (int64_t q : *given) p.push_back(q < 0 ? q + n : q);
    return p;
}

std::vector<int64_t> prompt_lengths(std::span<const Tokens> prompts) {
    std::vector<int64_t> lengths;
    for (const Tokens& tokens : prompts) {
        if (tokens.empty()) throw std::invalid_argument(std::format("empty prompt {}", lengths.size()));
        lengths.push_back(std::ssize(tokens));
    }
    return lengths;
}

// The planner takes a slice without copying inputs. A residual entry supplies
// its own rows in configure. Only cached decoding admits inactive sequences.
template <class Configure>
std::vector<Segment> make_segments(std::span<const Tokens> prompts, int64_t first, int64_t last,
                                   const std::vector<int64_t>* sources, const std::vector<const Hooks*>* own,
                                   Configure configure) {
    std::vector<Segment> segments;
    segments.reserve(last - first);
    for (int64_t i = first; i < last; ++i) {
        if (!prompts.empty() && prompts[i].empty()) continue;
        Segment& s = segments.emplace_back();
        if (!prompts.empty()) {
            s.tokens = &prompts[i];
            s.len = std::ssize(prompts[i]);
        }
        s.source = sources ? (*sources)[i] : i;
        if (own && !own->empty() && (*own)[i]) s.hooks.extend(*(*own)[i]);
        configure(s, i);
    }
    return segments;
}

}  // namespace

std::vector<Tensor> TransformerModel::forward_cached(const std::vector<Tokens>& tokens, KVBatch& kb, const Hooks* hooks,
                                          bool last_only) const {
    return forward_cached(tokens, kb, hooks, last_only, nullptr);
}

std::vector<Tensor> TransformerModel::forward_cached(const std::vector<Tokens>& tokens, KVBatch& kb,
                                          const std::vector<const Hooks*>& per_sequence, const Hooks* hooks,
                                          bool last_only) const {
    return forward_cached(tokens, kb, hooks, last_only, nullptr, &per_sequence);
}

std::vector<Tensor> TransformerModel::forward_after(const std::vector<Tokens>& suffixes,
                                                    const std::vector<int64_t>& prefix_of, KVBatch& batch,
                                                    const Hooks* hooks, bool last_only,
                                                    const std::vector<std::vector<int64_t>>* pick,
                                                    const std::vector<const Hooks*>* per_suffix) const {
    return forward_cached(suffixes, batch, hooks, last_only, pick, per_suffix, &prefix_of);
}

std::vector<Tensor> TransformerModel::forward_cached(const std::vector<Tokens>& tokens, KVBatch& kb,
                                                     const Hooks* shared, bool last_only,
                                                     const std::vector<std::vector<int64_t>>* pick,
                                                     const std::vector<const Hooks*>* per_sequence,
                                                     const std::vector<int64_t>* prefix_of) const {
    const int64_t n_seq = kb.size();
    // Token lists: one per sequence, or (prefix_of: forward_after) one per suffix, each after a sequence's positions.
    const int64_t n_in = prefix_of ? std::ssize(*prefix_of) : n_seq;
    const char* what = prefix_of ? "suffixes" : "a batch of";
    if (per_sequence && !per_sequence->empty() && std::ssize(*per_sequence) != n_in)
        throw std::invalid_argument(
            std::format("forward_cached: {} sequences' hooks for {} {}", per_sequence->size(), what, n_in));
    if (pick && std::ssize(*pick) != n_in)
        throw std::invalid_argument(std::format("forward_cached: {} row lists for {} {}", pick->size(), what, n_in));
    if (std::ssize(tokens) != n_in)
        throw std::invalid_argument(std::format("forward_cached: {} token lists for {} {}", tokens.size(), what, n_in));
    if (prefix_of) check_prefixes(kb, *prefix_of, n_in);
    check_hooks(*this, shared, per_sequence);
    std::vector<Tensor> out(n_in);
    auto segments = make_segments(tokens, 0, n_in, prefix_of, per_sequence, [&](Segment& s, int64_t i) {
        s.result = &out[i];
        if (pick) s.pick = (*pick)[i];
        else if (last_only) s.pick = {s.len - 1};
    });
    if (segments.empty()) return out;
    Forward request{*this, segments, Output::logits};
    request.kind = Forward::Kind::prompts;
    request.shared = shared;
    request.use(kb, prefix_of ? StateUpdate::discard : StateUpdate::append);
    request.run();
    return out;
}

namespace {

void check_positions(const std::vector<std::vector<int64_t>>& positions, const std::vector<int64_t>& lengths) {
    if (positions.size() != lengths.size())
        throw std::invalid_argument(
            std::format("run_batch: {} position lists for {} prompts", positions.size(), lengths.size()));
    for (size_t i = 0; i < lengths.size(); ++i)
        for (int64_t q : positions[i])
            if (q < -lengths[i] || q >= lengths[i])
                throw std::invalid_argument(
                    std::format("run_batch: position {} of prompt {}, which has {} tokens", q, i, lengths[i]));
}

BatchResult batch(const TransformerModel& m, const BatchOptions& opt, std::span<const Tokens> prompts,
                  int64_t layer = 0, std::span<const Tensor> residuals = {},
                  std::span<const ActivationCache> states = {}) {
    auto lengths = prompt_lengths(prompts);
    if (layer < 0 || layer > m.cfg().n_layers) throw std::out_of_range("run_batch: layer out of range");
    if (!states.empty() && states.size() != residuals.size())
        throw std::invalid_argument("run_batch: expected one state per residual");
    for (size_t i = 0; i < residuals.size(); ++i) {
        detail::check_restart(m, layer, residuals[i], states.empty() ? nullptr : &states[i]);
        lengths.push_back(residuals[i].shape[0]);
    }
    const int64_t n = std::ssize(lengths);
    bool want_positions = opt.logits == BatchRows::positions ||
                          (opt.capture && opt.capture_rows == BatchRows::positions);
    NameFilter capture = opt.capture;
    if (!opt.rows_by_name.empty()) {
        const auto names = m.hook_names();
        for (const auto& [name, selection] : opt.rows_by_name) {
            if (std::ranges::find(names, name) == names.end())
                throw std::invalid_argument("run_batch: no hook point named " + name);
            if (selection.rows == BatchRows::positions) {
                if (selection.positions.empty()) want_positions = true;
                else check_positions(selection.positions, lengths);
            } else if (!selection.positions.empty())
                throw std::invalid_argument("run_batch: unexpected positions for " + name);
        }
        capture = [&opt](const std::string& name) {
            auto it = opt.rows_by_name.find(name);
            if (it != opt.rows_by_name.end())
                return it->second.rows != BatchRows::none || !name.ends_with("hook_pattern");
            return opt.capture && opt.capture(name) &&
                   (opt.capture_rows != BatchRows::none || !name.ends_with("hook_pattern"));
        };
    }
    if (want_positions) check_positions(opt.positions, lengths);
    if (!opt.prompt_hooks.empty() && std::ssize(opt.prompt_hooks) != n)
        throw std::invalid_argument(
            std::format("run_batch: {} prompts' hooks for {} prompts", opt.prompt_hooks.size(), prompts.size()));
    if (opt.prefix) check_prefixes(*opt.prefix, opt.prefix_of, n);
    else if (!opt.prefix_of.empty()) throw std::invalid_argument("run_batch: prefix_of without a prefix batch");
    const auto starts = detail::plan_prompts(m, lengths, opt.max_rows, opt.logits == BatchRows::all);
    if (n) check_hooks(m, opt.hooks, &opt.prompt_hooks);
    bool patterns = false;
    if (capture && (opt.capture_rows != BatchRows::none || !opt.rows_by_name.empty()))
        for (int64_t l = layer; !patterns && l < m.cfg().n_layers; ++l)
            patterns = capture(detail::layer_prefix(l) + "attn.hook_pattern");

    const int64_t stop = n ? capture_stop(m, opt, capture) : -1;
    BatchResult out;
    out.logits.resize(n);
    out.activations.resize(n);
    for (size_t b = 1; b < starts.size(); ++b) {
        auto configure = [&](Segment& s, int64_t i) {
            s.result = &out.logits[i];
            const auto* given = want_positions ? &opt.positions[i] : nullptr;
            if (!s.tokens) {
                s.input = residuals[i].ptr();
                s.layer = layer;
                s.len = lengths[i];
                if (opt.prefix) s.start = (*opt.prefix)[s.source].size();
                if (!states.empty()) s.baseline = &states[i];
                s.baseline_start = s.start;
            }
            s.pick = kept(opt.logits, s.len, given);
            if (capture) {
                if (opt.capture) s.capture_rows = kept(opt.capture_rows, s.len, given);
                for (const auto& [name, choice] : opt.rows_by_name) {
                    const auto* at = choice.positions.empty() ? given : &choice.positions[i];
                    s.named_rows.emplace(name, kept(choice.rows, s.len, at));
                }
                s.captured = &out.activations[i];
            }
        };
        auto segments = make_segments(prompts, starts[b - 1], starts[b], opt.prefix ? &opt.prefix_of : nullptr,
                                       &opt.prompt_hooks, configure);
        Forward request{m, segments, Output::logits};
        request.kind = Forward::Kind::prompts;
        request.shared = opt.hooks;
        request.rows.stop = stop;
        request.capture = capture;
        request.patterns = patterns;
        if (opt.prefix) request.use(*opt.prefix, StateUpdate::discard);
        request.run();
    }
    return out;
}

}  // namespace

BatchResult run_batch(const TransformerModel& m, const std::vector<Tokens>& prompts, const BatchOptions& opt) {
    return batch(m, opt, prompts);
}

BatchResult run_batch(const TransformerModel& m, int64_t layer, const std::vector<Tensor>& residuals,
                      const BatchOptions& opt, const std::vector<ActivationCache>& states) {
    return batch(m, opt, {}, layer, residuals, states);
}

KVBatch prefill(const TransformerModel& m, const std::vector<Tokens>& prompts, int64_t max_rows) {
    KVBatch kb(std::ssize(prompts));
    auto lengths = prompt_lengths(prompts);
    const auto starts = detail::plan_prompts(m, lengths, max_rows, false);
    kb.reserve(std::move(lengths));
    for (size_t b = 1; b < starts.size(); ++b) {
        auto segments = make_segments(prompts, starts[b - 1], starts[b], nullptr, nullptr,
                                       [](Segment& s, int64_t) { s.pick.emplace(); });  // no logits
        Forward request{m, segments, Output::logits};
        request.kind = Forward::Kind::prompts;
        request.use(kb, StateUpdate::append);
        request.run();
    }
    return kb;
}

}  // namespace tfi
