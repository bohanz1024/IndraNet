// Direct head-to-head and head-to-MLP interventions on the residual stream.
#include "tfi/analysis.h"

#include <algorithm>
#include <format>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

#include "analysis/common.h"
#include "model/transformer/jobs.h"

namespace tfi {
namespace {

using detail::head_label;
using detail::lp;
using Head = std::pair<int64_t, int64_t>;
using Writers = std::set<Head>;
using Port = std::tuple<int64_t, int64_t, std::string>;  // reader block, head or unit, q/k/v/mlp

std::string input_name(const Port& p) {
    const auto& [layer, index, port] = p;
    return lp(layer) + (port == "mlp" ? "mlp.hook_post" : "attn.hook_" + port);
}

std::string check_edge(const TransformerModel& m, const CircuitEdge& e) {
    const auto& [l, h, r, i, port] = e;
    const auto& writer = m.layer_cfg(l);
    const auto& reader = m.layer_cfg(r);
    if (h < 0 || h >= writer.n_heads) throw std::out_of_range("writer head out of range");
    if (port == "mlp") {
        if (!reader.has_mlp()) throw std::invalid_argument("reader layer has no MLP");
        if (l > r || (l == r && reader.parallel_residual))
            throw std::invalid_argument("MLP must run after the writer head");
        if (i < 0 || i >= m.weight(lp(r) + "mlp.down.weight").shape[1])
            throw std::out_of_range("MLP unit out of range");
        return std::format("{} -> L{}M{}", head_label(l, h), r, i);
    }
    if (port != "q" && port != "k" && port != "v") throw std::invalid_argument("expected q, k, v or mlp");
    if (port != "q" && m.kv_source(r) != r)
        throw std::invalid_argument(std::format("layer {} reads {} from layer {}. Target the producer", r, port,
                                                m.kv_source(r)));
    if (l >= r) throw std::invalid_argument("reader head must be in a later layer");
    if (i < 0 || i >= reader.n_heads) throw std::out_of_range("reader head out of range");
    return std::format("{} -> {}.{}", head_label(l, h), head_label(r, i), port);
}

// Extract a head of z (T,H,D) or a single unit of mlp.hook_post (T,width).
Intervention rows(const Tensor& a, int64_t index) {
    const int64_t width = a.dim() == 3 ? a.shape[2] : 1;
    std::vector<float> data(a.shape[0] * width);
    for (int64_t t = 0; t < a.shape[0]; ++t)
        std::copy_n(a.ptr() + (t * a.shape[1] + index) * width, width, data.data() + t * width);
    return Intervention::set_head(index, width, std::move(data));
}

// Keep the writes of all other sublayers fixed. In a later block that also has writers,
// restore its other heads before the output projection, including any sandwich norm.
Hooks isolate(const ActivationCache& donor, const ActivationCache& base, const Writers& writers, int64_t last) {
    Hooks hooks;
    auto freeze = [&](const std::string& name) {
        Intervention edit;
        edit.length = base.at(name).shape[1];
        edit.values = base.at(name).data;
        hooks.add_intervention(name, std::move(edit));
    };
    auto it = writers.begin();
    for (int64_t l = it->first; l <= last; ++l) {
        const std::string p = lp(l);
        if (it != writers.end() && it->first == l) {
            const std::string z = p + "attn.hook_z";
            if (l != writers.begin()->first) {
                Intervention reset;
                reset.length = base.at(z).shape[1] * base.at(z).shape[2];
                reset.values = base.at(z).data;
                hooks.add_intervention(z, std::move(reset));
            }
            while (it != writers.end() && it->first == l) {
                hooks.add_intervention(z, rows(donor.at(z), it->second));
                ++it;
            }
        } else freeze(p + "hook_attn_out");
        if (l < last && base.contains(p + "hook_mlp_out")) freeze(p + "hook_mlp_out");
        if (l < last && base.contains(p + "hook_per_layer_out")) freeze(p + "hook_per_layer_out");
    }
    return hooks;
}

// Each pass starts at a baseline residual and ends after its last observation.
// Job callbacks can run concurrently. Each pass owns its destination.
struct Observation {
    std::function<Hooks()> edits;
    std::function<void(const ActivationCache&)> read;
};

struct Observations {
    std::set<std::string> names;
    std::vector<Observation> passes;
    int64_t last = 0;
};

void observe(const TransformerModel& m, const ActivationCache& base, const std::map<int64_t, Observations>& groups) {
    for (const auto& [layer, group] : groups) {
        const Tensor& input = base.at(lp(layer) + "hook_resid_pre");
        detail::Job job{.kind = detail::JobKind::patch_heads};
        job.items.resize(m.cfg().n_layers);
        for (int64_t i = 0; i < std::ssize(group.passes); ++i) job.items[layer].push_back(i);
        job.rows = [&](int64_t, int64_t) { return input.shape[0]; };
        job.pass = [&](int64_t, int64_t i) {
            return detail::Segment{.len = input.shape[0], .input = input.ptr(), .hooks = group.passes[i].edits()};
        };
        job.output = detail::Output::none;
        if (detail::needs_resume_state(m)) job.baseline = &base;
        job.captures = group.names;
        job.capture_stop = group.last + 1;
        detail::run_job(m, job, [&](detail::JobBatch& b, const Tensor&) {
            for (int64_t i = 0; i < b.size(); ++i) group.passes[b.item(i)].read(b.captured(i));
        });
    }
}

struct Trial {
    std::map<Port, Writers> sources;
    std::map<Head, Hooks> readers;
    std::map<std::string, std::map<int64_t, Intervention>> outputs;
    int64_t first;
};

}  // namespace

PatchResult patch_edges(const TransformerModel& m, const Tokens& clean, const Tokens& corrupt,
                        const std::vector<CircuitEdge>& edges, int64_t pos, int64_t target, int64_t other, bool joint) {
    detail::check_patch_inputs(m, clean, corrupt, pos, target, other);
    if (edges.empty()) throw std::invalid_argument("expected at least one circuit edge");
    const int64_t T = pos + 1, L = m.cfg().n_layers, n = joint ? 1 : std::ssize(edges);
    PatchResult result;
    result.col_labels = {"effect"};
    result.effect = Tensor({n, 1}, 0.f);
    std::vector<Trial> trials(n);
    for (auto& trial : trials) trial.first = L;
    std::set<std::pair<Head, Port>> seen;
    std::set<std::string> clean_names, corrupt_names;
    for (int64_t j = 0; j < std::ssize(edges); ++j) {
        const auto& e = edges[j];
        const auto label = check_edge(m, e);
        const auto& [l, h, r, i, port] = e;
        const Head writer{l, h};
        const Port reader{r, i, port};
        if (!seen.emplace(writer, reader).second) throw std::invalid_argument("duplicate circuit edge");
        Trial& trial = trials[joint ? 0 : j];
        trial.sources[reader].insert(writer);
        trial.first = std::min(trial.first, r);
        if (!joint) result.row_labels.push_back(label);
        clean_names.insert(lp(l) + "attn.hook_z");
        corrupt_names.insert({lp(l) + "hook_resid_pre", lp(r) + "hook_resid_pre", lp(l) + "attn.hook_z"});
        for (int64_t b = l; b <= r; ++b) {
            if (b > l) corrupt_names.insert(lp(b) + "hook_attn_out");
            if (b < r && m.layer_cfg(b).has_mlp()) corrupt_names.insert(lp(b) + "hook_mlp_out");
            if (b < r && m.has_per_layer_inputs()) corrupt_names.insert(lp(b) + "hook_per_layer_out");
        }
    }
    if (joint) result.row_labels.push_back("joint");
    if (detail::needs_resume_state(m)) detail::add_resume_state(m, corrupt_names, false);
    ActivationCache donor, base;
    result.clean_metric = detail::patch_metric(m, Tokens(clean.begin(), clean.begin() + T), donor,
                                               detail::only(std::move(clean_names)), target, other);
    result.corrupt_metric = detail::patch_metric(m, Tokens(corrupt.begin(), corrupt.begin() + T), base,
                                                 detail::only(std::move(corrupt_names)), target, other);
    if (std::equal(clean.begin(), clean.begin() + T, corrupt.begin())) {
        detail::normalize_patch(result);
        return result;
    }

    // All requested destinations of the same set of writers share one isolation pass.
    // A joint edit combines writers *before* computing the receiver's normalization.
    std::map<Writers, std::map<Port, Intervention>> induced;
    for (const auto& trial : trials)
        for (const auto& [p, writers] : trial.sources) induced[writers].try_emplace(p);
    std::map<int64_t, Observations> groups;
    for (auto& [writers, ports] : induced) {
        auto& group = groups[writers.begin()->first];
        const int64_t last = std::get<0>(ports.rbegin()->first);
        group.last = std::max(group.last, last);
        for (const auto& [p, _] : ports) group.names.insert(input_name(p));
        group.passes.push_back({[&, last] { return isolate(donor, base, writers, last); },
                                [&](const ActivationCache& cache) {
                                    for (auto& [p, edit] : ports) {
                                        const auto& [l, i, port] = p;
                                        const Tensor& a = cache.at(input_name(p));
                                        if (port == "mlp") {
                                            edit = rows(a, i);
                                            continue;
                                        }
                                        const auto& c = m.layer_cfg(l);
                                        const int64_t h = port == "q" ? i : i / (c.n_heads / c.kv_heads());
                                        const int64_t D = c.head_dim();
                                        const float* start = a.ptr() + h * T * D;
                                        edit = Intervention::set_head(h, D, {start, start + T * D});
                                    }
                                }});
    }
    observe(m, base, groups);

    // Recompute each reader separately from its original input. Only that head's
    // z survives, so a shared K or V cannot leak into its GQA siblings.
    groups.clear();
    for (auto& trial : trials) {
        for (const auto& [p, writers] : trial.sources) {
            auto& edit = induced.at(writers).at(p);
            const auto& [l, i, port] = p;
            if (port == "mlp") trial.outputs[input_name(p)][i] = std::move(edit);
            else trial.readers[{l, i}].add_intervention(input_name(p), std::move(edit));
        }
        for (auto& [head, hooks] : trial.readers) {
            const auto [l, h] = head;
            auto& group = groups[l];
            group.last = l;
            const auto z = lp(l) + "attn.hook_z";
            group.names.insert(z);
            auto& dest = trial.outputs[z][h];
            group.passes.push_back({[&] { return std::move(hooks); },
                                    [&, z, h](const ActivationCache& cache) { dest = rows(cache.at(z), h); }});
        }
    }
    observe(m, base, groups);

    // Replay selected receiver outputs together in the corrupt run. Downstream
    // computations are free to respond. Never add independently measured effects.
    detail::Job job{.kind = detail::JobKind::patch_heads};
    job.items.resize(L);
    for (int64_t j = 0; j < n; ++j) job.items[trials[j].first].push_back(j);
    job.rows = [T](int64_t, int64_t) { return T; };
    job.pass = [&](int64_t l, int64_t j) {
        detail::Segment pass{.len = T, .input = base.at(lp(l) + "hook_resid_pre").ptr()};
        for (auto& [name, edits] : trials[j].outputs)
            for (auto& [_, edit] : edits) pass.hooks.add_intervention(name, std::move(edit));
        return pass;
    };
    if (detail::needs_resume_state(m)) job.baseline = &base;
    if (other >= 0) job.logit_tokens = {target, other};
    detail::run_job(m, job, [&](detail::JobBatch& b, const Tensor& logits) {
        for (int64_t s = 0; s < b.size(); ++s) {
            const float value = logit_metric(logits, s, other >= 0 ? 0 : target, other >= 0 ? 1 : -1);
            result.effect.data[b.item(s)] = value - result.corrupt_metric;
        }
    });
    detail::normalize_patch(result);
    return result;
}

}  // namespace tfi
