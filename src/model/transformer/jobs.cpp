#include "model/transformer/jobs.h"

#include <algorithm>
#include <mutex>
#include <numeric>
#include <stdexcept>

#include "backend/backend.h"
#include "model/transformer/binding.h"
#include "model/transformer/impl.h"
#include "model/transformer/kv.h"
#include "model/transformer/placement.h"
#include "support/parallel.h"
#include "support/hardware.h"

namespace tfi::detail {

namespace {

// The original pass groups determine placement and CPU multiply choice even
// when a smaller batching.logits_bytes or one long pass requires several tiles.
int64_t ablation_rows(const TransformerModel& m) {
    return std::max<int64_t>(1, (1 << 23) / m.cfg().vocab_size);  // 32 MiB or one wider row
}

void project_next(const TransformerModel& m, const RowBatch& rows, const Tensor& fin, const NextLogits& consume) {
    const int64_t d = m.cfg().d_model, T = rows.len.front(), S = std::ssize(rows.len);
    if (T < 2 || !std::ranges::all_of(rows.len, [T](int64_t n) { return n == T; }) || fin.shape != Shape{S * T, d})
        throw std::logic_error("ablation: expected equal-length passes of at least two rows");
    const int64_t per = std::max<int64_t>(1, ablation_rows(m) / (T - 1));
    const int64_t limit = std::min(ablation_rows(m), logits_row_limit(m));
    for (int64_t s0 = 0; s0 < S; s0 += per) {
        // Flatten in pass order, skipping each pass's last position.
        const int64_t total = std::min(per, S - s0) * (T - 1);
        for (int64_t first = 0; first < total; first += limit) {
            const int64_t n = std::min(limit, total - first);
            Tensor x({n, d});
            for (int64_t i = 0; i < n;) {
                const int64_t s = s0 + (first + i) / (T - 1), t = (first + i) % (T - 1);
                const int64_t count = std::min(n - i, T - 1 - t);
                std::copy_n(fin.ptr() + (rows.offset[s] + t) * d, count * d, x.ptr() + i * d);
                i += count;
            }
            const Tensor logits = project_logits(m, x, &rows, rows.whole ? T : total);
            for (int64_t i = 0; i < n; ++i)
                consume(s0 + (first + i) / (T - 1), (first + i) % (T - 1), logits.row_view(i));
        }
    }
}

}  // namespace

void JobBatch::next_logits(const Tensor& normed, const NextLogits& consume) const {
    if (!rb_) throw std::logic_error("next_logits: capture-only job");
    project_next(*m_, *rb_, normed, consume);
}

void run_ablation_baseline(const TransformerModel& m, const Tokens& tokens, ActivationCache& cache, NameFilter filter,
                           const NextLogits& consume) {
    const int64_t T = std::ssize(tokens);
    if (T <= std::min(ablation_rows(m), logits_row_limit(m))) {
        const Tensor logits = m.run_with_cache(tokens, cache, std::move(filter));
        for (int64_t t = 0; t < T - 1; ++t) consume(0, t, logits.row_view(t));
        return;
    }
    // Keep single-pass placement and the usual final norm (including fused GPU
    // execution), requesting only hook_final instead of the full vocabulary.
    Segment s{.len = T, .tokens = &tokens, .captured = &cache};
    s.pick.emplace();
    Forward request{m, {&s, 1}, Output::logits};
    request.kind = Forward::Kind::sequence;
    request.capture = [&](const std::string& n) { return n == "hook_final" || !filter || filter(n); };
    request.run();
    const Tensor fin = std::move(cache.at("hook_final"));
    cache.erase("hook_final");
    project_next(m, request.rows, fin, consume);
}

void run_job(const TransformerModel& m, const Job& job, const std::function<void(JobBatch&, const Tensor& out)>& done) {
    const bool ordered = job.ordered_capture_rows != 0;
    if (ordered && (job.output != Output::none || job.items.size() != 1 || job.ordered_capture_rows < 0))
        throw std::logic_error("run_job: ordered captures require one layer and no output");
    const Plan plan = plan_job(m, job.kind, job.items, job.rows, ordered);
    Weight selected;
    if (!job.logit_tokens.empty()) {
        if (job.output != Output::last_logits) throw std::logic_error("run_job: token selection requires last_logits");
        selected = select_unembedding(m.unembed(), job.logit_tokens);
    }
    std::vector<LayerKV> prefix;
    if (job.baseline) {
        prefix.resize(m.cfg().n_layers);
        for (int64_t i = 0; i < m.cfg().n_layers; ++i) {
            const auto& block = block_program(m, i);
            if (!block.kv_heads || block.source != i) continue;
            const std::string p = layer_prefix(i) + "attn.";
            if (needs_resume_state(m) && !job.baseline->contains(p + "hook_k")) continue;
            prefix[i] = {&job.baseline->at(p + "hook_k"), &job.baseline->at(p + "hook_v")};
        }
    }
    // Only a batch using GPU attention needs a device mirror. CPU attention (also
    // in hybrid passes) continues to borrow the observations directly.
    std::once_flag upload;
    std::shared_ptr<GpuKV> observed;
    // Residency is independent of submission width. With multiple waves of parallel
    // batches, submit by block so concurrent batches can interleave their reads.
    int64_t threads = num_threads();
    if (const auto p = profile(); plan.gpu && p && p->has_gpu()) threads = std::min(threads, p->streams);
    const bool fuse = threads == 1 || std::ssize(plan.batches) <= threads;
    auto run = [&](int64_t j, JobBatch& out) {
        const PlanBatch& b = plan.batches[j];
        out.m_ = &m;
        out.items_ = b.items;
        out.layers_ = b.item_layers;
        if (!job.captures.empty()) out.caches_.resize(b.items.size());
        std::vector<Segment> passes;
        passes.reserve(b.items.size());
        for (size_t i = 0; i < b.items.size(); ++i) {
            Segment& pass = passes.emplace_back(job.pass(b.item_layers[i], b.items[i]));
            pass.layer = b.item_layers[i];
            pass.baseline = job.baseline;
            if (!job.captures.empty()) pass.captured = &out.caches_[i];
            if (pass.len != job.rows(pass.layer, b.items[i]))
                throw std::logic_error("run_job: a pass's rows differ from the job's");
        }
        Forward request{m, passes, job.logit_tokens.empty() ? job.output : Output::last_final};
        if (job.capture_stop >= 0) {
            if (job.output != Output::none || job.captures.empty() || b.shared() || job.capture_stop <= b.layer)
                throw std::logic_error("run_job: invalid capture range");
            request.rows.stop = job.capture_stop;
        }
        request.rows.gpu = plan.gpu;
        if (job.baseline) {
            RowBatch& rows = request.rows;
            rows.fp16 = m.weight_format() == WeightFormat::fp16;
            const bool prefixed = std::ranges::any_of(passes, [](const Segment& s) { return s.start > 0; });
            const bool resident = (prefixed || needs_resume_state(m)) && blocks_on_gpu(m, rows, b.rows, b.layer) &&
                                  batch_attention_on_gpu(m, rows, b.layer);
            if (prefixed && resident) {
                std::call_once(upload, [&] {
                    const int64_t first = std::ranges::min_element(plan.batches, {}, &PlanBatch::layer)->layer;
                    observed = Forward::observed(m, prefix, first);
                });
                for (const Segment& s : passes)
                    if (observed->positions() && s.start > observed->positions())
                        throw std::invalid_argument("run_job: prefix exceeds baseline");
                rows.state.device = observed;
            } else if (prefixed) {
                const auto start = std::ranges::max_element(passes, {}, &Segment::start)->start;
                for (int64_t l = b.layer; l < m.cfg().n_layers; ++l) {
                    const auto& block = block_program(m, l);
                    if (!block.kv_heads) continue;
                    const auto& pair = prefix[block.source];
                    pair.check_fp32(block.kv_heads, block.width);
                    if (start > pair.k.T) throw std::invalid_argument("run_job: prefix exceeds baseline");
                }
                rows.state.host.push_back(prefix);
            }
            rows.fused = resident && fuse;
        }
        if (!job.captures.empty()) request.capture = [&](const std::string& n) { return job.captures.contains(n); };
        if (ordered) {
            request.run();
            return;  // only the captures survive until done
        }
        out.rb_ = &request.rows;
        if (job.logit_tokens.empty()) done(out, request.run());
        else {
            Tensor logits = unembed_cpu(request.run(), selected);
            final_softcap_(m.cfg(), logits);
            done(out, logits);
        }
    };
    if (!ordered) {
        parallel_for(std::ssize(plan.batches), [&](int64_t j) {
            JobBatch out;
            run(j, out);
        }, threads);
        return;
    }
    const auto& batches = plan.batches;
    for (int64_t j = 0; j < std::ssize(batches);) {
        int64_t end = j + 1, rows = batches[j].rows;
        while (end < std::ssize(batches) && rows + batches[end].rows <= job.ordered_capture_rows)
            rows += batches[end++].rows;
        std::vector<JobBatch> completed(end - j);
        parallel_for(end - j, [&](int64_t i) { run(j + i, completed[i]); }, threads);
        for (auto& batch : completed) done(batch, {});
        j = end;
    }
}

void prepare_ablation_jobs(const TransformerModel& m, int64_t T, const std::vector<Tokens>& reference) {
    if (!use_gpu()) return;
    const int64_t L = m.cfg().n_layers;
    std::vector<std::vector<int64_t>> heads(L);
    for (int64_t i = 0; i < L; ++i)
        for (int64_t h = 0; h < m.layer_cfg(i).n_heads; ++h) heads[i].push_back(h);
    std::vector<int64_t> refs(reference.size());
    std::iota(refs.begin(), refs.end(), int64_t{0});
    plan_together(m, {{JobKind::ablation, heads}, {JobKind::ablation, {refs}}},
                  {[T](int64_t, int64_t) { return T; },
                   [&](int64_t, int64_t n) { return std::ssize(reference[n]); }});
}

std::vector<ActivationCache> run_gradient_job(const TransformerModel& m, GradientBaseline& clean,
                                              GradientBaseline& corrupt, int64_t steps,
                                              const std::function<Hooks(int64_t)>& interpolate,
                                              const std::function<Tensor(const Tensor&)>& dlogits,
                                              const NameFilter& filter) {
    const Tokens& x = corrupt.tokens;
    const int64_t P = std::ssize(x);
    const GradientPlan plan = plan_gradient_steps(m, steps, P);
    const auto& cpu_steps = plan.cpu_steps;
    const bool individual_zero = std::ranges::find(cpu_steps, 0) != cpu_steps.end();
    // The two baselines must use the same forward precision. A GPU gradient pass multiplies
    // in FP32 even with FP16 weights, so only a CPU step zero can supply the corrupted baseline.
    const bool reuse = individual_zero && !gradients_go_to_gpu(m, P);
    std::vector<ActivationCache> grads(steps);
    auto baseline = [&](GradientBaseline& b) {
        b.logits = m.run_with_cache(b.tokens, b.cache, std::move(b.filter), nullptr, true);
    };
    auto step = [&](int64_t k, ActivationCache* acts, const Hooks* hooks) {
        return gradient_pass(m, x, dlogits, grads[k], filter, acts, hooks, true);
    };
    // GPU batches share the device and retain every layer's activations. Run them in turn
    // beside the two baselines and any individual steps.
    const int64_t gpu_job = plan.gpu_batches.empty() ? 0 : 1;
    std::vector<int64_t> later;
    for (int64_t k : cpu_steps)
        if (k != 0) later.push_back(k);
    parallel_for(2 + gpu_job + std::ssize(later), [&](int64_t j) {
        if (j == 0) baseline(clean);
        else if (j == 1) {
            if (reuse) {
                ActivationCache all;
                corrupt.logits = step(0, &all, nullptr);
                for (auto& [name, act] : all)
                    if (!corrupt.filter || corrupt.filter(name)) corrupt.cache[name] = std::move(act);
            } else {
                baseline(corrupt);
                if (individual_zero) step(0, nullptr, nullptr);
            }
        } else if (j < 2 + gpu_job) {
            for (const PlanBatch& b : plan.gpu_batches) {
                std::vector<Segment> passes;
                passes.reserve(b.items.size());
                for (int64_t k : b.items) {
                    const Hooks hooks = interpolate(k);
                    passes.push_back({.len = P, .own = m.embed(x, &hooks)});
                }
                Forward request{m, passes, Output::none};
                request.layout();
                request.rows.gpu = plan.gpu;
                const auto input = request.input(nullptr);
                if (m.has_per_layer_inputs()) {
                    for (auto& pass : passes) pass.tokens = &x;
                    request.rows.decoder = std::make_shared<DecoderInputs>();
                    request.rows.decoder->prepare(m, request.rows, input, passes);
                }
                auto batch = m.gradients_rows(
                    input, request.rows, [&](int64_t, const Tensor& logits) { return dlogits(logits); }, filter);
                for (size_t s = 0; s < b.items.size(); ++s) grads[b.items[s]] = std::move(batch[s]);
            }
        } else {
            const int64_t k = later[j - 2 - gpu_job];
            const Hooks hooks = interpolate(k);
            step(k, nullptr, &hooks);
        }
    });
    return grads;
}

bool run_weights_job(const TransformerModel& m, double work, const std::function<bool(Gpu& gpu, bool fp16)>& run) {
    try {
        Gpu* gpu = plan_work(m, work);
        if (!gpu) return false;
        const bool half = m.weight_format() == WeightFormat::fp16;
        const bool overflow = run(*gpu, half);
        if (half) gpu->count_half(overflow);
        return !overflow || !run(*gpu, false);
    } catch (const GpuFailure&) {
        if (gpu_only()) throw;
        return false;
    }
}

}  // namespace tfi::detail
