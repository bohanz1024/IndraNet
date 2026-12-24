#include "model/transformer/placement.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>

#include "backend/backend.h"
#include "backend/device.h"
#include "model/transformer/binding.h"
#include "model/transformer/ops.h"
#include "support/settings.h"
#include "support/hardware.h"
#include "tfi/device.h"
#include "tfi/transformer.h"

namespace tfi::detail {

namespace {
std::atomic<bool> g_gpu_resident{true};
std::atomic<bool> g_gpu_attention{false};  // tests: GPU attention outside GPU-only mode
std::atomic<bool> g_attn_tiled{true};      // tests: false uses the per-row attention kernel
}  // namespace

void set_gpu_resident(bool on) { g_gpu_resident = on; }
void set_gpu_attention(bool on) { g_gpu_attention = on; }
void set_gpu_attention_tiled(bool on) { g_attn_tiled = on; }
bool gpu_attention_tiled() { return g_attn_tiled.load(); }

// The measured product already includes weight reads. Charge separately
// for CPU/device transitions, work on the attention matrices, dispatch and
// command completion. FP16 storage with FP32 gradients uses the FP32 curve.
Cost estimate(const Calibration& p, const Region& r) {
    const bool half = r.half && !r.backward;
    const auto& cpu = half ? p.cpu16 : p.cpu32;
    const auto& gpu = half ? p.gpu16 : p.gpu32;
    const double work = r.rows * r.weights * (r.backward ? 3. : 1.);
    const double attn = r.attention * (r.backward ? 3. : 1.);
    const double cpu_us = (work / cpu.at(r.rows) + r.cpu_bytes / p.cpu_gbps +
                           attn / p.cpu_attention_gmac) / 1000.;
    if (!p.has_gpu()) return {cpu_us, std::numeric_limits<double>::infinity()};
    const auto extra = (r.cold ? p.startup_us : 0.) + r.submissions * p.submit_us +
                       r.layers * (r.backward ? 2 : 1) * p.dispatch_us;
    const double gpu_us = (work / gpu.at(r.rows) + r.gpu_bytes / std::min(p.gpu_gbps, p.cpu_gbps) +
                           attn / gpu.gemm) / 1000.;
    return {cpu_us, extra + gpu_us};
}

// The settings placement.gpu_min_rows and placement.gpu_min_work (support/settings.h). The tests' setters override
// them, 0 or less resetting.
int64_t gpu_min_rows() {
    if (gpu_only()) return 1;  // GPU-only: no threshold
    return knob_int(Knob::gpu_min_rows);
}
void set_gpu_min_rows(int64_t rows) {
    if (rows > 0) set_knob(Knob::gpu_min_rows, static_cast<double>(rows));
    else reset_knob(Knob::gpu_min_rows);
}
double gpu_min_work() {
    if (gpu_only()) return 0;  // GPU-only: no threshold
    if (const auto p = profile(); p && p->has_gpu() && !explicit_knob(Knob::gpu_min_work)) {
        const auto saved = 1. / p->cpu32.gemm - 1. / p->gpu32.gemm;
        if (saved > 0.) return p->startup_us * 1000 / saved;
    }
    return knob(Knob::gpu_min_work);
}
void set_gpu_min_work(double multiply_adds) {
    if (multiply_adds > 0) set_knob(Knob::gpu_min_work, multiply_adds);
    else reset_knob(Knob::gpu_min_work);
}

double block_weights(const TransformerModel& m) { return m.block_weight_count(); }

double block_weights_per_layer(const TransformerModel& m) {
    return block_weights(m) / static_cast<double>(std::max<int64_t>(1, m.cfg().n_layers));
}

bool single_pass_on_gpu(int64_t T, int64_t layers, double layer_weights, bool started, int64_t min_rows,
                        double min_work) {
    const double work = static_cast<double>(T) * static_cast<double>(layers) * layer_weights;
    if (work <= 0) return false;
    if (T >= min_rows && (started || work >= min_work)) return true;  // the batched passes' rule
    // Once the GPU has started, shorter passes too, where it measured faster (M5 Pro): from 2 rows (a
    // 1-row pass is a matrix-vector product, cheap on the CPU), when each layer's weights take the
    // CPU longer to read than the GPU's fixed cost per layer (about 0.4 ms), or the multiply-adds
    // take it longer to do.
    return started && T >= 2 &&
           (layer_weights >= knob(Knob::single_pass_layer_weights) ||
            static_cast<double>(T) * layer_weights >= knob(Knob::single_pass_row_work));
}

// Twice the sum of visible key counts. The count rises by one per query
// until the sliding window is full, then remains constant.
static double causal_work(int64_t prefix, int64_t queries, int64_t window) {
    const auto rising = window ? std::clamp<int64_t>(window - prefix, 0, queries) : queries;
    return rising * (2. * prefix + rising + 1.) + 2. * (queries - rising) * window;
}

double attention_work(const RowBatch& batch, int64_t layer, int64_t window) {
    double work = 0;
    for (size_t i = 0, n = batch.segments_at(layer); i < n; ++i)
        work += causal_work(batch.start[i], batch.len[i], window);
    return work;
}

namespace {
// The device setting allows the GPU, and a GPU backend was built (without one, every pass runs on the CPU).
bool may_use_gpu() { return use_gpu() && Gpu::any_built(); }
// Whether the model's batched and single passes multiply on the GPU with fp16 inputs (fp16 weights).
bool fp16_passes(const TransformerModel& m) { return m.weight_format() == WeightFormat::fp16; }

// An explicit threshold (even the compiled default) owns its decision.
Profile measured(bool half) {
    auto p = profile();
    if (!p || !p->has_gpu() || gpu_only() || explicit_knob(Knob::gpu_min_rows) || explicit_knob(Knob::gpu_min_work) ||
        explicit_knob(half ? Knob::gpu_row_work_fp16 : Knob::gpu_row_work_fp32)) return {};
    return p;
}

bool choose_region(const TransformerModel& m, const Calibration& p, int64_t layer, int64_t rows,
                   bool backward, const CacheTraffic& cache = {}, const RowBatch* batch = nullptr,
                   int64_t sequences = 1) {
    const auto end = batch && batch->stop >= 0 ? batch->stop : m.cfg().n_layers;
    const auto count = std::max<int64_t>(0, end - layer);
    const bool half = fp16_passes(m);
    const double weights = block_weights_per_layer(m) * count;
    Region region{rows, count, backward ? 2 * count : 1, weights};
    region.half = half;
    region.backward = backward;
    region.resident = cache.resident;
    region.gpu_bytes = 2. * rows * m.cfg().d_model * sizeof(float);
    // A mirror update covers every owner, even when a replay skips earlier blocks.
    for (int64_t l = 0; l < m.cfg().n_layers; ++l) {
        const auto& b = block_program(m, l);
        if (b.kv_heads == 0) continue;
        if (b.source == l) {
            const double bytes = 2. * b.kv_heads * b.width * (half ? 2 : 4);
            region.gpu_bytes += cache.upload * bytes;
            region.cpu_bytes += cache.download * bytes;
        }
        if (l < layer || l >= end) continue;
        const auto work = batch ? attention_work(*batch, l, b.window)
                                : sequences * causal_work(0, rows / sequences, b.window);
        region.attention += work * b.heads * b.width;
    }
    // Preserve auto-start for models whose steady-state one-token passes
    // already amortize the launch overhead. Otherwise charge a cold start.
    if (!m.has_gpu()) {
        Region decode{1, count, 1, weights};
        decode.half = half;
        region.cold = !knob_int(Knob::gpu_start) || !estimate(p, decode).prefer_gpu();
    }
    return estimate(p, region).prefer_gpu(region.resident);
}

bool explicit_single() {
    return explicit_knob(Knob::decode_weights) || explicit_knob(Knob::gpu_start) ||
           explicit_knob(Knob::single_pass_layer_weights) || explicit_knob(Knob::single_pass_row_work);
}

bool measured_projection(const TransformerModel& m, const Calibration& p, int64_t rows, int64_t batch,
                         double weights, bool half = false) {
    Region region{rows, 1, (rows + batch - 1) / batch, weights};
    region.half = half;
    region.cold = !m.has_gpu();
    region.gpu_bytes = 2. * rows * m.cfg().d_model * sizeof(float);
    return estimate(p, region).prefer_gpu();
}

int64_t configured_gpu_rows(int64_t most, double per_layer, bool fp16) {
    if (most <= 1 || per_layer <= 0) return most;
    const double rows = std::ceil(knob(fp16 ? Knob::gpu_row_work_fp16 : Knob::gpu_row_work_fp32) / per_layer);
    return std::clamp<int64_t>(static_cast<int64_t>(std::min(rows, 1e18)), 1, most);
}
}  // namespace

int64_t gpu_rows(const TransformerModel& m, bool fp16) {
    const int64_t most = gpu_min_rows();  // 1 in GPU-only mode
    const double per_layer = block_weights_per_layer(m);
    if (auto p = measured(fp16); p && most > 1 && per_layer > 0) {
        for (int64_t rows = 1; rows <= 1024; rows *= 2) {
            Region r{rows, 1, 1, per_layer, 0., 2. * rows * m.cfg().d_model * sizeof(float)};
            r.half = fp16;
            if (estimate(*p, r).prefer_gpu()) return rows;
        }
        return INT64_MAX / 4;
    }
    return configured_gpu_rows(most, per_layer, fp16);
}

Gpu* projection_gpu(const TransformerModel& m, int64_t rows, int64_t batch, double weights) {
    if (auto p = measured(false); p && batch > 0)
        return may_use_gpu() && measured_projection(m, *p, rows, batch, weights) ? m.gpu() : nullptr;
    return batch >= gpu_rows(m, false) ? gpu_for_work(m, rows * weights) : nullptr;
}

Gpu* external_projection_gpu(const TransformerModel& m, int64_t rows, int64_t batch, const Weight& w) {
    // The cost depends on this matrix alone. With half weights the CPU also pays for conversion.
    const double weights = w.numel();
    if (auto p = measured(false); p && batch > 0 && !explicit_knob(Knob::single_pass_layer_weights))
        return may_use_gpu() && measured_projection(m, *p, rows, batch, weights) ? m.gpu() : nullptr;
    const bool stage = batch >= 2 && (batch * weights >= knob(Knob::gpu_row_work_fp32) ||
                                      (w.is_fp16() && weights >= knob(Knob::single_pass_layer_weights)));
    return gpu_only() || stage ? gpu_for_work(m, rows * weights) : nullptr;
}

Gpu* gpu_for_work(const TransformerModel& m, double work) {
    if (!may_use_gpu() || work <= 0 || (!m.has_gpu() && work < gpu_min_work())) return nullptr;
    return m.gpu();
}

Gpu* single_pass_gpu(const TransformerModel& m, int64_t layer, int64_t T, bool gradient) {
    if (!may_use_gpu()) return nullptr;
    if (gpu_only() && Executable::get(m).tensor_layers) return m.gpu();
    if (auto p = measured(!gradient && fp16_passes(m)); p && !explicit_single())
        return T > 0 && choose_region(m, *p, layer, T, gradient) ? m.gpu() : nullptr;
    // placement.gpu_start: a large model's passes are judged as if the GPU had started, which their first such pass
    // then does.
    const bool started =
        m.has_gpu() || (knob_int(Knob::gpu_start) == 1 && block_weights(m) >= knob(Knob::decode_weights));
    const bool on = single_pass_on_gpu(T, m.cfg().n_layers - layer, block_weights_per_layer(m), started,
                                       gpu_rows(m, fp16_passes(m)), gpu_min_work());
    return on ? m.gpu() : nullptr;
}

Gpu* cached_pass_gpu(const TransformerModel& m, int64_t layer, const RowBatch& batch, bool fresh,
                     const CacheTraffic& cache) {
    if (!g_gpu_resident.load() || !may_use_gpu() || !gpu_attention_fits(m, layer)) return nullptr;
    const int64_t rows = batch.rows();
    if (fresh) return single_pass_gpu(m, layer, rows);
    if (auto p = measured(fp16_passes(m)); p && !explicit_single())
        return choose_region(m, *p, layer, rows, false, cache, &batch) ? m.gpu() : nullptr;
    if (gpu_only() || rows >= gpu_rows(m, fp16_passes(m)) || block_weights(m) >= knob(Knob::decode_weights))
        return m.gpu();
    return nullptr;
}

bool gpu_attention_fits(const TransformerModel& m, int64_t layer) {
    for (int64_t l = layer; l < m.cfg().n_layers; ++l)
        if (const auto& b = block_program(m, l); b.has_attention() && b.width > Gpu::kMaxHeadDim) return false;
    return true;
}

bool linear_on_gpu(const TransformerModel& m, const RowBatch* batch, const Tensor& x) {
    return batch && batch->gpu && x.size(-1) && x.numel() / x.size(-1) >= gpu_rows(m, batch->fp16);
}

bool unembed_on_gpu(const TransformerModel& m, const RowBatch* batch, const Tensor& normed, int64_t full_rows) {
    if (!batch || !batch->gpu || !normed.size(-1)) return false;
    if (batch->whole || gpu_only()) return true;
    const int64_t rows = full_rows ? full_rows : normed.numel() / normed.size(-1);
    if (auto p = measured(batch->fp16); p && !explicit_knob(Knob::gpu_unembed_rows_fp32))
        return measured_projection(m, *p, rows, rows, m.unembed().numel(), batch->fp16);
    return rows >= (batch->fp16 ? gpu_rows(m, true) : knob_int(Knob::gpu_unembed_rows_fp32));
}

// A single pass (batch.whole) comes here only if single_pass_on_gpu chose the GPU for it.
bool blocks_on_gpu(const TransformerModel& m, const RowBatch& batch, int64_t R, int64_t) {
    if (!g_gpu_resident.load() || !batch.gpu) return false;
    // A CPU pullback needs the host tape, including unnamed operands.
    if (batch.tape && !batch.tape->empty()) return false;
    return batch.whole || batch.fused || R >= gpu_rows(m, batch.fp16);
}

// A live host continuation needs rectangular attention (and possibly half
// prefixes). Only that region runs on the host. Its adjoining projections,
// residual and pointwise steps can still be resident.
bool attention_on_gpu(const TransformerModel& m, const RowBatch& batch, int64_t layer) {
    const auto& b = block_program(m, layer);
    if (!b.has_attention()) return true;
    if (!batch.state.host.empty() && (batch.cached || !batch.state.sources.empty())) return false;
    if (gpu_only() || batch.fused) return true;
    return b.width <= Gpu::kMaxHeadDim && (g_gpu_attention.load() || batch.whole || needs_resume_state(m));
}

// Device-cache placement and a single fused submission need every active
// attention region to qualify. A split pass asks the same question per layer.
bool batch_attention_on_gpu(const TransformerModel& m, const RowBatch& batch, int64_t layer) {
    const auto stop = batch.stop < 0 ? m.cfg().n_layers : batch.stop;
    for (int64_t l = layer; l < stop; ++l)
        if (!attention_on_gpu(m, batch, l)) return false;
    return true;
}

bool gradient_attention_on_gpu(const TransformerModel& m, Gpu& gpu, int64_t layer, int64_t rows_per_segment) {
    const auto& b = block_program(m, layer);
    if (!b.has_attention() || gpu_only()) return true;
    if (b.width > Gpu::kMaxHeadDim) return false;
    return g_gpu_attention.load() || b.shared || b.source != layer || b.pairs || !b.value_norm.empty() ||
           !b.tensors.empty() || !b.side_input.empty() ||
           (g_attn_tiled.load() && Gpu::Seq::attention_blocks(b.width, rows_per_segment, true) &&
            gpu_attention_backward_accelerated(gpu, b.width));
}

bool gradients_go_to_gpu(const TransformerModel& m, int64_t T) { return T > 0 && single_pass_gpu(m, 0, T, true) != nullptr; }

bool overlap_single_gradient(const Calibration& p, int64_t rows, bool started, double per_layer) {
    // A lone step cannot stack with others. Keep the warm batch cutoff for
    // running a third job alongside the two baselines. The individual step
    // still uses single_pass_gpu to pick its device.
    return p.streams >= 3 && (!started || rows >= configured_gpu_rows(gpu_min_rows(), per_layer, false));
}

bool gradient_runs_use_gpu(const TransformerModel& m, int64_t steps, int64_t positions) {
    if (steps <= 0 || !may_use_gpu()) return false;
    const int64_t rows = steps * positions;
    if (auto p = measured(false); p && !explicit_single()) {
        if (steps == 1 && !overlap_single_gradient(*p, rows, m.has_gpu(), block_weights_per_layer(m))) return false;
        return choose_region(m, *p, 0, rows, true, {}, nullptr, steps);
    }
    if (m.has_gpu()) return rows >= gpu_rows(m, false);
    return 3.0 * static_cast<double>(rows * m.cfg().n_layers) * block_weights_per_layer(m) >= gpu_min_work();
}

Gpu* pull_back_gpu(const TransformerModel& m, int64_t rows) {
    if (rows < gpu_rows(m, false) || (!gpu_only() && !gpu_attention_fits(m, 0))) return nullptr;
    if (auto p = measured(false); p && !explicit_single()) {
        Region r{rows, m.cfg().n_layers, 2, block_weights(m)};
        r.backward = true;
        r.cold = !m.has_gpu();
        return may_use_gpu() && estimate(*p, r).prefer_gpu() ? m.gpu() : nullptr;
    }
    if (gpu_only() && Executable::get(m).tensor_layers && may_use_gpu()) return m.gpu();
    return gpu_for_work(m, static_cast<double>(rows) * block_weights(m));
}

int64_t min_gradient_batch_rows(const TransformerModel& m) { return std::max<int64_t>(1, gpu_rows(m, false) / 4); }


}  // namespace tfi::detail
