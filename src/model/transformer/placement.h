// Where the model's passes run: every rule that chooses between the CPU and the GPU for a forward pass, a
// gradient pass or a batch of patched passes, in one place. The rules weigh a pass's work against the GPU's fixed
// costs (gpu_min_rows, gpu_min_work below), as measured on an M5 Pro, and follow the device setting
// (tfi/device.h). Callers ask here instead of comparing sizes themselves, so that passes meant to agree (e.g.
// attribution patching's clean and corrupted runs) are always placed alike. Jobs of many batched passes (patching,
// ablation, prompt lists) ask through the planner (model/transformer/planner.h), which sizes their batches. Internal.
#pragma once

#include <cstdint>

#include "tfi/tensor.h"

namespace tfi {

class TransformerModel;
class Weight;

namespace detail {

class Gpu;
struct RowBatch;
struct Calibration;

// Microseconds for one contiguous region. Transfers name only bytes missing
// from that side, e.g. a cache prefix still valid on both sides costs neither.
struct Region {
    int64_t rows = 1, layers = 1, submissions = 1;
    double weights = 0;  // matrices visited once per pass
    double cpu_bytes = 0, gpu_bytes = 0;
    double attention = 0;  // multiply-adds
    bool half = false, backward = false, resident = false, cold = false;
};
struct Cost {
    double cpu, gpu;
    bool prefer_gpu(bool resident = false) const { return gpu < cpu * (resident ? 1.10 : .90); }
};
Cost estimate(const Calibration& p, const Region& region);
struct CacheTraffic {
    int64_t upload = 0, download = 0;  // positions, counting each source once
    bool resident = false;
};

// Query-key and probability-value products per head dimension. Segments
// attend only to their own prefix and to earlier rows in the same segment.
double attention_work(const RowBatch& batch, int64_t layer, int64_t window);

// Batched passes and linear layers with at least this many rows use the GPU (smaller ones are
// faster on the CPU). GPU-only mode (Device::Gpu): 1.
int64_t gpu_min_rows();
// For tests: 0 restores the default; a very large value turns the GPU off.
void set_gpu_min_rows(int64_t rows);
// A command uses the GPU only if the multiply-adds its GPU-sized batches would run add up to at
// least this many (rows x layers x each layer's weights; a gradient run counts 3 passes). Below it,
// the CPU finishes before the GPU would repay its start-up (about 35 ms in a fresh process).
// GPU-only mode: 0.
double gpu_min_work();
// For tests: 0 restores the default.
void set_gpu_min_work(double multiply_adds);

// The 2-D weights (multiply-adds per row) of all the model's blocks, and of one block on average.
double block_weights(const TransformerModel& m);
double block_weights_per_layer(const TransformerModel& m);

// The fewest rows with which a pass of `m` (a batched pass's blocks and linear layers, a single or cached pass) uses
// the GPU, with fp16 multiply inputs or float32 ones: gpu_min_rows, or fewer for a model with large layers, where
// the rows times one layer's weights reach placement.gpu_row_work_fp16 / _fp32 (the GPU's fixed costs per layer are
// then small against the CPU's work). Measured on an M5 Pro: with 256 rows for every model, Llama 3.2 1B and Qwen3 4B
// left the GPU idle on 128-token prompts and short patching runs that it does 4 to 15 times faster.
int64_t gpu_rows(const TransformerModel& m, bool fp16);
// FP32 projections of model weights, or a caller-owned matrix staged for one call.
Gpu* projection_gpu(const TransformerModel& m, int64_t rows, int64_t batch, double weights);
Gpu* external_projection_gpu(const TransformerModel& m, int64_t rows, int64_t batch, const Weight& w);

// The model's GPU for `work` multiply-adds, or null (then the CPU does it): only above gpu_min_work, unless the GPU
// has started already (its start-up is paid), and never with Device::Cpu.
Gpu* gpu_for_work(const TransformerModel& m, double work);

// Whether a single pass (TransformerModel::forward_from) of T rows through `layers` blocks of `layer_weights`
// weights each goes to the GPU, `started` saying whether it is running, with the batched passes'
// thresholds min_rows and min_work (gpu_rows, gpu_min_work). The batched passes' rule, or, once
// the GPU is running, from 2 rows when a layer holds placement.single_pass_layer_weights weights or the rows x
// a layer's weights reach placement.single_pass_row_work (the settings; tuned on an M5 Pro, models of 4x256 to
// 24x1024).
bool single_pass_on_gpu(int64_t T, int64_t layers, double layer_weights, bool started, int64_t min_rows,
                        double min_work);
// The GPU for a single pass of T rows from `layer` (single_pass_on_gpu), or null. With placement.gpu_start 1, a model
// of placement.decode_weights weights or more counts as started: its first such pass starts the GPU.
Gpu* single_pass_gpu(const TransformerModel& m, int64_t layer, int64_t T, bool gradient = false);

// A generated token's pass (forward_cached) goes to the GPU in both mode when the blocks hold at least
// this many weights: then reading them takes the CPU longer than the GPU's whole pass, fixed costs
// included (M5 Pro, fp16: Llama 3.2 1B's 1.0e9 is 1.5x faster on the GPU, Qwen2.5 0.5B's 3.6e8 about
// even, faster with long contexts; smaller models are faster on the CPU): the setting placement.decode_weights.
//
// The GPU for a cached pass (forward_cached) of `rows` new rows, or null: a first pass (`fresh`, an empty cache)
// as a single pass; later ones when the rows are many, the model large (placement.decode_weights), or in GPU-only
// mode. Never when a layer's heads are too wide for the GPU's attention. (A hook reading the pattern is the caller's to
// check: only the CPU's cached attention hands it over.)
Gpu* cached_pass_gpu(const TransformerModel& m, int64_t layer, const RowBatch& batch, bool fresh,
                     const CacheTraffic& cache = {});

// Whether the GPU's attention kernels take every layer from `layer` on (Gpu::kMaxHeadDim).
bool gpu_attention_fits(const TransformerModel& m, int64_t layer);

// Batched passes with a GPU in `batch`: whether a linear layer over x's rows
// multiplies on the GPU; whether the unembedding does (a single pass's too: its rows were already judged worth it);
// whether the blocks run there with the residual stream kept on the GPU (TransformerModel::run_rows), R rows; and
// whether their attention does too from `layer` on. (The unembedding of a batched pass with float32 multiplies stays on
// the CPU below placement.gpu_unembed_rows_fp32 rows: MPS took 3 times as long as the CPU for 252 rows of Llama 3.2 1B
// and Qwen3 4B, turning head ablation's gain into a loss.)
bool linear_on_gpu(const TransformerModel& m, const RowBatch* batch, const Tensor& x);
bool unembed_on_gpu(const TransformerModel& m, const RowBatch* batch, const Tensor& normed, int64_t full_rows);
bool blocks_on_gpu(const TransformerModel& m, const RowBatch& batch, int64_t R, int64_t layer = 0);
bool attention_on_gpu(const TransformerModel& m, const RowBatch& batch, int64_t layer);
bool batch_attention_on_gpu(const TransformerModel& m, const RowBatch& batch, int64_t layer);
// Gradient passes on the GPU (TransformerModel::gradients_rows): whether attention and its backward pass run there too.
// In GPU-only mode, for extended attention, and when this region runs on neural accelerators, faster than the
// CPU's backward pass (M5 Pro, 0.9B model, attribution patching with 4 steps: 3.0 s against 5.0 at 1024 tokens,
// 8.3 against 23.4 at 2048) and no pattern is kept per segment.
bool gradient_attention_on_gpu(const TransformerModel& m, Gpu& gpu, int64_t layer, int64_t rows_per_segment);
// Whether GPU attention uses the tiled kernels (set_gpu_attention_tiled).
bool gpu_attention_tiled();

// Whether the gradient recording pass for T tokens runs on the GPU.
// Its products use float32 even with fp16 weights, unlike forward() there.
bool gradients_go_to_gpu(const TransformerModel& m, int64_t T);
// Whether a calibrated single step may overlap both attribution baselines.
bool overlap_single_gradient(const Calibration& p, int64_t rows, bool started, double per_layer);
// The GPU for TransformerModel::pull_back of `rows` rows in all (directions x tokens), or null: enough work, and the
// GPU's attention takes every layer (except in GPU-only mode, where it says why it can't).
Gpu* pull_back_gpu(const TransformerModel& m, int64_t rows);
// Attribution patching's gradient runs (steps x positions): whether to form GPU batches (enough
// work to repay starting it; a forward and backward pass count as 3 passes), and the fewest rows of a batch that
// goes to it: a quarter of gpu_rows (float32: gradient passes multiply in float32), where one such sequence already
// runs faster there.
bool gradient_runs_use_gpu(const TransformerModel& m, int64_t steps, int64_t positions);
int64_t min_gradient_batch_rows(const TransformerModel& m);

// For tests (with a GPU backend): false runs a batched pass's GPU work one linear layer at a time, the residual
// stream returning to the CPU after each, instead of keeping it on the GPU (TransformerModel::run_rows).
void set_gpu_resident(bool on);
// For tests (with a GPU backend): true computes a batched pass's attention (and, in gradient passes, its backward
// pass) on the GPU outside GPU-only mode too. By default only GPU-only mode and single passes do:
// elsewhere the CPU's attention, overlapping the GPU's work on other batches, is faster than the GPU
// kernels (tiled: 0.83-0.94x at 128 tokens, 0.59-0.86x at 512).
void set_gpu_attention(bool on);
// For tests, disable tiled GPU attention. Eligible widths are multiples of 8
// through 128 and, for sufficiently long segments, 256 and 512.
void set_gpu_attention_tiled(bool on);

}  // namespace detail
}  // namespace tfi
