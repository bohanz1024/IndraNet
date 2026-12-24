// One planner batch, one prompt or one decoding step. Internal to the model layer.
#pragma once

#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

#include "model/transformer/ops.h"
#include "tfi/transformer.h"

namespace tfi::detail {

// Borrow tokens or residual rows until the pass returns, or supply the residual in own.
// A planner can assign a different starting block to each segment. Its hooks see local rows.
struct Segment {
    int64_t start = 0, len = 0;
    const float* input = nullptr;
    Tensor own{};
    const Tokens* tokens = nullptr;
    Hooks hooks{};
    int64_t layer = 0;
    ActivationCache* captured = nullptr;
    int64_t source = 0;  // cache index, independent of segment and result order
    Tensor* result = nullptr;
    // Local rows in the requested order. Absent means all, empty means none.
    using Selection = std::optional<std::vector<int64_t>>;
    Selection pick{}, capture_rows{};
    std::map<std::string, Selection> named_rows{};
    const Selection& selection(const std::string& name) const {
        auto it = named_rows.find(name);
        return it == named_rows.end() ? capture_rows : it->second;
    }
    // Separate from source, which indexes the prefix KV. Jobs may share a
    // whole-prompt baseline while a residual batch supplies one per suffix.
    const ActivationCache* baseline = nullptr;
    int64_t baseline_start = 0;
};

void check_restart(const TransformerModel& m, int64_t layer, const Tensor& residual, const ActivationCache* state);

// Tensor dependencies that survive a block boundary independently of
// its residual. A joined job borrows skipped producers from its baseline.
struct DecoderInputs {
    Tensor side;  // (token rows, layers * side width)
    std::vector<std::pair<Tensor, Tensor>> shared;
    std::span<const Segment> inputs{};

    void prepare(const TransformerModel& m, const RowBatch& rows, const Tensor& x, std::span<const Segment> segments);
    void extend(const TransformerModel& m, const RowBatch& rows, int64_t source);
    void restore(const TransformerModel& m, const RowBatch& rows, int64_t source, int64_t active, int64_t total,
                 float* keys, float* values, bool heads_first) const;
    void gather(const TransformerModel& m, const RowBatch& rows, int64_t layer, int64_t count, float* into) const;
    void apply(const TransformerModel& m, const RowBatch& rows, int64_t layer, Tensor& x, const Hooks* hooks) const;
};

// Local selections in stack order. Starts delimit each segment's rows, including empty
// selections. The full-tensor fallback and asynchronous GPU delivery use the same stores.
struct CaptureRows {
    size_t entry = 0;
    struct Packed {
        std::vector<int64_t> indices, starts{0};
    };
    Packed common;
    std::map<std::string, Packed> named;
    std::span<Segment> segments;
    std::mutex mutex;

    void pack(const RowBatch& rows);
    const Packed& selection(const std::string& name) const {
        auto it = named.find(name);
        return it == named.end() ? common : it->second;
    }

    void store(size_t i, const std::string& name, Tensor part) {
        std::scoped_lock lock(mutex);
        (*segments[i].captured)[name] = std::move(part);
    }
};

// Public passes expose hook_final on all rows before selection. Internal last_logits and last_final can
// prune the last block after attention when its hooks allow it.
enum class Output { logits, last_logits, last_final, final_rows, none };

// The request owns the layout for the duration of the call, including asynchronous capture delivery.
// Preparation is also used by the gradient batches, which run their own mathematical program.
struct Forward {
    const TransformerModel& m;
    std::span<Segment> segments;
    Output output;
    RowBatch rows{};
    const Hooks* shared = nullptr;
    NameFilter capture{};
    bool patterns = false;
    // Independent of which outputs are requested. A planned job brings its own device.
    enum class Kind { sequence, prompts, planned };
    Kind kind = Kind::planned;

    // Persistent storage is borrowed. A CPU write stages K/V until the pass (including hooks)
    // succeeds. On the GPU the slots belong to the cache and only validity needs committing.
    std::span<KVCache> caches{};
    std::shared_ptr<GpuKV>* storage = nullptr;
    std::mutex* prepare = nullptr;  // shared prefix batches only, never held during execution
    std::span<const int64_t> room{};
    std::vector<Tensor> k{}, v{};

    void use(KVCache& cache, StateUpdate update);
    void use(KVBatch& batch, StateUpdate update);
    void prepare_state(Hooks& hooks);
    void prepare_device(std::span<const int64_t> need, bool fresh);
    // Bind the immutable baseline once for the GPU batches of an exact patch job.
    static std::shared_ptr<GpuKV> observed(const TransformerModel& m, std::span<const LayerKV> prefix, int64_t first);
    static std::shared_ptr<GpuKV> allocate(const TransformerModel& m, std::vector<int64_t> starts, bool half,
                                           int64_t first);
    void commit_state();

    void layout();
    Tensor input(const Hooks* hooks) const;
    Tensor run();

    // Run the block range on already stacked residuals and a prepared layout.
    static Tensor blocks(const TransformerModel& m, int64_t layer, Tensor x, const RowBatch& rows, const Hooks* hooks,
                         Output output, std::span<const Segment> segments = {});
};

Tensor single_pass(const TransformerModel& m, Segment s, const Hooks* hooks, bool last_only, KVCache* cache = nullptr,
                   NameFilter capture = {}, TensorTape* tape = nullptr, const ActivationCache* state = nullptr,
                   int64_t state_start = 0);

// Single-sequence placement with no logits. A negative position retains all rows.
ActivationCache capture_sequence(const TransformerModel& m, const Tokens& tokens,
                                 const std::vector<std::string>& points, int64_t pos = -1);

// Attribution steps consume only the final predictor. Generic callbacks still receive all logits.
// The compact GPU path reports block gradients, as in run_gradient_job.
Tensor gradient_pass(const TransformerModel& m, const Tokens& tokens,
                     const std::function<Tensor(const Tensor&)>& dlogits, ActivationCache& grads,
                     const NameFilter& filter, ActivationCache* acts, const Hooks* hooks, bool last_only);

}  // namespace tfi::detail
