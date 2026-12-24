// The GPU lowering of the model's batched passes: TransformerModel::run_rows (several sequences' rows stacked through
// the blocks, the residual stream kept on the GPU where placement.h says so; otherwise block by block, linear layers on
// the GPU only where they are large) and TransformerModel::gradients_rows (forward and backward passes on the GPU, for
// attribution patching and run_with_gradients). GpuBlocks records each block's work, and its backward pass, as
// Gpu::Seq operations (backend/backend.h), from the same bound program as the CPU's TransformerModel::block
// (transformer.cpp) and Backward::block (grad.cpp), which the tests hold it to.
#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <future>
#include <map>
#include <optional>
#include <stdexcept>

#include "backend/backend.h"
#include "core/buffers.h"
#include "model/transformer/binding.h"
#include "model/transformer/execution.h"
#include "model/transformer/gpu_tensor.h"
#include "model/transformer/kv.h"
#include "model/transformer/tensor_ops.h"
#include "model/transformer/ops.h"
#include "model/transformer/placement.h"
#include "model/transformer/planner.h"
#include "support/half.h"
#include "support/parallel.h"
#include "support/vmath.h"
#include "tfi/device.h"
#include "tfi/transformer.h"

namespace tfi {

using detail::alibi_slopes;
using detail::hook;
using detail::layer_prefix;
using namespace detail::names;

namespace {

using detail::GpuAct;

using detail::gpu_act;

// Gpu::Seq slots of a batched pass. Inference (run_rows) uses fixed slots: the residual stream
// alternates between kResid0 and kResid1 (each step reads one and writes the other), and a
// parallel-residual MLP's output between kPar0 and kPar1, so that a step never overwrites its own
// inputs (Gpu::Seq::run may run it twice). A pass run as one submission (run_rows: a whole sequence, or a KV
// cache's) rotates through kResid0 to kResid3, never writing a slot the run it is in read first. Gradient passes
// (gradients_rows) give each layer's activations and gradients slots of their own, from kLayerSlots on, for the
// backward pass.
enum Slot : int {
    kResid0,
    kResid1,
    kResid2,
    kResid3,
    kJoin,  // the input rows of segments that join a batched pass at a later layer (RowBatch::join)
    kAttnIn,
    kQ,
    kK,
    kV,
    kZ,
    kAttnOut,
    kAttnNormed,
    kMlpIn,
    kGate,
    kUp,
    kMlpOut,
    kMlpRaw,
    kPar0,
    kPar1,
    kTmp,
    kDZ,
    kDQ,
    kDK,
    kDV,
    kDIn,
    kDPost,
    kDPre,
    kDUp,
    kDMlpIn,
    kTmpB,
    kTmpC,
    kTmpD,
    kTop,  // backward
    // attention on the GPU: q, k, v of odd layers; q, k after qk_norm / RoPE; per-row
    // positions; RoPE frequencies; ALiBi slopes; earlier positions' keys and values
    kQ2,
    kK2,
    kV2,
    kQn,
    kKn,
    kQr,
    kKr,
    kMeta,
    kInvFreq,
    kSlopes,
    kPK,
    kPV,
    kBlocks,
    // attention's backward on the GPU: dz of odd layers, delta, dq and dk between steps
    kDZ2,
    kDelta,
    kDQ1,
    kDQ2,
    kDK1,
    kDK2,
    // a whole sequence's attention pattern (hook_pattern) and the lse it is made from
    kPattern,
    kLse,
    // run_rows' last layer on each segment's last row only: z, the residual stream and a parallel MLP's output
    kZLast,
    kXLast,
    kParLast,
    kVn,
    kSideGate,
    kSideOut,
    kSideNorm,
    kLayerSlots = 64
};
static_assert(kSideNorm < kLayerSlots);
constexpr int kSlotsPerLayer = 21;
// Hooked activations of inference passes (GpuBlocks::at), in turn: the layer slots, which only
// gradient passes use (and they have no hooks). More than two blocks' hook points, so a slot is
// never reused while it may still be read.
constexpr int kHand0 = kLayerSlots, kHandSlots = 32;
// Activations that only capture hooks want (GpuBlocks::defer), copied on the GPU and handed over
// after each run: next to the hooked ones.
constexpr int kCapture0 = kHand0 + kHandSlots, kCaptureSlots = 64;
// Two banks of asynchronous captures, then pass-wide and per-layer slots.
// Fused passes bind persistent K/V here alongside their private RoPE and ALiBi inputs.
constexpr int kKBase = kCapture0 + 2 * kCaptureSlots, kFinal = kKBase + 1, kFinalLast = kKBase + 2, kLogits = kKBase + 3;
int key_slot(int64_t layer) { return kLogits + 1 + 4 * static_cast<int>(layer); }
int value_slot(int64_t layer) { return key_slot(layer) + 1; }
int inv_freq_slot(int64_t layer) { return key_slot(layer) + 2; }
int slopes_slot(int64_t layer) { return key_slot(layer) + 3; }
// Only programs with extra inputs reserve any slots beyond the original
// four per layer. The shared pair outlives projection scratch and edits.
int side_slot(int64_t layers, int64_t layer) { return key_slot(layers) + 3 * static_cast<int>(layer); }
int shared_key_slot(int64_t layers, int64_t layer) { return side_slot(layers, layer) + 1; }
int shared_value_slot(int64_t layers, int64_t layer) { return side_slot(layers, layer) + 2; }

// Where one block's activations go.
struct LayerSlots {
    int x, out;            // the residual stream in and out
    int attn_raw;          // o_proj's output (before any sandwich norm)
    int mid;               // hook_resid_mid (may be `out`)
    int pre, up;           // the MLP's pre-activation (GLU: the gate's) and a GLU's up projection
    int mlp_raw, mlp_out;  // the MLP's output before and after a sandwich norm
};

// Inference: block `layer` reads slot `cur` and writes `next`, everything else in scratch slots.
LayerSlots inference_slots(const detail::BlockProgram& b, int64_t layer, int cur, int next) {
    const int par = kPar0 + static_cast<int>(layer & 1);  // must survive from before to after attention
    const bool sandwich = b.sandwich;
    return {cur, next, kAttnOut, next, kGate, kUp, b.parallel && !sandwich ? par : kMlpRaw, b.parallel ? par : kMlpOut};
}

// Gradient passes: every activation the backward pass needs has a slot of its own.
LayerSlots saved_slots(int64_t layer) {
    const int b = kLayerSlots + kSlotsPerLayer * static_cast<int>(layer);
    return {b, b + kSlotsPerLayer, b + 1, b + 2, b + 3, b + 4, b + 5, b + 6};
}
struct GradSlots {
    int resid_pre, mid, attn_out, mlp_out;  // gradients at these hook points (mid is scratch with parallel residual)
};
GradSlots grad_slots(int64_t layer) {
    const int b = kLayerSlots + kSlotsPerLayer * static_cast<int>(layer);
    return {b + 7, b + 8, b + 9, b + 10};
}
// Gradient passes with attention on the GPU: what attention's backward pass reads.
struct AttnLayerSlots {
    int q0, k0, v;       // the projections' outputs
    int qn, kn, qr, kr;  // q, k after qk_norm and after RoPE
    int z, lse;          // attention's output and each (row, head)'s log-sum-exp of its scores
};
AttnLayerSlots attn_slots(int64_t layer) {
    const int b = kLayerSlots + kSlotsPerLayer * static_cast<int>(layer) + 11;
    return {b, b + 1, b + 2, b + 3, b + 4, b + 5, b + 6, b + 7, b + 8};
}

// A gradient pass's slots: of their own per layer only for what the backward pass reads, or (gradients) what is
// handed over; the rest share scratch slots. (Each pass holds every layer's: 5.9 GB for a 0.9B model's 2048 rows.)
// - o_proj's and the MLP's outputs before the residual add: read back only with post-norm or sandwich norms.
// - q, k before RoPE: read back only by qk_norm's backward pass, and qk_norm's outputs only without RoPE.
// - The residual gradients of a layer nobody asked about: two sets, by layer parity (a layer's are read
//   while the next one down writes its own).
struct PassSlots {
    const TransformerModel& m;
    int raw, mlp_raw, q, k, qn, kn, grads;
    PassSlots(const TransformerModel& model, int& next_slot) : m(model) {
        raw = next_slot++;
        mlp_raw = next_slot++;
        q = next_slot++;
        k = next_slot++;
        qn = next_slot++;
        kn = next_slot++;
        grads = next_slot;
        next_slot += 8;
    }
    LayerSlots layer(int64_t l) const {
        LayerSlots ls = saved_slots(l);
        if (const auto& b = detail::block_program(m, l); !b.post && !b.sandwich) {
            ls.attn_raw = raw;
            ls.mlp_raw = mlp_raw;
        }
        return ls;
    }
    AttnLayerSlots attn(int64_t l) const {
        const auto& b = detail::block_program(m, l);
        AttnLayerSlots a = attn_slots(l);
        if (b.rotary) {
            if (!b.qk_norm) a.q0 = q, a.k0 = k;
            a.qn = qn;
            a.kn = kn;
        }
        return a;
    }
    GradSlots scratch_grads(int64_t l) const {
        const int b = grads + 4 * static_cast<int>(l & 1);
        return {b, b + 1, b + 2, b + 3};
    }
};

// Bind the block instructions to GPU slots for batched forward and backward passes.
struct GpuBlocks {
    const TransformerModel& m;
    detail::Gpu::Seq& s;
    int64_t R, d;
    int qs = kQ, ks = kK, vs = kV;               // where before_attention puts q, k and v
    int qn = kQn, kn = kKn, qr = kQr, kr = kKr;  // where qk() puts q, k after qk_norm and RoPE
    int zs = kZ, lse = -1;                       // where attention() puts z (and lse, if >= 0)
    int dzs = kDZ;                               // where backward_before puts dL/dz
    int64_t blocks = 0;                          // attention blocks in kBlocks (0: the per-row kernel)
    int64_t block_rows = 32;                     // ... of up to this many rows
    // Where attention reads earlier positions' keys and values, RoPE frequencies and ALiBi slopes
    // (a KV cache kept on the GPU gives each layer slots of its own: detail::GpuKV).
    int pk = kPK, pv = kPV, inv_freq = kInvFreq, slopes = kSlopes;
    int kbase = -1;                // a slot of each row's region start in pk / pv (several sequences' caches), or none
    bool half_prefix = false;      // pk / pv hold fp16 values (a KV cache kept in fp16)
    const Hooks* hooks = nullptr;  // the pass's hooks (GpuBlocks::at)
    const detail::RowBatch* batch = nullptr;  // active rows, prefixes and capture selections
    // Gradient passes: hooked and captured activations go past every layer's slots, and a hook's edit goes back
    // into the activation's own slot (at), where the backward pass reads it as the activation, as
    // run_with_gradients' cache holds it. (Their runs are float32, never repeated.)
    int hand0 = kHand0, capture0 = kCapture0;
    bool in_place = false;
    int next = side_slot(m.cfg().n_layers, m.cfg().n_layers);
    detail::TensorRecorder recorder{m, s, next, kMeta};
    std::function<void(const std::string&, const detail::DeviceValue&)> grad_tensor;
    // A variable-size frame only for blocks containing tensor instructions.
    // Activation slots hold post-hook values. Output-based derivatives keep
    // their unedited primals separately.
    struct Frame {
        std::vector<detail::DeviceValue> values;
        std::vector<int> raw, gradients;
        detail::RowBatch rows;
        int64_t run = 0;
    };
    std::map<int64_t, Frame> frames;
    std::map<int64_t, std::vector<int>> available;
    int temporary(int64_t n) {
        if (!in_place) {
            auto& free = available[n];
            if (!free.empty()) {
                const int slot = free.back();
                free.pop_back();
                return slot;
            }
        }
        return recorder.allocate(n);
    }
    // Gradient passes: called with each hook point's gradient where the backward pass leaves it (rows x width, a
    // View as at()'s), for the caller to copy before a later step overwrites it.
    std::function<void(const std::string& name, int slot, int64_t width, int view, int64_t D)> grad_at = nullptr;
    bool fp16 = false;             // ... and how its runs multiply
    int par_out = -1;              // a parallel-residual MLP's output (set by mlp())
    // The most rows R grows to (segments joining later, RowBatch::join): a hooked activation's slot holds that many,
    // so that it can take the joining rows if it is the residual stream.
    int64_t R_most = 0;
    int next_hand = 0;
    // Inference passes: a run's captures are handed over on another thread while the pass goes on (their slots
    // alternate between two banks), and finish() waits for the last (also before a hook runs on the pass's
    // thread, so it sees every earlier capture stored). Off: handed over by run() itself.
    bool async_captures = false;
    int bank = 0;                  // the bank new captures go to
    std::future<void> handing;     // the previous run's handover
    GpuBlocks(const TransformerModel& m_, detail::Gpu::Seq& s_, int64_t R_, int64_t d_) : m(m_), s(s_), R(R_), d(d_) {}
    GpuBlocks(const GpuBlocks&) = delete;
    GpuBlocks& operator=(const GpuBlocks&) = delete;
    ~GpuBlocks() {
        if (handing.valid()) handing.wait();  // (an error already being raised: this one is dropped)
    }
    // Waits for the captures handed over on another thread; a hook's exception comes out here.
    void finish() {
        if (handing.valid()) handing.get();
    }

    // A hook point on the activation in `slot` (rows x width). If a hook wants it, everything
    // recorded so far runs, the hook gets the activation as TransformerModel::block passes it ((rows, width);
    // Heads: (width / D, rows, D), as q, k, v; RowsHeads: (rows, width / D, D), as z), and what the
    // hook leaves goes to a slot of its own, returned, that the rest of the pass reads instead (so no
    // later run overwrites a value it read, which Gpu::Seq::run's repeat of a run would need).
    // Otherwise returns `slot`. With in_place (gradient passes), what the hook leaves goes back into `slot`
    // instead, unless `keep`: the slot holds another activation too, or a value the backward pass reads as
    // it was before the hook.
    // When every hook that wants it only captures (Hooks::add_capture), the pass does not stop: the
    // activation is copied on the GPU and handed over after the run (defer).
    enum class View { Rows, Heads, RowsHeads, Whole };
    void report(const std::string& name, int slot, int64_t width, View view = View::Rows, int64_t D = 0) {
        if (grad_at) grad_at(name, slot, width, static_cast<int>(view), D);
    }
    // `rows` rows of `width` at `src`, as `view` shows them.
    static Tensor view_of(const float* src, int64_t rows, int64_t width, View view, int64_t D) {
        const int64_t n = rows * width;
        return view == View::Heads ? detail::split_heads(src, rows, width / D, D)
                                   : Tensor(view == View::Rows ? Shape{rows, width} : Shape{rows, width / D, D},
                                            std::vector<float>(src, src + n));
    }
    int at(const std::string& name, int slot, int64_t width, View view = View::Rows, int64_t D = 0, bool keep = false) {
        if (!hooks || !hooks->matches(name)) return slot;
        const int64_t n = R * width;
        // Only captures and interventions: all on the GPU, in order, without stopping the pass.
        if (const std::optional<std::vector<Hooks::DeviceStep>> steps = hooks->device_steps(name)) {
            int cur = slot;
            for (size_t k = 0; k < steps->size();) {
                const Hooks::DeviceStep& st = (*steps)[k];
                if (!st.edit) {  // captures one after another: one copy for them all
                    size_t next = k;
                    while (next < steps->size() && !(*steps)[next].edit) ++next;
                    // A store or another observer sharing this capture must see all rows.
                    if (next != k + 1 || !capture_rows(name, st.entry, cur, width, view, D)) {
                        const int dst = capture_slot(n);
                        s.copy(cur, dst, n);
                        defer(name, dst, Shape{}, view, width, D, st.entry, (*steps)[next - 1].entry + 1);
                    }
                    k = next;
                    continue;
                }
                // An edit goes to a copy of the activation (a run may be repeated, and `slot` may be read again),
                // except in a gradient pass's own slot, as a hook's edit does.
                if (cur == slot && !(in_place && !keep)) {
                    cur = hand0 + next_hand++ % kHandSlots;
                    s.reserve(cur, std::max(R, R_most) * width);
                    s.copy(slot, cur, n);
                }
                const Intervention& e = *st.edit;
                const detail::ResolvedEdit r = detail::resolve_edit(e, name, R, width);
                std::vector<uint32_t> listed(r.rows.begin(), r.rows.end());
                if (e.op == Intervention::Op::project) {
                    using V = detail::ResolvedEdit;
                    const int per = r.values == V::none ? 0 : r.values == V::span ? 1 : 2;
                    s.project(cur, R, width, e.offset, r.length, std::move(listed), e.basis, e.values, per,
                              e.complement);
                }
                else
                    s.edit(cur, R, width, static_cast<int>(e.op), e.offset, r.length, std::move(listed), e.values,
                           static_cast<int>(r.values));
                ++k;
            }
            return cur;
        }
        run();
        finish();  // earlier captures reach their stores before a hook function runs (and not beside it)
        const float* src = s.data(slot);
        Tensor t = view_of(src, R, width, view, D);
        const auto expected = t.shape;
        hook(hooks, name, t);
        if (t.shape != expected) throw std::runtime_error(name + ": hook changed shape");
        const Tensor back = view == View::Heads ? detail::merge_heads(t) : std::move(t);
        if (in_place && !keep) {
            std::copy_n(back.ptr(), n, s.data(slot));
            return slot;
        }
        const int dst = hand0 + next_hand++ % kHandSlots;
        std::copy_n(back.ptr(), n, s.reserve(dst, std::max(R, R_most) * width));
        return dst;
    }
    // Captures waiting for the end of the run: the slot the GPU copied the activation into, and how
    // to hand it over (View::Whole: as `shape`, e.g. a pattern).
    struct Capture {
        std::string name;
        int slot;
        Shape shape;
        View view;
        int64_t width, D;
        int64_t rows;                            // R when it was captured
        size_t first = 0, last = SIZE_MAX;       // the hooks' entries it is for (Hooks::run_owned)
        std::function<void(const float*)> deliver = nullptr;  // instead: what hands the slot's values over
        int64_t values() const { return view == View::Whole ? shape_numel(shape) : rows * width; }
        // What it is handed over as (view_of's shapes), and its values copied out of the slot in that layout.
        Shape view_shape() const {
            switch (view) {
            case View::Whole: return shape;
            case View::Rows: return {rows, width};
            case View::RowsHeads: return {rows, width / D, D};
            case View::Heads: return {width / D, rows, D};
            }
            return {};
        }
        void copy(const float* src, float* out) const {
            if (view != View::Heads) {
                std::copy_n(src, values(), out);
                return;
            }
            const int64_t H = width / D;
            for (int64_t t = 0; t < rows; ++t)
                for (int64_t h = 0; h < H; ++h) std::copy_n(src + (t * H + h) * D, D, out + (h * rows + t) * D);
        }
    };
    std::vector<Capture> captures = {};
    int64_t runs = 0;  // run() calls so far
    // A free capture slot of n floats (running what is recorded first if they are all taken).
    int capture_slot(int64_t n) {
        if (captures.size() == static_cast<size_t>(kCaptureSlots)) run();
        const int dst = capture0 + bank * kCaptureSlots + static_cast<int>(captures.size());
        s.reserve(dst, n);
        return dst;
    }
    void defer(const std::string& name, int slot, Shape shape, View view, int64_t width, int64_t D, size_t first = 0,
               size_t last = SIZE_MAX) {
        captures.push_back({name, slot, std::move(shape), view, width, D, R, first, last});
    }
    // Device slots are row-major even for Q/K/V. Pack only the joined segments, then
    // transpose each segment's selected rows on delivery, preserving duplicates and order.
    bool capture_rows(const std::string& name, size_t entry, int src, int64_t width, View view, int64_t D) {
        if (!batch || !batch->capture) return false;
        auto& capture = *batch->capture;
        const auto& plan = capture.selection(name);
        if (entry != capture.entry || plan.starts.size() == 1) return false;
        const size_t active = batch->segments_at(name == "hook_final" ? m.cfg().n_layers : detail::hook_layer(name));
        const int64_t count = plan.starts[active];
        if (count >= R) return false;
        const int dst = capture_slot(std::max<int64_t>(1, count * width));
        s.gather(src, dst, R, width, std::span(plan.indices).first(count));
        Capture c{name, dst, {}, view, width, D, count};
        c.deliver = [&capture, &plan, active, name, width, view, D](const float* data) {
            for (size_t i = 0; i < active; ++i) {
                const int64_t off = plan.starts[i], n = plan.starts[i + 1] - off;
                capture.store(i, name, view_of(data + off * width, n, width, view, D));
            }
        };
        captures.push_back(std::move(c));
        return true;
    }
    // Runs what is recorded, then hands the captured activations to their hooks.
    // The copies are made side by side; the hooks then run in turn, a store taking its copy as it is.
    void run() {
        ++runs;
        // An instruction spanning submissions may need all of the previous
        // run's inputs untouched for retry. Only recycle within one run.
        available.clear();
        s.run(fp16);
        if (captures.empty()) return;
        std::vector<Capture> done;
        done.swap(captures);
        std::vector<const float*> from(done.size());  // looked up here: the pass's thread owns the slots
        for (size_t i = 0; i < done.size(); ++i) from[i] = s.data(done[i].slot);
        auto hand_over = [hooks = hooks, done = std::move(done), from = std::move(from)] {
            // The memory: a store's entry refilled in place (a cache passed again), else memory given back
            // (tfi::recycle), its pages mapped already, else new memory. Neither of the first two is faulted in or
            // freed.
            std::vector<Tensor*> into(done.size());
            for (size_t i = 0; i < done.size(); ++i)
                if (!done[i].deliver)
                    into[i] = hooks->store_entry(done[i].name, static_cast<size_t>(done[i].values()), done[i].first,
                                             done[i].last);
            std::vector<Tensor> got(done.size());
            detail::side_by_side(std::ssize(done), [&](int64_t i) {
                const Capture& c = done[static_cast<size_t>(i)];
                const float* src = from[static_cast<size_t>(i)];
                if (c.deliver) return;
                if (Tensor* dst = into[static_cast<size_t>(i)]) {
                    dst->shape = c.view_shape();
                    c.copy(src, dst->ptr());
                    return;
                }
                const auto n = static_cast<size_t>(c.values());
                std::vector<float> buf = detail::take_buffer(n);
                if (buf.empty() && c.view != View::Heads) {
                    buf.assign(src, src + n);  // one pass over new memory
                } else {
                    buf.resize(n);
                    c.copy(src, buf.data());
                }
                got[static_cast<size_t>(i)] = Tensor(c.view_shape(), std::move(buf));
            });
            for (size_t i = 0; i < done.size(); ++i)
                if (done[i].deliver) done[i].deliver(from[i]);
                else if (!into[i]) hooks->run_owned(done[i].name, std::move(got[i]), done[i].first, done[i].last);
        };
        if (!async_captures) return hand_over();
        finish();  // the previous run's, from the other bank: new captures go there now
        handing = std::async(std::launch::async, std::move(hand_over));
        bank ^= 1;
    }

    // Attention's slots of a gradient pass's layer.
    void use(const AttnLayerSlots& a) {
        qs = a.q0;
        ks = a.k0;
        vs = a.v;
        qn = a.qn;
        kn = a.kn;
        qr = a.qr;
        kr = a.kr;
        zs = a.z;
        lse = a.lse;
    }
    int64_t n_positions = 0;  // longest sequence active at this layer
    // Row metadata and tiles are in segment order. Each layer sees an immutable
    // prefix of both tables, even when later layers are in the same submission.
    struct Limit {
        int64_t positions, blocks;
    };
    std::vector<Limit> limits;
    void select_segments(size_t count) {
        if (limits.empty()) return;
        const Limit& active = limits.at(count - 1);
        n_positions = active.positions;
        blocks = active.blocks;
    }
    // For attention on the GPU: each row's position, segment start, segment's first row and
    // segment's rows (kMeta), and blocks of rows for the tiled kernel (kBlocks, unless `tiled` is false).
    void write_rows(const detail::RowBatch& batch, bool tiled) {
        const int64_t S = std::ssize(batch.start);
        uint32_t* meta = reinterpret_cast<uint32_t*>(s.reserve(kMeta, 4 * R));
        std::vector<uint32_t> blk;
        n_positions = 0;
        limits.clear();
        for (int64_t sg = 0; sg < S; ++sg) {
            const auto off = static_cast<uint32_t>(batch.offset[sg]), start = static_cast<uint32_t>(batch.start[sg]);
            const auto len = static_cast<uint32_t>(batch.len[sg]);
            n_positions = std::max<int64_t>(n_positions, int64_t(start) + len);
            if (!batch.join.empty()) limits.push_back({n_positions, 0});
            for (uint32_t r = 0; r < len; ++r) {
                uint32_t* row = meta + 4 * (off + r);
                row[0] = start + r;
                row[1] = start;
                row[2] = off;
                row[3] = len;
            }
        }
        int64_t longest = 0;
        for (int64_t n : batch.len) longest = std::max(longest, n);
        block_rows = detail::Gpu::Seq::attn_block_rows(longest);
        const auto br = static_cast<uint32_t>(block_rows);
        for (int64_t sg = 0; sg < S; ++sg) {
            const auto off = static_cast<uint32_t>(batch.offset[sg]), start = static_cast<uint32_t>(batch.start[sg]);
            const auto len = static_cast<uint32_t>(batch.len[sg]);
            for (uint32_t r = 0; r < len; r += br) blk.insert(blk.end(), {off + r, std::min(br, len - r), start, off});
            if (tiled && !limits.empty()) limits[sg].blocks = static_cast<int64_t>(blk.size() / 4);
        }
        blocks = tiled ? static_cast<int64_t>(blk.size() / 4) : 0;
        if (blocks) std::ranges::copy(blk, reinterpret_cast<uint32_t*>(s.reserve(kBlocks, blk.size())));
    }
    // What block `layer`'s attention (and its backward pass) reads besides q, k, v and kMeta: RoPE
    // frequencies (into inv_freq, or `freq_slot`) and ALiBi slopes (into slopes, or `slopes_slot`). Written between
    // runs.
    void write_layer_inputs(int64_t layer) { write_layer_inputs(layer, inv_freq, slopes); }
    void write_layer_inputs(int64_t layer, int freq_slot, int slopes_slot) {
        const auto& code = detail::block_program(m, layer);
        const auto& c = code.config;
        if (code.rotary) {  // as apply_rope_
            const detail::RopeTable t = detail::rope_table(c);
            detail::check_rope_length(c, t, n_positions);
            auto* frequencies = s.reserve(freq_slot, t.rot / 2);
            std::ranges::copy(t.inv_freq, frequencies);
            if (code.pairs) std::fill(frequencies + code.pairs, frequencies + t.rot / 2, 0.f);
        }
        if (c.alibi()) {
            const std::vector<float> sl = alibi_slopes(code.heads);
            std::ranges::copy(sl, s.reserve(slopes_slot, code.heads));
        }
    }

    // Layer l's hook_pattern with attention on the GPU, from q, k and the lse attention wrote (all R rows: a whole
    // sequence). Only captured: the pattern is made on the GPU and handed over after the run. Otherwise it is made
    // in slot P and handed to the hook, and z = P v is made from what the hook leaves there.
    void pattern_hook(int64_t l, int q, int k, int lse_slot, int v, int z, int P) {
        const std::string name = layer_prefix(l) + "attn.hook_pattern";
        const detail::Gpu::Seq::AttnShape shape = attn_shape(l, 0);
        const int64_t H = detail::block_program(m, l).heads, n = H * R * R;
        const int sl = shape.has_slopes ? slopes : lse_slot;
        if (!hooks->changes(name)) {
            const int dst = capture_slot(n);
            s.attention_pattern(q, k, lse_slot, sl, dst, shape);
            defer(name, dst, Shape{H, R, R}, View::Whole, 0, 0);
            return;
        }
        s.reserve(P, n);
        s.attention_pattern(q, k, lse_slot, sl, P, shape);
        run();
        finish();  // earlier captures first, as at()
        Tensor t({H, R, R}, std::vector<float>(s.data(P), s.data(P) + n));
        hook(hooks, name, t);
        if (t.shape != Shape{H, R, R}) throw std::runtime_error(name + ": hook changed shape");
        std::copy_n(t.ptr(), n, s.data(P));
        s.attention_apply(P, v, z, shape);
    }


    // norm(prefix, c, x) of slot `src` into `dst`; with norm "none", returns `src` unchanged.
    int norm(const std::string& name, const ModelConfig& c, int src, int dst) {
        if (!c.has_norm()) return src;
        const Tensor& w = m.weight(name + ".weight").f32();
        if (w.numel() != d) throw std::runtime_error(name + ".weight does not match the normalized size");
        const bool layernorm = c.layernorm();
        const Weight* b = layernorm ? m.weight_or_null(name + ".bias") : nullptr;
        s.reserve(dst, R * d);
        s.norm(src, dst, R, w, b ? &b->f32() : nullptr, layernorm, static_cast<float>(c.norm_eps));
        return dst;
    }
    void linear(const detail::BlockProgram& b, int param, int x, int y) {
        const Weight& W = m.weight(b.parameters[2 * param]);
        s.reserve(y, R * W.shape[0]);
        s.linear(x, y, R, W, m.weight_or_null(b.parameters[2 * param + 1]));
    }

    int mlp(const detail::BlockProgram& b, int in, const LayerSlots& ls) {
        const auto act = gpu_act(b.activation);
        const int64_t width = b.hidden, n = R * width;
        linear(b, b.gated ? kParamGate : kParamUp, in, ls.pre);
        const int pre = at(b.hooks[kHookPre], ls.pre, width);
        s.reserve(kGate, n);
        if (pre != kGate) s.copy(pre, kGate, n);  // keep the pre-activation for backward
        if (b.gated) {
            linear(b, kParamUp, in, ls.up);
            s.glu(kGate, at(b.hooks[kHookUp], ls.up, width), n, act);
        } else s.activate(kGate, n, act);
        linear(b, kParamDown, at(b.hooks[kHookPost], kGate, width), ls.mlp_raw);
        return ls.mlp_raw;
    }

    // The layer slice remains immutable across FP16 retries. Project,
    // gate, normalize and scale in the same submission as the residual.
    struct Side {
        int gate, input, raw;
    };
    std::map<int64_t, Side> sides;
    int dside = -1;
    void side_branch(const detail::BlockProgram& b, int x, int out) {
        const auto width = detail::Executable::get(m).side;
        const auto prefix = layer_prefix(b.layer);
        const int input = in_place ? recorder.allocate(R * width) : side_slot(m.cfg().n_layers, b.layer);
        batch->decoder->gather(m, *batch, b.layer, R, s.reserve(input, R * width));
        const int side = at(b.side_input, input, width);
        const int gate = in_place ? recorder.allocate(R * width) : static_cast<int>(kSideGate);
        const int raw = in_place ? recorder.allocate(R * d) : static_cast<int>(kSideOut);
        s.reserve(kSideGate, R * width);
        s.linear(x, gate, R, m.weight(prefix + "per_layer_input_gate.weight"), nullptr);
        if (in_place) {
            sides[b.layer] = {gate, side, raw};
            s.copy(gate, kSideGate, R * width);
        }
        s.glu(kSideGate, side, R * width, GpuAct::GeluTanh);
        s.reserve(raw, R * d);
        s.linear(kSideGate, raw, R, m.weight(prefix + "per_layer_projection.weight"), nullptr);
        const int h = norm(prefix + "post_per_layer_input_norm", b.config, raw, kSideNorm);
        s.reserve(out, R * d);
        s.add(x, at(b.side_out, h, d), out, R * d);
        if (b.output_scale != 1.f) s.edit(out, R, d, 1, 0, d, {}, {b.output_scale}, 0);
    }

    int scaled(int x, int64_t n, float factor) {
        const int dst = recorder.allocate(n);
        s.tensor({"scale", {n}, {}, {n}, {}, 0, 0, factor}, x, -1, dst);
        return dst;
    }

    int side_backward(const detail::BlockVjp& block, int g) {
        const auto& b = detail::block_program(m, block.layer);
        const auto prefix = layer_prefix(block.layer);
        const auto& a = sides.at(block.layer);
        const auto width = detail::Executable::get(m).side;
        const auto n = R * width;
        const int dy = scaled(g, R * d, b.output_scale);
        report(b.side_out, dy, d);
        const int raw = norm_bwd(prefix + "post_per_layer_input_norm", b.config, a.raw, dy, kSideNorm);
        linear_t(raw, kSideGate, prefix + "per_layer_projection");
        s.reserve(kDPre, n);
        s.reserve(kDUp, n);
        s.glu_backward(kSideGate, a.gate, a.input, kDPre, kDUp, n, GpuAct::GeluTanh);
        report(b.side_input, kDUp, width);
        if (dside >= 0)
            s.tensor({"insert", {R, width}, {}, {R, m.cfg().n_layers * width}, {}, 1, block.side_offset}, kDUp, -1,
                     dside);
        linear_t(kDPre, kSideOut, prefix + "per_layer_input_gate");
        s.add(dy, kSideOut, dy, R * d);
        return dy;
    }

    // The token table has no floating input. Only the projection connects
    // the concatenated side slices back to the embedding.
    int embedding_backward(int g, const Tensor& embedding) {
        if (dside < 0) return g;
        const auto width = detail::Executable::get(m).side;
        const auto count = R * m.cfg().n_layers, n = count * width;
        const auto& w = m.weight("per_layer_model_projection.weight");
        const auto scale = static_cast<float>(1 / std::sqrt(double(d)));
        const int x = recorder.allocate(R * d), projected = recorder.allocate(n), dx = recorder.allocate(n);
        std::copy_n(embedding.ptr(), R * d, s.data(x));
        s.linear(x, projected, R, w, nullptr);
        s.norm_backward(scaled(projected, n, scale), scaled(dside, n, std::sqrt(.5f)), dx, count,
                        m.weight("per_layer_projection_norm.weight").f32(), m.cfg().layernorm(), m.cfg().norm_eps);
        const int dst = recorder.allocate(R * d);
        s.linear_t(scaled(dx, n, scale), dst, R, w);
        s.add(g, dst, dst, R * d);
        return dst;
    }

    // One tensor step. Fallback materializes just this operation's operands
    // for ranks outside the device ABI or a host-only prefix.
    void instruction(Frame& frame, const detail::BlockProgram& b, int id, const detail::Adjoint* rule = nullptr) {
        const auto& v = b.tensors[id];
        const auto& op = v.tensor.op;
        const auto& inputs = rule ? rule->reads : v.inputs;
        auto& out = frame.values[id];
        const auto& rows = frame.rows;
        const bool history = op == "history_k" || op == "history_v";
        const bool host_history = history && rows.keys() != R && !rows.state.device;
        const bool supported = !host_history && out.supported() &&
                               std::ranges::all_of(inputs, [&](int64_t i) { return frame.values[i].supported(); });
        const int dy = rule ? frame.gradients[id] : -1;
        auto contribute = [&](size_t i, int slot) {
            const auto target = rule->targets[i];
            auto& dx = frame.gradients[target];
            if (dx < 0) dx = slot;
            else {
                // A rank fallback may have supplied dx before this run.
                // Keep it intact for a half-precision pullback's retry.
                const auto n = frame.values[target].size();
                const int sum = fp16 ? recorder.allocate(n) : dx;
                s.add(dx, slot, sum, n);
                dx = sum;
            }
        };
        if (!supported) {
            run();
            finish();
            std::vector<Tensor> tensors;
            for (auto i : inputs) tensors.push_back(frame.values[i].read(s));
            std::vector<const Tensor*> args;
            for (const auto& t : tensors) args.push_back(&t);
            if (rule) {
                const auto seed = detail::DeviceValue{out.shape, dy}.read(s);
                auto dx = detail::differentiate(v.tensor, args, seed, m, v.weights);
                for (size_t i = 0; i < dx.size(); ++i) {
                    const int slot = recorder.allocate(dx[i].numel());
                    std::copy_n(dx[i].ptr(), dx[i].numel(), s.data(slot));
                    contribute(i, slot);
                }
            } else {
                const Tensor t = history ? detail::history(*args[0], rows, b.layer, op == "history_v")
                                         : detail::evaluate(v.tensor, args, out.shape, m, v.weights, &rows);
                out.slot = recorder.allocate(out.size());
                std::copy_n(t.ptr(), t.numel(), s.data(out.slot));
            }
            return;
        }
        if (rule) {
            for (int i = 0; i < std::ssize(rule->targets); ++i) {
                const int dst = recorder.allocate(frame.values[rule->targets[i]].size());
                recorder.record(v, frame.values, inputs, {out.shape, frame.raw[id]}, rows, dst, dy, i);
                contribute(i, dst);
            }
        } else if (history) {
            out.slot = temporary(out.size());
            auto x = frame.values[inputs[0]];
            if (rows.fused && rows.round_kv) {
                x.slot = recorder.allocate(x.size());
                s.copy(frame.values[inputs[0]].slot, x.slot, x.size());
                s.round_half(x.slot, x.size());
            }
            recorder.history(rows, op == "history_v" ? value_slot(b.layer) : key_slot(b.layer), x, out);
        } else {
            out.slot = op == "parameter" ? recorder.allocate(out.size()) : temporary(out.size());
            recorder.record(v, frame.values, inputs, out, rows, out.slot);
        }
    }

    void observe(Frame& frame, const detail::BlockProgram& b, int id) {
        auto& out = frame.values[id];
        frame.raw[id] = out.slot;
        const auto& name = b.tensors[id].port;
        if (name.empty() || !hooks) return;
        const bool pattern = name == b.hooks[kHookPattern];
        if (!hooks->matches(name) && (!pattern || hooks->pattern_rows(name).empty())) return;
        if (!pattern && !hooks->changes(name)) {
            const int copy = capture_slot(out.size());
            s.copy(out.slot, copy, out.size());
            defer(name, copy, out.shape, View::Whole, 0, 0);
        } else if (!pattern && out.shape.size() == 2 && hooks->device_steps(name)) {
            // Give an edited value its own lifetime even when the raw value
            // is needed by an output-based VJP.
            out.slot = recorder.allocate(out.size());
            s.copy(frame.raw[id], out.slot, out.size());
            const bool save = in_place;
            in_place = true;
            at(name, out.slot, out.shape[1]);
            in_place = save;
        } else {
            run();
            finish();
            auto t = out.read(s);
            if (pattern) detail::pattern(t, name, frame.rows, hooks);
            else hook(hooks, name, t);
            if (t.shape != out.shape) throw std::runtime_error(name + ": hook changed shape");
            out.slot = recorder.allocate(out.size());
            std::copy_n(t.ptr(), t.numel(), s.data(out.slot));
        }
    }

    void tensor_steps(const detail::BlockProgram& b, Frame& frame, size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            const int id = b.steps[i].dst;
            const auto& v = b.tensors[id];
            auto& out = frame.values[id];
            out.shape = v.shape;
            for (auto& extent : out.shape) {
                if (extent == -1) extent = R;
                if (extent == -2) extent = frame.rows.keys();
            }
            if (v.tensor.op == "attention") {
                for (int j = 0; j < 3; ++j) {
                    const auto& x = frame.values[v.inputs[j]];
                    recorder.swap_axes(x.slot, j == 0 ? qs : j == 1 ? ks : vs, x.shape[0], R, x.shape[2]);
                }
            } else {
                instruction(frame, b, id);
                observe(frame, b, id);
            }
            if (!in_place && frame.run == runs) {
                for (auto src : v.inputs) {
                    auto& x = frame.values[src];
                    // Only recycle results written by this submission. The
                    // residual, attention scratch and CPU-seeded parameters
                    // are borrowed. Callbacks and host fallback change runs.
                    const auto& origin = b.tensors[src];
                    if (src && x.slot >= 0 && origin.last_use == id && origin.tensor.op != "attention" &&
                        origin.tensor.op != "parameter") {
                        available[x.size()].push_back(x.slot);
                        x.slot = -1;  // a repeated operand is released only once
                    }
                }
            }
        }
    }

    void tensor_backward(const detail::BlockVjp& block, const GradSlots& gs, int seed = -1) {
        const auto& b = detail::block_program(m, block.layer);
        auto& frame = frames.at(block.layer);
        auto& gradients = frame.gradients;
        size_t begin = 0;
        if (seed >= 0) {
            gradients.assign(frame.values.size() + 1, -1);
            gradients[block.steps.front().src] = seed;
        } else {
            const auto& rule = block.tensors[block.steps[block.attention].input];
            for (int i = 0; i < 3; ++i) {
                const auto id = rule.targets[i];
                const auto& x = frame.values[id];
                const int dst = recorder.allocate(x.size());
                recorder.swap_axes(i == 0 ? kDQ : i == 1 ? kDK : kDV, dst, R, x.shape[0], x.shape[2]);
                gradients[id] = dst;  // contracted Q, K and V have one use
            }
            begin = block.attention + 1;
        }
        for (size_t i = begin; i < block.steps.size(); ++i) {
            const auto& step = block.steps[i];
            const int id = step.src;
            if (step.op == detail::Pullback::identity) {
                gradients[step.dst] = gradients[id];
                continue;
            }
            const auto& v = b.tensors[id];
            const int dy = gradients[id];
            if (!v.port.empty() && grad_tensor) grad_tensor(v.port, {frame.values[id].shape, dy});
            const auto& rule = block.tensors[step.input];
            if (rule.op == "attention_vjp") {
                s.reserve(dzs, frame.values[id].size());
                s.copy(dy, dzs, frame.values[id].size());
                report(b.hooks[kHookZ], dzs, b.heads * b.width, View::RowsHeads, b.width);
                return;
            }
            instruction(frame, b, id, &rule);
        }
        s.reserve(gs.resid_pre, R * d);
        s.copy(gradients[block.residual], gs.resid_pre, R * d);
    }

    // Bind a range of the same instructions used by the CPU to recorder slots.
    // A logical register can change physical location after a hook, a norm or
    // a pinned backward value. Only the residual crosses the attention split.
    int record(const detail::BlockProgram& b, const LayerSlots& ls, size_t begin, size_t end, int z = -1) {
        using detail::Step;
        std::array<int, detail::BlockProgram::slots> slots{ls.x};
        for (size_t i = begin; i < end; ++i) {
            if (b.parallel && i == b.mlp_begin && z >= 0) {
                i = b.mlp_end - 1;
                slots[b.steps[i].dst] = par_out;
                continue;
            }
            const auto& op = b.steps[i];
            const int src = slots[op.src];
            int dst = src;
            switch (op.op) {
                case Step::alias:
                case Step::copy:
                    // Keep a saved mid or output distinct, even for an identity.
                    if (op.point == kHookResidPost) dst = ls.out;
                    else if (op.point == kHookResidMid) dst = ls.mid;
                    if (dst != src) {
                        s.reserve(dst, R * d);
                        s.copy(src, dst, R * d);
                    }
                    break;
                case Step::normalize: {
                    switch (op.parameter) {
                        case kParamLn1: dst = op.point == kHookAttnIn ? kAttnIn : ls.mid; break;
                        case kParamLn2: dst = op.point == kHookMlpIn ? kMlpIn : ls.out; break;
                        case kParamLn1Post: dst = kAttnNormed; break;
                        case kParamLn2Post: dst = ls.mlp_out; break;
                    }
                    const auto& w = m.weight(b.parameters[2 * op.parameter]).f32();
                    const auto* bias = m.weight_or_null(b.parameters[2 * op.parameter + 1]);
                    s.reserve(dst, R * d);
                    s.norm(src, dst, R, w, bias ? &bias->f32() : nullptr, b.config.layernorm(),
                           static_cast<float>(b.config.norm_eps));
                    break;
                }
                case Step::attention:
                    linear(b, kParamO, z, ls.attn_raw);
                    dst = ls.attn_raw;
                    break;
                case Step::mlp: dst = mlp(b, src, ls); break;
                case Step::tensor: throw std::logic_error("unexpected tensor in contracted region");
                case Step::add: {
                    const bool raw = op.point == kHookPoints;
                    const int point = raw ? b.steps[i + 1].point : op.point;
                    dst = raw && b.config.has_norm() ? kTmp : point == kHookResidMid && !b.parallel ? ls.mid : ls.out;
                    s.reserve(dst, R * d);
                    s.add(src, slots[op.rhs], dst, R * d);
                    break;
                }
                case Step::side:
                    dst = ls.out;
                    side_branch(b, src, dst);
                    break;
            }
            if (op.point != kHookPoints) {
                const bool keep = (op.point == kHookAttnIn || op.point == kHookMlpIn) && src == dst;
                dst = at(b.hooks[op.point], dst, d, View::Rows, 0, keep);
            }
            slots[op.dst] = dst;
        }
        return slots[b.steps[end - 1].dst];
    }

    // A parallel MLP can run beside the projections, before the attention
    // kernel (possibly on the CPU). It reads only the entry residual.
    void before_attention(int64_t layer, LayerSlots&& ls) { before_attention(layer, ls); }
    void before_attention(int64_t layer, LayerSlots& ls) {
        const auto& b = detail::block_program(m, layer);
        ls.x = at(b.hooks[kHookResidPre], ls.x, d);
        if (!b.tensors.empty()) {
            auto& frame = frames[layer];
            frame.run = runs;
            frame.rows = batch->joined(layer);
            frame.values.resize(b.tensors.size());
            frame.raw.resize(b.tensors.size());
            frame.values[0] = {{R, d}, ls.x};
            tensor_steps(b, frame, 0, b.has_attention() ? b.attention + 1 : b.steps.size() - 1);
            return;
        }
        const int in = record(b, ls, 0, b.attention);
        linear(b, kParamQ, in, qs);
        if (b.source == layer) {
            linear(b, kParamK, in, ks);
            linear(b, kParamV, in, vs);
        }
        if (b.parallel) par_out = record(b, ls, b.mlp_begin, b.mlp_end);
    }
    int after_attention(int64_t layer, const LayerSlots& ls, int z = -1) {
        const auto& b = detail::block_program(m, layer);
        if (b.tensors.empty()) return record(b, ls, b.attention, b.steps.size(), z < 0 ? zs : z);
        auto& frame = frames.at(layer);
        if (b.has_attention()) {
            auto& context = frame.values[b.steps[b.attention].dst];
            context.slot = z < 0 ? zs : z;
            if (in_place && context.slot != zs) {
                // Edited Z may come from a rotating handover slot. Its
                // consumers can still need the edited value during reverse.
                context.slot = recorder.allocate(context.size());
                s.copy(z, context.slot, context.size());
            }
            tensor_steps(b, frame, b.attention + 1, b.steps.size() - 1);
        }
        const auto& out = frame.values[b.result];
        s.reserve(ls.out, R * d);
        s.copy(out.slot, ls.out, R * d);
        if (!in_place) frames.erase(layer);
        return at(b.hooks[kHookResidPost], ls.out, d);
    }
    // Block `layer`'s qk_norm and RoPE of q and k (in slots q, k) on the GPU; returns the slots that
    // hold the results. RoPE needs kMeta and kInvFreq written.
    std::pair<int, int> qk(int64_t layer, int q, int k) {
        const auto& code = detail::block_program(m, layer);
        const auto& c = code.config;
        const std::string p = layer_prefix(layer) + "attn.";
        const int64_t H = code.heads, Hkv = code.kv_heads, D = code.width;
        if (code.qk_norm) {
            ModelConfig qc = c;
            if (!qc.has_norm()) qc.norm = "rmsnorm";
            const bool layernorm = qc.layernorm();
            auto norm_heads = [&](const std::string& name, int src, int dst, int64_t heads) {
                const Tensor& w = m.weight(p + name + ".weight").f32();
                if (w.numel() != D) throw std::runtime_error(p + name + ".weight does not match the head size");
                const Weight* b = layernorm ? m.weight_or_null(p + name + ".bias") : nullptr;
                s.reserve(dst, R * heads * D);
                s.norm(src, dst, R * heads, w, b ? &b->f32() : nullptr, layernorm, static_cast<float>(qc.norm_eps));
            };
            norm_heads("q_norm", q, qn, H);
            if (code.source == layer) norm_heads("k_norm", k, kn, Hkv);
            q = qn;
            k = kn;
        }
        if (code.rotary) {
            const detail::RopeTable t = detail::rope_table(c);
            s.reserve(qr, R * H * D);
            s.rope(q, qr, R, H, D, t.rot, inv_freq, kMeta, false, t.factor);
            if (code.source == layer) {
                s.reserve(kr, R * Hkv * D);
                s.rope(k, kr, R, Hkv, D, t.rot, inv_freq, kMeta, false, t.factor);
            }
            q = qr;
            k = kr;
        }
        return {q, k};
    }
    // Saved at the post-intervention boundary. A reader binds to its
    // producer's actual device slots, including any value normalization.
    struct Qkv {
        int q, k, v;
    };
    std::vector<Qkv> saved;
    std::map<int64_t, std::pair<int, int>> pending;
    Qkv save_attention(int64_t l, const AttnLayerSlots& a) {
        const auto& b = detail::block_program(m, l);
        const auto H = b.heads, G = b.kv_heads, D = b.width;
        auto [q, k] = qk(l, a.q0, a.k0);
        q = at(b.hooks[kHookQ], q, H * D, View::Heads, D);
        int v = a.v;
        if (b.source != l) {
            k = saved[b.source].k;
            v = saved[b.source].v;
        } else {
            if (!b.value_norm.empty()) {
                v = recorder.allocate(R * G * D);
                s.norm(a.v, v, R * G, b.value_norm, nullptr, false, b.config.norm_eps);
            }
            k = at(b.hooks[kHookK], k, G * D, View::Heads, D);
            v = at(b.hooks[kHookV], v, G * D, View::Heads, D);
        }
        attention(l, q, k, v, 0);
        return saved[l] = {q, k, v};
    }

    detail::Gpu::Seq::AttnShape attn_shape(int64_t layer, int64_t Tp, bool backward = false) const {
        const auto& code = detail::block_program(m, layer);
        const auto& c = code.config;
        const int64_t D = code.width;
        const auto segments = batch ? static_cast<int64_t>(batch->segments_at(layer)) : 1;
        const bool tiled = segments && detail::Gpu::Seq::attention_blocks(D, R / segments, backward);
        return {R,
                code.heads,
                code.kv_heads,
                D,
                Tp,
                code.window,
                static_cast<float>(c.attn_scale ? *c.attn_scale : 1.0 / std::sqrt(double(D))),
                c.attn_logit_softcap ? static_cast<float>(*c.attn_logit_softcap) : 0.f,
                c.alibi(),
                tiled ? blocks : 0,
                half_prefix && Tp > 0,
                block_rows,
                batch && segments == 1};
    }
    // Block `layer`'s attention on the GPU, into zs; with Tp > 0, positions before each segment's
    // start read kPK / kPV (Hkv, Tp, D). Needs write_rows and write_layer_inputs.
    void attention(int64_t layer, int q, int k, int v, int64_t Tp) {
        const detail::Gpu::Seq::AttnShape shape = attn_shape(layer, Tp);
        s.reserve(zs, R * shape.H * shape.D);
        if (lse >= 0) s.reserve(lse, R * shape.H);
        s.attention(q, k, v, zs, Tp ? pk : k, Tp ? pv : v, kMeta, shape.has_slopes ? slopes : kMeta, shape, kBlocks,
                    lse, Tp ? kbase : -1);
    }
    // The masks (Intervention::mask) at block `layer`'s hook_pattern for the segments of `b` (all R rows), after
    // attention(): the masked (row, head) pairs' z made again without the masked keys' weights.
    void attention_masks(int64_t layer, int q, int k, int v, int64_t Tp, const detail::RowBatch& b) {
        const std::string name = layer_prefix(layer) + "attn.hook_pattern";
        if (!hooks || hooks->masks(name).empty()) return;
        const int64_t H = detail::block_program(m, layer).heads;
        std::map<std::pair<int64_t, int64_t>, std::vector<uint32_t>> keys;  // (row, head) -> its spans' ends
        for (size_t sg = 0, count = b.segments_at(layer); sg < count; ++sg)
            for (const detail::MaskedKeys& mk :
                 detail::masked_keys(hooks, name, static_cast<int64_t>(sg), b.start[sg], b.len[sg], H)) {
                std::vector<uint32_t>& ks = keys[{b.offset[sg] + mk.row, mk.head}];
                ks.push_back(static_cast<uint32_t>(mk.k0));
                ks.push_back(static_cast<uint32_t>(mk.k1));
            }
        if (keys.empty()) return;
        std::vector<uint32_t> items, spans;
        for (const auto& [rh, ks] : keys) {
            items.insert(items.end(), {static_cast<uint32_t>(rh.first), static_cast<uint32_t>(rh.second),
                                       static_cast<uint32_t>(spans.size() / 2), static_cast<uint32_t>(ks.size() / 2)});
            spans.insert(spans.end(), ks.begin(), ks.end());
        }
        const detail::Gpu::Seq::AttnShape shape = attn_shape(layer, Tp);
        s.attention_mask(q, k, v, zs, Tp ? pk : k, Tp ? pv : v, kMeta, shape.has_slopes ? slopes : kMeta, shape,
                         Tp ? kbase : -1, std::move(items), std::move(spans));
    }
    // The pattern rows wanted at block `layer`'s hook_pattern (Hooks::add_pattern_rows) for the segments of `b` (all R
    // rows), from the q and k attention() read: the rows' weights made on the GPU into a capture slot, then masked and
    // handed over with the run's captures, each segment's as (H, queries, its keys).
    void attention_rows(int64_t layer, int q, int k, int64_t Tp, const detail::RowBatch& b) {
        const std::string name = layer_prefix(layer) + "attn.hook_pattern";
        if (!hooks) return;
        std::vector<Hooks::PatternRowsStep> want = hooks->pattern_rows(name);
        if (want.empty()) return;
        const int64_t H = detail::block_program(m, layer).heads;
        struct Part {
            const HookFn* fn;
            int64_t segment, first, n, nq, at;  // at: where its (H, nq, first + n) weights start in the slot
            std::vector<int64_t> rows;          // its queries' rows in the segment
        };
        std::vector<Part> parts;
        std::vector<uint32_t> items;
        int64_t total = 0;
        for (size_t sg = 0, count = b.segments_at(layer); sg < count; ++sg) {
            const int64_t first = b.start[sg], n = b.len[sg], nk = first + n;
            for (const Hooks::PatternRowsStep& w : want) {
                if (w.segment >= 0 && w.segment != static_cast<int64_t>(sg)) continue;
                std::vector<int64_t> at;
                for (int64_t p : *w.positions)
                    if (p >= first && p < nk) at.push_back(p);
                const int64_t nq = std::ssize(at);
                parts.push_back({w.fn, static_cast<int64_t>(sg), first, n, nq, total, {}});
                for (int64_t p : at) parts.back().rows.push_back(p - first);
                for (int64_t h = 0; h < H; ++h)
                    for (int64_t i = 0; i < nq; ++i)
                        items.insert(items.end(),
                                     {static_cast<uint32_t>(b.offset[sg] + at[static_cast<size_t>(i)] - first),
                                      static_cast<uint32_t>(h), static_cast<uint32_t>(nk),
                                      static_cast<uint32_t>(total + (h * nq + i) * nk)});
                total += H * nq * nk;
                if (total >= (int64_t(1) << 32)) throw std::invalid_argument(name + ": too many pattern rows at once");
            }
        }
        const int dst = capture_slot(std::max<int64_t>(total, 1));
        const detail::Gpu::Seq::AttnShape shape = attn_shape(layer, Tp);
        s.attention_rows(q, k, Tp ? pk : k, kMeta, shape.has_slopes ? slopes : kMeta, shape, Tp ? kbase : -1, dst,
                         std::move(items));
        Capture c{name, dst, Shape{std::max<int64_t>(total, 1)}, View::Whole, 0, 0, R, 0, 0};
        c.deliver = [hooks = hooks, name, H, parts = std::move(parts)](const float* src) {
            for (const Part& p : parts) {
                const int64_t nk = p.first + p.n;
                Tensor P({H, p.nq, nk}, std::vector<float>(src + p.at, src + p.at + H * p.nq * nk));
                for (const detail::MaskedKeys& mk : detail::masked_keys(hooks, name, p.segment, p.first, p.n, H))
                    for (int64_t i = 0; i < p.nq; ++i)
                        if (p.rows[static_cast<size_t>(i)] == mk.row)
                            std::fill(P.ptr() + (mk.head * p.nq + i) * nk + mk.k0,
                                      P.ptr() + (mk.head * p.nq + i) * nk + std::min(mk.k1, nk), 0.f);
                (*p.fn)(name, P);
            }
        };
        captures.push_back(std::move(c));
    }
    // Block `layer`'s attention backward pass on the GPU, from dL/dz in slot `dz` to the q, k, v
    // projections' gradients (kDQ, kDK, kDV): attention, then RoPE and qk_norm backward. `a` holds
    // the forward pass's slots (attention() with lse, after qk() into a's slots); q, k are the
    // slots qk() returned. Needs write_rows and write_layer_inputs. With pattern >= 0, the slot of the
    // pattern the forward pass applied (a hook edited it): the backward pass then takes it as it is, with dP
    // (dL/dpattern) into slot dp and scratch of the same size in slot ds.
    void attention_backward(const detail::BlockVjp& block, const AttnLayerSlots& a, int dz, int pattern = -1,
                            int dp = -1, int ds = -1) {
        const auto layer = block.layer;
        const auto [q, k, v] = saved[layer];
        const auto& code = detail::block_program(m, layer);
        const auto& c = code.config;
        const detail::Gpu::Seq::AttnShape shape = attn_shape(layer, 0, true);
        const int64_t H = shape.H, Hkv = shape.Hkv, D = shape.D;
        const bool rope = code.rotary;
        // Each step writes the next slot; the last writes kDQ / kDK.
        int dq = code.qk_norm && rope ? kDQ2 : code.qk_norm || rope ? kDQ1 : kDQ;
        int dk = code.qk_norm && rope ? kDK2 : code.qk_norm || rope ? kDK1 : kDK;
        s.reserve(kDelta, R * H);
        s.reserve(dq, R * H * D);
        s.reserve(dk, R * Hkv * D);
        s.reserve(kDV, R * Hkv * D);
        const int sl = shape.has_slopes ? slopes : static_cast<int>(kMeta);
        const detail::Gpu::Seq::AttnSlots in{q, k, v, a.z, dz, a.lse, kMeta, sl, kBlocks};
        if (pattern >= 0) {
            s.reserve(dp, H * R * R);
            s.reserve(ds, H * R * R);
            s.attention_backward_pattern(in, pattern, dp, ds, kDelta, dq, dk, kDV, shape);
        } else {
            s.attention_backward(in, kDelta, dq, dk, kDV, shape);
        }
        const std::string p = layer_prefix(layer) + "attn.";
        report(p + "hook_q", dq, H * D, View::Heads, D);
        // All readers contribute before the producer reports either hook
        // or differentiates the shared rotations, norms and projections.
        const bool writer = block.kv < 0 || block.kv == layer;
        const auto n = R * Hkv * D;
        if (!writer || code.shared) {
            auto it = pending.find(block.kv);
            if (it == pending.end()) {
                if (!writer) {
                    const int a = recorder.allocate(n), b = recorder.allocate(n);
                    s.copy(dk, a, n);
                    s.copy(kDV, b, n);
                    pending.emplace(block.kv, std::pair{a, b});
                }
            } else {
                const auto [a, b] = it->second;
                s.add(dk, a, writer ? dk : a, n);
                s.add(kDV, b, writer ? kDV : b, n);
                if (writer) pending.erase(it);
            }
        }
        if (writer) {
            report(p + "hook_k", dk, Hkv * D, View::Heads, D);
            report(p + "hook_v", kDV, Hkv * D, View::Heads, D);
            if (!code.value_norm.empty()) {
                const int tmp = recorder.allocate(n);
                s.norm_backward(a.v, kDV, tmp, R * Hkv, code.value_norm, false, c.norm_eps);
                s.copy(tmp, kDV, n);
            }
        }
        if (rope) {
            const detail::RopeTable t = detail::rope_table(c);
            const int nq = code.qk_norm ? kDQ1 : kDQ, nk = code.qk_norm ? kDK1 : kDK;
            s.reserve(nq, R * H * D);
            s.reserve(nk, R * Hkv * D);
            s.rope(dq, nq, R, H, D, t.rot, inv_freq, kMeta, /*inverse=*/true, t.factor);
            if (writer) s.rope(dk, nk, R, Hkv, D, t.rot, inv_freq, kMeta, /*inverse=*/true, t.factor);
            dq = nq;
            dk = nk;
        }
        if (code.qk_norm) {
            const bool layernorm = c.layernorm();
            const float eps = static_cast<float>(c.norm_eps);
            s.reserve(kDQ, R * H * D);
            s.reserve(kDK, R * Hkv * D);
            s.norm_backward(a.q0, dq, kDQ, R * H, m.weight(p + "q_norm.weight").f32(), layernorm, eps);
            if (writer) s.norm_backward(a.k0, dk, kDK, R * Hkv, m.weight(p + "k_norm.weight").f32(), layernorm, eps);
        }
    }
    // --- backward ---
    // norm_backward(name, c, x, dy) into `dst`; with norm "none", returns `dy`.
    int norm_bwd(const std::string& name, const ModelConfig& c, int x, int dy, int dst) {
        if (!c.has_norm()) return dy;
        const Tensor& w = m.weight(name + ".weight").f32();
        if (w.numel() != d) throw std::runtime_error(name + ".weight does not match the normalized size");
        s.reserve(dst, R * d);
        s.norm_backward(x, dy, dst, R, w, c.layernorm(), static_cast<float>(c.norm_eps));
        return dst;
    }
    void linear_t(int dy, int dx, const std::string& name) {
        const Weight& W = m.weight(name + ".weight");
        s.reserve(dx, R * W.shape[1]);
        s.linear_t(dy, dx, R, W);
    }
    // dL/d(MLP input) from its projection output, into kDMlpIn.
    int mlp_bwd(int64_t layer, int g_out, const LayerSlots& ls) {
        const auto& code = detail::block_program(m, layer);
        const std::string p = layer_prefix(layer) + "mlp.";
        const GpuAct act = gpu_act(code.activation);
        linear_t(g_out, kDPost, p + "down");
        const int64_t width = code.hidden, n = R * width;
        report(p + "hook_post", kDPost, width);
        s.reserve(kDPre, n);
        if (!code.gated) {
            s.act_backward(kDPost, ls.pre, kDPre, n, act);
            report(p + "hook_pre", kDPre, width);
            linear_t(kDPre, kDMlpIn, p + "up");
        } else {
            s.reserve(kDUp, n);
            s.glu_backward(kDPost, ls.pre, ls.up, kDPre, kDUp, n, act);
            report(p + "hook_pre", kDPre, width);
            linear_t(kDPre, kDMlpIn, p + "gate");
            report(p + "hook_up", kDUp, width);
            linear_t(kDUp, kTmpC, p + "up");
            s.add(kDMlpIn, kTmpC, kDMlpIn, R * d);
        }
        report(layer_prefix(layer) + "hook_mlp_in", kDMlpIn, d);
        return kDMlpIn;
    }
    // Gradient slots of the hook points between the attention and the block's output.
    struct Reported {
        int mid = -1, attn_out = -1, mlp_out = -1;
    };
    // Record the same pullbacks as the CPU. The attention split keeps
    // dZ and the residual contribution alive across a submission.
    int backward_before(const detail::BlockVjp& block, const LayerSlots& ls, const GradSlots& gs, int g_post,
                        Reported& rep) {
        using detail::Pullback;
        const auto layer = block.layer;
        const auto& code = detail::block_program(m, layer);
        const auto p = layer_prefix(layer);
        if (!code.tensors.empty()) {
            tensor_backward(block, gs, g_post);
            return -1;
        }
        std::array<int, detail::BlockVjp::slots> slots;
        slots.fill(-1);
        slots[0] = g_post;
        for (const auto& step : block.steps) {
            int g = slots[step.src];
            if (step.point == kHookResidMid) rep.mid = g;
            if (step.point == kHookAttnOut) rep.attn_out = g;
            if (step.point == kHookMlpOut) rep.mlp_out = g;
            switch (step.op) {
                case Pullback::identity: break;
                case Pullback::add: slots[step.rhs] = g; break;
                case Pullback::normalize: {
                    int x = step.input == kHookResidPre ? ls.x : ls.mid;
                    int dst = kTmpB;
                    if (step.rhs >= 0) {
                        const bool attn = step.rhs == kHookAttnOut;
                        s.reserve(kTmp, R * d);
                        s.add(x, attn ? ls.attn_raw : ls.mlp_raw, kTmp, R * d);
                        x = kTmp;
                        dst = attn ? gs.attn_out : gs.mlp_out;
                    } else if (step.input == kHookZ || step.input == kHookPost) {
                        x = step.input == kHookZ ? ls.attn_raw : ls.mlp_raw;
                        dst = kTmpD;
                    }
                    g = norm_bwd(p + kParamPrefix[step.parameter], code.config, x, g, dst);
                    break;
                }
                case Pullback::mlp: g = mlp_bwd(layer, g, ls); break;
                case Pullback::attention:
                    linear_t(g, dzs, p + "attn.o_proj");
                    report(p + "attn.hook_z", dzs, code.heads * code.width, View::RowsHeads, code.width);
                    return slots[block.residual];
                case Pullback::side: g = side_backward(block, g); break;
                case Pullback::tensor: throw std::logic_error("unexpected tensor in contracted pullback");
            }
            auto& target = slots[step.dst];
            if (target < 0) target = g;
            else {
                s.reserve(gs.mid, R * d);
                s.add(target, g, gs.mid, R * d);
                target = gs.mid;
            }
        }
        throw std::logic_error("missing attention pullback");
    }
    // The rest of block `layer`'s backward pass from the q, k, v projections' gradients (kDQ, kDK,
    // kDV): dL/d(hook_resid_pre) = base + the attention path, into gs.resid_pre.
    void backward_after(const detail::BlockVjp& block, const LayerSlots& ls, const GradSlots& gs, int base) {
        const auto layer = block.layer;
        const auto& code = detail::block_program(m, layer);
        const auto& c = code.config;
        const std::string p = layer_prefix(layer);
        if (!code.tensors.empty()) return tensor_backward(block, gs);
        linear_t(kDQ, kDIn, p + "attn.q_proj");
        if (block.kv == layer) {
            linear_t(kDK, kTmpB, p + "attn.k_proj");
            s.add(kDIn, kTmpB, kDIn, R * d);
            linear_t(kDV, kTmpB, p + "attn.v_proj");
            s.add(kDIn, kTmpB, kDIn, R * d);
        }
        report(p + "hook_attn_in", kDIn, d);
        const auto& input = block.steps[block.attention + 1];
        const int t = input.op == detail::Pullback::normalize
                          ? norm_bwd(p + kParamPrefix[input.parameter], c, ls.x, kDIn, kTmpC)
                          : kDIn;
        s.reserve(gs.resid_pre, R * d);
        s.add(base, t, gs.resid_pre, R * d);
    }
};
}  // namespace

// On the GPU, the residual stream stays on the GPU from `layer` to the end: one submission per block
// (Gpu::Seq), the CPU doing only attention in between (or nothing, with attention on the GPU), and
// hooks getting their activations through GpuBlocks::at. Otherwise (the CPU, or set_gpu_resident
// false) TransformerModel::block, its linear layers still on the GPU if batch.gpu is set.
Tensor TransformerModel::run_rows(int64_t layer, Tensor x, const detail::RowBatch& batch, const Hooks* hooks,
                                  bool last_rows, Tensor* logits, const std::vector<int64_t>* logit_rows) const {
    const int64_t L = batch.stop >= 0 ? batch.stop : cfg_.n_layers;
    const int64_t d = cfg_.d_model, S = std::ssize(batch.start);
    const detail::GpuKV* device_kv = batch.state.device.get();
    // Each segment's last row of a (rows, d) residual stream at `src`.
    auto lasts = [&](const float* src) {
        Tensor out({S, d});
        for (int64_t s = 0; s < S; ++s) {
            const int64_t r = batch.offset[s] + batch.len[s] - 1;
            std::copy(src + r * d, src + (r + 1) * d, out.ptr() + s * d);
        }
        return out;
    };
    const int64_t R = batch.rows();
    // With only each segment's last row wanted, the last layer needs the others only for attention's keys and values:
    // after attention it runs on the last rows alone, unless a hook there would see the rows.
    std::vector<int64_t> keep;
    if (last_rows && batch.state.update == detail::StateUpdate::discard && program_->blocks[L - 1].tensors.empty()) {
        const auto& last = program_->blocks[L - 1];
        bool hooked = hooks && program_->side && (hooks->matches(last.side_input) || hooks->matches(last.side_out));
        for (int point : {kHookAttnOut, kHookMlpIn, kHookMlpOut, kHookResidMid, kHookResidPost, kHookPre, kHookUp,
                          kHookPost})
            hooked = hooked || (hooks && hooks->matches(hook_name(L - 1, point)));
        if (!hooked && S < R)
            for (int64_t sg = 0; sg < S; ++sg) keep.push_back(batch.offset[sg] + batch.len[sg] - 1);
    }
    if (detail::blocks_on_gpu(*this, batch, R, layer)) {
        detail::Gpu::Seq s(*batch.gpu);
        if (device_kv) {
            const bool write = batch.state.update != detail::StateUpdate::discard;
            // A resumed reader may address a producer before the first
            // running block. Bind each allocated owner exactly once.
            for (int64_t l = program_->shared_kv ? 0 : layer; l < L; ++l) {
                const auto& history = device_kv->layers.at(l);
                if (!history.k) continue;
                s.bind(key_slot(l), *history.k, write);
                s.bind(value_slot(l), *history.v, write);
            }
        }
        GpuBlocks gb{*this, s, R, d};
        gb.async_captures = true;
        gb.batch = &batch;
        // A KV cache pass is one submission for every layer, and so is a whole sequence's pass with attention on the
        // GPU (a single pass, forward()). The residual stream rotates through kResid0 to kResid3 (out_slot, below),
        // so no run overwrites a slot it read before writing it, and fp16's repeat of a run in fp32 finds its inputs
        // intact; each layer's RoPE frequencies and ALiBi slopes have slots of their own. No waiting for the GPU between layers.
        const bool gpu_attention = detail::batch_attention_on_gpu(*this, batch, layer);
        auto on_device = [&](int64_t l) { return gpu_attention || detail::attention_on_gpu(*this, batch, l); };
        bool any_attention = gpu_attention && layer < L;
        for (auto l = layer; l < L && !any_attention; ++l) any_attention = on_device(l);
        const bool prefixed = std::ranges::any_of(batch.start, [](int64_t st) { return st > 0; });
        // (Not when a hook function stops the pass: the next run would read what the CPU or the previous run left
        // in the residual and activation slots, and could overwrite it.)
        auto stops_pass = [&] {  // a hook function that may change an activation of this pass wants it
            if (!hooks || hooks->empty()) return false;
            auto stops = [&](const std::string& name, bool pattern) {
                return hooks->changes(name) && (pattern || !hooks->device_steps(name));
            };
            for (int64_t l = layer; l < L; ++l) {
                const auto& b = program_->blocks[l];
                for (const auto& v : b.tensors)
                    if (!v.port.empty() && stops(v.port, v.port == b.hooks[kHookPattern])) return true;
                if (program_->side && (stops(b.side_input, false) || stops(b.side_out, false))) return true;
                for (int point = 0; point < kHookPoints; ++point)
                    if (stops(hook_name(l, point), point == kHookPattern)) return true;
            }
            return stops("hook_final", false);
        };
        const bool whole_run = !batch.fused && batch.whole && gpu_attention && !prefixed && !stops_pass();
        const bool single_run = batch.fused || whole_run;
        if (layer == L && !single_run) return x;
        const bool joins = !batch.join.empty();
        if (joins && batch.whole) throw std::logic_error("run_rows: a whole sequence cannot join another segment");
        // q, k, v alternate between two sets of slots by layer, so that a run never overwrites the
        // slots its attention reads (Gpu::Seq::run may repeat a run).
        const int qkv[2][3] = {{kQ, kK, kV}, {kQ2, kK2, kV2}};
        auto use_qkv = [&](int64_t l) {
            gb.qs = qkv[l & 1][0];
            gb.ks = qkv[l & 1][1];
            gb.vs = qkv[l & 1][2];
        };
        if (any_attention || program_->tensor_layers) gb.write_rows(batch, detail::gpu_attention_tiled());
        // What layer l's attention reads besides q, k, v: RoPE frequencies, ALiBi slopes and the earlier
        // positions' keys and values (Hkv, Tp, D). Written between runs. Returns Tp (0: none needed).
        auto attention_inputs = [&](int64_t l) {
            const auto& code = program_->blocks[l];
            const int64_t Hkv = code.kv_heads, D = code.width;
            if (single_run) {  // the layer's own slots, written before the pass (below): nothing to copy
                gb.inv_freq = inv_freq_slot(l);
                gb.slopes = slopes_slot(l);
            } else gb.write_layer_inputs(l);
            if (device_kv) {
                gb.pk = key_slot(code.source);
                gb.pv = value_slot(code.source);
                return prefixed ? device_kv->positions() : int64_t(0);
            }
            if (!prefixed) return int64_t(0);
            if (!batch.state.sources.empty())
                throw std::logic_error("run_rows: staged GPU attention needs a shared baseline");
            const auto& history = batch.state.at(0, code.source);
            history.check_fp32(Hkv, D);
            const auto& [pk, pv] = history;
            const int64_t n = pk.H * pk.T * pk.D;
            std::copy_n(pk.f, n, s.reserve(kPK, n));
            std::copy_n(pv.f, n, s.reserve(kPV, n));
            return pk.T;
        };
        gb.hooks = hooks;
        gb.fp16 = batch.fp16;
        if (device_kv) gb.half_prefix = device_kv->half;
        if (device_kv && !batch.state.sources.empty()) {  // each row's sequence's region start, for attention
            uint32_t* kb = reinterpret_cast<uint32_t*>(s.reserve(kKBase, R));
            for (int64_t sg = 0; sg < S; ++sg)
                for (int64_t r = 0; r < batch.len[sg]; ++r)
                    kb[batch.offset[sg] + r] = static_cast<uint32_t>(device_kv->base(batch.state.source(sg)));
            gb.kbase = kKBase;
        }
        if (single_run)  // every layer's RoPE frequencies and ALiBi slopes, into its own slots
            for (int64_t l = layer; l < L; ++l) {
                gb.select_segments(batch.segments_at(l));
                gb.write_layer_inputs(l, inv_freq_slot(l), slopes_slot(l));
            }
        auto other = [](int slot) { return slot == kResid0 ? static_cast<int>(kResid1) : static_cast<int>(kResid0); };
        // Where a layer writes the residual stream, given the one it reads (cur_slot): with a run per layer, the
        // other of kResid0 and kResid1. In a single run, one of kResid0 to kResid3 that the run it is in may have
        // read before (a capture fills the slots, or a hook function wants an activation, and the pass is run so
        // far: the next run reads the residual stream that the layer read, and the one it wrote) is never written:
        // a slot no layer reads after holds no more than a few residual streams, not one per layer.
        int prev_in = kResid0;                        // the previous layer's input
        std::array<int, 2> guarded{kResid0, kResid0};  // what the current run read first
        int64_t runs_seen = gb.runs;
        auto out_slot = [&](int cur_slot) {
            if (!single_run) return other(cur_slot);
            if (gb.runs != runs_seen) {  // a run ended since the previous layer began
                guarded = {prev_in, cur_slot};
                runs_seen = gb.runs;
            }
            prev_in = cur_slot;
            for (int slot : {kResid1, kResid2, kResid3, kResid0})
                if (slot != cur_slot && slot != guarded[0] && slot != guarded[1]) return slot;
            throw std::logic_error("run_rows: no free residual slot");
        };
        s.reserve(kResid1, R * d);
        if (single_run)
            for (int slot : {kResid2, kResid3}) s.reserve(slot, R * d);
        // Segments joining later (RowBatch::join): a layer runs on the rows joined by it (gb.R), the later ones'
        // inputs waiting in kJoin until they join, copied in after the layer before.
        auto rows_at = [&](int64_t l) { return joins ? batch.rows_at(l) : R; };
        std::copy_n(x.ptr(), R * d, s.reserve(kResid0, R * d));
        if (joins) std::copy_n(x.ptr(), R * d, s.reserve(kJoin, R * d));
        gb.R = rows_at(layer);
        gb.R_most = R;
        if (any_attention && program_->shared_kv) {
            // Reserve to the last reader's extent before recording a single
            // producer. Growing a slot later discards its previous contents.
            // Only a contiguous leading range is live at the producer; later
            // entrants borrow the baseline in the untouched tail.
            std::vector<int64_t> required(cfg_.n_layers);
            for (int64_t l = layer; l < L; ++l) {
                const auto& b = program_->blocks[l];
                if ((b.shared || b.source != l) && on_device(l)) required[b.source] = rows_at(l);
            }
            for (int64_t l = 0; l < L; ++l) {
                if (!required[l]) continue;
                const auto& b = program_->blocks[l];
                const int64_t capacity = required[l] * b.kv_heads * b.width;
                float* keys = s.reserve(shared_key_slot(cfg_.n_layers, l), capacity);
                float* values = s.reserve(shared_value_slot(cfg_.n_layers, l), capacity);
                const int64_t active = l < layer ? 0 : rows_at(l);
                if (active < required[l])
                    batch.decoder->restore(*this, batch, l, active, required[l], keys, values, false);
            }
        }
        if (joins && any_attention) {  // avoid growing an input slot across a hook or capture flush
            int64_t widest = 0, normalized = 0;
            for (int64_t l = layer; l < L; ++l) {
                const auto& b = program_->blocks[l];
                widest = std::max(widest, b.heads * b.width);
                if (!b.value_norm.empty()) normalized = std::max(normalized, b.kv_heads * b.width);
            }
            for (int slot : {kQ, kK, kV, kQ2, kK2, kV2, kQn, kKn, kQr, kKr, kZ}) s.reserve(slot, R * widest);
            if (normalized) s.reserve(kVn, R * normalized);
            if (program_->side) {
                s.reserve(kSideGate, R * program_->side);
                for (int slot : {kTmp, kSideOut, kSideNorm}) s.reserve(slot, R * d);
            }
        }
        // Attention's segments at layer l: those joined by it.
        std::optional<detail::RowBatch> joined;
        auto batch_at = [&](int64_t l) -> const detail::RowBatch& {
            if (!joins) return batch;
            joined = batch.joined(l);
            return *joined;
        };
        int64_t block_run = gb.runs;
        int cur = kResid0;
        LayerSlots ls{};
        if (layer < L) {
            ls = inference_slots(program_->blocks[layer], layer, cur, out_slot(cur));
            use_qkv(layer);
            gb.before_attention(layer, ls);
            if (!gpu_attention) gb.run();
        }
        for (int64_t l = layer; l < L; ++l) {
            const auto& code = program_->blocks[l];
            const std::string p = layer_prefix(l) + "attn.";
            const int64_t H = code.heads, Hkv = code.kv_heads, D = code.width;
            const int q0 = qkv[l & 1][0], k0 = qkv[l & 1][1], v0 = qkv[l & 1][2];
            int z = kZ;
            if (code.has_attention() && on_device(l)) {
                const size_t active = batch.segments_at(l);
                gb.select_segments(active);
                const int64_t Tp = attention_inputs(l);  // the previous run has finished with these slots
                auto [q, k] = gb.qk(l, q0, k0);
                q = gb.at(p + "hook_q", q, H * D, GpuBlocks::View::Heads, D);
                int v = v0;
                if (code.source == l) {
                    const int64_t count = gb.R * Hkv * D;
                    if (!code.value_norm.empty()) {
                        s.reserve(kVn, count);
                        s.norm(v, kVn, gb.R * Hkv, code.value_norm, nullptr, false, code.config.norm_eps);
                        v = kVn;
                    }
                    k = gb.at(p + "hook_k", k, Hkv * D, GpuBlocks::View::Heads, D);
                    v = gb.at(p + "hook_v", v, Hkv * D, GpuBlocks::View::Heads, D);
                    if (batch.fused && batch.round_kv) {
                        s.round_half(k, count);
                        s.round_half(v, count);
                    }
                    if (code.shared) {
                        s.copy(k, shared_key_slot(cfg_.n_layers, l), count);
                        s.copy(v, shared_value_slot(cfg_.n_layers, l), count);
                    }
                } else {
                    k = shared_key_slot(cfg_.n_layers, code.source);
                    v = shared_value_slot(cfg_.n_layers, code.source);
                }
                // The pattern made for a hook (a whole sequence's; masks with it there), or masks made on z.
                const bool pattern = batch.whole && hooks && hooks->matches_unmasked(p + "hook_pattern");
                gb.lse = pattern ? static_cast<int>(kLse) : -1;
                gb.attention(l, q, k, v, Tp);
                if (!pattern) gb.attention_masks(l, q, k, v, Tp, batch);
                gb.attention_rows(l, q, k, Tp, batch);
                gb.lse = -1;
                if (device_kv && code.source == l && batch.state.update != detail::StateUpdate::discard) {
                    const int64_t Tp_all = device_kv->positions();
                    for (size_t sg = 0; sg < active; ++sg) {
                        const int64_t at = device_kv->base(batch.state.source(sg)) + batch.start[sg];
                        s.kv_append(k, gb.pk, batch.len[sg], Hkv, D, Tp_all, at, batch.offset[sg], device_kv->half);
                        s.kv_append(v, gb.pv, batch.len[sg], Hkv, D, Tp_all, at, batch.offset[sg], device_kv->half);
                    }
                }
                if (pattern) gb.pattern_hook(l, q, k, kLse, v, kZ, kPattern);
                z = gb.at(p + "hook_z", kZ, H * D, GpuBlocks::View::RowsHeads, D);
            } else if (code.has_attention()) {  // CPU attention reads and writes GPU slots
                float* zp = s.reserve(kZ, R * H * D);
                gb.finish();  // its hooks run here: earlier captures first, as GpuBlocks::at
                const bool writer = code.source == l;
                attend_into(l, s.data(q0), writer ? s.data(k0) : nullptr, writer ? s.data(v0) : nullptr, gb.R,
                            hooks, &batch_at(l), zp);
            }
            if (l == L - 1 && !keep.empty()) {  // the last rows of z, the residual stream and a parallel MLP's output
                const int64_t Hd = H * D;
                const bool par = code.parallel;
                s.reserve(kZLast, S * Hd);
                s.reserve(kXLast, S * d);
                if (par) s.reserve(kParLast, S * d);
                s.gather(z, kZLast, R, Hd, keep);
                s.gather(ls.x, kXLast, R, d, keep);
                if (par) s.gather(gb.par_out, kParLast, R, d, keep);
                z = kZLast;
                ls.x = kXLast;
                if (par) gb.par_out = kParLast;
                gb.R = S;
            }
            cur = gb.after_attention(l, ls, z);
            // A callback or a full capture bank split the block. Finish its outstanding
            // reads before a later block can grow/reuse scratch needed for fp32 retry.
            if (single_run && gb.runs != block_run && l + 1 < L &&
                (joins || detail::needs_resume_state(*this) || program_->tensor_layers))
                gb.run();
            block_run = gb.runs;
            if (l + 1 < L && joins && rows_at(l + 1) > gb.R) {  // segments joining at the next layer
                const int64_t from = rows_at(l), to = rows_at(l + 1);
                s.copy(kJoin, cur, (to - from) * d, from * d, from * d);
                gb.R = to;
            }
            if (l + 1 < L) {
                ls = inference_slots(program_->blocks[l + 1], l + 1, cur, out_slot(cur));
                use_qkv(l + 1);
                gb.before_attention(l + 1, ls);
            }
            if (!single_run) gb.run();
        }
        int64_t n_logits = -1;  // rows unembedded, when this pass does it
        if (single_run && logits) {  // the final norm (every row, for hook_final) and the unembedding, in the same run
            const int fin =
                gb.at("hook_final", !program_->final_norm ? cur : gb.norm("ln_final", cfg_, cur, kFinal), d);
            int src = fin;
            n_logits = logit_rows ? std::ssize(*logit_rows) : R;  // the rows asked for, or every row
            bool every = n_logits == R;  // the rows in order (e.g. one row each): unembed `fin` itself
            for (int64_t i = 0; logit_rows && every && i < n_logits; ++i)
                every = (*logit_rows)[static_cast<size_t>(i)] == i;
            if (logit_rows && !every) {
                s.reserve(kFinalLast, std::max<int64_t>(1, n_logits) * d);
                s.gather(fin, kFinalLast, R, d, *logit_rows);
                src = kFinalLast;
            }
            if (n_logits > 0) detail::record_unembed(s, src, kLogits, n_logits, unembed());
        }
        if (single_run) gb.run();
        gb.finish();  // every capture handed over
        if (n_logits >= 0) {
            const float* lp = n_logits ? s.data(kLogits) : nullptr;
            *logits = Tensor({n_logits, cfg_.vocab_size},
                             n_logits ? std::vector<float>(lp, lp + n_logits * cfg_.vocab_size) : std::vector<float>{});
        }
        if (batch.stop >= 0 || n_logits >= 0) return {};  // no residual readback
        if (!keep.empty()) return Tensor({S, d}, std::vector<float>(s.data(cur), s.data(cur) + S * d));
        if (last_rows) return lasts(s.data(cur));  // only what the caller reads comes back
        x = Tensor({R, d});
        std::copy_n(s.data(cur), R * d, x.ptr());
        return x;
    }
    if (!batch.join.empty()) {  // each layer on the segments joined by it, the next ones' rows appended
        Tensor all = std::move(x);
        int64_t have = batch.rows_at(layer);
        x = Tensor({have, d}, std::vector<float>(all.ptr(), all.ptr() + have * d));
        for (int64_t i = layer; i < L; ++i) {
            if (const int64_t now = batch.rows_at(i); now > have) {
                x.data.insert(x.data.end(), all.ptr() + have * d, all.ptr() + now * d);
                x.shape[0] = have = now;
            }
            const detail::RowBatch at = batch.joined(i);
            x = block(i, std::move(x), hooks, &at, i == L - 1 && !keep.empty() ? &keep : nullptr);
        }
        return last_rows && keep.empty() ? lasts(x.ptr()) : x;
    }
    for (int64_t i = layer; i < L; ++i)
        x = block(i, std::move(x), hooks, &batch, i == L - 1 && !keep.empty() ? &keep : nullptr);
    return last_rows && keep.empty() ? lasts(x.ptr()) : x;
}

// Forward: one submission per block as in run_rows, keeping each block's activations on the GPU
// (saved_slots) and each segment's attention tensors on the CPU. Backward: from the last layer
// down, one submission per block (GpuBlocks::backward_after of one block, backward_before of the
// next), with attention's backward on the CPU in between, per segment (detail::attention_backward).
// With attention on the GPU (GPU-only mode), attention and its backward pass run inside those
// submissions instead, from what the forward pass kept on the GPU (attn_slots).
std::vector<ActivationCache> TransformerModel::gradients_rows(const Tensor& x0, const detail::RowBatch& batch,
                                                   const std::function<Tensor(int64_t, const Tensor&)>& dmetric,
                                                   const NameFilter& filter) const {
    return gradients_rows(x0, batch, dmetric, filter, detail::GradientOptions{});
}

std::vector<ActivationCache> TransformerModel::gradients_rows(const Tensor& x0, const detail::RowBatch& batch,
                                                   const std::function<Tensor(int64_t, const Tensor&)>& dmetric,
                                                   const NameFilter& filter, const detail::GradientOptions& opt) const {
    if (program_->side && !batch.decoder)
        throw std::invalid_argument("gradients_rows: this program requires token inputs");
    const int64_t L = cfg_.n_layers, d = cfg_.d_model, R = batch.rows(), S = std::ssize(batch.start);
    const int64_t V = cfg_.vocab_size;
    if (!batch.gpu) throw std::logic_error("gradients_rows needs a GPU");
    if (!S) throw std::invalid_argument("gradients_rows: no segments");
    if (x0.dim() != 2 || x0.shape[0] != R || x0.shape[1] != d)
        throw std::invalid_argument("gradients_rows: input must be (rows, d_model), got " + shape_str(x0.shape));
    for (int64_t start : batch.start)
        if (start != 0) throw std::invalid_argument("gradients_rows: every segment must start at position 0");
    const Hooks* hooks = opt.hooks;
    if (hooks && S != 1) throw std::invalid_argument("gradients_rows: hooks need a single sequence");
    auto wanted = [&](const std::string& n) { return !filter || filter(n); };

    detail::Gpu::Seq s(*batch.gpu);
    GpuBlocks gb{*this, s, R, d};
    // Hooks edit activations in their own slots, where the backward pass reads them; hooked and captured
    // activations, the gradients handed over and edited patterns go past every layer's slots.
    gb.hooks = hooks;
    gb.in_place = true;
    gb.batch = &batch;
    gb.hand0 = saved_slots(L - 1).out + 1;
    gb.capture0 = gb.hand0 + kHandSlots;
    int& next_slot = gb.next;
    next_slot = gb.capture0 + kCaptureSlots;
    const PassSlots ps(*this, next_slot);
    auto layer_slots = [&](int64_t l) { return ps.layer(l); };
    auto attn_of = [&](int64_t l) { return ps.attn(l); };
    auto handed_over = [&](int64_t l) {
        if (l < 0) return false;
        const std::string p = layer_prefix(l);
        for (const char* n : {"hook_resid_pre", "hook_resid_mid", "hook_attn_out", "hook_mlp_out", "hook_resid_post"})
            if (wanted(p + n)) return true;
        return l == 0 && (wanted("hook_embed") || wanted("hook_pos_embed"));
    };
    auto gslots = [&](int64_t l) {
        if (handed_over(l) || handed_over(l - 1)) return grad_slots(l);  // (l - 1's resid_post is l's resid_pre)
        return ps.scratch_grads(l);
    };
    std::vector<bool> on_device(L);
    for (int64_t l = 0; l < L; ++l) on_device[l] = detail::gradient_attention_on_gpu(*this, *batch.gpu, l, R / S);
    if (std::ranges::find(on_device, true) != on_device.end() || program_->tensor_layers)
        gb.write_rows(batch, detail::gpu_attention_tiled());
    gb.saved.resize(L);
    std::vector<int> pattern_slot(L, -1);          // ... and the pattern a hook edited, if one did
    auto use_attn_slots = [&](int64_t l) {
        if (on_device[l]) gb.use(attn_of(l));
        else gb.use({kQ, kK, kV, kQn, kKn, kQr, kKr, kZ, -1});
    };
    // Each segment's attention inputs (after qk_norm and RoPE), pattern, and projections before qk_norm.
    struct SegAttn {
        Tensor q, k, v, pattern, q0, k0, v0;
        detail::KVGrads pending;
    };
    std::vector<std::vector<SegAttn>> saved(L);
    std::vector<detail::RowBatch> host;
    if (program_->shared_kv && std::ranges::find(on_device, false) != on_device.end()) {
        host.resize(S);
        for (int64_t i = 0; i < S; ++i) {
            host[i].add(0, batch.len[i]);
            host[i].whole = true;
            host[i].decoder = std::make_shared<detail::DecoderInputs>();
            host[i].decoder->shared.resize(L);
        }
    }
    auto rows = [&](int slot, int64_t seg, int64_t width) {
        Tensor t({batch.len[seg], width});
        const float* src = s.data(slot) + batch.offset[seg] * width;
        std::copy_n(src, t.numel(), t.ptr());
        return t;
    };
    // Gradients the backward pass leaves in slots that later steps overwrite: copied on the GPU when wanted,
    // handed over at the end as run_with_gradients gives them.
    struct Kept {
        std::string name;
        int slot;
        int64_t width;
        GpuBlocks::View view;
        int64_t D;
        Shape whole;  // View::Whole
    };
    std::vector<Kept> kept;
    gb.grad_at = [&](const std::string& name, int slot, int64_t width, int view, int64_t D) {
        if (!wanted(name)) return;
        const int dst = next_slot++;
        s.reserve(dst, R * width);
        s.copy(slot, dst, R * width);
        kept.push_back({name, dst, width, static_cast<GpuBlocks::View>(view), D, {}});
    };

    gb.grad_tensor = [&](const std::string& name, const detail::DeviceValue& value) {
        if (!wanted(name)) return;
        // SSA cotangents have their own slots and remain live until delivery.
        kept.push_back({name, value.slot, 0, GpuBlocks::View::Whole, 0, value.shape});
    };
    if (program_->side && wanted("hook_embed")) gb.dside = gb.recorder.allocate(R * program_->side * L);

    std::copy_n(x0.ptr(), R * d, s.reserve(layer_slots(0).x, R * d));
    use_attn_slots(0);
    gb.before_attention(0, layer_slots(0));
    if (!on_device[0]) gb.run();
    for (int64_t l = 0; l < L; ++l) {
        const auto& code = program_->blocks[l];
        const std::string p = layer_prefix(l) + "attn.";
        const int64_t H = code.heads, Hkv = code.kv_heads, D = code.width;
        if (on_device[l]) {
            int z = -1;
            if (code.has_attention()) {
                const AttnLayerSlots a = attn_of(l);
                gb.write_layer_inputs(l);
                const auto [q, k, v] = gb.save_attention(l, a);
                gb.attention_rows(l, q, k, 0, batch);
                if (hooks && hooks->matches(p + "hook_pattern")) {
                    if (hooks->changes(p + "hook_pattern")) pattern_slot[l] = next_slot++;
                    gb.pattern_hook(l, q, k, a.lse, v, a.z, pattern_slot[l]);
                }
                // The pullback reads the original z = P v.
                z = gb.at(p + "hook_z", a.z, H * D, GpuBlocks::View::RowsHeads, D, /*keep=*/true);
            }
            gb.after_attention(l, layer_slots(l), z);
            if (l + 1 < L) {
                use_attn_slots(l + 1);
                gb.before_attention(l + 1, layer_slots(l + 1));
            }
            gb.run();
            continue;
        }
        float* z = s.reserve(kZ, R * H * D);
        saved[l].resize(S);
        for (int64_t g = 0; g < S; ++g) {
            SegAttn& a = saved[l][g];
            const int64_t off = batch.offset[g], n = batch.len[g];
            // This segment's rows of the GPU buffers, read in place.
            const float* q2 = s.data(kQ) + off * H * D;
            const bool writer = code.source == l;
            const float* k2 = writer ? s.data(kK) + off * Hkv * D : nullptr;
            const float* v2 = writer ? s.data(kV) + off * Hkv * D : nullptr;
            if (!code.value_norm.empty()) a.v0 = detail::split_heads(v2, n, Hkv, D);
            if (code.qk_norm) {
                a.q0 = detail::split_heads(q2, n, H, D);
                if (writer) a.k0 = detail::split_heads(k2, n, Hkv, D);
            }
            Hooks keep;  // the caller's hooks, then captures of what they leave, for the backward pass
            if (hooks) keep.extend(*hooks);
            auto only = [](std::string name) { return [name](const std::string& n) { return n == name; }; };
            keep.add_capture(only(p + "hook_q"), [&](const std::string&, Tensor& t) { a.q = t; });
            keep.add_capture(only(p + "hook_k"), [&](const std::string&, Tensor& t) { a.k = t; });
            keep.add_capture(only(p + "hook_v"), [&](const std::string&, Tensor& t) { a.v = t; });
            keep.add_capture(only(p + "hook_pattern"), [&](const std::string&, Tensor& t) { a.pattern = t; });
            attend_into(l, q2, k2, v2, n, &keep, host.empty() ? nullptr : &host[g], z + off * H * D);
        }
        gb.after_attention(l, layer_slots(l));
        if (l + 1 < L) {
            use_attn_slots(l + 1);
            gb.before_attention(l + 1, layer_slots(l + 1));
        }
        gb.run();
    }

    // dF/d(hook_resid_post) of the last block, from dmetric's gradient on the logits.
    const int final_resid = layer_slots(L - 1).out;
    float* top = s.reserve(kTop, R * d);
    std::fill_n(top, R * d, 0.f);
    if (opt.logits) opt.logits->assign(static_cast<size_t>(S), Tensor());
    if (opt.all_rows) {
        // Every row: the final norm (hook_final among the hook points) and the unembedding on the GPU, the
        // gradient on the logits back through them there.
        const bool post = !program_->final_norm;
        const int fin_slot = next_slot++, fgrad = next_slot++;
        int fin = post ? final_resid : gb.norm("ln_final", cfg_, final_resid, fin_slot);
        fin = gb.at("hook_final", fin, d, GpuBlocks::View::Rows, 0, /*keep=*/fin == final_resid);
        const int lg = next_slot++;
        detail::record_unembed(s, fin, lg, R, unembed());
        gb.run();
        float* lp = s.data(lg);
        detail::final_softcap_(cfg_, lp, R * V);
        for (int64_t g = 0; g < S; ++g) {
            const int64_t off = batch.offset[g], n = batch.len[g];
            Tensor logits({n, V}, std::vector<float>(lp + off * V, lp + (off + n) * V));
            Tensor dl = dmetric(g, logits);
            detail::final_softcap_grad_(cfg_, logits, dl);
            std::copy_n(dl.ptr(), n * V, lp + off * V);  // the gradient takes the logits' place
            if (opt.logits) (*opt.logits)[static_cast<size_t>(g)] = std::move(logits);
        }
        s.reserve(fgrad, R * d);
        s.linear_t(lg, fgrad, R, unembed());
        gb.report("hook_final", fgrad, d);
        const int t = post ? fgrad : gb.norm_bwd("ln_final", cfg_, final_resid, fgrad, kTop);
        if (t != kTop) s.copy(t, kTop, R * d);
    } else if (const int64_t chunk = detail::gradient_unembed_rows(*this, S); chunk > 1) {
        // Each segment seeds just one row. Reuse one bounded vocabulary slot for logits and their
        // derivatives. The callbacks still see individual (1, V) tensors, in segment order.
        const int fin = next_slot++, lg = next_slot++;
        auto last = [&](int64_t g) { return batch.offset[g] + batch.len[g] - 1; };
        for (int64_t first = 0; first < S; first += chunk) {
            const int64_t n = std::min(chunk, S - first);
            Tensor x({n, d});
            for (int64_t i = 0; i < n; ++i)
                std::copy_n(s.data(final_resid) + last(first + i) * d, d, x.ptr() + i * d);
            std::ranges::copy(final_norm(x).data, s.reserve(fin, n * d));
            float* lp = detail::record_unembed(s, fin, lg, n, unembed());
            gb.run();  // gradient passes always keep float32 inputs, including with fp16 weights
            detail::final_softcap_(cfg_, lp, n * V);
            for (int64_t i = 0; i < n; ++i) {
                Tensor logits({1, V}, std::vector<float>(lp + i * V, lp + (i + 1) * V));
                Tensor dl = dmetric(first + i, logits);
                detail::final_softcap_grad_(cfg_, logits, dl);
                std::copy_n(dl.ptr(), V, lp + i * V);
                if (opt.logits) (*opt.logits)[first + i] = std::move(logits);
            }
            s.linear_t(lg, fin, n, unembed());
            gb.run();
            Tensor gr({n, d}, std::vector<float>(s.data(fin), s.data(fin) + n * d));
            if (program_->final_norm) gr = detail::norm_backward(*this, "ln_final", cfg_, x, gr);
            for (int64_t i = 0; i < n; ++i) std::copy_n(gr.ptr() + i * d, d, top + last(first + i) * d);
        }
    } else {  // only each segment's last row, from the CPU
        for (int64_t g = 0; g < S; ++g) {
            const int64_t r = batch.offset[g] + batch.len[g] - 1;
            Tensor x({1, d});
            std::copy(s.data(final_resid) + r * d, s.data(final_resid) + (r + 1) * d, x.ptr());
            Tensor logits = logits_from_final(final_norm(x));
            Tensor dl = dmetric(g, logits);
            detail::final_softcap_grad_(cfg_, logits, dl);
            Tensor gr = matmul(dl, unembed());
            if (program_->final_norm) gr = detail::norm_backward(*this, "ln_final", cfg_, x, gr);
            std::copy_n(gr.ptr(), d, top + r * d);
            if (opt.logits) (*opt.logits)[static_cast<size_t>(g)] = std::move(logits);
        }
    }

    auto g_post = [&](int64_t l) { return l == L - 1 ? static_cast<int>(kTop) : gslots(l + 1).resid_pre; };
    std::vector<GpuBlocks::Reported> rep(L);
    std::vector<int> base(L);
    std::vector<ActivationCache> out(S);
    const int dscore = next_slot++;  // scratch of the backward passes from an edited pattern
    // With gpu_attention, dL/dz alternates between two slots by layer: a run reads one layer's and
    // writes the next one's (Gpu::Seq::run may repeat a run).
    auto dz_slot = [&](int64_t l) { return on_device[l] && (l & 1) ? static_cast<int>(kDZ2) : static_cast<int>(kDZ); };
    gb.dzs = dz_slot(L - 1);
    base[L - 1] = gb.backward_before(program_->reverse.front(), layer_slots(L - 1), gslots(L - 1), g_post(L - 1), rep[L - 1]);
    if (!on_device[L - 1]) gb.run();
    for (const auto& vjp : program_->reverse) {
        const auto l = vjp.layer;
        const auto& code = program_->blocks[l];
        const std::string p = layer_prefix(l) + "attn.";
        const int64_t H = code.heads, Hkv = code.kv_heads, D = code.width;
        if (on_device[l]) {
            if (code.has_attention()) {
                const AttnLayerSlots a = attn_of(l);
                const bool want_pattern = S == 1 && wanted(p + "hook_pattern");
                gb.write_layer_inputs(l);
                int dp = -1;
                if (want_pattern || pattern_slot[l] >= 0) {
                    dp = next_slot++;
                    if (want_pattern)
                        kept.push_back({p + "hook_pattern", dp, 0, GpuBlocks::View::Whole, 0, Shape{H, R, R}});
                }
                if (pattern_slot[l] < 0 && want_pattern) {
                    s.reserve(dp, H * R * R);
                    s.attention_dpattern(dz_slot(l), gb.saved[l].v, dp, gb.attn_shape(l, 0));
                }
                gb.attention_backward(vjp, a, dz_slot(l), pattern_slot[l], dp, dscore);
                gb.backward_after(vjp, layer_slots(l), gslots(l), base[l]);
            }
            if (l > 0) {
                gb.dzs = dz_slot(l - 1);
                base[l - 1] =
                    gb.backward_before(program_->reverse[L - l], layer_slots(l - 1), gslots(l - 1), g_post(l - 1), rep[l - 1]);
            }
            gb.run();
            continue;
        }
        float* dq = s.reserve(kDQ, R * H * D);
        float* dk = s.reserve(kDK, R * Hkv * D);
        float* dv = s.reserve(kDV, R * Hkv * D);
        for (int64_t g = 0; g < S; ++g) {
            const SegAttn& a = saved[l][g];
            const int64_t off = batch.offset[g], n = batch.len[g];
            // dF/dz of this segment, straight from its GPU buffer.
            Tensor dzg({n, H * D}, std::vector<float>(s.data(kDZ) + off * H * D, s.data(kDZ) + (off + n) * H * D));
            auto& owner = saved[code.source][g];
            auto* shared = program_->blocks[code.source].shared ? &owner.pending : nullptr;
            auto ag = detail::attention_backward(*this, l, dzg, a.q, owner.k, owner.v, a.pattern, &a.q0, &a.k0, &a.v0,
                                                 shared);
            for (auto [name, t] : {std::pair{"hook_pattern", &ag.pattern}, std::pair{"hook_q", &ag.q},
                                   std::pair{"hook_k", &ag.k}, std::pair{"hook_v", &ag.v}})
                if (!t->empty() && wanted(p + name)) out[g][p + name] = std::move(*t);
            std::copy_n(ag.q_proj.ptr(), n * H * D, dq + off * H * D);
            if (code.source != l) continue;
            std::copy_n(ag.k_proj.ptr(), n * Hkv * D, dk + off * Hkv * D);
            std::copy_n(ag.v_proj.ptr(), n * Hkv * D, dv + off * Hkv * D);
        }
        gb.backward_after(vjp, layer_slots(l), gslots(l), base[l]);
        if (l > 0) {
            gb.dzs = dz_slot(l - 1);
            base[l - 1] = gb.backward_before(program_->reverse[L - l], layer_slots(l - 1), gslots(l - 1), g_post(l - 1),
                                             rep[l - 1]);
        }
        gb.run();
    }

    auto put = [&](const std::string& name, int slot) {
        if (slot < 0 || !wanted(name)) return;
        for (int64_t g = 0; g < S; ++g) out[g][name] = rows(slot, g, d);
    };
    for (int64_t l = 0; l < L; ++l) {
        const std::string p = layer_prefix(l);
        put(p + "hook_resid_pre", gslots(l).resid_pre);
        put(p + "hook_resid_post", g_post(l));
        put(p + "hook_resid_mid", rep[l].mid);
        put(p + "hook_attn_out", rep[l].attn_out);
        put(p + "hook_mlp_out", rep[l].mlp_out);
    }
    const int embedding = gb.embedding_backward(gslots(0).resid_pre, x0);
    if (gb.dside >= 0) gb.run();
    put("hook_embed", embedding);
    if (program_->position) put("hook_pos_embed", gslots(0).resid_pre);
    for (const Kept& k : kept) {
        const float* src = s.data(k.slot);
        for (int64_t g = 0; g < S; ++g) {
            const int64_t off = batch.offset[g], n = batch.len[g];
            if (k.view == GpuBlocks::View::Whole && S > 1) {
                // Named tensor observations are rows-first, except for raw
                // attention (heads, rows, width) and its packed square pattern.
                const bool pattern = k.name.ends_with(".attn.hook_pattern");
                const bool heads = pattern || k.name.ends_with(".attn.hook_q") || k.name.ends_with(".attn.hook_k") ||
                                   k.name.ends_with(".attn.hook_v");
                auto shape = k.whole;
                shape[heads ? 1 : 0] = n;
                if (pattern) shape[2] = n;
                Tensor t(shape);
                if (!heads) std::copy_n(src + off * t.numel() / n, t.numel(), t.ptr());
                else
                    for (int64_t h = 0; h < shape[0]; ++h) {
                        if (!pattern)
                            std::copy_n(src + (h * R + off) * shape[2], n * shape[2], t.ptr() + h * n * shape[2]);
                        else
                            for (int64_t r = 0; r < n; ++r)
                                std::copy_n(src + ((h * R + off + r) * R + off), n, t.ptr() + (h * n + r) * n);
                    }
                out[g][k.name] = std::move(t);
                continue;
            }
            const float* a = src + off * k.width;
            out[g][k.name] = k.view == GpuBlocks::View::Whole
                                 ? Tensor(k.whole, std::vector<float>(src, src + shape_numel(k.whole)))
                                 : GpuBlocks::view_of(a, n, k.width, k.view, k.D);
        }
    }
    return out;
}

// run_with_gradients on the GPU (grad.cpp asks first), where a single pass of the tokens would run there: one
// sequence through gradients_rows with the caller's hooks and requested logits. Embeddings are made on the CPU.
bool detail::gradients_on_gpu(const TransformerModel& m, const Tokens& tokens,
                              const std::function<Tensor(const Tensor&)>& dlogits, ActivationCache& grads,
                              const NameFilter& filter, ActivationCache* acts, const Hooks* hooks, Tensor& logits,
                              bool last_only) {
    const int64_t T = std::ssize(tokens);
    detail::Gpu* g = T ? detail::single_pass_gpu(m, 0, T, true) : nullptr;
    if (!g) return false;
    Hooks all;  // the caller's hooks, then (acts) a capture of every activation they leave
    if (hooks) all.extend(*hooks);
    ActivationCache cache;
    if (acts) all.add_capture(nullptr, [&cache](const std::string& name, Tensor& t) { cache[name] = t; });
    const Hooks* h = hooks || acts ? &all : nullptr;
    const Tensor x0 = m.embed(tokens, h);
    detail::RowBatch rb;
    rb.gpu = g;
    rb.add(0, T);
    rb.whole = true;
    if (m.has_per_layer_inputs()) {
        rb.decoder = std::make_shared<DecoderInputs>();
        const Segment seg{.len = T, .tokens = &tokens};
        rb.decoder->prepare(m, rb, x0, {&seg, 1});
    }
    detail::GradientOptions opt;
    opt.hooks = h;
    opt.all_rows = !last_only;
    std::vector<Tensor> lg;
    opt.logits = &lg;
    std::vector<ActivationCache> out =
        m.gradients_rows(x0, rb, [&](int64_t, const Tensor& l) { return dlogits(l); }, filter, opt);
    grads = std::move(out.at(0));
    if (acts) *acts = std::move(cache);
    logits = std::move(lg.at(0));
    return true;
}

// One forward pass of copies of the sequence (kPullBackRows rows), every activation the backward pass reads kept on
// the GPU; then one backward pass per group of directions, a copy each, from the last block's output down to the
// lowest layer asked for. Each backward pass is one submission, and the GPU sums each layer's gradient over the
// positions, so only (copies, d_model) values a layer come back.
bool detail::pull_back_on_gpu(const TransformerModel& m, const Tokens& tokens, const Tensor& U, int64_t first,
                              int64_t last, const std::vector<int64_t>& layers, float scale, std::vector<Tensor>& into,
                              const PullBackOptions& opt) {
    const int64_t T = std::ssize(tokens), N = U.shape[0], d = m.cfg().d_model, L = m.cfg().n_layers;
    Gpu* gpu = pull_back_gpu(m, N * T);
    if (!gpu) return false;
    const int64_t C = std::min(N, std::max<int64_t>(1, kPullBackRows / T)), R = C * T;
    const int64_t bottom = *std::ranges::min_element(layers);
    RowBatch batch;
    batch.gpu = gpu;
    for (int64_t c = 0; c < C; ++c) batch.add(0, T);

    Gpu::Seq s(*gpu);
    GpuBlocks gb{m, s, R, d};
    gb.batch = &batch;
    gb.in_place = true;
    int& next_slot = gb.next;
    next_slot = saved_slots(L - 1).out + 1;
    const PassSlots ps(m, next_slot);
    const int inputs = next_slot;  // each layer's RoPE frequencies and ALiBi slopes: no run waits to rewrite them
    next_slot += 2 * static_cast<int>(L);
    const int sums = next_slot;  // each layer's summed gradients
    next_slot += static_cast<int>(layers.size());
    auto layer_inputs = [&](int64_t l) {
        gb.inv_freq = inputs + 2 * static_cast<int>(l);
        gb.slopes = gb.inv_freq + 1;
    };
    const Tensor e = m.embed(tokens);
    float* x0 = s.reserve(ps.layer(0).x, R * d);
    for (int64_t c = 0; c < C; ++c) std::copy_n(e.ptr(), T * d, x0 + c * T * d);
    gb.write_rows(batch, gpu_attention_tiled());
    if (m.has_per_layer_inputs()) {
        batch.decoder = std::make_shared<DecoderInputs>();
        std::vector<Segment> segments(C);
        for (auto& seg : segments) {
            seg.len = T;
            seg.tokens = &tokens;
        }
        batch.decoder->prepare(m, batch, Tensor({R, d}, std::vector<float>(x0, x0 + R * d)), segments);
    }
    gb.saved.resize(L);
    for (int64_t l = 0; l < L; ++l) {
        const AttnLayerSlots a = ps.attn(l);
        gb.use(a);
        layer_inputs(l);
        gb.write_layer_inputs(l);
        gb.before_attention(l, ps.layer(l));
        if (block_program(m, l).has_attention()) gb.save_attention(l, a);
        gb.after_attention(l, ps.layer(l));
    }
    gb.run();

    gb.fp16 = opt.fp16;
    float* top = s.reserve(kTop, R * d);
    for (size_t i = 0; i < layers.size(); ++i) s.reserve(sums + static_cast<int>(i), C * d);
    std::vector<GpuBlocks::Reported> rep(static_cast<size_t>(L));
    const int scratch = next_slot;
    for (int64_t n0 = 0; n0 < N; n0 += C) {
        next_slot = scratch;
        gb.pending.clear();
        const int64_t n = std::min(C, N - n0);
        std::fill_n(top, R * d, 0.f);
        for (int64_t c = 0; c < n; ++c)
            for (int64_t t = first; t < last; ++t) std::copy_n(U.ptr() + (n0 + c) * d, d, top + (c * T + t) * d);
        for (const auto& vjp : Executable::get(m).reverse) {
            const auto l = vjp.layer;
            const int g = l == L - 1 ? static_cast<int>(kTop) : ps.scratch_grads(l + 1).resid_pre;
            for (size_t i = 0; i < layers.size(); ++i)
                if (layers[i] == l) s.segment_sum(g, sums + static_cast<int>(i), C, T, first, last, d);
            if (l == bottom) break;
            const GradSlots gs = ps.scratch_grads(l);
            gb.dzs = l & 1 ? kDZ2 : kDZ;
            layer_inputs(l);
            const int base = gb.backward_before(vjp, ps.layer(l), gs, g, rep[static_cast<size_t>(l)]);
            if (!block_program(m, l).has_attention()) continue;
            gb.attention_backward(vjp, ps.attn(l), gb.dzs);
            gb.backward_after(vjp, ps.layer(l), gs, base);
        }
        gb.run();
        for (size_t i = 0; i < layers.size(); ++i) {
            const float* y = s.data(sums + static_cast<int>(i));
            float* out = into[i].ptr() + n0 * d;
            for (int64_t j = 0; j < n * d; ++j) out[j] += scale * y[j];
        }
    }
    return true;
}

}  // namespace tfi
