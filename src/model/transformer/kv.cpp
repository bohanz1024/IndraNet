#include "model/transformer/kv.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <format>
#include <string_view>

#include "model/transformer/binding.h"
#include "model/transformer/execution.h"
#include "model/transformer/placement.h"
#include "support/half.h"
#include "support/hardware.h"
#include "support/settings.h"

namespace tfi {

// Keys or values rounded to fp16 values in place, clamped to fp16's finite range: what a KV cache kept in
// fp16 holds (as the GPU's round_half does).
void detail::round_kv(std::span<float> data) {
    for (float& v : data) v = detail::half_to_float(detail::float_to_half(std::clamp(v, -65504.f, 65504.f)));
}
namespace {
// Which layer's keys or values a hook point name is ("blocks.<l>.attn.hook_k" / "hook_v"), read from the
// name without building strings (every pass of a cached step asks at each hook point); layer -1: neither.
struct KVHook {
    int64_t layer = -1;
    bool value = false;
};
KVHook kv_hook(std::string_view n) {
    const bool value = n.ends_with(".attn.hook_v");
    if (!value && !n.ends_with(".attn.hook_k")) return {};
    return {detail::hook_layer(n), value};
}

void add_kv_rounding(Hooks& h, int64_t layers) {
    h.add_filter(
        [layers](const std::string& n) {
            const int64_t l = kv_hook(n).layer;
            return l >= 0 && l < layers;
        },
        [](const std::string&, Tensor& a) { detail::round_kv(a.data); });
}

// Slots keep layer indexing stable even for stateless blocks and shared readers.
bool owns_kv(const auto& slot) { return slot.H && slot.alias < 0; }

// Floats a KV slot needs for n values: n, or for fp16 values half that.
int64_t kv_floats(bool half, int64_t n) { return half ? (n + 1) / 2 : n; }
// Both mirrors and a replacement Metal allocation store the same head-major
// elements. Copy live rows with their original precision and independent strides.
template <class T>
void copy_rows(T* dst, int64_t dst_stride, const T* src, int64_t src_stride, int64_t heads, int64_t width, int64_t n) {
    for (int64_t h = 0; h < heads; ++h)
        std::copy_n(src + h * src_stride * width, n * width, dst + h * dst_stride * width);
}

}  // namespace

KVCache::KVCache(const KVCache& o) {
    o.sync_cpu();
    k_ = o.k_;
    v_ = o.v_;
    len_ = cpu_len_ = o.len_;
    valid_ = o.valid_;
    stale_from_ = o.stale_from_;
    half_ = o.half_;
}

KVCache& KVCache::operator=(const KVCache& o) {
    if (this == &o) return *this;
    o.sync_cpu();
    k_ = o.k_;
    v_ = o.v_;
    len_ = cpu_len_ = o.len_;
    valid_ = o.valid_;
    stale_from_ = o.stale_from_;
    half_ = o.half_;
    gpu_.reset();
    region_ = gpu_len_ = 0;
    return *this;
}

void KVCache::clear() {
    k_.clear();
    v_.clear();
    len_ = valid_ = cpu_len_ = gpu_len_ = 0;  // the GPU's buffers stay, for the next sequence
}

void KVCache::truncate(int64_t n) {
    if (n < 0 || n > len_) throw std::out_of_range(std::format("KVCache::truncate: {} is not in 0..{}", n, len_));
    if (n == 0) return clear();
    len_ = n;  // later positions are overwritten as the sequence continues, on either side
    valid_ = std::min(valid_, n);
    cpu_len_ = std::min(cpu_len_, n);
    gpu_len_ = std::min(gpu_len_, n);
}

void KVCache::invalidate(int64_t pos, int64_t layer) {
    stale_from_ = valid_ == len_ ? layer : std::min(stale_from_, layer);
    valid_ = pos;
}

void KVCache::shapes(const TransformerModel& m) {
    if (!k_.empty()) return;
    for (int64_t l = 0; l < m.cfg().n_layers; ++l) {
        const auto& b = detail::block_program(m, l);
        Store slot{.H = b.kv_heads, .D = b.width, .alias = b.source == l ? -1 : b.source};
        k_.push_back(slot);
        v_.push_back(std::move(slot));
    }
}

// Limit geometric spare capacity, never the live prefix or an explicit
// reservation. Once over budget, grow in smaller geometric increments.
static int64_t bounded_growth(int64_t need, int64_t target, int64_t budget) {
    if (budget <= 0 || target <= budget) return target;
    return std::min(target, std::max(budget, need + std::max<int64_t>(1, need / 8)));
}

void KVCache::reserve_cpu(int64_t n) const {
    int64_t budget = 0;
    if (const auto p = detail::profile(); p && p->memory_budget) {
        int64_t size = 0;
        for (const auto& k : k_)
            if (owns_kv(k)) size += k.H * k.D * (half_ ? 4 : 8);
        if (size) budget = std::max<int64_t>(1, p->memory_budget / size);
    }
    for (int pass = 0; pass < 2; ++pass)
        for (Store& t : pass ? v_ : k_) {
            if (!owns_kv(t) || n <= t.cap) continue;
            // geometrically, with room after a prompt, so that appending one position at a time stays linear
            const auto grown = bounded_growth(n, std::max(n + std::max<int64_t>(16, n / 2), 2 * t.cap), budget);
            auto regrow = [&](auto& old) {
                std::remove_reference_t<decltype(old)> g(static_cast<size_t>(t.H * grown * t.D));
                for (int64_t h = 0; h < t.H; ++h)
                    std::copy(old.begin() + h * t.cap * t.D, old.begin() + (h * t.cap + cpu_len_) * t.D,
                              g.begin() + h * grown * t.D);
                old = std::move(g);
            };
            if (half_) regrow(t.h);
            else regrow(t.f);
            t.cap = grown;
        }
}

void KVCache::put(Store& s, const Tensor& src, int64_t offset, int64_t n, int64_t at) const {
    for (int64_t h = 0; h < s.H; ++h) {
        const float* from = src.ptr() + (h * src.shape[1] + offset) * s.D;
        const int64_t to = (h * s.cap + at) * s.D;
        if (half_) detail::floats_to_halves(from, s.h.data() + to, n * s.D);  // fp16 values already (add_kv_rounding)
        else std::copy_n(from, n * s.D, s.f.data() + to);
    }
}

detail::KVRef KVCache::ref(int64_t layer, bool values) const {
    const auto alias = k_.at(layer).alias;
    if (alias >= 0) layer = alias;
    const Store& s = (values ? v_ : k_).at(static_cast<size_t>(layer));
    detail::KVRef r;
    if (half_) r.h = s.h.data();
    else r.f = s.f.data();
    r.H = s.H;
    r.T = s.cap;
    r.D = s.D;
    return r;
}

int64_t KVCache::clamped() const {
    if (!half_ || len_ == 0) return 0;
    // GPU buffers are shared and the forward pass has completed. Scan the live
    // region in place so a warning check never has to allocate a CPU mirror.
    const bool on_gpu = cpu_len_ < len_;
    if (on_gpu && (!gpu_ || gpu_len_ < len_)) throw std::logic_error("KVCache: positions held on neither side");
    const int64_t base = on_gpu ? gpu_->base(region_) : 0;
    int64_t n = 0;
    for (size_t l = 0; l < k_.size(); ++l) {
        const auto& s = k_[l];
        if (!owns_kv(s)) continue;
        const int64_t stride = on_gpu ? gpu_->positions() : s.cap;
        const auto* k = on_gpu ? reinterpret_cast<const uint16_t*>(gpu_->layers[l].k->data()) : s.h.data();
        const auto* v = on_gpu ? reinterpret_cast<const uint16_t*>(gpu_->layers[l].v->data()) : v_[l].h.data();
        for (const uint16_t* data : {k, v})
            for (int64_t h = 0; h < s.H; ++h) {
                const uint16_t* p = data + (h * stride + base) * s.D;
                for (int64_t i = 0; i < len_ * s.D; ++i) n += (p[i] & 0x7fff) == 0x7bff;  // +-65504
            }
    }
    return n;
}

void KVCache::sync_cpu() const {
    if (cpu_len_ >= len_) return;
    if (!gpu_ || gpu_len_ < len_) throw std::logic_error("KVCache: positions held on neither side");
    reserve_cpu(len_);
    const int64_t Tp = gpu_->positions(), base = gpu_->base(region_);
    for (size_t l = 0; l < k_.size(); ++l) {
        if (!owns_kv(k_[l])) continue;
        auto download = [&](Store& dst, const detail::Gpu::Buffer& src) {
            const auto at = (base + cpu_len_) * dst.D, to = cpu_len_ * dst.D;
            if (half_)
                copy_rows(dst.h.data() + to, dst.cap, reinterpret_cast<const uint16_t*>(src.data()) + at, Tp,
                          dst.H, dst.D, len_ - cpu_len_);
            else
                copy_rows(dst.f.data() + to, dst.cap, src.data() + at, Tp, dst.H, dst.D, len_ - cpu_len_);
        };
        download(k_[l], *gpu_->layers[l].k);
        download(v_[l], *gpu_->layers[l].v);
    }
    cpu_len_ = len_;
}

namespace {
std::atomic<int> g_check_kv{-1};  // -1: TFI_CHECK_KV decides
}  // namespace

void detail::set_check_kv(bool on) { g_check_kv = on ? 1 : 0; }
void detail::set_kv_side_by_side(int64_t values) {
    if (values > 0) set_knob(Knob::kv_side_by_side, static_cast<double>(values));
    else reset_knob(Knob::kv_side_by_side);
}

void KVCache::check() const {
    if (g_check_kv.load() < 0) {
        const char* e = std::getenv("TFI_CHECK_KV");
        g_check_kv = e && *e && std::string(e) != "0" ? 1 : 0;
    }
    if (g_check_kv.load() == 0) return;
    if (valid_ > len_ || cpu_len_ > len_ || gpu_len_ > len_ || std::max(cpu_len_, gpu_len_) != len_)
        throw std::logic_error(
            std::format("KVCache: up-to-date prefixes {} (CPU), {} (GPU) for {} positions", cpu_len_, gpu_len_, len_));
    const int64_t both = std::min(cpu_len_, gpu_len_);
    if (!gpu_ || both == 0) return;
    const int64_t Tp = gpu_->positions(), base = gpu_->base(region_);
    for (size_t l = 0; l < k_.size(); ++l) {
        if (!owns_kv(k_[l])) continue;
        const int64_t H = k_[l].H, c = k_[l].cap, D = k_[l].D;
        for (int64_t h = 0; h < H; ++h) {
            const int64_t from = (h * Tp + base) * D, to = h * c * D, n = both * D;
            bool same;
            if (gpu_->half) {  // bit for bit
                const uint16_t* gk = reinterpret_cast<const uint16_t*>(gpu_->layers[l].k->data()) + from;
                const uint16_t* gv = reinterpret_cast<const uint16_t*>(gpu_->layers[l].v->data()) + from;
                same = std::equal(gk, gk + n, k_[l].h.data() + to) && std::equal(gv, gv + n, v_[l].h.data() + to);
            } else {
                const float* gk = gpu_->layers[l].k->data() + from;
                const float* gv = gpu_->layers[l].v->data() + from;
                same = std::equal(gk, gk + n, k_[l].f.data() + to) && std::equal(gv, gv + n, v_[l].f.data() + to);
            }
            if (!same) throw std::logic_error(std::format("KVCache: the CPU and GPU copies differ in layer {}", l));
        }
    }
}

Tensor KVCache::read(int64_t layer, bool values) const {
    sync_cpu();
    if (layer < 0 || layer >= std::ssize(k_))
        throw std::out_of_range(
            std::format("KVCache: no layer {}{}", layer, (k_.empty() ? " (the cache is empty)" : "")));
    if (!k_[layer].H) throw std::invalid_argument(std::format("KVCache: layer {} has no keys or values", layer));
    const detail::KVRef r = ref(layer, values);
    Tensor out({r.H, len_, r.D});
    for (int64_t h = 0; h < r.H; ++h) {  // positions [0, len_) of each head, as float32 (fp16 values widened exactly)
        if (r.h) detail::halves_to_floats(r.h + h * r.T * r.D, out.ptr() + h * len_ * r.D, len_ * r.D);
        else std::copy(r.f + h * r.T * r.D, r.f + (h * r.T + len_) * r.D, out.ptr() + h * len_ * r.D);
    }
    return out;
}
Tensor KVCache::keys(int64_t layer) const { return read(layer, false); }
Tensor KVCache::values(int64_t layer) const { return read(layer, true); }

void KVCache::prefix_refs(std::vector<detail::LayerKV>& layers) const {
    sync_cpu();
    if (!len_) return;
    layers.resize(k_.size());
    for (int64_t l = 0; l < std::ssize(k_); ++l)
        if (k_[l].H) layers[l] = {ref(l, false), ref(l, true)};
}

void TransformerModel::check_cache(const KVCache& cache) const {
    const int64_t L = cfg_.n_layers;
    if (cache.len_) {  // the cache must be this model's: a tensor per layer, each with the layer's heads
        bool ok = std::ssize(cache.k_) == L;
        for (int64_t l = 0; ok && l < L; ++l)
            ok = cache.k_[l].H == program_->blocks[l].kv_heads && cache.k_[l].D == program_->blocks[l].width &&
                 cache.k_[l].alias == (kv_source(l) == l ? -1 : kv_source(l));
        if (!ok) throw std::invalid_argument("forward_cached: the cache holds another model's keys and values");
    }
    // fp16 values for a model with fp16 weights; a cache keeps the precision of its first step.
    const bool half = format_ == WeightFormat::fp16;
    if ((cache.len_ || !cache.k_.empty()) && cache.half_ != half)
        throw std::invalid_argument(
            std::format("forward_cached: the cache holds {} keys and values; this model's are {}",
                        (cache.half_ ? "fp16" : "float32"), (half ? "fp16" : "float32")));
}

namespace detail {

void Forward::use(KVCache& cache, StateUpdate update) {
    caches = {&cache, 1};
    storage = &cache.gpu_;
    rows.state.update = update;
}

void Forward::use(KVBatch& batch, StateUpdate update) {
    caches = batch.caches_;
    storage = &batch.gpu_;
    if (update == StateUpdate::discard) prepare = batch.prepare_.get();
    room = batch.room_;
    rows.state.update = update;
}

void LayerKV::check_fp32(int64_t heads, int64_t width) const {
    if (!k.f || !v.f || k.H != heads || k.D != width || v.H != k.H || v.T != k.T || v.D != k.D)
        throw std::invalid_argument("forward: prefix keys / values must be float32 (Hkv, T, D) for every layer");
}

std::shared_ptr<GpuKV> Forward::allocate(const TransformerModel& m, std::vector<int64_t> starts, bool half,
                                         int64_t first) {
    auto device = std::make_shared<GpuKV>();
    device->gpu = m.gpu_.gpu;
    device->half = half;
    device->starts = std::move(starts);
    device->layers.resize(m.cfg().n_layers);
    for (int64_t reader = first; reader < m.cfg().n_layers; ++reader) {
        const int64_t l = m.kv_source(reader);
        if (device->layers[l].k) continue;
        const auto& block = block_program(m, l);
        if (!block.kv_heads) continue;
        const int64_t n = kv_floats(half, block.kv_heads * device->positions() * block.width);
        device->layers[l] = {device->gpu->buffer(n), device->gpu->buffer(n)};
    }
    return device;
}

std::shared_ptr<GpuKV> Forward::observed(const TransformerModel& m, std::span<const LayerKV> prefix, int64_t first) {
    if (std::ssize(prefix) != m.cfg().n_layers) throw std::invalid_argument("run_job: invalid baseline layer count");
    int64_t T = 0;
    for (int64_t l = first; l < m.cfg().n_layers; ++l) {
        const auto& block = block_program(m, l);
        if (!block.kv_heads) continue;
        const auto& pair = prefix[block.source];
        pair.check_fp32(block.kv_heads, block.width);
        if (!T) T = pair.k.T;
        if (pair.k.T != T || T <= 0) throw std::invalid_argument("run_job: inconsistent baseline lengths");
    }
    // Observations are float32 even for half-weight models. They already have the
    // device's head-major layout, and live rows must not acquire cache rounding.
    auto device = allocate(m, {0, T}, false, first);
    for (int64_t l = 0; l < m.cfg().n_layers; ++l) {
        if (!device->layers[l].k) continue;  // a reader can use an owner before first
        const auto& [k, v] = prefix[l];
        const int64_t n = k.H * T * k.D;
        std::copy_n(k.f, n, device->layers[l].k->data());
        std::copy_n(v.f, n, device->layers[l].v->data());
    }
    return device;
}

// Single and batched device copies have the same regions, upload rules and validity.
// Reserve the full batch (including sequences sitting this pass out), upload only active histories.
void Forward::prepare_device(std::span<const int64_t> need, bool fresh) {
    auto& device = *storage;
    if (!need.empty()) {
        int64_t budget = 0;
        if (const auto p = profile(); p && p->memory_budget) {
            int64_t size = 0;
            for (const auto& b : Executable::get(m).blocks)
                if (b.source == b.layer) size += b.kv_heads * b.width * (rows.fp16 ? 4 : 8);
            if (size) budget = std::max<int64_t>(1, p->memory_budget / size / std::ssize(need));
        }
        std::vector<int64_t> starts{0};
        for (size_t i = 0; i < need.size(); ++i) {
            const int64_t n = need[i], hint = i < room.size() ? room[i] : 0;
            int64_t cap = hint >= n ? hint : n + std::max<int64_t>(256, n / 2);
            if (!fresh) cap = std::max(cap, (kind == Kind::sequence ? 2 : 1) * device->room(i));
            if (hint < n) {
                cap = bounded_growth(n, cap, budget);
                if (!fresh) cap = std::max(cap, device->room(i));
            }
            starts.push_back(starts.back() + cap);
        }
        // Metal buffers are host-visible. Move the device-valid prefix directly
        // into its new region, including inactive streams and physical stale tails.
        // Keep the old storage pinned until every allocation and copy succeeds.
        auto next = allocate(m, std::move(starts), rows.fp16, 0);
        for (size_t i = 0; i < caches.size(); ++i) {
            const auto& c = caches[i];
            if (!c.gpu_len_) continue;
            m.check_cache(c);
            const auto& old = *c.gpu_;
            for (size_t l = 0; l < c.k_.size(); ++l) {
                const auto& t = c.k_[l];
                if (!owns_kv(t)) continue;
                auto move = [&](Gpu::Buffer& dst, const Gpu::Buffer& src) {
                    const auto to = next->base(i) * t.D, at = old.base(c.region_) * t.D;
                    if (next->half)
                        copy_rows(reinterpret_cast<uint16_t*>(dst.data()) + to, next->positions(),
                                  reinterpret_cast<const uint16_t*>(src.data()) + at, old.positions(),
                                  t.H, t.D, c.gpu_len_);
                    else
                        copy_rows(dst.data() + to, next->positions(), src.data() + at, old.positions(),
                                  t.H, t.D, c.gpu_len_);
                };
                move(*next->layers[l].k, *old.layers[l].k);
                move(*next->layers[l].v, *old.layers[l].v);
            }
        }
        device = std::move(next);
        for (size_t i = 0; i < caches.size(); ++i) {
            caches[i].gpu_ = device;
            caches[i].region_ = i;
        }
    }
    for (const Segment& s : segments) {
        KVCache& c = caches[s.source];
        if (c.gpu_len_ == c.len_) continue;
        // A repair also needs the position itself at unchanged earlier layers, and any later
        // rows retained for replay. Whenever the GPU lacks rows, the CPU has all of them.
        for (int64_t l = 0; l < m.cfg().n_layers; ++l) {
            if (!owns_kv(c.k_[l])) continue;
            auto upload = [&](Gpu::Buffer& buffer, const KVCache::Store& src) {
                const auto to = (device->base(s.source) + c.gpu_len_) * src.D, at = c.gpu_len_ * src.D;
                if (device->half)
                    copy_rows(reinterpret_cast<uint16_t*>(buffer.data()) + to, device->positions(), src.h.data() + at,
                              src.cap, src.H, src.D, c.len_ - c.gpu_len_);
                else
                    copy_rows(buffer.data() + to, device->positions(), src.f.data() + at, src.cap,
                              src.H, src.D, c.len_ - c.gpu_len_);
            };
            upload(*device->layers[l].k, c.k_[l]);
            upload(*device->layers[l].v, c.v_[l]);
        }
        c.gpu_len_ = c.len_;
    }
    rows.state.device = device;
}

// Select placement before adding storage hooks. A first step with an arbitrary pattern hook
// can still be a whole pass. Later such steps use rectangular attention on the CPU.
void Forward::prepare_state(Hooks& hooks) {
    const bool single = kind == Kind::sequence;
    const int64_t L = m.cfg().n_layers;
    bool pattern = false;
    for (int64_t l = 0; single && l < L && !hooks.empty() && !pattern; ++l)
        pattern = hooks.matches_unmasked(layer_prefix(l) + "attn.hook_pattern");
    const bool fresh = single && caches.front().empty();

    // Only preparing the mirrors mutates a shared prefix. Callbacks, GPU recording,
    // execution and capture delivery all run outside this lock.
    std::unique_lock<std::mutex> lock;
    if (prepare) lock = std::unique_lock(*prepare);
    std::vector<int64_t> need;
    bool replace = false;
    auto plan_storage = [&](Gpu* gpu) {
        const auto& device = *storage;
        replace = !device || device->gpu.get() != gpu || device->half != rows.fp16 ||
                  device->starts.size() != caches.size() + 1;
        for (const KVCache& c : caches) need.push_back(c.len_);
        if (rows.state.update == StateUpdate::append)
            for (const Segment& s : segments) need[s.source] += s.len;
        if (replace) return;
        for (size_t i = 0; i < need.size(); ++i)
            if (need[i] > device->room(i)) return;
        need.clear();  // reuse all regions
    };
    CacheTraffic traffic;
    const bool measured = !fresh && !pattern && storage && profile();
    if (measured) {
        plan_storage(m.has_gpu() ? m.gpu() : nullptr);
        // A repair can read only an early prefix, but both mirrors synchronize
        // to len_. Suffix branches with the same source pay for that copy once.
        std::vector<bool> seen(caches.size());
        for (const auto& s : segments) {
            traffic.resident |= s.start > 0;
            if (seen[s.source]) continue;
            seen[s.source] = true;
            const auto& c = caches[s.source];
            traffic.upload += c.len_ - c.gpu_len_;
            traffic.download += c.len_ - c.cpu_len_;
        }
        // Growth copies device-valid rows once, even for inactive regions.
        if (!need.empty())
            for (const auto& c : caches) traffic.upload += c.gpu_len_;
        traffic.resident = traffic.resident && !traffic.upload;
    }
    const int64_t layer = segments.front().layer;
    rows.gpu = pattern ? nullptr : cached_pass_gpu(m, layer, rows, fresh, traffic);
    rows.fused = rows.gpu != nullptr;
    rows.round_kv = rows.fp16;
    if (rows.fused) {
        if (storage) {
            if (!measured) plan_storage(rows.gpu);
            prepare_device(need, replace);
        }
        return;
    }
    if (fresh) {
        rows.whole = true;
        rows.gpu = single_pass_gpu(m, layer, rows.rows());
    } else if (storage) {
        rows.cached = single;
        rows.state.host.resize(caches.size());
        for (const Segment& s : segments) {
            auto& prefix = rows.state.host[s.source];
            if (prefix.empty()) caches[s.source].prefix_refs(prefix);
        }
    }
    // Even a discarded suffix must attend to K/V at the cache's precision.
    if ((needs_resume_state(m) || Executable::get(m).tensor_layers) && !fresh &&
        (pattern || !gpu_attention_fits(m, layer) || !profile()))
        rows.gpu = single_pass_gpu(m, layer, rows.rows());
    if (rows.round_kv) add_kv_rounding(hooks, L);
    if (rows.state.update == StateUpdate::discard) return;
    k.resize(L);
    v.resize(L);
    hooks.add_capture(
        [first = segments.front().layer, L](const std::string& name) {
            const int64_t l = kv_hook(name).layer;
            return l >= first && l < L;
        },
        [this](const std::string& name, Tensor& act) {
            const KVHook kv = kv_hook(name);
            (kv.value ? v : k)[kv.layer] = act;
        });
}

void Forward::commit_state() {
    if (!storage) return;
    const StateUpdate update = rows.state.update;
    const int64_t first = segments.front().layer, L = m.cfg().n_layers;
    if (update == StateUpdate::discard) {
        std::unique_lock<std::mutex> lock;
        if (prepare) lock = std::unique_lock(*prepare);
        for (const Segment& s : segments) caches[s.source].check();
        return;
    }
    if (!rows.state.device) {
        // Validate every layer before making any part of the pass visible.
        for (int64_t l = first; l < L; ++l) {
            const auto& block = block_program(m, l);
            if (!block.kv_heads || block.source != l) continue;
            const Shape want{block.kv_heads, rows.rows_at(l), block.width};
            if (k[l].shape != want || v[l].shape != want)
                throw std::runtime_error(std::format("forward_cached: {}attn's keys or values are not {}",
                                                     layer_prefix(l), shape_str(want)));
        }
    }
    for (size_t i = 0; i < segments.size(); ++i) {
        const Segment& s = segments[i];
        KVCache& c = caches[s.source];
        c.shapes(m);
        const int64_t end = s.start + s.len;
        if (rows.state.device) {
            c.cpu_len_ = std::min(c.cpu_len_, s.start);
            c.gpu_len_ = std::max(c.len_, end);
        } else {
            c.reserve_cpu(end);
            for (int64_t l = s.layer; l < L; ++l) {
                if (!owns_kv(c.k_[l])) continue;
                c.put(c.k_[l], k[l], rows.offset[i], s.len, s.start);
                c.put(c.v_[l], v[l], rows.offset[i], s.len, s.start);
            }
            c.gpu_len_ = std::min(c.gpu_len_, s.start);
            c.cpu_len_ = std::max(c.len_, end);
        }
        if (update == StateUpdate::append) c.len_ = end;
        else if (!rows.state.device) c.invalidate(s.start, s.layer);
        c.valid_ = end;
        c.check();
    }
}

}  // namespace detail
}  // namespace tfi
