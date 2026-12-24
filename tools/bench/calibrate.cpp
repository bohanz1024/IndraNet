// Model-independent calibration. Only the explicit tfi_tune --calibrate
// command runs these workloads. It never writes the settings file.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unistd.h>

#include "backend/backend.h"
#include "model/transformer/attention.h"
#include "support/hardware.h"
#include "support/parallel.h"
#include "support/settings.h"
#include "tfi/json.h"

namespace {
using namespace tfi;
using namespace tfi::detail;
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point then) {
    return std::chrono::duration<double, std::micro>(Clock::now() - then).count();
}

struct Samples {
    bool quick;

    // Warm the pipelines and data pages, then use the median of several
    // independent runs. Keep the cold-start measurement separate.
    double operator()(auto&& run) const {
        run();
        std::vector<double> times;
        for (int i = 0; i < (quick ? 3 : 7); ++i) {
            const auto start = Clock::now();
            run();
            times.push_back(std::max(.001, elapsed(start)));
        }
        std::ranges::sort(times);
        return times[times.size() / 2];
    }

    int64_t choose(std::initializer_list<int64_t> candidates, auto&& cost) const {
        double best = std::numeric_limits<double>::infinity();
        int64_t winner = 0;
        for (auto n : candidates) {
            const double us = cost(n);
            if (us < .95 * best) best = us, winner = n;
        }
        return winner;
    }
};

void measure_cpu(Calibration& p, Samples time, const Weight& w32, const Weight& w16) {
    const auto& c = cpu_caps();
    const auto width = w32.shape.back();
    // Keep the amount copied fixed. Include join costs, as the job planner does.
    const int64_t n = time.quick ? 1 << 22 : 1 << 24;
    std::vector<float> src(n, .125f), dst(n);
    double best = std::numeric_limits<double>::infinity();
    for (auto workers : {int64_t(1), std::max<int64_t>(1, c.physical / 2), c.level0_cores, c.physical, c.logical}) {
        if (!workers || workers > c.logical || workers == p.workers) continue;
        set_num_threads(workers);
        const auto us = time([&] {
            parallel_for(workers, [&](int64_t i) {
                std::copy(src.data() + i * n / workers, src.data() + (i + 1) * n / workers,
                          dst.data() + i * n / workers);
            });
        });
        if (us < .95 * best) best = us, p.workers = workers;
    }
    p.cpu_gbps = 8. * n / (1000 * best);
    set_num_threads(p.workers);
    auto rate = [&](const Weight& w, int64_t rows) {
        const Tensor x({rows, width}, .1f);
        const auto us = time([&] { (void)linear(x, w); });
        return rows * w.numel() / (1000 * us);
    };
    auto rates = [&](const Weight& w) { return Rates{rate(w, 1), rate(w, 8), rate(w, 256)}; };
    p.cpu32 = rates(w32);
    p.cpu16 = rates(w16);

    constexpr int64_t D = 64;
    const auto rows = time.quick ? 256 : 512;
    const auto past = time.quick ? 1024 : 4096;
    const Tensor q({rows, D}, .2f);
    const auto k = Weight::fp16(Tensor({past, D}, .25f));
    Tensor probabilities({rows, past + rows}), z(q.shape);
    const HeadAttention head{D, .125f, 0, 0, 0};
    auto prefix = [&](int64_t count) {
        return time([&] {
            head.pattern(q.ptr(), count, past, {nullptr, k.f16()}, q.ptr(), probabilities.ptr(), past + count);
            head.apply(probabilities.ptr(), count, past, past + count, {nullptr, k.f16()}, q.ptr(), z.ptr(), D);
        });
    };
    set_knob(Knob::direct_query_rows, 0);
    p.prefix_tile = time.choose({512, 128, 1024}, [&](int tile) {
        set_knob(Knob::prefix_tile, tile);
        return prefix(32);
    });
    set_knob(Knob::prefix_tile, p.prefix_tile);
    for (int n : {1, 4, 8, 16, 32, 64}) {
        set_knob(Knob::direct_query_rows, 0);
        const auto tiled = prefix(n);
        set_knob(Knob::direct_query_rows, n);
        if (prefix(n) > 1.05 * tiled) break;
        p.direct_queries = n;
    }
    auto causal = [&](int block) {
        return time([&] {
            for (int pos = 0; pos < rows; pos += block) {
                const auto len = std::min(block, rows - pos);
                const auto* fresh = q.ptr() + pos * D;
                head.pattern(fresh, len, pos, {q.ptr()}, fresh, probabilities.ptr(), pos + len);
                head.apply(probabilities.ptr(), len, pos, pos + len, {q.ptr()}, fresh, z.ptr() + pos * D, D);
            }
        });
    };
    p.causal_block = time.choose({128, 64, 256}, causal);
    p.cpu_attention_gmac = double(rows) * (rows + 1) * D / (1000 * causal(p.causal_block));
}

AttentionTiming measure_attention(Gpu& gpu, Samples time, int64_t d, int64_t rows, int64_t H, bool half,
                                  int64_t window = 0) {
    using Seq = Gpu::Seq;
    Seq s(gpu);
    const int64_t G = H / 4;
    const int64_t n = rows * H * d;
    for (int slot : {0, 1, 2, 3, 4, 5, 6, 7}) std::fill_n(s.reserve(slot, n), n, .03125f);
    for (int slot : {8, 9}) s.reserve(slot, rows * H);
    auto* meta = reinterpret_cast<uint32_t*>(s.reserve(10, 4 * rows));
    for (int i = 0; i < rows; ++i) {
        meta[4 * i] = i;
        meta[4 * i + 1] = meta[4 * i + 2] = 0;
        meta[4 * i + 3] = rows;
    }
    const auto block = Seq::attn_block_rows(rows);
    const auto count = (rows + block - 1) / block;
    auto* tiles = reinterpret_cast<uint32_t*>(s.reserve(11, 4 * count));
    for (int i = 0; i < count; ++i) {
        tiles[4 * i] = i * block;
        tiles[4 * i + 1] = std::min(block, rows - i * block);
        tiles[4 * i + 2] = tiles[4 * i + 3] = 0;
    }
    Seq::AttnShape shape{rows, H, G, d, 0, window, float(1. / std::sqrt(double(d))), 0, false, 0, false, block};
    auto measure = [&](bool tiled, bool tensor, bool reverse = false) {
        set_gpu_attention_tensor(tensor);
        shape.blocks = tiled ? count : 0;
        auto forward = [&](bool save) { s.attention(0, 1, 2, 3, 1, 2, 10, 10, shape, 11, save ? 8 : -1); };
        if (reverse) {
            forward(true);
            s.run(false);
        }
        const int times = rows <= 64 ? 12 : 3;
        return time([&] {
            for (int i = 0; i < times; ++i) {
                if (reverse) s.attention_backward({0, 1, 2, 3, 4, 8, 10, 10, 11}, 9, 5, 6, 7, shape);
                else forward(false);
            }
            s.run(half);
        }) / times;
    };
    AttentionTiming t{d, rows, H, G, half};
    t.window = window;
    t.row_us = measure(false, false);
    if (gpu.caps().matrix && (d <= 128 || Seq::wide_head(d)) && d % 8 == 0) {
        // A wide tile can exceed a particular GPU's threadgroup limits.
        // Do not label a fallback to the row kernel as a tile measurement.
        const auto before = Seq::wide_counts().tiled;
        const auto us = measure(true, false);
        if (d <= 128 || Seq::wide_counts().tiled > before) t.tiled_us = us;
    }
    if (gpu.caps().tensor && gpu.attention_tensor_available(d)) t.tensor_us = measure(true, true);
    if (!half) {
        t.backward_us = measure(false, false, true);
        if (gpu.caps().tensor && gpu.attention_backward_tensor_available(d))
            t.tensor_backward_us = measure(true, true, true);
    }
    set_gpu_attention_tensor(true);
    return t;
}

void measure_gpu(Calibration& p, Samples time, const Weight& w32, const Weight& w16) {
    const auto begin = Clock::now();
    auto gpu = Gpu::create();
    if (!gpu) return;
    Gpu::Seq s(*gpu);
    *s.reserve(0, 1) = .25f;
    s.reserve(1, 1);
    auto copy = [&](int count, int64_t n) {
        for (int i = 0; i < count; ++i) s.copy(0, 1, n);
        s.run(false);
    };
    copy(1, 1);
    p.startup_us = elapsed(begin);
    p.submit_us = time([&] { copy(1, 1); });
    p.dispatch_us = std::max(.001, (time([&] { copy(128, 1); }) - p.submit_us) / 127);
    const int64_t n = time.quick ? 1 << 22 : 1 << 24;
    std::fill_n(s.reserve(0, n), n, .125f);
    s.reserve(1, n);
    p.gpu_gbps = 8. * n * 4 / (1000 * time([&] { copy(4, n); }));

    auto series = [&](Gpu::Seq& seq, const Weight& w, int64_t rows, int count) {
        for (int i = 0; i < count; ++i) seq.linear(0, 1, rows, w, nullptr);
        seq.run(w.is_fp16());
    };
    // An interval has to improve the geometric mean without slowing a
    // prompt, a decode or a batched workload by more than five percent.
    p.commit = 8;
    double best = 0;
    for (const int interval : {2, 16, 32}) {
        double sum = 0, worst = 0;
        for (const auto rows : {1, 32, 256}) {
            for (const Weight* w : {&w32, &w16}) {
                auto measure = [&](int k) {
                    set_commit_linears(k);
                    return time([&] { series(s, *w, rows, 32); });
                };
                const double baseline = measure(8);
                const double ratio = measure(interval) / baseline;
                sum += std::log(ratio);
                worst = std::max(worst, ratio);
            }
        }
        if (worst <= 1.05 && sum / 6 < best + std::log(.95)) p.commit = interval, best = sum / 6;
    }
    set_commit_linears(p.commit);
    auto rate = [&](const Weight& w, int64_t rows) {
        const auto count = rows <= 8 ? 32 : 8;
        const auto us = time([&] { series(s, w, rows, count); });
        return rows * w.numel() * count / (1000 * std::max(us * .5, us - p.submit_us));
    };
    auto rates = [&](const Weight& w) { return Rates{rate(w, 1), rate(w, 8), rate(w, 256)}; };
    p.gpu32 = rates(w32);
    p.gpu16 = rates(w16);
    p.streams = time.choose({1, 2, 4, 8}, [&](int workers) {
        if (workers > p.workers) return std::numeric_limits<double>::infinity();
        return time([&] {
            parallel_for(workers, [&](int) {
                Gpu::Seq local(*gpu);
                const auto size = 32 * w16.shape.back();
                std::fill_n(local.reserve(0, size), size, .125f);
                local.reserve(1, size);
                for (int i = 0; i < 8 / workers; ++i) series(local, w16, 32, 4);
            });
        });
    });
    for (const auto d : {32, 64, 96, 128, 256, 512}) {
        if (time.quick && d != 64 && d != 128 && !Gpu::Seq::wide_head(d)) continue;
        for (const auto rows : {32, 128, 512, 1024}) {
            if (time.quick && rows > 128) continue;
            if (rows == 1024 && d != 256) continue;
            for (bool half : {false, true}) {
                if (rows <= 512) p.attention.push_back(measure_attention(*gpu, time, d, rows, 8, half));
                if (d == 256) p.attention.push_back(measure_attention(*gpu, time, d, rows, 8, half, 512));
                if (d == 128) p.attention.push_back(measure_attention(*gpu, time, d, rows, 32, half));
            }
        }
    }
}
}  // namespace

int hardware_command(const std::vector<std::string>& args) {
    if (args[0] == "--profile") {
        if (args.size() != 1) throw std::invalid_argument("--profile takes no options");
        const auto path = profile_path();
        std::string status;
        const auto p = read_profile(path, &status);
        const auto body = p ? profile_json(*p) : std::format("{{\"hardware\": {}}}", hardware_json());
        std::printf("{\"path\": %s, \"status\": %s, \"profile\": %s}\n", json::quote(path).c_str(),
                    json::quote(status).c_str(), body.c_str());
        return 0;
    }
    Samples time{false};
    bool dry = false;
    auto out = profile_path();
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--quick") time.quick = true;
        else if (args[i] == "--dry-run") dry = true;
        else if (args[i] == "--out" && ++i < args.size()) out = args[i];
        else throw std::invalid_argument("expected --quick, --dry-run or --out FILE");
    }
    if (!dry && out.empty()) throw std::invalid_argument("no cache path, specify --out FILE");
    // The previous calibration must never affect the next one.
    setenv("TFI_PROFILE", "none", 1);
    Calibration p;
    const int64_t d = !gemm_prefers_batches() ? 192 : time.quick ? 1024 : 2048;
    const Tensor values({d, d}, .0625f);
    const Weight w32(values), w16 = Weight::fp16(values);
    measure_cpu(p, time, w32, w16);
    measure_gpu(p, time, w32, w16);
    p.measured_at = std::time(nullptr);
    const auto text = profile_json(p);
    if (dry) {
        std::fputs(text.c_str(), stdout);
        return 0;
    }
    const auto dir = std::filesystem::path(out).parent_path();
    if (!dir.empty()) std::filesystem::create_directories(dir);
    const auto tmp = std::format("{}.{}.tmp", out, getpid());
    try {
        std::ofstream f(tmp);
        f.exceptions(std::ios::badbit | std::ios::failbit);
        f << text;
        f.close();
        std::string error;
        if (!read_profile(tmp, &error)) throw std::runtime_error(error);
        std::filesystem::rename(tmp, out);
    } catch (...) {
        std::filesystem::remove(tmp);
        throw;
    }
    std::printf("wrote %s\n", out.c_str());
    return 0;
}
