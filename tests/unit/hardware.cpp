#include "tests.h"

#include <ctime>

#include "backend/backend_impl.h"
#include "model/transformer/placement.h"
#include "support/hardware.h"
#include "support/settings.h"

namespace {
struct Environment {
    std::map<std::string, std::optional<std::string>> old;
    void set(const char* key, const char* value) {
        if (!old.contains(key)) {
            const auto* p = std::getenv(key);
            old[key] = p ? std::optional<std::string>{p} : std::nullopt;
        }
        if (value) setenv(key, value, 1);
        else unsetenv(key);
    }
    ~Environment() {
        for (const auto& [key, value] : old) {
            if (value) setenv(key.c_str(), value->c_str(), 1);
            else unsetenv(key.c_str());
        }
        reload_settings();
    }
};
}  // namespace

void test_hardware() {
    using namespace tfi::detail;
    RowBatch packed;
    for (int i = 0; i < 8; ++i) packed.add(40, 33);
    CHECK(attention_work(packed, 19, 0) == 30096);
    CHECK(attention_work(packed, 19, 32) == 2 * 264 * 32);
    RowBatch joined;
    joined.add(1, 4);
    joined.add(3, 2);
    joined.join = {1, 2};
    CHECK(attention_work(joined, 0, 0) == 0);
    CHECK(attention_work(joined, 1, 3) == 2 * (2 + 3 + 3 + 3));
    CHECK(attention_work(joined, 2, 3) == 2 * (2 + 3 + 3 + 3 + 3 + 3));
    CHECK(attention_work(joined, 2, 0) == 2 * (2 + 3 + 4 + 5 + 4 + 5));
    const auto& cpu = cpu_caps();
    CHECK(cpu.logical > 0 && cpu.physical > 0);
    Environment env;
    env.set("TFI_BACKEND", "none");
    env.set("TFI_THREADS", nullptr);
    const auto path = std::format("/tmp/tfi-hardware-{}.json", getpid());
    env.set("TFI_PROFILE", path.c_str());
    CHECK(profile_path() == path);
    Calibration p;
    p.measured_at = std::time(nullptr);
    p.cpu32 = {10, 40, 200};
    p.cpu16 = {20, 60, 240};
    p.cpu_gbps = 80;
    p.cpu_attention_gmac = 24;
    p.workers = 1;
    p.prefix_tile = 1024;
    p.causal_block = 64;
    p.direct_queries = 4;
    const auto good = profile_json(p);
    auto write = [&](const std::string& text) {
        std::ofstream(path) << text;
        reload_settings();
    };
    write(good);
    CHECK(profile() && !profile()->has_gpu());
    CHECK(num_threads() == 1 && knob_int(Knob::prefix_tile) == 1024);
    CHECK(!explicit_knob(Knob::prefix_tile));
    set_setting("cpu.prefix_tile", 512);  // even the compiled default wins
    reload_settings();
    CHECK(knob_int(Knob::prefix_tile) == 512 && explicit_knob(Knob::prefix_tile));
    reset_setting("cpu.prefix_tile");
    CHECK(knob_int(Knob::prefix_tile) == 1024);
    env.set("TFI_THREADS", "3");
    reload_settings();
    CHECK(num_threads() == 3 && explicit_knob(Knob::threads));
    env.set("TFI_THREADS", nullptr);
    for (const auto& [key, bad] : std::vector<std::pair<std::string, std::string>>{
             {"scheme", "1"}, {"schema", "3"}, {"measured_at", "1e38"}, {"measured_at", "0"},
             {"logical", "99999999"}, {"device_id", "\"other\""}, {"gemm", "-1"}, {"workers", "1.5"}}) {
        auto text = good;
        const auto at = text.find(json::quote(key));
        if (at == std::string::npos) text = "{";
        else {
            const auto start = text.find(':', at) + 1;
            text.replace(start, text.find_first_of(",}", start) - start, bad);
        }
        write(text);
        CHECK(!profile());
        CHECK(knob_int(Knob::prefix_tile) == 512);
    }
    std::remove(path.c_str());
    reload_settings();
    CHECK(!profile());

    // Deterministic cost crossings, independent of whether the host has Metal.
    p.gpu32 = {12, 80, 400};
    p.gpu16 = {20, 120, 1600};
    p.gpu_gbps = 100;
    p.startup_us = 200000;
    p.submit_us = 100;
    p.dispatch_us = 2;
    Region r{256, 8, 1, 1.e7};
    CHECK(estimate(p, r).prefer_gpu());
    r.cold = true;
    CHECK(!estimate(p, r).prefer_gpu());
    r.cold = false;
    r.gpu_bytes = 2.e9;
    CHECK(!estimate(p, r).prefer_gpu());
    r.gpu_bytes = 0;
    r.half = true;
    const auto half = estimate(p, r).gpu;
    r.half = false;
    CHECK(estimate(p, r).gpu > half);
    r.backward = true;
    const auto full = estimate(p, r).gpu;
    r.half = true;
    CHECK(estimate(p, r).gpu == full);
    CHECK((Cost{100, 103}.prefer_gpu(true)));
    CHECK((!Cost{100, 103}.prefer_gpu(false)));

    // A seven-row gradient can favor the GPU yet run after the corrupted
    // baseline. At 100M weights per layer the warm overlap cutoff is 10.
    p.streams = 3;
    Region grad{7, 36, 72, 36.e8};
    grad.backward = true;
    CHECK(estimate(p, grad).prefer_gpu());
    CHECK(!overlap_single_gradient(p, 7, true, 1.e8));
    CHECK(overlap_single_gradient(p, 10, true, 1.e8));
    CHECK(overlap_single_gradient(p, 7, false, 1.e8));
    p.streams = 2;
    CHECK(!overlap_single_gradient(p, 10, true, 1.e8));
    CHECK(!overlap_single_gradient(p, 10, false, 1.e8));

    p.attention.push_back({64, 32, 8, 2, false, 6, 4, 8, 3, 8});
    Gpu::Seq::AttnShape shape{32, 8, 2, 64, 0, 0, .125f, 0, false, 1, false, 32, true};
    CHECK(attention_variant(p, shape, false, false) == AttentionVariant::tiled);
    CHECK(attention_variant(p, shape, false, true) == AttentionVariant::row);
    CHECK(attention_variant(p, shape, true, false) == AttentionVariant::automatic);
    for (int field = 0; field < 6; ++field) {
        auto other = shape;
        if (field == 0) other.D = 128;
        if (field == 1) other.Hkv = 4;
        if (field == 2) other.single_sequence = false;
        if (field == 3) other.Tp = 1024;
        if (field == 4) other.window = 16;
        if (field == 5) other.blocks = 0;
        CHECK(attention_variant(p, other, false, false) == AttentionVariant::automatic);
    }

    // Packed decodes can have many rows but only one per segment.
    using Seq = Gpu::Seq;
    CHECK(!Seq::attention_blocks(256, 31, false));
    CHECK(Seq::attention_blocks(256, 32, false));
    CHECK(!Seq::attention_blocks(256, 64, true));
    CHECK(Seq::attention_blocks(256, 128, true));
    CHECK(Seq::attention_blocks(512, 32, true));
    CHECK(!Seq::attention_blocks(512, 1, false));
    p.attention.push_back({256, 1024, 8, 2, true, 3, 8, 6, 0, 0, 512});
    shape = {513, 8, 2, 256, 0, 512, 1.f, 0, false, 9, false, 64, true};
    CHECK(attention_variant(p, shape, true, false) == AttentionVariant::row);
    shape.rows = 512;
    CHECK(attention_variant(p, shape, true, false) == AttentionVariant::automatic);
    shape.rows = 1024;
    shape.window = 0;
    CHECK(attention_variant(p, shape, true, false) == AttentionVariant::automatic);
}
