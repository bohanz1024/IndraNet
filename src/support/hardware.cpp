#include "support/hardware.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <format>
#include <fstream>
#include <set>
#include <stdexcept>
#include <thread>
#include <tuple>

#include <sys/utsname.h>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sched.h>
#endif

#include "tfi/json.h"

namespace tfi::detail {
namespace {
constinit std::atomic<DeviceProbe> probe{nullptr};
constinit const char* cpu_math = "portable";

#ifdef __APPLE__
int64_t property(const char* key, int64_t fallback = 0) {
    uint64_t result = 0;
    size_t n = sizeof(result);
    return sysctlbyname(key, &result, &n, nullptr, 0) == 0 ? static_cast<int64_t>(result) : fallback;
}
#endif

CpuCaps discover_cpu() {
    CpuCaps c;
    struct utsname u{};
    if (uname(&u) == 0) c.system = std::format("{} {} {}", u.sysname, u.release, u.machine);
    c.name = u.machine;
    c.physical = c.logical = std::max(1u, std::thread::hardware_concurrency());
    c.math = cpu_math;
#ifdef __APPLE__
    char model[256]{};
    size_t n = sizeof(model);
    if (!sysctlbyname("machdep.cpu.brand_string", model, &n, nullptr, 0)) c.name = model;
    c.physical = property("hw.physicalcpu", c.logical);
    if (property("hw.nperflevels") > 1) {
        c.level0_cores = property("hw.perflevel0.physicalcpu");
        c.level1_cores = property("hw.perflevel1.physicalcpu");
    }
    c.memory_bytes = property("hw.memsize");
    c.cache_bytes = c.level0_cores ? property("hw.perflevel0.l2cachesize") : property("hw.l2cachesize");
#elif defined(__linux__)
    const long pages = sysconf(_SC_PHYS_PAGES), size = sysconf(_SC_PAGESIZE);
    if (pages > 0 && size > 0) c.memory_bytes = int64_t(pages) * size;
    std::ifstream info("/proc/cpuinfo");
    for (std::string line; std::getline(info, line);)
        if (line.starts_with("model name") && line.find(':') != line.npos) {
            c.name = line.substr(line.find(':') + 1);
            break;
        }
    cpu_set_t mask;
    if (!sched_getaffinity(0, sizeof(mask), &mask)) {
        c.logical = std::max(1, CPU_COUNT(&mask));
        std::set<std::pair<int, int>> cores;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (!CPU_ISSET(cpu, &mask)) continue;
            const auto dir = std::format("/sys/devices/system/cpu/cpu{}/topology/", cpu);
            int socket, core;
            if (std::ifstream(dir + "physical_package_id") >> socket && std::ifstream(dir + "core_id") >> core)
                cores.emplace(socket, core);
        }
        c.physical = cores.empty() ? c.logical : std::ssize(cores);
    }
#endif
    return c;
}

bool same(const json::Value& a, const json::Value& b) {
    if (a.type != b.type) return false;
    if (a.is_string()) return a.string == b.string;
    if (a.is_number()) return a.number == b.number;
    if (a.is_bool()) return a.boolean == b.boolean;
    if (!a.is_object() || a.keys.size() != b.keys.size()) return false;
    for (const auto& key : b.keys)
        if (!a.find(key) || !same(a.at(key), b.at(key))) return false;
    return true;
}

double metric(const json::Value& obj, const char* name, double low = 1.e-8, double high = 1.e8) {
    const double v = obj.at(name).as_number();
    if (!(v >= low && v <= high)) throw std::invalid_argument(std::format("invalid {}", name));
    return v;
}

int64_t count(const json::Value& obj, const char* name, int64_t low, int64_t high) {
    metric(obj, name, low, high);
    return obj.at(name).as_int();
}

std::string rates_json(const Rates& a) {
    return std::format(R"({{"gemv": {}, "small": {}, "gemm": {}}})", a.gemv, a.small, a.gemm);
}

Rates rates(const json::Value& a) { return {metric(a, "gemv"), metric(a, "small"), metric(a, "gemm")}; }

}  // namespace

void register_device_probe(DeviceProbe fn, const char* math) {
    cpu_math = math;
    probe = fn;
}

const CpuCaps& cpu_caps() {
    static const auto cpu = discover_cpu();
    return cpu;
}

std::string hardware_json() {
    const auto& c = cpu_caps();
    const auto fn = probe.load();
    const auto g = fn ? fn() : DeviceCaps{};
    return std::format(
        R"({{"system": {}, "cpu": {}, "math": {}, "logical": {}, "physical": {}, "level0_cores": {}, )"
        R"("level1_cores": {}, "memory_bytes": {}, "cache_bytes": {}, "backend": {}, "device": {}, "device_id": {}, )"
        R"("family": {}, "unified": {}, "half": {}, "matrix": {}, "tensor": {}, "max_threads": {}, )"
        R"("local_bytes": {}, "max_buffer_bytes": {}, "working_set_bytes": {}}})",
        json::quote(c.system), json::quote(c.name), json::quote(c.math), c.logical, c.physical, c.level0_cores,
        c.level1_cores, c.memory_bytes, c.cache_bytes, json::quote(g.name), json::quote(g.device), json::quote(g.id),
        g.family, g.unified_memory, g.fp16_multiply, g.matrix, g.tensor, g.max_threads, g.local_bytes,
        g.max_buffer_bytes, g.working_set_bytes);
}

std::string profile_path() {
    if (const char* p = std::getenv("TFI_PROFILE"); p && *p) return std::string_view(p) == "none" ? "" : p;
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) return std::string(xdg) + "/tfi/hardware.json";
    if (const char* home = std::getenv("HOME"); home && *home) return std::string(home) + "/.cache/tfi/hardware.json";
    return {};
}

double Rates::at(int64_t rows) const {
    if (rows <= 1) return gemv;
    if (rows >= 256) return gemm;
    const double t = std::log2(static_cast<double>(rows));
    return rows <= 8 ? std::lerp(gemv, small, t / 3.) : std::lerp(small, gemm, (t - 3.) / 5.);
}

const AttentionTiming* Calibration::sample(int64_t width, int64_t rows, int64_t heads, int64_t kv_heads,
                                            bool half, int64_t window) const {
    const AttentionTiming* best = nullptr;
    for (const auto& t : attention) {
        if (width != t.width || heads != t.heads || kv_heads != t.kv_heads || half != t.half || window != t.window)
            continue;
        if (window && (rows > window) != (t.rows > window)) continue;
        if (rows < t.rows / 2 || rows > 2 * t.rows) continue;
        if (!best || std::abs(rows - t.rows) < std::abs(rows - best->rows)) best = &t;
    }
    return best;
}

std::string profile_json(const Calibration& p) {
    auto text = std::format(
        "{{\n  \"schema\": 1, \"measured_at\": {},\n  \"hardware\": {},\n"
        "  \"cpu\": {{\"fp32\": {}, \"fp16\": {}, \"copy_gbps\": {}, \"attention_gmac\": {},\n"
        "          \"workers\": {}, \"direct_queries\": {}, \"prefix_tile\": {}, \"causal_block\": {}}},\n  \"gpu\": ",
        p.measured_at, hardware_json(), rates_json(p.cpu32), rates_json(p.cpu16), p.cpu_gbps, p.cpu_attention_gmac,
        p.workers, p.direct_queries, p.prefix_tile, p.causal_block);
    if (!p.has_gpu()) return text + "null\n}\n";
    text += std::format(
        "{{\"fp32\": {}, \"fp16\": {}, \"copy_gbps\": {},\n"
        "          \"startup_us\": {}, \"submit_us\": {}, \"dispatch_us\": {}, \"commit\": {}, \"streams\": {},\n"
        "          \"attention\": [", rates_json(p.gpu32), rates_json(p.gpu16), p.gpu_gbps, p.startup_us, p.submit_us,
        p.dispatch_us, p.commit, p.streams);
    for (const auto& t : p.attention) {
        if (&t != p.attention.data()) text += ',';
        text += std::format("\n    {{\"width\": {}, \"rows\": {}, \"heads\": {}, \"kv_heads\": {}, "
                            "\"half\": {}, \"window\": {}, \"row_us\": {}, \"tiled_us\": {}, "
                            "\"tensor_us\": {}, \"backward_us\": {}, \"tensor_backward_us\": {}}}",
                            t.width, t.rows, t.heads, t.kv_heads, t.half, t.window, t.row_us, t.tiled_us, t.tensor_us,
                            t.backward_us, t.tensor_backward_us);
    }
    return text + "\n  ]}\n}\n";
}

Profile read_profile(const std::string& path, std::string* status) {
    auto message = [&](const std::string& s) { if (status) *status = s; };
    try {
        if (path.empty()) { message("disabled"); return {}; }
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) { message("missing"); return {}; }
        const auto size = in.tellg();
        if (size <= 0 || size > 65536) throw std::invalid_argument("invalid profile size");
        std::string text(static_cast<size_t>(size), '\0');
        if (!in.seekg(0).read(text.data(), size)) throw std::invalid_argument("unreadable profile");
        const auto root = json::parse(text);
        if (root.at("schema").as_number() != 1) throw std::invalid_argument("unknown profile schema");
        auto p = std::make_shared<Calibration>();
        p->measured_at = count(root, "measured_at", 0, 100000000000);
        const auto now = std::time(nullptr);
        if (p->measured_at < now - 90 * 86400 || p->measured_at > now + 60)
            throw std::invalid_argument("stale profile");
        const auto& hw = root.at("hardware");
        if (!same(hw, json::parse(hardware_json()))) throw std::invalid_argument("hardware mismatch");
        const auto& c = root.at("cpu");
        p->cpu32 = rates(c.at("fp32"));
        p->cpu16 = rates(c.at("fp16"));
        p->cpu_gbps = metric(c, "copy_gbps");
        p->cpu_attention_gmac = metric(c, "attention_gmac");
        p->workers = count(c, "workers", 1, cpu_caps().logical);
        p->direct_queries = count(c, "direct_queries", 0, 128);
        p->prefix_tile = count(c, "prefix_tile", 1, 4096);
        p->causal_block = count(c, "causal_block", 1, 1024);
        p->memory_budget = cpu_caps().memory_bytes / 8;
        const auto& g = root.at("gpu");
        if (g.is_null() != hw.at("backend").as_string().empty()) throw std::invalid_argument("missing device data");
        if (!g.is_null()) {
            p->gpu32 = rates(g.at("fp32"));
            p->gpu16 = rates(g.at("fp16"));
            p->gpu_gbps = metric(g, "copy_gbps");
            p->startup_us = metric(g, "startup_us");
            p->submit_us = metric(g, "submit_us");
            p->dispatch_us = metric(g, "dispatch_us");
            p->commit = count(g, "commit", 1, 256);
            p->streams = count(g, "streams", 1, std::min<int64_t>(64, cpu_caps().logical));
            std::set<std::tuple<int64_t, int64_t, int64_t, int64_t, bool, int64_t>> seen;
            const auto& samples = g.at("attention");
            if (!samples.is_array() || samples.array.empty()) throw std::invalid_argument("missing attention data");
            for (const auto& obj : samples.array) {
                auto& t = p->attention.emplace_back();
                t.width = count(obj, "width", 1, 512);
                t.rows = count(obj, "rows", 1, 65536);
                t.heads = count(obj, "heads", 1, 65536);
                t.kv_heads = count(obj, "kv_heads", 1, t.heads);
                if (t.heads % t.kv_heads) throw std::invalid_argument("invalid head grouping");
                t.half = obj.at("half").as_bool();
                // Earlier profiles only measured unwindowed attention.
                if (obj.find("window")) t.window = count(obj, "window", 0, INT32_MAX);
                if (!seen.emplace(t.width, t.rows, t.heads, t.kv_heads, t.half, t.window).second)
                    throw std::invalid_argument("duplicate sample");
                t.row_us = metric(obj, "row_us");
                t.tiled_us = metric(obj, "tiled_us", 0);
                t.tensor_us = metric(obj, "tensor_us", 0);
                t.backward_us = metric(obj, "backward_us", 0);
                t.tensor_backward_us = metric(obj, "tensor_backward_us", 0);
            }
            for (const auto& key : {"working_set_bytes", "max_buffer_bytes"}) {
                const auto limit = hw.at(key).as_int();
                if (limit > 0 && (p->memory_budget == 0 || limit / 4 < p->memory_budget))
                    p->memory_budget = limit / 4;
            }
        }
        message("active");
        return p;
    } catch (const std::exception& e) {
        message(e.what());
        return {};
    }
}

}  // namespace tfi::detail
