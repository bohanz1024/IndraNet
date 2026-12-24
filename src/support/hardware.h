// Discovery and measurements shared by settings, placement and the offline
// calibrator. The backend supplies its own read-only device probe.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tfi::detail {

struct CpuCaps {
    std::string name, system, math;
    int64_t logical = 1, physical = 1, level0_cores = 0, level1_cores = 0;
    int64_t memory_bytes = 0, cache_bytes = 0;
};

struct DeviceCaps {
    const char* name = "";  // backend, empty when unavailable
    bool unified_memory = false, fp16_multiply = false;
    int64_t max_buffer_bytes = 0, working_set_bytes = 0;
    std::string device, id;
    int64_t family = 0, max_threads = 0, local_bytes = 0;
    bool matrix = false, tensor = false;
};

const CpuCaps& cpu_caps();
using DeviceProbe = DeviceCaps (*)();
void register_device_probe(DeviceProbe probe, const char* math);
std::string hardware_json();
std::string profile_path();

struct Rates {
    // Billions of multiply-adds per second at 1, 8 and 256 rows.
    double gemv = 0, small = 0, gemm = 0;
    double at(int64_t rows) const;
};

struct AttentionTiming {
    int64_t width = 0, rows = 0, heads = 0, kv_heads = 0;
    bool half = false;
    // A zero means this variant wasn't measured on this device.
    double row_us = 0, tiled_us = 0, tensor_us = 0;
    double backward_us = 0, tensor_backward_us = 0;
    int64_t window = 0;
};

struct Calibration {
    int64_t measured_at = 0;
    Rates cpu32, cpu16, gpu32, gpu16;
    double cpu_gbps = 0, cpu_attention_gmac = 0;
    int64_t workers = 0, direct_queries = 0, prefix_tile = 0, causal_block = 0;
    double gpu_gbps = 0, startup_us = 0, submit_us = 0, dispatch_us = 0;
    int64_t commit = 0, streams = 0;
    std::vector<AttentionTiming> attention;
    bool has_gpu() const { return gpu_gbps > 0; }
    const AttentionTiming* sample(int64_t width, int64_t rows, int64_t heads, int64_t kv_heads, bool half,
                                  int64_t window) const;
    // Limit scratch without rejecting a single large request.
    int64_t memory_budget = 0;
};

using Profile = std::shared_ptr<const Calibration>;
std::string profile_json(const Calibration& p);
Profile read_profile(const std::string& path, std::string* status = nullptr);
Profile profile();  // refreshed with reload_settings(), never benchmarks

}  // namespace tfi::detail
