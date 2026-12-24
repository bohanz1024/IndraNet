// The engine's settings: its tunable parameters (placement thresholds, batch sizes, chunk sizes, CPU tiles), every
// one a number. They choose where and in what batches work runs, never what it computes: a different value makes a
// command faster or slower and moves its results at most by the CPU's and GPU's rounding. docs/settings.md lists
// them; config/tfi.json holds the defaults.
//
// Each source overrides only the keys it sets, in increasing order of precedence.
//   1. Compiled defaults.
//   2. An optional hardware profile created by tfi_tune --calibrate.
//   3. $XDG_CONFIG_HOME/tfi/config.json, else ~/.config/tfi/config.json.
//   4. A file named by TFI_CONFIG.
//   5. A positive TFI_THREADS for cpu.threads.
//   6. Process overrides such as set_setting, set_num_threads and indra's --threads.
// TFI_PROFILE selects a profile file. TFI_PROFILE=none disables profile loading. Missing, expired, incompatible
// or invalid profiles are ignored. Explicit settings win even when equal to the compiled default.
// Files and environment variables are read at first use and on reload_settings. A config file holds sections of
// keys, {"placement": {"gpu_min_rows": 256}}, plus an optional "schema": 1 and an "about" object that is not read.
// An unknown key, a value that isn't a number, a fraction for a whole-number setting, or a value out of range is an
// error naming the file and the key.
#pragma once

#include <string>
#include <vector>

namespace tfi {

struct Setting {
    std::string key;     // "placement.gpu_min_rows"
    double value = 0;    // in effect
    double default_value = 0;
    double min = 0, max = 0;
    bool integer = false;  // a whole number
    std::string source;    // "default", a file's path, "TFI_THREADS", or "set_setting"
    std::string help;
};

// Every setting, in the order docs/settings.md lists them.
std::vector<Setting> settings();
// The value in effect for `key`; std::invalid_argument for an unknown key.
double setting(const std::string& key);
// Overrides `key` for this process. Throws std::invalid_argument for an unknown key or a bad value.
void set_setting(const std::string& key, double value);
// Drops set_setting's override of `key`: the files, the environment or the default decide again.
void reset_setting(const std::string& key);
// Reads the files and the environment again (set_setting's overrides stay). Throws, keeping the previous values,
// if a config file is unreadable or holds a bad key or value.
void reload_settings();
// The values in effect as a config file: every key, or only those that differ from the defaults.
std::string settings_json(bool only_changed = false);

}  // namespace tfi
