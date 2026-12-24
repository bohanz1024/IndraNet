// The compiler checks named MDL values and the runtime binds hooks using the same ports.
#pragma once

#include <charconv>
#include <cstdint>
#include <format>
#include <string>
#include <string_view>

namespace tfi::detail {

inline std::string layer_prefix(int64_t layer) { return std::format("blocks.{}.", layer); }

// A named block hook, or -1 for the embedding and final hooks.
inline int64_t hook_layer(std::string_view name) {
    if (!name.starts_with("blocks.")) return -1;
    int64_t layer;
    const char* end = name.data() + name.size();
    const auto parsed = std::from_chars(name.data() + 7, end, layer);
    return parsed.ec == std::errc{} && parsed.ptr != end && *parsed.ptr == '.' ? layer : -1;
}

// Names of a block's hook points and parameters, by index (`using namespace detail::names` brings them in).
namespace names {

// A block's hook points, in the order of BlockProgram::hooks.
enum HookPoint {
    kHookResidPre,
    kHookAttnIn,
    kHookAttnOut,
    kHookMlpIn,
    kHookMlpOut,
    kHookResidMid,
    kHookResidPost,
    kHookQ,
    kHookK,
    kHookV,
    kHookPattern,
    kHookZ,
    kHookPre,
    kHookUp,
    kHookPost,
    kHookPoints
};
inline constexpr std::string_view kPorts[kHookPoints] = {
    "residual",      "attention_in", "attention_out", "mlp_in", "mlp_out",
    "middle",        "output",       "query",         "key",    "value",
    "probabilities", "context",      "preactivation", "up",     "hidden"};
inline constexpr const char* kHookSuffix[kHookPoints] = {
    "hook_resid_pre",    "hook_attn_in",    "hook_attn_out", "hook_mlp_in",  "hook_mlp_out",
    "hook_resid_mid",    "hook_resid_post", "attn.hook_q",   "attn.hook_k",  "attn.hook_v",
    "attn.hook_pattern", "attn.hook_z",     "mlp.hook_pre",  "mlp.hook_up", "mlp.hook_post"};
// A block's parameters, in the order of BlockProgram::parameters.
enum Param {
    kParamQ,
    kParamK,
    kParamV,
    kParamO,
    kParamUp,
    kParamGate,
    kParamDown,
    kParamLn1,
    kParamLn1Post,
    kParamLn2,
    kParamLn2Post,
    kParamQNorm,
    kParamKNorm,
    kParams
};
inline constexpr const char* kParamPrefix[kParams] = {
    "attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.o_proj", "mlp.up",      "mlp.gate",   "mlp.down",
    "ln1",         "ln1_post",    "ln2",         "ln2_post",    "attn.q_norm", "attn.k_norm"};

}  // namespace names
}  // namespace tfi::detail
